"""変換したモデルで訳す (確認用)。

使い方: USE_OS_COREAI=1 python translate.py <HF のモデルのフォルダ> <.aimodel> [--to en|zh-hans|ko] 文...
"""
import argparse, asyncio, time
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from coreai.authoring import AIModelAsset
from coreai.runtime import NDArray, SpecializationOptions, ComputeUnitKind  # noqa: E401
import json
from static_plamo import MAX_LEN, rope_table

PREFILL = 64


NEG = -30000.0  # fp16 で -inf の代わり


def rope_tables(model_dir):
    rp = json.load(open(f"{model_dir}/config.json"))["rope_parameters"]
    full, local = rp["full_attention"], rp["sliding_attention"]
    cf, sf = rope_table(128, full["rope_theta"], full if full.get("rope_type") == "yarn" else None, MAX_LEN)
    cl, sl = rope_table(128, local["rope_theta"], None, MAX_LEN)
    return [t.numpy().astype(np.float16) for t in (cf, sf, cl, sl)]


def inputs(tables, start, T, n):
    """位置 start から T 個 (うち本物は n 個) のトークンを読むときの、ID 以外の入力。"""
    pos = np.minimum(np.arange(start, start + T), MAX_LEN - 1)
    onehot = np.zeros((1, 1, MAX_LEN, T), np.float16)
    onehot[0, 0, pos[:n], np.arange(n)] = 1  # パディングはキャッシュに書かない
    keep = 1 - onehot.sum(-1, keepdims=True)
    old = np.where(np.arange(MAX_LEN)[None] < start, 0, NEG).repeat(T, 0)   # キャッシュは start より前だけ
    new = np.where(np.arange(T)[None] <= np.arange(T)[:, None], 0, NEG)     # 今回の分は因果
    mask = np.concatenate([old, new], 1).astype(np.float16)[None, None]
    feed = {k: NDArray(np.ascontiguousarray(t[pos][None, None])) for k, t in zip(("cos_full", "sin_full", "cos_local", "sin_local"), tables)}
    return feed | {"onehot": NDArray(onehot), "keep": NDArray(keep), "mask": NDArray(mask)}


def prompt(text, target):
    return ("<|plamo:tag|>dataset<|plamo:msg|>translation"
            f"<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>{text}"
            f"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{target}<|plamo:msg|>")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("aimodel")
    ap.add_argument("--to", default="en")
    ap.add_argument("--compute", default="neural_engine", choices=["neural_engine", "gpu"])
    ap.add_argument("text", nargs="+")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    stop = {tok.convert_tokens_to_ids("<|plamo:tag|>"), tok.convert_tokens_to_ids("<|plamo:bos|>"), 1}
    tables = rope_tables(a.model_dir)
    opts = SpecializationOptions.from_preferred_compute_unit_kind(getattr(ComputeUnitKind, a.compute)())
    async with AIModelAsset.load(Path(a.aimodel)).executable(opts) as model:
        n = 0
        while True:  # 区間の数
            try:
                model.load_function(f"prefill_{n}")
            except Exception:
                break
            n += 1
        fns = {k: [model.load_function(f"{k}_{c}") for c in range(n)] for k in ("prefill", "decode")}

        async def step(kind, ids, start, T, last):
            common = inputs(tables, start, T, len(ids))
            h = NDArray(np.array([ids + [3] * (T - len(ids))], np.int32))
            for c, f in enumerate(fns[kind]):
                feed = {"input_ids" if c == 0 else "hidden": h} | common
                if c == n - 1:
                    sel = np.zeros((1, 1, T), np.float16); sel[0, 0, last] = 1
                    feed["lastsel"] = NDArray(sel)
                o = await f(feed, state=states[c])
                h = o["logits" if c == n - 1 else "hidden"]
            return h.numpy()

        for text in a.text:
            t = time.time()
            ids = tok(prompt(text, a.to))["input_ids"]
            states = [{kv: NDArray(np.zeros((16 // n, 1, 1, MAX_LEN, 128), np.float16)) for kv in "kv"} for _ in range(n)]
            for s in range(0, len(ids), PREFILL):  # 64 トークンずつ読み込む
                ch = ids[s:s + PREFILL]
                lg = await step("prefill", ch, s, PREFILL, len(ch) - 1)
            out, pos = [], len(ids)
            for _ in range(160):
                nxt = int(lg.argmax(-1)[0])
                if nxt in stop:
                    break
                out.append(nxt)
                lg = await step("decode", [nxt], pos, 1, 0)
                pos += 1
            print(f"{round((time.time() - t) * 1000)}ms\t{tok.decode(out)}", flush=True)


asyncio.run(main())
