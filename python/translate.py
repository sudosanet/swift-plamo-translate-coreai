"""変換したモデルで訳す (確認用)。

使い方: USE_OS_COREAI=1 python translate.py <HF のモデルのフォルダ> <.aimodel> [--to en|zh-hans|ko] 文...
"""
import argparse, asyncio, time
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from coreai.authoring import AIModelAsset
from coreai.runtime import NDArray, SpecializationOptions, ComputeUnitKind
from static_plamo import MAX_LEN

PREFILL = 64


def mask(start, T):
    q = np.arange(start, start + T)[:, None]
    k = np.arange(MAX_LEN)[None]
    return np.where(k <= q, 0, -np.inf).astype(np.float16)[None, None]


def prompt(text, target):
    return ("<|plamo:tag|>dataset<|plamo:msg|>translation"
            f"<|plamo:tag|>input<|plamo:key|>lang<|plamo:val|>ja<|plamo:msg|>{text}"
            f"<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>{target}<|plamo:msg|>")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("aimodel")
    ap.add_argument("--to", default="en")
    ap.add_argument("text", nargs="+")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model_dir, trust_remote_code=True)
    stop = {tok.convert_tokens_to_ids("<|plamo:tag|>"), tok.convert_tokens_to_ids("<|plamo:bos|>"), 1}
    opts = SpecializationOptions.from_preferred_compute_unit_kind(ComputeUnitKind.gpu())
    async with AIModelAsset.load(Path(a.aimodel)).executable(opts) as model:
        pre, dec = model.load_function("prefill"), model.load_function("decode")
        for text in a.text:
            t = time.time()
            ids = tok(prompt(text, a.to))["input_ids"]
            st = {n: NDArray(np.zeros((16, 1, 1, MAX_LEN, 128), np.float16)) for n in ("k_cache", "v_cache")}
            for s in range(0, len(ids), PREFILL):  # 64 トークンずつ読み込む
                ch = ids[s:s + PREFILL]
                o = await pre({"input_ids": NDArray(np.array([ch + [3] * (PREFILL - len(ch))], np.int32)),
                               "positions": NDArray(np.arange(s, s + PREFILL, dtype=np.int32)),
                               "mask": NDArray(mask(s, PREFILL)),
                               "last": NDArray(np.array([len(ch) - 1], np.int32))}, state=st)
            lg, out, pos = o["logits"].numpy(), [], len(ids)
            for _ in range(160):
                nxt = int(lg.argmax(-1)[0])
                if nxt in stop:
                    break
                out.append(nxt)
                o = await dec({"input_ids": NDArray(np.array([[nxt]], np.int32)),
                               "positions": NDArray(np.array([pos], np.int32)),
                               "mask": NDArray(mask(pos, 1)),
                               "last": NDArray(np.array([0], np.int32))}, state=st)
                lg, pos = o["logits"].numpy(), pos + 1
            print(f"{round((time.time() - t) * 1000)}ms\t{tok.decode(out)}", flush=True)


asyncio.run(main())
