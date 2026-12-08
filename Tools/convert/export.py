"""PLaMo 3 Translate を Core AI のモデル (.aimodel) に変換する。

使い方: python export.py [--plamo <HF のモデルのフォルダ>] [--bits 4|8|16] [--out ../../models]
--plamo を省くと Hugging Face から pfnet/plamo-3-translate-0.8b を落とす。
<out> に .aimodel・tokenizer.jsonl・README.md (モデルカード)・LICENSE (PLaMo Community License) と、
PlamoTranslator.download が読む manifest.json (Releases に 1 つずつ置くファイルの名前・場所・サイズ・SHA-256) を書く。

モデルは 8 層ずつの区間に分ける (1 つの区間が大きすぎると Neural Engine に載らない)。
区間ごとに prefill_<n> (64 トークン) と decode_<n> (1 トークン) の関数を持つ。

重みは既定で int4 (入力を 4 つに分け、それぞれ行ごとに fp16 のスケール) にする。--bits 8 なら int8 (行ごとのスケール)。
埋め込みと出力層も同じ。--bits 16 なら量子化しない (fp16)。
"""
import argparse, hashlib, json, shutil, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
import coreai_torch._compression.custom_layers  # noqa: F401  torch.ops.coreai.* を登録する
from coreai_torch import TorchConverter, get_decomp_table
from static_plamo import StaticPlamo, MAX_LEN, rot_half

PREFILL = 64
LAYERS_PER_CHUNK = 8  # 16 層を 1 つにすると Neural Engine で動かない。区間ごとに全体注意の層が 1 つ入る
DTYPES = {4: torch.int4, 8: torch.int8}
LINEAR_SCALE = 64  # 量子化した線形層は、入力をこれで割って掛け、出力に掛け戻す
INT4_GROUPS = 4  # int4 は入力の次元を 4 つに分け、別々の行列積にして足す
LM_HEAD_PARTS = 4  # int4 の出力層は行を 4 つに分ける。1 つのままだと GPU に回される (int8 は分けると Neural Engine のコンパイルが失敗する)


def quantize(w, bits):
    """行ごとに 1 つのスケールの対称量子化。誤差 (2 乗和) がいちばん小さくなる切り詰め幅を行ごとに選ぶ。
    Neural Engine (macOS 27.2) は、ブロックごとのスケールのうち「出力 1 行 × 入力の一部」を正しく計算できない。
    出力 2 行以上のブロックなら値は合うが、GPU の処理が大きく増えて 3 倍遅い。"""
    w = w.float()
    qmax = 2 ** (bits - 1) - 1
    amax = w.abs().amax(1, keepdim=True).clamp(min=1e-8)
    best_err = torch.full_like(amax, float("inf"))
    best_scale = amax / qmax
    for r in torch.linspace(0.5, 1.0, 26):
        sc = amax * r / qmax
        err = ((torch.round(w / sc).clamp(-qmax - 1, qmax) * sc - w) ** 2).sum(1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, sc, best_scale)
    q = torch.round(w / best_scale).clamp(-qmax - 1, qmax).to(torch.int8)
    return q, best_scale.to(torch.float16)


class QWeight(nn.Module):
    """モデルを読み込むときに fp16 へ戻す (constexpr) 量子化済みの重み。"""
    def __init__(self, w, bits):
        super().__init__()
        q, s = quantize(w, bits)
        self.register_buffer("q", q)
        self.register_buffer("s", s)
        self.bits = bits

    def forward(self):
        return torch.ops.coreai.constexpr_blockwise_shift_scale(self.q, self.s, input_dtype=DTYPES[self.bits])


class QLinear(nn.Module):
    """int4 は入力の次元を分けて、ブロックごとのスケールの代わりにする (行ごとのスケールなら Neural Engine で正しい)。"""
    def __init__(self, lin, bits):
        super().__init__()
        w = lin.weight.data
        g = INT4_GROUPS if bits == 4 else 1
        n = w.shape[1] // g
        self.ws = nn.ModuleList(QWeight(w[:, i * n:(i + 1) * n], bits) for i in range(g))

    def forward(self, x):
        # Neural Engine は、変換のたびに int8 の行列積を誤ったり誤らなかったりする (変換で変わるのは重みの名前だけ)。
        # 層 0 の down だけ int8 にすると再現する。入力を割って掛け戻すと、誤る回数が減る (なくなりはしない)
        xs = (x / LINEAR_SCALE).chunk(len(self.ws), -1)
        return sum(F.linear(a, w()) for a, w in zip(xs, self.ws)) * LINEAR_SCALE


class SplitLinear(nn.Module):
    """出力の行を分けた線形層 (出力層に使う)。分けた出力を並べて返す。"""
    def __init__(self, lin, parts, bits):
        super().__init__()
        lins = []  # 量子化した層だけで使う
        for w in lin.weight.data.chunk(parts, 0):
            part = nn.Linear(w.shape[1], w.shape[0], bias=False).requires_grad_(False)
            part.weight.data = w.clone()
            lins.append(QLinear(part, bits))
        self.ps = nn.ModuleList(lins)

    def forward(self, x):
        return torch.cat([p(x) for p in self.ps], -1)


class QEmbedding(nn.Module):
    def __init__(self, emb, bits):
        super().__init__()
        self.w = QWeight(emb.weight.data, bits)  # 行ごとに引くだけなので分けない

    def forward(self, ids):
        return F.embedding(ids, self.w())


def rms16(x, w, eps, offset):
    """fp16 のままの RMSNorm。2 乗であふれないよう、先に最大値で割る (RMSNorm は eps を除いて尺度によらない)。"""
    x = x / x.abs().amax(-1, keepdim=True).clamp(min=1e-4)
    return (offset + w) * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps))


class Chunk(nn.Module):
    """連続した層をまとめた 1 区間。Neural Engine に載るよう、1 区間は 8 層までにする。

    入力: 最初の区間は input_ids [1,T] int32、それ以外は hidden [1,T,hid] f16
          cos_full・sin_full・cos_local・sin_local [1,1,T,128] f16 (各トークンの位置の RoPE)
          onehot [1,1,ctx,T] f16 (トークン t を位置 p に書くなら [p,t] = 1。パディングの列は 0)
          keep [1,1,ctx,1] f16 (今回書かない位置が 1)
          mask [1,1,T,ctx+T] f16 (加算。前半はキャッシュの位置、後半は今回のトークン)
          最後の区間だけ lastsel [1,1,T] f16 (logits を返すトークンが 1)
    Neural Engine に載せるため、RoPE と keep はモデルの中で onehot から作らずに入力で受け取る。
    注意は 16 ヘッドの問い合わせを 1 本の軸に並べて、1 本の KV と掛ける。
    「行列積 → softmax → 行列積」がそのまま並ぶと、MPSGraph が注意 (SDPA) とみなしてまとめ、
    Neural Engine 向けの取り込みに失敗して (Failed to import MPS module)、関数ごと GPU に回される。
    1 本の KV を広げた形 (broadcast_to が入る) と、q を並べ替えた形 (reshape が入る) は、まとめられずに Neural Engine に載る。
    出力: 最後の区間は logits [1,vocab]、それ以外は hidden
    状態: k・v [区間の層の数,1,1,ctx,128] f16 (回転済みのキーと値)
    """
    def __init__(self, base, first, last):
        super().__init__()
        self.b, self.first, self.last = base, first, last
        self.idx = list(range(first, last))
        self.layers = nn.ModuleList(base.layers[i] for i in self.idx)
        self.embed = base.embed if first == 0 else None
        self.is_last = last == base.L
        self.register_buffer("k", torch.zeros(len(self.idx), 1, 1, MAX_LEN, base.D, dtype=torch.float16))
        self.register_buffer("v", torch.zeros(len(self.idx), 1, 1, MAX_LEN, base.D, dtype=torch.float16))

    def forward(self, x, cos_full, sin_full, cos_local, sin_local, onehot, keep, mask, lastsel=None):
        b = self.b
        if self.embed is not None:
            x = self.embed(x)
        T = x.shape[1]
        rope = {True: (cos_full, sin_full), False: (cos_local, sin_local)}
        for j, m in enumerate(self.layers):
            r = x
            h = rms16(x, m.pre_mixer_norm, b.eps, 1.0)
            q, k, v = torch.split(m.qkv(h), [b.H * b.D, b.D, b.D], -1)
            q = q.view(1, T, b.H, b.D).transpose(1, 2)
            k = k.view(1, T, 1, b.D).transpose(1, 2)
            v = v.view(1, T, 1, b.D).transpose(1, 2)
            q = rms16(q, m.q_norm, b.eps, 1.0)
            k = rms16(k, m.k_norm, b.eps, 1.0)
            cos, sin = rope[m.full]
            q = q * cos + rot_half(q) * sin
            k = k * cos + rot_half(k) * sin
            kc, vc = self.k[j], self.v[j]
            # 過去の位置は書き込む前のキャッシュから、今回の位置は今回のキーから読む。
            # 書き込んだあとのキャッシュを読むと、Neural Engine では書き込む前の値が見えてしまう。
            k1, v1 = torch.cat([kc, k], 2), torch.cat([vc, v], 2)           # [1,1,ctx+T,D]
            qf = q.reshape(1, 1, b.H * T, b.D)
            mf = mask.expand(1, b.H, T, -1).reshape(1, 1, b.H * T, -1)
            a = (torch.softmax((qf @ k1.transpose(-1, -2)) * (b.D ** -0.5) + mf, -1) @ v1).reshape(1, b.H, T, b.D)
            kc.copy_(kc * keep + onehot @ k)
            vc.copy_(vc * keep + onehot @ v)
            a = a.transpose(1, 2).reshape(1, T, b.H * b.D)
            x = r + rms16(m.o(a), m.post_mixer_norm, b.eps, 1.0 / 5)
            r = x
            h = rms16(x, m.pre_mlp_norm, b.eps, 1.0)
            g, u = m.gu(h).chunk(2, -1)
            x = r + rms16(m.down(F.silu(g) * u), m.post_mlp_norm, b.eps, 1.0 / (5 ** 1.5))
        if not self.is_last:
            return x
        x = rms16(lastsel @ x, b.norm_w, b.eps, 1.0)          # [1,1,hid]
        return b.lm_head(x)[:, 0]


REPO = Path(__file__).resolve().parents[2]
MODEL_CARD = """# {name}

Built with PLaMo.

An unofficial Core AI conversion of [PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b)
(Preferred Networks, Inc.) for the [swift-plamo-translate-coreai](https://github.com/sudosanet/swift-plamo-translate-coreai)
Swift package. Not affiliated with or endorsed by Preferred Networks.

| File | Contents |
|---|---|
| {name}.aimodel | {weights} weights, 16 layers in 2 chunks (prefill 64 tokens, decode 1 token), 1024-token context |
| tokenizer.jsonl | the original tokenizer vocabulary |
| LICENSE, LICENSE.en | PLaMo Community License (Japanese, English) |
| manifest.json | file list for `PlamoTranslator.download` |

This model is distributed under the PLaMo Community License. Using it, including commercially, and passing it on are
subject to that license: commercial use needs prior registration with Preferred Networks
(https://forms.gle/mTL8tBLrMYXKNZD56) and is limited to organizations whose revenue is 1 billion yen or less; anyone
passing the model on must give the license to the recipient, show "Built with PLaMo", and keep "PLaMo" in the name of
any model made from it.
"""


def write_manifest(out):
    """Releases の asset は平らなので、asset の名前とフォルダの中の場所を対応させる。"""
    files = []
    for f in sorted(p for p in Path(out).rglob("*") if p.is_file() and p.name != "manifest.json" and not p.name.startswith(".")):
        files.append({"asset": f.name, "path": f.relative_to(out).as_posix(), "size": f.stat().st_size,
                      "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    assert len({f["asset"] for f in files}) == len(files), "asset の名前が重なっている"
    (Path(out) / "manifest.json").write_text(json.dumps({"files": files}, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plamo", help="Hugging Face のモデルのフォルダ (省くと落とす)")
    ap.add_argument("--bits", type=int, default=4, choices=[4, 8, 16])
    ap.add_argument("--out", default=str(REPO / "models"))
    a = ap.parse_args()
    if a.plamo is None:
        from huggingface_hub import snapshot_download
        a.plamo = snapshot_download("pfnet/plamo-3-translate-0.8b")
    name = f"PLaMo-3-Translate-0.8B-CoreAI-{'fp16' if a.bits == 16 else f'int{a.bits}'}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    m = StaticPlamo(a.plamo, torch.float16).eval()
    if a.bits != 16:
        for layer in m.layers:
            for n in ["qkv", "o", "gu", "down"]:
                setattr(layer, n, QLinear(getattr(layer, n), a.bits))
        m.embed = QEmbedding(m.embed, a.bits)
        m.lm_head = SplitLinear(m.lm_head, LM_HEAD_PARTS, a.bits) if a.bits == 4 else QLinear(m.lm_head, a.bits)

    conv = TorchConverter(mode=TorchConverter.Mode.RELEASE)  # ソースの場所 (スタックトレース) を埋め込まない
    f16 = torch.float16
    for c, first in enumerate(range(0, m.L, LAYERS_PER_CHUNK)):
        chunk = Chunk(m, first, min(first + LAYERS_PER_CHUNK, m.L)).eval()
        for kind, T in [("prefill", PREFILL), ("decode", 1)]:
            x = torch.zeros(1, T, dtype=torch.int32) if first == 0 else torch.zeros(1, T, m.cfg["hidden_size"], dtype=f16)
            args = [x] + [torch.zeros(1, 1, T, m.D, dtype=f16) for _ in range(4)] + [
                torch.zeros(1, 1, MAX_LEN, T, dtype=f16), torch.ones(1, 1, MAX_LEN, 1, dtype=f16),
                torch.zeros(1, 1, T, MAX_LEN + T, dtype=f16)]
            names = ["input_ids" if first == 0 else "hidden", "cos_full", "sin_full", "cos_local", "sin_local",
                     "onehot", "keep", "mask"]
            if chunk.is_last:
                args.append(torch.zeros(1, 1, T, dtype=f16))
                names.append("lastsel")
            t = time.time()
            ep = torch.export.export(chunk, args=tuple(args)).run_decompositions(get_decomp_table())
            conv.add_exported_program(ep, state_names=["k", "v"],
                                      input_names=names, output_names=["logits" if chunk.is_last else "hidden"],
                                      entrypoint_name=f"{kind}_{c}")
            print(f"{kind}_{c}", "exported", round(time.time() - t, 1), "s", flush=True)
    conv.to_coreai().save_asset(out / f"{name}.aimodel")
    shutil.copy(Path(a.plamo) / "tokenizer.jsonl", out)
    shutil.copy(REPO / "LICENSE", out)
    shutil.copy(REPO / "LICENSE.en", out)
    weights = {4: "int4", 8: "int8", 16: "fp16"}[a.bits]
    (out / "README.md").write_text(MODEL_CARD.format(name=name, weights=weights))
    write_manifest(out)
    print("saved", out)


if __name__ == "__main__":
    main()
