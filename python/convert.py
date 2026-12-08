"""PLaMo 3 Translate を Core AI のモデル (.aimodel) に変換する。

使い方: python convert.py <HF のモデルのフォルダ> [--bits 4|8|16] [--out 出力先]

重みは既定で int4 (32 個ずつのブロックごとに fp16 のスケール) にする。埋め込みと出力層も同じ。
--bits 16 なら量子化しない (fp16)。
"""
import argparse, time
from pathlib import Path
import torch, torch.nn as nn, torch.nn.functional as F
import coreai_torch._compression.custom_layers  # noqa: F401  torch.ops.coreai.* を登録する
from coreai_torch import TorchConverter, get_decomp_table
from static_plamo import StaticPlamo, make_mask

PREFILL = 64
BLOCK = 32
DTYPES = {4: torch.int4, 8: torch.int8}


def quantize(w, bits):
    """対称量子化。入力側の 32 個ずつに 1 つのスケール。"""
    o, i = w.shape
    b = w.float().view(o, i // BLOCK, BLOCK)
    qmax = 2 ** (bits - 1) - 1
    scale = (b.abs().amax(-1, keepdim=True) / qmax).clamp(min=1e-8)
    q = torch.round(b / scale).clamp(-qmax - 1, qmax).to(torch.int8).view(o, i)
    return q, scale.squeeze(-1).to(torch.float16)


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
    def __init__(self, lin, bits):
        super().__init__()
        self.w = QWeight(lin.weight.data, bits)

    def forward(self, x):
        return F.linear(x, self.w())


class QEmbedding(nn.Module):
    def __init__(self, emb, bits):
        super().__init__()
        self.w = QWeight(emb.weight.data, bits)

    def forward(self, ids):
        return F.embedding(ids, self.w())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--bits", type=int, default=4, choices=[4, 8, 16])
    ap.add_argument("--out")
    a = ap.parse_args()
    out = Path(a.out or f"PLaMo-3-Translate-0.8B-CoreAI-{'fp16' if a.bits == 16 else f'int{a.bits}'}.aimodel")

    m = StaticPlamo(a.model_dir, torch.float16).eval()
    if a.bits != 16:
        for layer in m.layers:
            for n in ["qkv", "o", "gu", "down"]:
                setattr(layer, n, QLinear(getattr(layer, n), a.bits))
        m.lm_head = QLinear(m.lm_head, a.bits)
        m.embed = QEmbedding(m.embed, a.bits)

    conv = TorchConverter()
    for name, T in [("prefill", PREFILL), ("decode", 1)]:
        args = (torch.zeros(1, T, dtype=torch.int32), torch.arange(T, dtype=torch.int32),
                make_mask(0, T), torch.tensor([T - 1], dtype=torch.int32))
        t = time.time()
        ep = torch.export.export(m, args=args).run_decompositions(get_decomp_table())
        conv.add_exported_program(ep, state_names=["k_cache", "v_cache"],
                                  input_names=["input_ids", "positions", "mask", "last"],
                                  output_names=["logits"], entrypoint_name=name)
        print(name, "exported", round(time.time() - t, 1), "s", flush=True)
    conv.to_coreai().save_asset(out)
    print("saved", out)


if __name__ == "__main__":
    main()
