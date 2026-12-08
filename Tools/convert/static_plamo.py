"""PLaMo 3 を固定長の KV キャッシュで書き直したもの (Core AI への変換用)。

文脈が window_size (2048) 以下なら、スライディング窓の層も普通の因果注意と同じになる。
MAX_LEN <= 2048 に限ることで、窓の処理を省く。
"""
import json, math
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

MAX_LEN = 1024


def rms(x, w, eps, offset):
    dt = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return (offset + w) * x.to(dt)


def rope_table(dim, base, scaling, n):
    freq = base ** (torch.arange(0, dim, 2).float() / dim)
    if scaling is None:
        inv, conc = 1.0 / freq, 1.0
    else:
        factor, bf, bs, ol = scaling["factor"], scaling["beta_fast"], scaling["beta_slow"], scaling["original_max_position_embeddings"]
        d_h = dim // 2
        low = d_h * math.log(ol / (bf * 2 * math.pi)) / math.log(base)
        high = d_h * math.log(ol / (bs * 2 * math.pi)) / math.log(base)
        ramp = (torch.arange(d_h).float() - low) / (high - low)
        mask = 1 - torch.clamp(ramp, 0, 1)
        inv = (1.0 / (factor * freq)) * (1.0 - mask) + (1.0 / freq) * mask
        conc = 0.1 * math.log(factor) + 1.0
    t = torch.arange(n).float()
    f = torch.outer(t, inv)
    emb = torch.cat((f, f), -1)
    return emb.cos() * conc, emb.sin() * conc


def rot_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), -1)


class StaticPlamo(nn.Module):
    def __init__(self, path, dtype=torch.float16):
        super().__init__()
        cfg = json.load(open(f"{path}/config.json"))
        self.cfg = cfg
        self.L, self.H, self.D = cfg["num_hidden_layers"], cfg["num_attention_heads"], cfg["head_dim"]
        self.KV = cfg["num_key_value_heads"]
        self.eps = cfg["rms_norm_eps"]
        hid = cfg["hidden_size"]
        w = {k: v.to(dtype) for k, v in load_file(f"{path}/model.safetensors").items()}
        self.embed = nn.Embedding.from_pretrained(w["model.embed_tokens.weight"])
        self.lm_head = nn.Linear(hid, cfg["vocab_size"], bias=False, dtype=dtype)
        self.lm_head.weight = nn.Parameter(w["lm_head.weight"])
        self.norm_w = nn.Parameter(w["model.norm.weight"])
        self.layers = nn.ModuleList()
        pat = cfg["sliding_window_pattern"]
        rp = cfg["rope_parameters"]
        for i in range(self.L):
            p = f"model.layers.layers.{i}."
            m = nn.Module()
            m.qkv = nn.Linear(hid, (self.H + 2 * self.KV) * self.D, bias=False, dtype=dtype)
            m.qkv.weight = nn.Parameter(w[p + "mixer.qkv_proj.weight"])
            m.o = nn.Linear(self.H * self.D, hid, bias=False, dtype=dtype)
            m.o.weight = nn.Parameter(w[p + "mixer.o_proj.weight"])
            m.gu = nn.Linear(hid, cfg["intermediate_size"] * 2, bias=False, dtype=dtype)
            m.gu.weight = nn.Parameter(w[p + "mlp.gate_up_proj.weight"])
            m.down = nn.Linear(cfg["intermediate_size"], hid, bias=False, dtype=dtype)
            m.down.weight = nn.Parameter(w[p + "mlp.down_proj.weight"])
            for n in ["q_norm", "k_norm"]:
                setattr(m, n, nn.Parameter(w[p + "mixer." + n + ".weight"]))
            for n in ["pre_mixer_norm", "post_mixer_norm", "pre_mlp_norm", "post_mlp_norm"]:
                setattr(m, n, nn.Parameter(w[p + n + ".weight"]))
            m.full = not bool((i + 1) % pat)
            self.layers.append(m)
        full = rp["full_attention"]
        cf, sf = rope_table(self.D, full["rope_theta"], full if full.get("rope_type") == "yarn" else None, MAX_LEN)
        cl, sl = rope_table(self.D, rp["sliding_attention"]["rope_theta"], None, MAX_LEN)
        self.register_buffer("cos_full", cf.to(dtype), persistent=False)
        self.register_buffer("sin_full", sf.to(dtype), persistent=False)
        self.register_buffer("cos_local", cl.to(dtype), persistent=False)
        self.register_buffer("sin_local", sl.to(dtype), persistent=False)
        # 状態: 回転済みのキーと値
        self.register_buffer("k_cache", torch.zeros(self.L, 1, self.KV, MAX_LEN, self.D, dtype=dtype))
        self.register_buffer("v_cache", torch.zeros(self.L, 1, self.KV, MAX_LEN, self.D, dtype=dtype))

    def forward(self, input_ids, positions, mask, last):
        """input_ids: [1,T] int32、positions: [T] int32 (書き込む位置)、mask: [1,1,T,MAX_LEN] (加算、0 か -inf)。
        返り値: 最後のトークンの logits [1, vocab]。"""
        T = input_ids.shape[1]
        pos = positions.long()
        x = self.embed(input_ids.long())
        for i, m in enumerate(self.layers):
            r = x
            h = rms(x, m.pre_mixer_norm, self.eps, 1.0)
            qkv = m.qkv(h)
            q, k, v = torch.split(qkv, [self.H * self.D, self.KV * self.D, self.KV * self.D], -1)
            q = q.view(1, T, self.H, self.D).transpose(1, 2)
            k = k.view(1, T, self.KV, self.D).transpose(1, 2)
            v = v.view(1, T, self.KV, self.D).transpose(1, 2)
            q = rms(q, m.q_norm, self.eps, 1.0)
            k = rms(k, m.k_norm, self.eps, 1.0)
            cos = (self.cos_full if m.full else self.cos_local)[pos][None, None]
            sin = (self.sin_full if m.full else self.sin_local)[pos][None, None]
            q = q * cos + rot_half(q) * sin
            k = k * cos + rot_half(k) * sin
            self.k_cache[i].index_copy_(2, pos, k)
            self.v_cache[i].index_copy_(2, pos, v)
            a = F.scaled_dot_product_attention(q, self.k_cache[i], self.v_cache[i], attn_mask=mask, enable_gqa=True)
            a = a.transpose(1, 2).reshape(1, T, self.H * self.D)
            x = r + rms(m.o(a), m.post_mixer_norm, self.eps, 1.0 / 5)
            r = x
            h = rms(x, m.pre_mlp_norm, self.eps, 1.0)
            g, u = m.gu(h).chunk(2, -1)
            x = r + rms(m.down(F.silu(g) * u), m.post_mlp_norm, self.eps, 1.0 / (5 ** 1.5))
        x = rms(torch.index_select(x, 1, last.long()), self.norm_w, self.eps, 1.0)
        return self.lm_head(x)[:, 0]


def make_mask(start, T, dtype=torch.float16):
    """位置 start..start+T-1 の問い合わせが、0..自分 までのキーを見る加算マスク。"""
    q = torch.arange(start, start + T)[:, None]
    kpos = torch.arange(MAX_LEN)[None, :]
    m = torch.where(kpos <= q, 0.0, float("-inf"))
    return m[None, None].to(dtype)
