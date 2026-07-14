#!/usr/bin/env python3
import json
import math
import sys
from pathlib import Path

import torch

BASE = Path(__file__).resolve().parents[1] / "artifacts_decode"
THRESHOLDS = {
    "Prefill K Cache": 5e-5,
    "Prefill V Cache": 1e-5,
    "QKV": 1e-5,
    "Q": 5e-5,
    "K": 5e-5,
    "V": 1e-5,
    "Attention": 1e-5,
    "Block": 1e-5,
    "K Cache": 5e-5,
    "V Cache": 1e-5,
}


def fail(message):
    print(f"error: {message}", file=sys.stderr)
    print("Decode Correctness: FAIL")
    sys.exit(1)


def require_file(path):
    if not path.exists() or not path.is_file():
        fail(f"missing artifact: {path}")


def read_meta():
    path = BASE / "meta.json"
    require_file(path)
    meta = json.loads(path.read_text())
    required = [
        "B", "prefill_len", "decode_steps", "H", "q_heads", "kv_heads",
        "D", "group_size", "I", "max_seq_len", "eps",
    ]
    for key in required:
        if key not in meta:
            fail(f"meta.json missing key: {key}")
    vals = {k: int(meta[k]) for k in required if k != "eps"}
    vals["eps"] = float(meta["eps"])
    if vals["H"] != vals["q_heads"] * vals["D"]:
        fail("H must equal q_heads * D")
    if vals["q_heads"] % vals["kv_heads"] != 0:
        fail("q_heads must be divisible by kv_heads")
    if vals["group_size"] != vals["q_heads"] // vals["kv_heads"]:
        fail("group_size mismatch")
    return vals


M = read_meta()
B = M["B"]
PT = M["prefill_len"]
STEPS = M["decode_steps"]
H = M["H"]
QH = M["q_heads"]
KVH = M["kv_heads"]
D = M["D"]
GROUP = M["group_size"]
I = M["I"]
MAX_SEQ = M["max_seq_len"]
eps = M["eps"]
ROWS = B * PT
Q_WIDTH = QH * D
KV_WIDTH = KVH * D
QKV_WIDTH = Q_WIDTH + 2 * KV_WIDTH
DEVICE = torch.device("cuda")


def numel(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


def load(name, shape):
    path = BASE / name
    require_file(path)
    n = numel(shape)
    size = path.stat().st_size
    if size != n * 4:
        fail(f"artifact size mismatch for {name}: expected {n * 4}, got {size}")
    return torch.from_file(str(path), dtype=torch.float32, size=n).clone().reshape(shape).to(DEVICE)


def rmsnorm(x, w):
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * w


def rope_cache(build_cos):
    vals = []
    for pos in range(MAX_SEQ):
        for pair in range(D // 2):
            inv = math.pow(10000.0, -2.0 * float(pair) / float(D))
            angle = float(pos) * inv
            vals.append(math.cos(angle) if build_cos else math.sin(angle))
    return torch.tensor(vals, dtype=torch.float32, device=DEVICE).reshape(MAX_SEQ, D // 2)


COS = rope_cache(True)
SIN = rope_cache(False)


def rope(x, position_offset):
    y = x.clone()
    T = x.shape[2]
    c = COS[position_offset:position_offset + T][None, None, :, :]
    s = SIN[position_offset:position_offset + T][None, None, :, :]
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y[..., 0::2] = x0 * c - x1 * s
    y[..., 1::2] = x0 * s + x1 * c
    return y


def split_qkv(qkv, T):
    q_packed = qkv[:, :Q_WIDTH]
    k_packed = qkv[:, Q_WIDTH:Q_WIDTH + KV_WIDTH]
    v_packed = qkv[:, Q_WIDTH + KV_WIDTH:]
    q = q_packed.reshape(B, T, QH, D).permute(0, 2, 1, 3).contiguous()
    k = k_packed.reshape(B, T, KVH, D).permute(0, 2, 1, 3).contiguous()
    v = v_packed.reshape(B, T, KVH, D).permute(0, 2, 1, 3).contiguous()
    return q, k, v


def decode_attention(q, k_cache, v_cache, cache_len):
    q2 = q.reshape(B, QH, D)
    k = k_cache[:, :, :cache_len, :].repeat_interleave(GROUP, dim=1)
    v = v_cache[:, :, :cache_len, :].repeat_interleave(GROUP, dim=1)
    scores = torch.einsum("bhd,bhsd->bhs", q2, k) / (D ** 0.5)
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhs,bhsd->bhd", probs, v)
    return out.reshape(B, H)


def check(name, ref, got, threshold=None):
    if threshold is None:
        threshold = THRESHOLDS[name]
    diff = (ref - got).abs()
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    print(f"{name:16s} max_abs={max_abs:.6e} mean_abs={mean_abs:.6e}")
    return max_abs <= threshold, max_abs


def main():
    rms1 = load("rms1.bin", (H,))
    rms2 = load("rms2.bin", (H,))
    wqkv = load("wqkv.bin", (H, QKV_WIDTH))
    wo = load("wo.bin", (H, H))
    wgate = load("wgate.bin", (H, I))
    wup = load("wup.bin", (H, I))
    wdown = load("wdown.bin", (I, H))

    k_cache = torch.zeros((B, KVH, MAX_SEQ, D), device=DEVICE, dtype=torch.float32)
    v_cache = torch.zeros_like(k_cache)

    passed = True
    prefill_x = load("prefill_input.bin", (B, PT, H))
    pre_norm = rmsnorm(prefill_x, rms1).reshape(ROWS, H)
    pre_qkv = pre_norm @ wqkv
    pre_q, pre_k, pre_v = split_qkv(pre_qkv, PT)
    pre_q = rope(pre_q, 0)
    pre_k = rope(pre_k, 0)
    k_cache[:, :, :PT, :] = pre_k
    v_cache[:, :, :PT, :] = pre_v

    ok, _ = check("Prefill K Cache", k_cache, load("cache_k_after_prefill.bin", (B, KVH, MAX_SEQ, D)), THRESHOLDS["Prefill K Cache"])
    passed = passed and ok
    ok, _ = check("Prefill V Cache", v_cache, load("cache_v_after_prefill.bin", (B, KVH, MAX_SEQ, D)), THRESHOLDS["Prefill V Cache"])
    passed = passed and ok

    cache_len = PT
    for step in range(STEPS):
        x = load(f"decode_input_{step}.bin", (B, H))
        qkv = rmsnorm(x, rms1) @ wqkv
        q, k, v = split_qkv(qkv, 1)
        q = rope(q, cache_len)
        k = rope(k, cache_len)
        k_cache[:, :, cache_len:cache_len + 1, :] = k
        v_cache[:, :, cache_len:cache_len + 1, :] = v
        cache_len += 1

        attn = decode_attention(q, k_cache, v_cache, cache_len)
        x1 = x + attn @ wo
        norm = rmsnorm(x1, rms2)
        mlp = (torch.nn.functional.silu(norm @ wgate) * (norm @ wup)) @ wdown
        y = x1 + mlp

        print(f"Decode step {step}:")
        checks = [
            ("QKV", qkv, load(f"decode_{step}_qkv_cuda.bin", (B, QKV_WIDTH))),
            ("Q", q, load(f"decode_{step}_q_cuda.bin", (B, QH, 1, D))),
            ("K", k, load(f"decode_{step}_k_cuda.bin", (B, KVH, 1, D))),
            ("V", v, load(f"decode_{step}_v_cuda.bin", (B, KVH, 1, D))),
            ("Attention", attn, load(f"decode_{step}_attn_cuda.bin", (B, H))),
            ("Block", y, load(f"decode_{step}_block_cuda.bin", (B, H))),
            ("K Cache", k_cache, load(f"cache_k_after_decode_{step}.bin", (B, KVH, MAX_SEQ, D))),
            ("V Cache", v_cache, load(f"cache_v_after_decode_{step}.bin", (B, KVH, MAX_SEQ, D))),
        ]
        for name, ref, got in checks:
            ok, _ = check(name, ref, got)
            passed = passed and ok

    if passed:
        print("Decode Correctness: PASS")
        return 0
    print("Decode Correctness: FAIL")
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        fail(str(exc))
