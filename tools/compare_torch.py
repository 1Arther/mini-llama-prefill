import json
import math
import sys
from pathlib import Path

import torch

THRESHOLDS = {
    "Packed QKV": 1e-5,
    "Q": 5e-5,
    "K": 5e-5,
    "V": 1e-5,
    "Attention": 1e-5,
    "MLP": 1e-5,
    "Block": 1e-5,
}

base = Path(__file__).resolve().parents[1] / "artifacts"


def fail(message):
    print(f"error: {message}", file=sys.stderr)
    print("Correctness: FAIL")
    sys.exit(1)


def require_file(path):
    if not path.exists():
        fail(f"missing artifact: {path}")
    if not path.is_file():
        fail(f"artifact is not a file: {path}")


def read_meta():
    meta_path = base / "meta.json"
    require_file(meta_path)
    try:
        meta = json.loads(meta_path.read_text())
    except Exception as exc:
        fail(f"failed to parse {meta_path}: {exc}")

    required = ["B", "T", "H", "q_heads", "kv_heads", "D", "group_size", "I", "eps"]
    for key in required:
        if key not in meta:
            fail(f"meta.json missing key: {key}")

    B = int(meta["B"])
    T = int(meta["T"])
    H = int(meta["H"])
    q_heads = int(meta["q_heads"])
    kv_heads = int(meta["kv_heads"])
    D = int(meta["D"])
    group_size = int(meta["group_size"])
    I = int(meta["I"])
    eps = float(meta["eps"])

    if min(B, T, H, q_heads, kv_heads, D, group_size, I) <= 0:
        fail(f"invalid non-positive shape in meta.json: {meta}")
    if H != q_heads * D:
        fail(f"H must equal q_heads * D, got H={H}, q_heads={q_heads}, D={D}")
    if q_heads % kv_heads != 0:
        fail(f"q_heads must be divisible by kv_heads, got {q_heads}/{kv_heads}")
    if group_size != q_heads // kv_heads:
        fail(f"group_size mismatch: got {group_size}, expected {q_heads // kv_heads}")
    if "max_seq_len" in meta and int(meta["max_seq_len"]) < T:
        fail("meta max_seq_len must be >= T")

    return B, T, H, q_heads, kv_heads, D, group_size, I, eps


B, T, H, QH, KVH, D, GROUP, I, eps = read_meta()
rows = B * T
q_width = QH * D
kv_width = KVH * D
qkv_width = q_width + 2 * kv_width


def numel_of(shape):
    n = 1
    for dim in shape:
        n *= int(dim)
    return n


def load(name, shape):
    path = base / name
    require_file(path)
    expected_numel = numel_of(shape)
    expected_bytes = expected_numel * 4
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        fail(
            f"artifact size mismatch for {name}: "
            f"expected {expected_numel} float32 values "
            f"({expected_bytes} bytes), got {actual_bytes} bytes"
        )

    try:
        tensor = torch.from_file(
            str(path),
            dtype=torch.float32,
            size=expected_numel,
        ).clone()
    except Exception as exc:
        fail(f"failed to read {name}: {exc}")

    return tensor.reshape(shape).cuda()


def rmsnorm(x, w):
    return x * torch.rsqrt((x * x).mean(dim=-1, keepdim=True) + eps) * w


def rope_cache(build_cos):
    # CUDA 版本在 C++ host 侧预计算 RoPE cache 后上传 GPU；这里也逐项生成
    # float32 cache，避免 GPU torch.cos/sin 与 C++ cache 的微小实现差异放大。
    vals = []
    for pos in range(T):
        for pair in range(D // 2):
            inv = math.pow(10000.0, -2.0 * float(pair) / float(D))
            angle = float(pos) * inv
            vals.append(math.cos(angle) if build_cos else math.sin(angle))
    return torch.tensor(vals, dtype=torch.float32, device=x_device).reshape(T, D // 2)


x_device = torch.device("cuda")
COS_CACHE = rope_cache(True)
SIN_CACHE = rope_cache(False)


def rope(x):
    y = x.clone()
    c = COS_CACHE[None, None, :, :]
    s = SIN_CACHE[None, None, :, :]
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y[..., 0::2] = x0 * c - x1 * s
    y[..., 1::2] = x0 * s + x1 * c
    return y


def causal_attn(q, k, v):
    # PyTorch reference 可以显式 repeat K/V；CUDA kernel 不在 global memory 展开 K/V。
    k_for_q = k.repeat_interleave(GROUP, dim=1)
    v_for_q = v.repeat_interleave(GROUP, dim=1)
    scores = torch.matmul(q, k_for_q.transpose(-1, -2)) / (D ** 0.5)
    mask = torch.triu(torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, -float("inf"))
    p = torch.softmax(scores, dim=-1)
    out = torch.matmul(p, v_for_q)
    return out.permute(0, 2, 1, 3).reshape(B, T, H)


def main():
    x = load("x.bin", (B, T, H))
    rms1 = load("rms1.bin", (H,))
    rms2 = load("rms2.bin", (H,))
    wqkv = load("wqkv.bin", (H, qkv_width))
    wo = load("wo.bin", (H, H))
    wgate = load("wgate.bin", (H, I))
    wup = load("wup.bin", (H, I))
    wdown = load("wdown.bin", (I, H))

    x_norm = rmsnorm(x, rms1)
    qkv = x_norm.reshape(rows, H) @ wqkv

    q_packed = qkv[:, :q_width]
    k_packed = qkv[:, q_width:q_width + kv_width]
    v_packed = qkv[:, q_width + kv_width:]

    q = q_packed.reshape(B, T, QH, D).permute(0, 2, 1, 3).contiguous()
    k = k_packed.reshape(B, T, KVH, D).permute(0, 2, 1, 3).contiguous()
    v = v_packed.reshape(B, T, KVH, D).permute(0, 2, 1, 3).contiguous()

    q = rope(q)
    k = rope(k)

    attn = causal_attn(q, k, v)
    attn_proj = attn.reshape(rows, H) @ wo
    x1 = x.reshape(rows, H) + attn_proj

    x1_norm = rmsnorm(x1.reshape(B, T, H), rms2).reshape(rows, H)
    gate = x1_norm @ wgate
    up = x1_norm @ wup
    mlp = (torch.nn.functional.silu(gate) * up) @ wdown
    y = x1 + mlp

    checks = {
        "Packed QKV": (qkv, load("qkv_cuda.bin", (rows, qkv_width))),
        "Q": (q, load("q_cuda.bin", (B, QH, T, D))),
        "K": (k, load("k_cuda.bin", (B, KVH, T, D))),
        "V": (v, load("v_cuda.bin", (B, KVH, T, D))),
        "Attention": (attn.reshape(rows, H), load("attn_cuda.bin", (rows, H))),
        "MLP": (mlp, load("mlp_cuda.bin", (rows, H))),
        "Block": (y, load("block_cuda.bin", (rows, H))),
    }

    passed = True
    for name, (ref, got) in checks.items():
        diff = (ref - got).abs()
        max_abs = diff.max().item()
        mean_abs = diff.mean().item()
        print(f"{name:10s} max_abs={max_abs:.6e} mean_abs={mean_abs:.6e}")
        if max_abs > THRESHOLDS[name]:
            passed = False

    if passed:
        print("Correctness: PASS")
        return 0

    print("Correctness: FAIL")
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        fail(str(exc))
