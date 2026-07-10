import json
import sys
from pathlib import Path

import torch

THRESHOLDS = {
    "QKV": 1e-5,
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

    required = ["B", "T", "H", "heads", "I", "eps"]
    for key in required:
        if key not in meta:
            fail(f"meta.json missing key: {key}")

    B = int(meta["B"])
    T = int(meta["T"])
    H = int(meta["H"])
    heads = int(meta["heads"])
    I = int(meta["I"])
    eps = float(meta["eps"])

    if B <= 0 or T <= 0 or H <= 0 or heads <= 0 or I <= 0:
        fail(f"invalid non-positive shape in meta.json: {meta}")
    if H % heads != 0:
        fail(f"H must be divisible by heads, got H={H}, heads={heads}")

    D = H // heads
    if "D" in meta and int(meta["D"]) != D:
        fail(f"meta D mismatch: D={meta['D']} but H/heads={D}")
    if "max_seq_len" in meta and int(meta["max_seq_len"]) < T:
        fail("meta max_seq_len must be >= T")

    return B, T, H, heads, D, I, eps


B, T, H, heads, D, I, eps = read_meta()
rows = B * T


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
    return x * torch.rsqrt(
        (x * x).mean(dim=-1, keepdim=True) + eps
    ) * w


def rope(x):
    y = x.clone()
    pair = torch.arange(
        D // 2,
        device=x.device,
        dtype=torch.float32,
    )
    inv = 10000.0 ** (-2.0 * pair / D)
    pos = torch.arange(
        T,
        device=x.device,
        dtype=torch.float32,
    )
    ang = pos[:, None] * inv[None, :]
    c = torch.cos(ang)[None, None, :, :]
    s = torch.sin(ang)[None, None, :, :]
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y[..., 0::2] = x0 * c - x1 * s
    y[..., 1::2] = x0 * s + x1 * c
    return y


def causal_attn(q, k, v):
    scores = torch.matmul(q, k.transpose(-1, -2)) / (D ** 0.5)
    mask = torch.triu(
        torch.ones(T, T, device=q.device, dtype=torch.bool),
        diagonal=1,
    )
    scores = scores.masked_fill(mask, -float("inf"))
    p = torch.softmax(scores, dim=-1)
    out = torch.matmul(p, v)
    return out.permute(0, 2, 1, 3).reshape(B, T, H)


def main():
    x = load("x.bin", (B, T, H))
    rms1 = load("rms1.bin", (H,))
    rms2 = load("rms2.bin", (H,))
    wqkv = load("wqkv.bin", (H, 3 * H))
    wo = load("wo.bin", (H, H))
    wgate = load("wgate.bin", (H, I))
    wup = load("wup.bin", (H, I))
    wdown = load("wdown.bin", (I, H))

    x_norm = rmsnorm(x, rms1)
    qkv = x_norm.reshape(rows, H) @ wqkv

    qkv_4 = qkv.reshape(B, T, 3, heads, D)
    q = qkv_4[:, :, 0].permute(0, 2, 1, 3).contiguous()
    k = qkv_4[:, :, 1].permute(0, 2, 1, 3).contiguous()
    v = qkv_4[:, :, 2].permute(0, 2, 1, 3).contiguous()

    q = rope(q)
    k = rope(k)

    attn = causal_attn(q, k, v)
    attn_proj = attn.reshape(rows, H) @ wo
    x1 = x.reshape(rows, H) + attn_proj

    x1_norm = rmsnorm(
        x1.reshape(B, T, H),
        rms2,
    ).reshape(rows, H)

    gate = x1_norm @ wgate
    up = x1_norm @ wup
    mlp = (torch.nn.functional.silu(gate) * up) @ wdown
    y = x1 + mlp

    checks = {
        "QKV": (qkv, load("qkv_cuda.bin", (rows, 3 * H))),
        "Attention": (attn.reshape(rows, H), load("attn_cuda.bin", (rows, H))),
        "MLP": (mlp, load("mlp_cuda.bin", (rows, H))),
        "Block": (y, load("block_cuda.bin", (rows, H))),
    }

    passed = True
    for name, (ref, got) in checks.items():
        diff = (ref - got).abs()
        max_abs = diff.max().item()
        mean_abs = diff.mean().item()
        print(
            f"{name:10s} "
            f"max_abs={max_abs:.6e} "
            f"mean_abs={mean_abs:.6e}"
        )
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
