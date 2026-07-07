import json
from pathlib import Path

import torch

# artifacts 目录由 C++ main.cpp 生成。
base = Path(__file__).resolve().parents[1] / "artifacts"

# 读取模型 shape 元信息。
meta = json.loads((base / "meta.json").read_text())

B = meta["B"]
T = meta["T"]
H = meta["H"]
heads = meta["heads"]
I = meta["I"]
eps = meta["eps"]

# 每个 attention head 的维度。
D = H // heads

# GEMM 中将 [B, T, H] 展平为 [B*T, H]。
rows = B * T


def load(name, shape):
    """
    读取 C++ 导出的裸 float32 二进制文件。

    C++ 使用 write_bin 写入：
        std::vector<float>

    Python 使用 torch.from_file 读取，
    再 reshape 成对应张量。

    最后放到 GPU 上，
    与 CUDA kernel 输出进行比较。
    """
    numel = int(torch.tensor(shape).prod())

    tensor = torch.from_file(
        str(base / name),
        dtype=torch.float32,
        size=numel,
    ).clone()

    return tensor.reshape(shape).cuda()


def rmsnorm(x, w):
    """
    RMSNorm reference。

    rms = sqrt(mean(x^2) + eps)
    y = x / rms * w
    """
    return x * torch.rsqrt(
        (x * x).mean(dim=-1, keepdim=True) + eps
    ) * w


def rope(x):
    """
    RoPE reference。

    输入：
        x: [B, heads, T, D]

    当前使用 interleaved pair 方式：

        (x0, x1)
        ->
        (x0*cos - x1*sin,
         x0*sin + x1*cos)
    """
    y = x.clone()

    # D/2 个二维旋转 pair。
    pair = torch.arange(
        D // 2,
        device=x.device,
        dtype=torch.float32,
    )

    # 经典 RoPE inverse frequency。
    inv = 10000.0 ** (-2.0 * pair / D)

    # token position。
    pos = torch.arange(
        T,
        device=x.device,
        dtype=torch.float32,
    )

    # [T, D/2]
    ang = pos[:, None] * inv[None, :]

    # reshape 成可广播到 [B, heads, T, D/2]。
    c = torch.cos(ang)[None, None, :, :]
    s = torch.sin(ang)[None, None, :, :]

    # 偶数维和奇数维。
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]

    y[..., 0::2] = x0 * c - x1 * s
    y[..., 1::2] = x0 * s + x1 * c

    return y


def causal_attn(q, k, v):
    """
    PyTorch causal attention reference。

    输入：
        q/k/v: [B, heads, T, D]

    输出：
        [B, T, H]
    """
    # [B, heads, T, T]
    scores = torch.matmul(
        q,
        k.transpose(-1, -2),
    ) / (D ** 0.5)

    # 上三角位置是未来 token，需要 causal mask。
    mask = torch.triu(
        torch.ones(
            T,
            T,
            device=q.device,
            dtype=torch.bool,
        ),
        diagonal=1,
    )

    scores = scores.masked_fill(mask, -float("inf"))

    # softmax over key dimension。
    p = torch.softmax(scores, dim=-1)

    # [B, heads, T, D]
    out = torch.matmul(p, v)

    # 转回 [B, T, heads, D]，再合并 head。
    return out.permute(0, 2, 1, 3).reshape(B, T, H)


# =============================
# 加载 C++ 导出的输入和权重
# =============================

x = load("x.bin", (B, T, H))

rms1 = load("rms1.bin", (H,))
rms2 = load("rms2.bin", (H,))

wqkv = load("wqkv.bin", (H, 3 * H))
wo = load("wo.bin", (H, H))

wgate = load("wgate.bin", (H, I))
wup = load("wup.bin", (H, I))
wdown = load("wdown.bin", (I, H))


# =============================
# PyTorch Transformer Block Reference
# =============================

# 1. Pre-attention RMSNorm。
x_norm = rmsnorm(x, rms1)

# 2. QKV projection。
qkv = x_norm.reshape(rows, H) @ wqkv

# 3. [B*T, 3H] -> [B, T, 3, heads, D]。
qkv_4 = qkv.reshape(B, T, 3, heads, D)

# 4. 拆分 Q/K/V 并转成 [B, heads, T, D]。
q = qkv_4[:, :, 0].permute(0, 2, 1, 3).contiguous()
k = qkv_4[:, :, 1].permute(0, 2, 1, 3).contiguous()
v = qkv_4[:, :, 2].permute(0, 2, 1, 3).contiguous()

# 5. 对 Q/K 应用 RoPE。
q = rope(q)
k = rope(k)

# 6. Causal Attention。
attn = causal_attn(q, k, v)

# 7. Attention output projection。
attn_proj = attn.reshape(rows, H) @ wo

# 8. Residual add。
x1 = x.reshape(rows, H) + attn_proj

# 9. Post-attention RMSNorm。
x1_norm = rmsnorm(
    x1.reshape(B, T, H),
    rms2,
).reshape(rows, H)

# 10. SwiGLU MLP。
gate = x1_norm @ wgate
up = x1_norm @ wup

mlp = (
    torch.nn.functional.silu(gate) * up
) @ wdown

# 11. Final residual。
y = x1 + mlp


# =============================
# 与 CUDA checkpoint 对齐
# =============================

checks = {
    "QKV": (
        qkv,
        load("qkv_cuda.bin", (rows, 3 * H)),
    ),
    "Attention": (
        attn.reshape(rows, H),
        load("attn_cuda.bin", (rows, H)),
    ),
    "MLP": (
        mlp,
        load("mlp_cuda.bin", (rows, H)),
    ),
    "Block": (
        y,
        load("block_cuda.bin", (rows, H)),
    ),
}

for name, (ref, got) in checks.items():
    diff = (ref - got).abs()

    print(
        f"{name:10s} "
        f"max_abs={diff.max().item():.6e} "
        f"mean_abs={diff.mean().item():.6e}"
    )