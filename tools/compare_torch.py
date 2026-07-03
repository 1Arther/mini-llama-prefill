import json
from pathlib import Path
import torch

base = Path(__file__).resolve().parents[1] / "artifacts"
meta = json.loads((base / "meta.json").read_text())
B,T,H,heads,I,eps = meta["B"],meta["T"],meta["H"],meta["heads"],meta["I"],meta["eps"]
D = H // heads
rows = B*T

def load(name, shape):
    t = torch.from_file(str(base / name), dtype=torch.float32, size=int(torch.tensor(shape).prod())).clone()
    return t.reshape(shape).cuda()

def rmsnorm(x, w):
    return x * torch.rsqrt((x*x).mean(dim=-1, keepdim=True) + eps) * w

def rope(x):
    # x: [B, heads, T, D], interleaved pairs
    y = x.clone()
    pair = torch.arange(D//2, device=x.device, dtype=torch.float32)
    inv = 10000.0 ** (-2.0 * pair / D)
    pos = torch.arange(T, device=x.device, dtype=torch.float32)
    ang = pos[:, None] * inv[None, :]
    c = torch.cos(ang)[None, None, :, :]
    s = torch.sin(ang)[None, None, :, :]
    x0 = x[..., 0::2]
    x1 = x[..., 1::2]
    y[..., 0::2] = x0 * c - x1 * s
    y[..., 1::2] = x0 * s + x1 * c
    return y

def causal_attn(q,k,v):
    scores = torch.matmul(q, k.transpose(-1,-2)) / (D ** 0.5)
    mask = torch.triu(torch.ones(T,T,device=q.device,dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(mask, -float('inf'))
    p = torch.softmax(scores, dim=-1)
    o = torch.matmul(p, v) # [B, heads, T, D]
    return o.permute(0,2,1,3).reshape(B,T,H)

x = load("x.bin", (B,T,H))
rms1 = load("rms1.bin", (H,))
rms2 = load("rms2.bin", (H,))
wqkv = load("wqkv.bin", (H,3*H))
wo = load("wo.bin", (H,H))
wgate = load("wgate.bin", (H,I))
wup = load("wup.bin", (H,I))
wdown = load("wdown.bin", (I,H))

x_norm = rmsnorm(x, rms1)
qkv = x_norm.reshape(rows,H) @ wqkv
qkv_4 = qkv.reshape(B,T,3,heads,D)
q = qkv_4[:,:,0].permute(0,2,1,3).contiguous()
k = qkv_4[:,:,1].permute(0,2,1,3).contiguous()
v = qkv_4[:,:,2].permute(0,2,1,3).contiguous()
q = rope(q); k = rope(k)
attn = causal_attn(q,k,v)
attn_proj = attn.reshape(rows,H) @ wo
x1 = x.reshape(rows,H) + attn_proj
x1_norm = rmsnorm(x1.reshape(B,T,H), rms2).reshape(rows,H)
gate = x1_norm @ wgate
up = x1_norm @ wup
mlp = (torch.nn.functional.silu(gate) * up) @ wdown
y = x1 + mlp

checks = {
    "QKV": (qkv, load("qkv_cuda.bin", (rows,3*H))),
    "Attention": (attn.reshape(rows,H), load("attn_cuda.bin", (rows,H))),
    "MLP": (mlp, load("mlp_cuda.bin", (rows,H))),
    "Block": (y, load("block_cuda.bin", (rows,H))),
}
for name,(ref,got) in checks.items():
    diff = (ref - got).abs()
    print(f"{name:10s} max_abs={diff.max().item():.6e} mean_abs={diff.mean().item():.6e}")
