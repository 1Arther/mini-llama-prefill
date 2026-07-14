#!/usr/bin/env python3
import argparse
import pathlib
import sys
import numpy as np
import torch


def read_cfg(path):
    out = {}
    for line in pathlib.Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        k, v = line.split('=', 1)
        out[k.strip()] = v.strip()
    return out


def f32(path, shape):
    arr = np.fromfile(path, dtype=np.float32)
    exp = int(np.prod(shape))
    if arr.size != exp:
        raise RuntimeError(f'{path} size mismatch: got {arr.size}, expected {exp}')
    return torch.from_numpy(arr.reshape(shape).copy()).cuda()


def rmsnorm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w


def swiglu(g, u):
    return torch.nn.functional.silu(g) * u


def rope_half(x, cos, sin, offset, rotary_dim):
    y = x.clone()
    half = rotary_dim // 2
    for t in range(x.shape[2]):
        c = cos[offset + t].view(1, 1, 1, half)
        s = sin[offset + t].view(1, 1, 1, half)
        rot = y[:, :, t:t+1, :rotary_dim]
        a = rot[..., :half].clone()
        b = rot[..., half:rotary_dim].clone()
        rot[..., :half] = a * c - b * s
        rot[..., half:rotary_dim] = b * c + a * s
        y[:, :, t:t+1, :rotary_dim] = rot
    return y


def split_qkv(qkv, B, T, H, QH, KVH, D):
    q = qkv[:, :H].reshape(B, T, QH, D).permute(0, 2, 1, 3).contiguous()
    k0 = H
    k = qkv[:, k0:k0 + KVH * D].reshape(B, T, KVH, D).permute(0, 2, 1, 3).contiguous()
    v = qkv[:, k0 + KVH * D:].reshape(B, T, KVH, D).permute(0, 2, 1, 3).contiguous()
    return q, k, v


def prefill_attn(q, k, v):
    B, QH, T, D = q.shape
    KVH = k.shape[1]
    group = QH // KVH
    out = torch.empty((B, QH, T, D), device=q.device)
    scale = D ** -0.5
    mask = torch.triu(torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=1)
    for h in range(QH):
        kh = k[:, h // group]
        vh = v[:, h // group]
        scores = torch.matmul(q[:, h], kh.transpose(-1, -2)) * scale
        scores = scores.masked_fill(mask, float('-inf'))
        probs = torch.softmax(scores, dim=-1)
        out[:, h] = torch.matmul(probs, vh)
    return out.permute(0, 2, 1, 3).reshape(B, T, QH * D)


def decode_attn(q, kc, vc, valid_len):
    B, QH, _, D = q.shape
    KVH = kc.shape[1]
    group = QH // KVH
    out = torch.empty((B, QH, D), device=q.device)
    scale = D ** -0.5
    for h in range(QH):
        kh = kc[:, h // group, :valid_len, :]
        vh = vc[:, h // group, :valid_len, :]
        scores = torch.sum(q[:, h, 0:1, :] * kh, dim=-1) * scale
        probs = torch.softmax(scores, dim=-1)
        out[:, h] = torch.sum(probs.unsqueeze(-1) * vh, dim=1)
    return out.reshape(B, QH * D)


def stats(a, b):
    d = (a - b).abs()
    rel = d / torch.clamp(b.abs(), min=1e-8)
    return d.max().item(), d.mean().item(), rel.max().item()


def report(name, a, b, failures, max_abs_thr, mean_abs_thr):
    ma, me, mr = stats(a, b)
    ok = ma <= max_abs_thr and me <= mean_abs_thr
    print(f'{name:32s} max_abs={ma:.6e} mean_abs={me:.6e} max_rel={mr:.6e} {"PASS" if ok else "FAIL"}')
    if not ok:
        failures.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bundle', required=True)
    ap.add_argument('--artifacts', default='artifacts_real')
    ap.add_argument('--max-abs', type=float, default=5e-4)
    ap.add_argument('--mean-abs', type=float, default=1e-5)
    args = ap.parse_args()
    bundle = pathlib.Path(args.bundle)
    art = pathlib.Path(args.artifacts)
    cfg = read_cfg(bundle / 'manifest.cfg')
    B = int(cfg['batch']); T = int(cfg['prefill_len']); H = int(cfg['hidden'])
    I = int(cfg['intermediate']); QH = int(cfg['q_heads']); KVH = int(cfg['kv_heads'])
    D = int(cfg['head_dim']); max_seq = int(cfg['max_position_embeddings'])
    rotary = int(cfg['rotary_dim']); eps = float(cfg['rms_eps']); theta = float(cfg['rope_theta'])
    qkv_w = int(cfg['qkv_width']); steps = int(cfg['decode_steps'])
    if cfg['rope_style'] != 'llama_half_split':
        raise RuntimeError('compare_real currently expects llama_half_split')

    x = f32(bundle/'prefill_input.bin', (B, T, H))
    rms1 = f32(bundle/'rms1.bin', (H,)); rms2 = f32(bundle/'rms2.bin', (H,))
    wqkv = f32(bundle/'wqkv.bin', (H, qkv_w)); wo = f32(bundle/'wo.bin', (H, H))
    wg = f32(bundle/'wgate.bin', (H, I)); wu = f32(bundle/'wup.bin', (H, I)); wd = f32(bundle/'wdown.bin', (I, H))
    pos = torch.arange(max_seq, device='cuda', dtype=torch.float32)
    pair = torch.arange(rotary // 2, device='cuda', dtype=torch.float32)
    inv = theta ** (-2.0 * pair / rotary)
    ang = pos[:, None] * inv[None, :]
    cos = torch.cos(ang); sin = torch.sin(ang)
    failures = []

    n1 = rmsnorm(x, rms1, eps)
    qkv = n1.reshape(B*T, H) @ wqkv
    q, k, v = split_qkv(qkv, B, T, H, QH, KVH, D)
    q = rope_half(q, cos, sin, 0, rotary); k = rope_half(k, cos, sin, 0, rotary)
    attn = prefill_attn(q, k, v)
    res1 = x + (attn.reshape(B*T, H) @ wo).reshape(B, T, H)
    n2 = rmsnorm(res1, rms2, eps)
    mlp = (swiglu(n2.reshape(B*T,H) @ wg, n2.reshape(B*T,H) @ wu) @ wd).reshape(B,T,H)
    y = res1 + mlp

    hf = f32(bundle/'hf_prefill_output.bin', (B,T,H))
    report('prefill manual vs HF block', y, hf, failures, args.max_abs, args.mean_abs)
    pre = art / 'prefill'
    report('prefill qkv cuda', f32(pre/'qkv_cuda.bin', (B*T,qkv_w)), qkv, failures, args.max_abs, args.mean_abs)
    report('prefill q cuda(after rope)', f32(pre/'q_cuda.bin', (B,QH,T,D)), q, failures, args.max_abs, args.mean_abs)
    report('prefill k cuda(after rope)', f32(pre/'k_cuda.bin', (B,KVH,T,D)), k, failures, args.max_abs, args.mean_abs)
    report('prefill v cuda', f32(pre/'v_cuda.bin', (B,KVH,T,D)), v, failures, args.max_abs, args.mean_abs)
    report('prefill attn cuda', f32(pre/'attn_cuda.bin', (B,T,H)), attn, failures, args.max_abs, args.mean_abs)
    report('prefill mlp cuda', f32(pre/'mlp_cuda.bin', (B,T,H)), mlp, failures, args.max_abs, args.mean_abs)
    report('prefill block cuda', f32(pre/'block_cuda.bin', (B,T,H)), y, failures, args.max_abs, args.mean_abs)
    kc = torch.zeros((B,KVH,max_seq,D), device='cuda'); vc = torch.zeros_like(kc)
    kc[:,:,:T,:] = k; vc[:,:,:T,:] = v
    report('prefill kcache cuda valid', f32(pre/'cache_k_cuda.bin', (B,KVH,max_seq,D))[:,:,:T,:], kc[:,:,:T,:], failures, args.max_abs, args.mean_abs)
    report('prefill vcache cuda valid', f32(pre/'cache_v_cuda.bin', (B,KVH,max_seq,D))[:,:,:T,:], vc[:,:,:T,:], failures, args.max_abs, args.mean_abs)

    cur_len = T
    for i in range(steps):
        dx = f32(bundle/f'decode_input_{i}.bin', (B,H))
        dn1 = rmsnorm(dx, rms1, eps)
        dqkv = dn1 @ wqkv
        dq, dk, dv = split_qkv(dqkv, B, 1, H, QH, KVH, D)
        dq = rope_half(dq, cos, sin, cur_len, rotary); dk = rope_half(dk, cos, sin, cur_len, rotary)
        kc[:,:,cur_len:cur_len+1,:] = dk; vc[:,:,cur_len:cur_len+1,:] = dv
        datt = decode_attn(dq, kc, vc, cur_len + 1)
        dres = dx + datt @ wo
        dn2 = rmsnorm(dres, rms2, eps)
        dy = dres + (swiglu(dn2 @ wg, dn2 @ wu) @ wd)
        hfdy = f32(bundle/f'hf_decode_output_{i}.bin', (B,H))
        dp = art / f'decode_{i}'
        report(f'decode {i} manual vs HF', dy, hfdy, failures, args.max_abs, args.mean_abs)
        report(f'decode {i} qkv cuda', f32(dp/'qkv_cuda.bin', (B,qkv_w)), dqkv, failures, args.max_abs, args.mean_abs)
        report(f'decode {i} q cuda(after rope)', f32(dp/'q_cuda.bin', (B,QH,1,D)), dq, failures, args.max_abs, args.mean_abs)
        report(f'decode {i} k cuda(after rope)', f32(dp/'k_cuda.bin', (B,KVH,1,D)), dk, failures, args.max_abs, args.mean_abs)
        report(f'decode {i} v cuda', f32(dp/'v_cuda.bin', (B,KVH,1,D)), dv, failures, args.max_abs, args.mean_abs)
        report(f'decode {i} attn cuda', f32(dp/'attn_cuda.bin', (B,H)), datt, failures, args.max_abs, args.mean_abs)
        report(f'decode {i} block cuda', f32(dp/'block_cuda.bin', (B,H)), dy, failures, args.max_abs, args.mean_abs)
        report(f'decode {i} kcache valid', f32(dp/'cache_k_cuda.bin', (B,KVH,max_seq,D))[:,:,:cur_len+1,:], kc[:,:,:cur_len+1,:], failures, args.max_abs, args.mean_abs)
        report(f'decode {i} vcache valid', f32(dp/'cache_v_cuda.bin', (B,KVH,max_seq,D))[:,:,:cur_len+1,:], vc[:,:,:cur_len+1,:], failures, args.max_abs, args.mean_abs)
        cur_len += 1

    if failures:
        print('Real LLaMA Correctness: FAIL')
        print('failed:', ', '.join(failures))
        sys.exit(1)
    print('Real LLaMA Correctness: PASS')


if __name__ == '__main__':
    main()
