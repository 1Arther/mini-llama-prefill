#!/usr/bin/env python3
import argparse
import pathlib
import subprocess
import numpy as np
import torch

ROOT = pathlib.Path('/tmp/mini_llama_rope_style')

def load(name, shape):
    return torch.from_numpy(np.fromfile(ROOT / name, dtype=np.float32).reshape(shape).copy())

def apply_ref(x, cos, sin, offset, rotary_dim, style):
    y = x.clone()
    pairs = rotary_dim // 2
    for t in range(x.shape[2]):
        c = cos[offset + t]
        s = sin[offset + t]
        rot = y[:, :, t, :rotary_dim]
        if style == 'adjacent_pairs':
            a = rot[..., 0::2].clone()
            b = rot[..., 1::2].clone()
            rot[..., 0::2] = a * c - b * s
            rot[..., 1::2] = a * s + b * c
        else:
            a = rot[..., :pairs].clone()
            b = rot[..., pairs:rotary_dim].clone()
            rot[..., :pairs] = a * c - b * s
            rot[..., pairs:rotary_dim] = b * c + a * s
        y[:, :, t, :rotary_dim] = rot
    return y

def run_case(binary, style, D, rotary_dim, offset, B=1, T=5, QH=8, KVH=2):
    subprocess.check_call([binary, style, str(D), str(rotary_dim), str(offset), str(B), str(T), str(QH), str(KVH)])
    q0 = load('q_input.bin', (B, QH, T, D)); k0 = load('k_input.bin', (B, KVH, T, D))
    q = load('q_cuda.bin', (B, QH, T, D)); k = load('k_cuda.bin', (B, KVH, T, D))
    max_seq = offset + T + 1
    cos = load('cos.bin', (max_seq, rotary_dim // 2)); sin = load('sin.bin', (max_seq, rotary_dim // 2))
    qr = apply_ref(q0, cos, sin, offset, rotary_dim, style)
    kr = apply_ref(k0, cos, sin, offset, rotary_dim, style)
    qdiff = (q - qr).abs().max().item(); kdiff = (k - kr).abs().max().item()
    print(f'{style} D={D} rotary={rotary_dim} offset={offset}: q={qdiff:.3e} k={kdiff:.3e}')
    assert qdiff <= 1e-6 and kdiff <= 1e-6

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('binary')
    args = ap.parse_args()
    for style in ['adjacent_pairs', 'llama_half_split']:
        for D in [64, 128]:
            for rotary in [D, D // 2]:
                for offset in [0, 16]:
                    run_case(args.binary, style, D, rotary, offset)
    print('RoPE Style Correctness: PASS')

if __name__ == '__main__':
    main()
