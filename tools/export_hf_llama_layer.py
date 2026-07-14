#!/usr/bin/env python3
import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def save_f32(root, name, tensor, manifest):
    arr = tensor.detach().cpu().to(torch.float32).contiguous().numpy()
    path = root / name
    arr.tofile(path)
    manifest['files'][name] = {
        'shape': list(arr.shape),
        'numel': int(arr.size),
        'dtype': 'float32',
        'bytes': int(arr.nbytes),
        'sha256': sha256_file(path),
    }


def check_no_bias(module, name):
    bias = getattr(module, 'bias', None)
    if bias is not None:
        raise RuntimeError(f'{name} has bias; this runtime expects bias-free LLaMA weights')


def run_model(model, input_ids, attention_mask):
    out = model(input_ids=input_ids, attention_mask=attention_mask,
                output_hidden_states=True, use_cache=False, return_dict=True)
    return out


def parse_decode_ids(text):
    if not text:
        return None
    return [int(x) for x in text.replace(',', ' ').split() if x]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--layer-index', type=int, default=0)
    ap.add_argument('--prompt', default='The future of CUDA kernels is')
    ap.add_argument('--prompt-file')
    ap.add_argument('--decode-steps', type=int, default=2)
    ap.add_argument('--max-prefill-tokens', type=int, default=32)
    ap.add_argument('--output', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--decode-token-ids')
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    prompt = pathlib.Path(args.prompt_file).read_text() if args.prompt_file else args.prompt
    root = pathlib.Path(args.output)
    root.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    kwargs = dict(torch_dtype=torch.float32)
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation='eager', **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.eval().to(args.device)

    cfg = model.config
    if getattr(cfg, 'pretraining_tp', 1) != 1:
        raise RuntimeError('pretraining_tp != 1 is not supported')
    rope_scaling = getattr(cfg, 'rope_scaling', None)
    if rope_scaling:
        rope_type = rope_scaling.get('rope_type') or rope_scaling.get('type')
        if rope_type not in (None, 'default'):
            raise RuntimeError(f'unsupported rope_scaling: {cfg.rope_scaling}')

    enc = tok(prompt, return_tensors='pt', truncation=True, max_length=args.max_prefill_tokens)
    input_ids = enc.input_ids.to(args.device)
    attention_mask = enc.attention_mask.to(args.device)
    if input_ids.shape[1] <= 0:
        raise RuntimeError('empty prompt after tokenization')

    explicit = parse_decode_ids(args.decode_token_ids)
    decode_ids = []
    cur_ids = input_ids.clone()
    cur_mask = attention_mask.clone()
    for i in range(args.decode_steps):
        if explicit is not None:
            if i >= len(explicit):
                raise RuntimeError('not enough --decode-token-ids')
            nxt = torch.tensor([[explicit[i]]], device=args.device, dtype=torch.long)
        else:
            logits = run_model(model, cur_ids, cur_mask).logits[:, -1, :]
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
        decode_ids.append(int(nxt.item()))
        cur_ids = torch.cat([cur_ids, nxt], dim=1)
        cur_mask = torch.ones_like(cur_ids, device=args.device)

    pre = run_model(model, input_ids, attention_mask)
    hidden = pre.hidden_states
    L = args.layer_index
    if L < 0 or L >= len(model.model.layers):
        raise RuntimeError('layer-index out of range')

    manifest = {'bundle_version': 1, 'files': {}}
    save_f32(root, 'prefill_input.bin', hidden[L], manifest)
    save_f32(root, 'hf_prefill_output.bin', hidden[L + 1], manifest)

    prefix = input_ids.clone()
    for i, tid in enumerate(decode_ids):
        prefix = torch.cat([prefix, torch.tensor([[tid]], device=args.device)], dim=1)
        mask = torch.ones_like(prefix, device=args.device)
        dec = run_model(model, prefix, mask).hidden_states
        save_f32(root, f'decode_input_{i}.bin', dec[L][:, -1, :], manifest)
        save_f32(root, f'hf_decode_output_{i}.bin', dec[L + 1][:, -1, :], manifest)

    layer = model.model.layers[L]
    attn = layer.self_attn
    mlp = layer.mlp
    for name, mod in [('q_proj', attn.q_proj), ('k_proj', attn.k_proj), ('v_proj', attn.v_proj),
                      ('o_proj', attn.o_proj), ('gate_proj', mlp.gate_proj), ('up_proj', mlp.up_proj),
                      ('down_proj', mlp.down_proj)]:
        check_no_bias(mod, name)

    wq = attn.q_proj.weight.float().t().contiguous()
    wk = attn.k_proj.weight.float().t().contiguous()
    wv = attn.v_proj.weight.float().t().contiguous()
    save_f32(root, 'rms1.bin', layer.input_layernorm.weight.float(), manifest)
    save_f32(root, 'rms2.bin', layer.post_attention_layernorm.weight.float(), manifest)
    save_f32(root, 'wqkv.bin', torch.cat([wq, wk, wv], dim=1), manifest)
    save_f32(root, 'wo.bin', attn.o_proj.weight.float().t().contiguous(), manifest)
    save_f32(root, 'wgate.bin', mlp.gate_proj.weight.float().t().contiguous(), manifest)
    save_f32(root, 'wup.bin', mlp.up_proj.weight.float().t().contiguous(), manifest)
    save_f32(root, 'wdown.bin', mlp.down_proj.weight.float().t().contiguous(), manifest)

    token_ids = torch.cat([input_ids.cpu(), torch.tensor([decode_ids], dtype=torch.long)], dim=1).numpy().astype(np.int32)
    token_ids.tofile(root / 'token_ids.bin')
    np.ones_like(token_ids, dtype=np.int32).tofile(root / 'attention_mask.bin')

    hidden_size = int(cfg.hidden_size)
    q_heads = int(cfg.num_attention_heads)
    kv_heads = int(getattr(cfg, 'num_key_value_heads', q_heads))
    head_dim = hidden_size // q_heads
    rotary_dim = int(getattr(cfg, 'head_dim', head_dim))
    rope_theta = float(getattr(cfg, 'rope_theta', 10000.0))
    lines = {
        'model_name': args.model,
        'layer_index': L,
        'dtype': 'float32',
        'batch': int(input_ids.shape[0]),
        'prefill_len': int(input_ids.shape[1]),
        'decode_steps': int(args.decode_steps),
        'hidden': hidden_size,
        'intermediate': int(cfg.intermediate_size),
        'q_heads': q_heads,
        'kv_heads': kv_heads,
        'head_dim': head_dim,
        'group_size': q_heads // kv_heads,
        'max_position_embeddings': max(int(getattr(cfg, 'max_position_embeddings', 2048)), int(input_ids.shape[1] + args.decode_steps + 1)),
        'rope_theta': rope_theta,
        'rotary_dim': rotary_dim,
        'rope_style': 'llama_half_split',
        'rms_eps': float(cfg.rms_norm_eps),
        'qkv_width': hidden_size + 2 * kv_heads * head_dim,
    }
    (root / 'manifest.cfg').write_text('\n'.join(f'{k}={v}' for k, v in lines.items()) + '\n')
    manifest['config'] = lines
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(f'exported {args.model} layer {L} to {root}')
    print(f'prefill_len={input_ids.shape[1]} decode_ids={decode_ids} QH={q_heads} KVH={kv_heads} D={head_dim}')


if __name__ == '__main__':
    main()
