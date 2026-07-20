#!/usr/bin/env python3
"""比较 C++/CUDA 全模型 checkpoint、Hugging Face 和手写 FP32 reference。"""

import argparse
import json
import pathlib
from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def read_cfg(bundle: pathlib.Path) -> dict:
    result = {}
    for raw in (bundle / "manifest.cfg").read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if raw and not raw.startswith("#"):
            key, value = raw.split("=", 1)
            result[key] = value
    for key in (
        "vocab_size", "hidden_size", "intermediate_size", "num_layers",
        "q_heads", "kv_heads", "head_dim", "group_size",
        "max_position_embeddings", "rotary_dim", "bos_token_id",
        "eos_token_id", "pad_token_id", "pretraining_tp",
    ):
        result[key] = int(result[key])
    for key in ("rms_eps", "rope_theta"):
        result[key] = float(result[key])
    result["tie_word_embeddings"] = result["tie_word_embeddings"] == "true"
    return result


def read_ids(path: pathlib.Path):
    return [int(value) for value in path.read_text(encoding="utf-8").split()]


def read_f32(path: pathlib.Path, shape):
    array = np.fromfile(path, dtype=np.float32)
    expected = int(np.prod(shape))
    if array.size != expected:
        raise RuntimeError(f"{path}: expected {shape} ({expected} values), got {array.size}")
    return torch.from_numpy(array.copy()).reshape(shape)


def read_checkpoint(stage: pathlib.Path, filename: str, shape):
    manifest_path = stage / "manifest.json"
    if not manifest_path.exists():
        return read_f32(stage / filename, shape)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = next((item for item in manifest["tensors"] if item["path"] == filename), None)
    if entry is None:
        raise RuntimeError(f"missing checkpoint manifest entry: {filename}")
    if list(shape) != entry["shape"]:
        raise RuntimeError(f"checkpoint shape mismatch for {filename}")
    path = stage / filename
    if entry["dtype"] == "float32":
        return read_f32(path, shape)
    if entry["dtype"] == "bfloat16":
        raw = np.fromfile(path, dtype=np.uint16)
        expected = int(np.prod(shape))
        if raw.size != expected or path.stat().st_size != entry["bytes"]:
            raise RuntimeError(f"BF16 checkpoint size mismatch for {filename}")
        return torch.from_numpy(raw.copy()).view(torch.bfloat16).reshape(shape).float()
    raise RuntimeError(f"unsupported checkpoint dtype: {entry['dtype']}")


@dataclass
class Error:
    max_abs: float
    mean_abs: float
    max_rel: float
    cosine: float
    finite: bool


def error(actual: torch.Tensor, reference: torch.Tensor) -> Error:
    actual = actual.detach().float().cpu()
    reference = reference.detach().float().cpu()
    difference = (actual - reference).abs()
    relative = difference / reference.abs().clamp_min(1e-8)
    cosine = torch.nn.functional.cosine_similarity(
        actual.flatten(), reference.flatten(), dim=0, eps=1e-12)
    return Error(
        float(difference.max()), float(difference.mean()), float(relative.max()),
        float(cosine), bool(torch.isfinite(actual).all()))


def report(name: str, actual, reference, max_abs, mean_abs, min_cosine=0.0) -> bool:
    stats = error(actual, reference)
    passed = (stats.finite and stats.max_abs <= max_abs and
              stats.mean_abs <= mean_abs and stats.cosine >= min_cosine)
    print(
        f"{name:<32} max_abs={stats.max_abs:.6e} mean_abs={stats.mean_abs:.6e} "
        f"max_rel={stats.max_rel:.6e} cosine={stats.cosine:.8f} "
        f"finite={stats.finite} {'PASS' if passed else 'FAIL'}"
    )
    return passed


def rotate_half_split(x, cos, sin, rotary_dim):
    pairs = rotary_dim // 2
    first = x[..., :pairs]
    second = x[..., pairs:rotary_dim]
    rotated = torch.cat((first * cos - second * sin, second * cos + first * sin), dim=-1)
    return torch.cat((rotated, x[..., rotary_dim:]), dim=-1)


def reference_cache(layer, hidden_input, cfg):
    hidden = layer.input_layernorm(hidden_input)
    length = hidden.shape[1]
    kv_heads, dim = cfg["kv_heads"], cfg["head_dim"]
    key = layer.self_attn.k_proj(hidden).view(1, length, kv_heads, dim).transpose(1, 2)
    value = layer.self_attn.v_proj(hidden).view(1, length, kv_heads, dim).transpose(1, 2)
    positions = torch.arange(length, device=hidden.device, dtype=torch.float32)
    pairs = torch.arange(cfg["rotary_dim"] // 2, device=hidden.device, dtype=torch.float32)
    inv_freq = cfg["rope_theta"] ** (-2.0 * pairs / cfg["rotary_dim"])
    angles = positions[:, None] * inv_freq[None, :]
    cos = torch.cos(angles)[None, None, :, :]
    sin = torch.sin(angles)[None, None, :, :]
    key = rotate_half_split(key, cos, sin, cfg["rotary_dim"])
    return key[0].float().cpu(), value[0].float().cpu()


def run_hf_reference(model, token_ids, selected, cfg):
    layer_inputs = {}
    layer_outputs = {}
    handles = []

    def pre_hook(index):
        def hook(_module, args):
            layer_inputs[index] = args[0].detach()
        return hook

    def out_hook(index):
        def hook(_module, _args, output):
            value = output[0] if isinstance(output, tuple) else output
            layer_outputs[index] = value.detach()
        return hook

    for index in selected:
        handles.append(model.model.layers[index].register_forward_pre_hook(pre_hook(index)))
        handles.append(model.model.layers[index].register_forward_hook(out_hook(index)))

    ids = torch.tensor([token_ids], device=next(model.parameters()).device, dtype=torch.long)
    with torch.no_grad():
        embedding = model.model.embed_tokens(ids).detach()
        output = model(input_ids=ids, use_cache=False, return_dict=True)
    for handle in handles:
        handle.remove()

    caches = {
        index: reference_cache(model.model.layers[index], layer_inputs[index], cfg)
        for index in selected
    }
    return {
        "embedding": embedding.float().cpu(),
        "layers": {i: layer_outputs[i].float().cpu() for i in selected},
        "final_norm": model.model.norm(layer_outputs[cfg["num_layers"] - 1]).float().cpu(),
        "logits": output.logits[:, -1, :].float().cpu(),
        "token": int(output.logits[:, -1, :].argmax(dim=-1).item()),
        "caches": caches,
    }


def rmsnorm(x, weight, eps):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps) * weight


def manual_full_reference(bundle: pathlib.Path, token_ids, cfg):
    """逐层流式读取 bundle，避免在 host 同时保留完整 1.1B 手写权重副本。"""
    hidden_size, inter = cfg["hidden_size"], cfg["intermediate_size"]
    qh, kvh, dim = cfg["q_heads"], cfg["kv_heads"], cfg["head_dim"]
    qkv_width = hidden_size + 2 * kvh * dim
    embedding = read_f32(bundle / "embed_tokens.bin", (cfg["vocab_size"], hidden_size))
    hidden = embedding[torch.tensor(token_ids)].float()
    length = hidden.shape[0]
    positions = torch.arange(length, dtype=torch.float32)
    pairs = torch.arange(cfg["rotary_dim"] // 2, dtype=torch.float32)
    angles = positions[:, None] * cfg["rope_theta"] ** (-2.0 * pairs / cfg["rotary_dim"])
    cos, sin = torch.cos(angles)[None, :, :], torch.sin(angles)[None, :, :]

    for index in range(cfg["num_layers"]):
        root = bundle / "layers" / f"{index:03d}"
        rms1 = read_f32(root / "rms1.bin", (hidden_size,))
        rms2 = read_f32(root / "rms2.bin", (hidden_size,))
        wqkv = read_f32(root / "wqkv.bin", (hidden_size, qkv_width))
        wo = read_f32(root / "wo.bin", (hidden_size, hidden_size))
        wgate = read_f32(root / "wgate.bin", (hidden_size, inter))
        wup = read_f32(root / "wup.bin", (hidden_size, inter))
        wdown = read_f32(root / "wdown.bin", (inter, hidden_size))

        norm = rmsnorm(hidden, rms1, cfg["rms_eps"])
        packed = norm @ wqkv
        q = packed[:, :hidden_size].view(length, qh, dim).transpose(0, 1)
        k_begin = hidden_size
        k = packed[:, k_begin:k_begin + kvh * dim].view(length, kvh, dim).transpose(0, 1)
        v = packed[:, k_begin + kvh * dim:].view(length, kvh, dim).transpose(0, 1)
        q = rotate_half_split(q, cos, sin, cfg["rotary_dim"])
        k = rotate_half_split(k, cos, sin, cfg["rotary_dim"])
        k = k.repeat_interleave(cfg["group_size"], dim=0)
        v = v.repeat_interleave(cfg["group_size"], dim=0)
        scores = torch.matmul(q, k.transpose(-1, -2)) / np.sqrt(dim)
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask[None, :, :], float("-inf"))
        attention = torch.softmax(scores, dim=-1) @ v
        attention = attention.transpose(0, 1).contiguous().view(length, hidden_size) @ wo
        residual = hidden + attention
        norm2 = rmsnorm(residual, rms2, cfg["rms_eps"])
        mlp = torch.nn.functional.silu(norm2 @ wgate) * (norm2 @ wup)
        hidden = residual + mlp @ wdown

    final_weight = read_f32(bundle / "final_norm.bin", (hidden_size,))
    final_hidden = rmsnorm(hidden, final_weight, cfg["rms_eps"])
    if cfg["tie_word_embeddings"]:
        logits = final_hidden[-1:] @ embedding.t()
    else:
        lm_head = read_f32(bundle / "lm_head.bin", (hidden_size, cfg["vocab_size"]))
        logits = final_hidden[-1:] @ lm_head
    return final_hidden, logits


def compare_artifacts(model, bundle: pathlib.Path, artifacts: pathlib.Path, manual=False) -> bool:
    cfg = read_cfg(bundle)
    prompt_ids = read_ids(artifacts / "prompt_ids.txt")
    generated_ids = read_ids(artifacts / "generated_ids.txt")
    selected = sorted({0, cfg["num_layers"] // 2, cfg["num_layers"] - 1})
    is_bf16 = cfg["dtype"] == "bfloat16"
    success = True

    stages = [("prefill", prompt_ids)]
    for index in range(max(0, len(generated_ids) - 1)):
        stages.append((f"decode_{index:03d}", prompt_ids + generated_ids[:index + 1]))

    for stage_name, sequence in stages:
        print(f"\n[{stage_name}] sequence_length={len(sequence)}")
        reference = run_hf_reference(model, sequence, selected, cfg)
        stage = artifacts / stage_name
        is_prefill = stage_name == "prefill"
        rows = len(sequence) if is_prefill else 1
        hidden = cfg["hidden_size"]

        embedding = read_checkpoint(stage, "embedding.bin", (rows, hidden))
        ref_embedding = reference["embedding"] if is_prefill else reference["embedding"][:, -1:, :]
        success &= report(
            "Embedding", embedding, ref_embedding.reshape(rows, hidden),
            0.0 if is_bf16 else 1e-7, 0.0 if is_bf16 else 1e-8,
            1.0 if is_bf16 else 0.0)

        for layer in selected:
            actual = read_checkpoint(stage, f"layer_{layer:03d}.bin", (rows, hidden))
            expected = reference["layers"][layer]
            if not is_prefill:
                expected = expected[:, -1:, :]
            if is_bf16:
                if layer == 0:
                    abs_limit, mean_limit, cosine_limit = 2e-2, 2e-4, 0.9999
                elif layer == cfg["num_layers"] - 1:
                    abs_limit, mean_limit, cosine_limit = 1e-1, 1e-3, 0.999
                else:
                    abs_limit, mean_limit, cosine_limit = 5e-2, 5e-4, 0.999
            else:
                abs_limit = 2e-3 if layer == 0 else 1e-2
                mean_limit = 2e-5 if layer == 0 else 1e-4
                cosine_limit = 0.0
            success &= report(
                f"Layer {layer}", actual, expected.reshape(rows, hidden),
                abs_limit, mean_limit, cosine_limit
            )

            cache_shape = (cfg["kv_heads"], len(sequence), cfg["head_dim"])
            actual_k = read_checkpoint(stage, f"cache_k_layer_{layer:03d}.bin", cache_shape)
            actual_v = read_checkpoint(stage, f"cache_v_layer_{layer:03d}.bin", cache_shape)
            ref_k, ref_v = reference["caches"][layer]
            cache_abs = 2e-2 if is_bf16 else 2e-3
            cache_mean = 2e-4 if is_bf16 else 2e-5
            cache_cosine = 0.999 if is_bf16 else 0.0
            success &= report(
                f"Layer {layer} K cache", actual_k, ref_k,
                cache_abs, cache_mean, cache_cosine)
            success &= report(
                f"Layer {layer} V cache", actual_v, ref_v,
                cache_abs, cache_mean, cache_cosine)

        final_actual = read_checkpoint(stage, "final_norm.bin", (rows, hidden))
        final_ref = reference["final_norm"]
        if not is_prefill:
            final_ref = final_ref[:, -1:, :]
        success &= report(
            "Final RMSNorm", final_actual, final_ref.reshape(rows, hidden),
            1e-1 if is_bf16 else 1e-2, 1e-3 if is_bf16 else 1e-4,
            0.999 if is_bf16 else 0.0)

        logits = read_checkpoint(stage, "logits.bin", (1, cfg["vocab_size"]))
        success &= report(
            "Last-token logits", logits, reference["logits"],
            2e-1 if is_bf16 else 2e-2, 2e-3 if is_bf16 else 2e-4,
            0.999 if is_bf16 else 0.0)
        actual_token = int((stage / "next_token.txt").read_text().strip())
        token_ok = actual_token == reference["token"]
        print(f"Argmax token                    CUDA={actual_token} HF={reference['token']} "
              f"{'PASS' if token_ok else 'FAIL'}")
        success &= token_ok

    if manual and is_bf16:
        print("\n[manual full-model cross-check skipped for raw BF16 bundle]")
    elif manual:
        print("\n[manual full-model cross-check]")
        manual_hidden, manual_logits = manual_full_reference(bundle, prompt_ids, cfg)
        hf = run_hf_reference(model, prompt_ids, selected, cfg)
        success &= report("Manual final norm vs HF", manual_hidden, hf["final_norm"][0], 1e-2, 1e-4)
        success &= report("Manual logits vs HF", manual_logits, hf["logits"], 2e-2, 2e-4)

    print(f"\nFull Model Correctness: {'PASS' if success else 'FAIL'}")
    return bool(success)


def load_model(model_name: str, device: str, dtype="fp32"):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch_dtype = torch.float32 if dtype == "fp32" else torch.bfloat16
    kwargs = {"torch_dtype": torch_dtype}
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, attn_implementation="eager", **kwargs
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    return model.eval().to(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--bundle", required=True, type=pathlib.Path)
    parser.add_argument("--artifacts", required=True, type=pathlib.Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--manual", action="store_true")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    model = load_model(args.model, args.device, args.dtype)
    if not compare_artifacts(model, args.bundle, args.artifacts, args.manual):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
