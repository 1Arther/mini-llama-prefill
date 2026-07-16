#!/usr/bin/env python3
"""把 Hugging Face LLaMA 权重导出为 C++/CUDA runtime 的 FP32 bundle。"""

import argparse
import hashlib
import json
import pathlib
import shutil

import numpy as np
import torch
from transformers import AutoModelForCausalLM


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_f32(root: pathlib.Path, relative: str, tensor: torch.Tensor, manifest: dict) -> None:
    """写文件后重新读取并审计，避免 manifest 只描述写入前的内存对象。"""
    array = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    array.tofile(path)

    actual = np.fromfile(path, dtype=np.float32)
    expected_bytes = int(array.size * np.dtype(np.float32).itemsize)
    if path.stat().st_size != expected_bytes:
        raise RuntimeError(f"byte verification failed for {path}")
    if actual.size != array.size or not np.isfinite(actual).all():
        raise RuntimeError(f"finite/numel verification failed for {path}")

    manifest["files"].append({
        "path": relative,
        "shape": list(array.shape),
        "numel": int(array.size),
        "dtype": "float32",
        "bytes": expected_bytes,
        "sha256": sha256_file(path),
        "finite": True,
    })


def config_bool(config, name: str, default: bool = False) -> bool:
    value = getattr(config, name, default)
    if not isinstance(value, bool):
        raise RuntimeError(f"{name} must be boolean, got {value!r}")
    return value


def check_supported_config(config) -> None:
    if config.model_type != "llama":
        raise RuntimeError(f"unsupported model_type: {config.model_type}")
    if getattr(config, "hidden_act", None) != "silu":
        raise RuntimeError(f"unsupported hidden_act: {getattr(config, 'hidden_act', None)}")
    if int(getattr(config, "pretraining_tp", 1)) != 1:
        raise RuntimeError("pretraining_tp != 1 is unsupported")
    if config_bool(config, "attention_bias", False):
        raise RuntimeError("attention_bias=true is unsupported")
    if config_bool(config, "mlp_bias", False):
        raise RuntimeError("mlp_bias=true is unsupported")

    # 新版 Transformers 会把原始 null 规范化成 rope_type=default 的描述对象。
    # 该对象不改变标准 RoPE 数学；除此之外的 scaling 必须明确拒绝。
    rope_scaling = getattr(config, "rope_scaling", None)
    if rope_scaling:
        rope_type = rope_scaling.get("rope_type") or rope_scaling.get("type")
        extra = set(rope_scaling) - {"rope_type", "type", "rope_theta"}
        if rope_type not in (None, "default") or extra:
            raise RuntimeError(f"unsupported rope_scaling: {rope_scaling}")
        print(f"normalized default RoPE descriptor accepted: {rope_scaling}")

    hidden = int(config.hidden_size)
    q_heads = int(config.num_attention_heads)
    kv_heads = int(getattr(config, "num_key_value_heads", q_heads))
    head_dim = int(getattr(config, "head_dim", hidden // q_heads))
    if hidden != q_heads * head_dim:
        raise RuntimeError("hidden_size != num_attention_heads * head_dim")
    if q_heads % kv_heads != 0:
        raise RuntimeError("num_attention_heads is not divisible by num_key_value_heads")


def check_no_bias(module: torch.nn.Module, name: str) -> None:
    if getattr(module, "bias", None) is not None:
        raise RuntimeError(f"{name} contains bias, but v10 is bias-free")


def prepare_output(path: pathlib.Path, force: bool) -> None:
    path = path.resolve()
    if path == pathlib.Path(path.anchor) or path == pathlib.Path.cwd().resolve():
        raise RuntimeError(f"refusing unsafe output directory: {path}")
    if path.exists():
        if any(path.iterdir()):
            if not force:
                raise RuntimeError(f"output directory is not empty: {path}; pass --force")
            shutil.rmtree(path)
        else:
            path.rmdir()
    path.mkdir(parents=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    output = pathlib.Path(args.output)
    prepare_output(output, args.force)

    kwargs = {"torch_dtype": torch.float32}
    try:
        model = AutoModelForCausalLM.from_pretrained(
            args.model, attn_implementation="eager", **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model.eval().to(args.device)
    config = model.config
    check_supported_config(config)

    hidden = int(config.hidden_size)
    q_heads = int(config.num_attention_heads)
    kv_heads = int(getattr(config, "num_key_value_heads", q_heads))
    head_dim = int(getattr(config, "head_dim", hidden // q_heads))
    num_layers = int(config.num_hidden_layers)
    tie_embeddings = config_bool(config, "tie_word_embeddings", False)

    cfg = {
        "model_name": args.model,
        "model_type": config.model_type,
        "dtype": "float32",
        "vocab_size": int(config.vocab_size),
        "hidden_size": hidden,
        "intermediate_size": int(config.intermediate_size),
        "num_layers": num_layers,
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "group_size": q_heads // kv_heads,
        "max_position_embeddings": int(config.max_position_embeddings),
        "rms_eps": float(config.rms_norm_eps),
        "rope_theta": float(getattr(config, "rope_theta", 10000.0)),
        "rotary_dim": head_dim,
        "rope_style": "llama_half_split",
        "hidden_act": str(config.hidden_act),
        "tie_word_embeddings": tie_embeddings,
        "bos_token_id": int(config.bos_token_id if config.bos_token_id is not None else -1),
        "eos_token_id": int(config.eos_token_id if config.eos_token_id is not None else -1),
        "pad_token_id": int(config.pad_token_id if config.pad_token_id is not None else -1),
        "pretraining_tp": int(getattr(config, "pretraining_tp", 1)),
        "attention_bias": config_bool(config, "attention_bias", False),
        "mlp_bias": config_bool(config, "mlp_bias", False),
    }
    manifest = {"bundle_version": 2, "config": cfg, "files": []}

    save_f32(output, "embed_tokens.bin", model.model.embed_tokens.weight, manifest)
    save_f32(output, "final_norm.bin", model.model.norm.weight, manifest)
    if not tie_embeddings:
        save_f32(
            output,
            "lm_head.bin",
            model.lm_head.weight.detach().float().t().contiguous(),
            manifest,
        )

    for index, layer in enumerate(model.model.layers):
        attention = layer.self_attn
        mlp = layer.mlp
        for name, module in (
            ("q_proj", attention.q_proj), ("k_proj", attention.k_proj),
            ("v_proj", attention.v_proj), ("o_proj", attention.o_proj),
            ("gate_proj", mlp.gate_proj), ("up_proj", mlp.up_proj),
            ("down_proj", mlp.down_proj),
        ):
            check_no_bias(module, f"layer {index} {name}")

        prefix = f"layers/{index:03d}"
        wq = attention.q_proj.weight.detach().float().t().contiguous()
        wk = attention.k_proj.weight.detach().float().t().contiguous()
        wv = attention.v_proj.weight.detach().float().t().contiguous()
        save_f32(output, f"{prefix}/rms1.bin", layer.input_layernorm.weight, manifest)
        save_f32(output, f"{prefix}/rms2.bin", layer.post_attention_layernorm.weight, manifest)
        save_f32(output, f"{prefix}/wqkv.bin", torch.cat((wq, wk, wv), dim=1), manifest)
        del wq, wk, wv
        save_f32(output, f"{prefix}/wo.bin", attention.o_proj.weight.float().t(), manifest)
        save_f32(output, f"{prefix}/wgate.bin", mlp.gate_proj.weight.float().t(), manifest)
        save_f32(output, f"{prefix}/wup.bin", mlp.up_proj.weight.float().t(), manifest)
        save_f32(output, f"{prefix}/wdown.bin", mlp.down_proj.weight.float().t(), manifest)
        print(f"exported layer {index + 1}/{num_layers}")

    def cfg_text(value):
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)

    (output / "manifest.cfg").write_text(
        "".join(f"{key}={cfg_text(value)}\n" for key, value in cfg.items()),
        encoding="utf-8",
    )
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"exported full FP32 model to {output.resolve()}")
    print(json.dumps(cfg, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
