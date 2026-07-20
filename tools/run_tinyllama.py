#!/usr/bin/env python3
"""用 Hugging Face tokenizer 驱动 C++/CUDA TinyLlama greedy runtime。"""

import argparse
import json
import pathlib
import shutil
import subprocess

from transformers import AutoTokenizer


def read_prompt(args) -> str:
    if args.prompt_file:
        return pathlib.Path(args.prompt_file).read_text(encoding="utf-8")
    if args.prompt is None:
        raise RuntimeError("one of --prompt or --prompt-file is required")
    return args.prompt


def read_ids(path: pathlib.Path):
    return [int(value) for value in path.read_text(encoding="utf-8").split()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--binary", required=True)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--prompt")
    parser.add_argument("--prompt-file")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--output", default="generation_outputs/run")
    parser.add_argument("--apply-chat-template", action="store_true")
    parser.add_argument("--dump-checkpoints", action="store_true")
    args = parser.parse_args()

    prompt = read_prompt(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if args.apply_chat_template:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
        )
        added_bos = bool(ids and tokenizer.bos_token_id is not None and ids[0] == tokenizer.bos_token_id)
    else:
        encoded = tokenizer(prompt, add_special_tokens=True)
        ids = list(encoded.input_ids)
        added_bos = bool(ids and tokenizer.bos_token_id is not None and ids[0] == tokenizer.bos_token_id)
    if not ids:
        raise RuntimeError("tokenizer produced an empty prompt")

    output = pathlib.Path(args.output)
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    input_file = output / "input_ids.txt"
    input_file.write_text(" ".join(map(str, ids)) + "\n", encoding="utf-8")
    tokenization = {
        "model": args.model,
        "prompt": prompt,
        "added_bos": added_bos,
        "used_chat_template": args.apply_chat_template,
        "prompt_ids": ids,
    }
    (output / "tokenization.json").write_text(
        json.dumps(tokenization, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    command = [
        args.binary,
        "--model-dir", args.bundle,
        "--input-ids", str(input_file),
        "--max-new-tokens", str(args.max_new_tokens),
        "--max-seq-len", str(args.max_seq_len),
        "--output", str(output),
        "--dtype", args.dtype,
    ]
    if args.dump_checkpoints:
        command.append("--dump-checkpoints")
    subprocess.run(command, check=True)

    generated_ids = read_ids(output / "generated_ids.txt")
    all_ids = read_ids(output / "all_ids.txt")
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
    all_text = tokenizer.decode(all_ids, skip_special_tokens=False)
    result = {
        **tokenization,
        "generated_ids": generated_ids,
        "generated_text": generated_text,
        "all_text": all_text,
    }
    (output / "text_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(f"Prompt: {prompt}")
    print(f"Added BOS: {added_bos}")
    print(f"Used chat template: {args.apply_chat_template}")
    print(f"Prompt token IDs: {ids}")
    print(f"Generated token IDs: {generated_ids}")
    print(f"Generated text: {generated_text}")
    print(f"Full decoded text: {all_text}")


if __name__ == "__main__":
    main()
