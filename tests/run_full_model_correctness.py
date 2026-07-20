#!/usr/bin/env python3
"""对三个真实 prompt 运行 C++ 全模型，并逐层对齐 Hugging Face。"""

import argparse
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from compare_full_llama import compare_artifacts, load_model  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


PROMPTS = {
    "english": "The capital of France is",
    "chinese": "中国的首都是",
    "code": "def fibonacci(n):",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--bundle", required=True, type=pathlib.Path)
    parser.add_argument("--binary", required=True, type=pathlib.Path)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    args = parser.parse_args()
    if args.max_new_tokens < 2:
        raise RuntimeError("full correctness needs at least two tokens to verify Decode")

    if args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = load_model(args.model, args.device, args.dtype)
    all_passed = True

    for name, prompt in PROMPTS.items():
        run_dir = args.output / name
        run_dir.mkdir()
        ids = tokenizer(prompt, add_special_tokens=True).input_ids
        input_file = run_dir / "input_ids.txt"
        input_file.write_text(" ".join(map(str, ids)) + "\n", encoding="utf-8")
        command = [
            str(args.binary), "--model-dir", str(args.bundle),
            "--input-ids", str(input_file), "--max-new-tokens", str(args.max_new_tokens),
            "--max-seq-len", str(args.max_seq_len), "--output", str(run_dir),
            "--dump-checkpoints",
            "--dtype", args.dtype,
        ]
        print(f"\n=== {name}: {prompt} ===", flush=True)
        subprocess.run(command, check=True)
        passed = compare_artifacts(
            model, args.bundle, run_dir, manual=(name == "english")
        )
        generated = [int(x) for x in (run_dir / "generated_ids.txt").read_text().split()]
        sequence = list(ids)
        hf_generated = []
        with __import__("torch").no_grad():
            for _ in range(len(generated)):
                tensor = __import__("torch").tensor([sequence], device=args.device)
                token = int(model(input_ids=tensor, use_cache=False).logits[:, -1].argmax().item())
                hf_generated.append(token)
                sequence.append(token)
        exact = generated == hf_generated
        print(f"Prompt IDs: {ids}")
        print(f"HF generated IDs: {hf_generated}")
        print(f"CUDA generated IDs: {generated}")
        print(f"Exact match: {exact}")
        print(f"Generated text: {tokenizer.decode(generated, skip_special_tokens=False)}")
        all_passed &= passed and exact

    print(f"\nFull TinyLlama Test Suite: {'PASS' if all_passed else 'FAIL'}")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
