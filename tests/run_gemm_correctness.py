#!/usr/bin/env python3
import argparse
import re
import subprocess


SHAPES = [
    (1, 2048, 2560, False, "QKV decode"),
    (16, 2048, 2560, False, "QKV prefill-16"),
    (128, 2048, 2560, False, "QKV prefill-128"),
    (1, 2048, 5632, False, "Gate/Up decode"),
    (1, 5632, 2048, False, "Down decode"),
    (1, 2048, 32000, True, "LM Head"),
]


def metric(text, name):
    match = re.search(rf"\b{name}=([0-9.eE+-]+)", text)
    if not match:
        raise RuntimeError(f"missing metric {name}\n{text}")
    return float(match.group(1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    shapes = SHAPES if args.all else SHAPES[:1]
    failed = False
    for m, k, n, fp32_output, name in shapes:
        command = [args.binary, "--m", str(m), "--k", str(k), "--n", str(n)]
        if fp32_output:
            command.append("--fp32-output")
        process = subprocess.run(command, text=True, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT)
        print(f"\n[{name}]\n{process.stdout}", end="")
        if process.returncode:
            failed = True
            continue
        max_abs = metric(process.stdout, "max_abs")
        mean_abs = metric(process.stdout, "mean_abs")
        cosine = metric(process.stdout, "cosine")
        passed = max_abs <= 2e-2 and mean_abs <= 2e-3 and cosine >= 0.999
        print(f"status={'PASS' if passed else 'FAIL'}")
        failed |= not passed
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
