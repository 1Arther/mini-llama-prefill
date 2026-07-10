#!/usr/bin/env python3
import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

D64_T = [64, 96, 128, 192, 256, 384, 512, 768, 1024]
D128_T = [64, 128, 256, 512, 1024]
FIELDS = [
    "B",
    "T",
    "q_heads",
    "kv_heads",
    "group_size",
    "D",
    "kernel",
    "avg_ms",
    "max_abs_error",
    "speedup_vs_naive",
    "supported",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--q-heads", type=int, default=4)
    parser.add_argument("--kv-heads", type=int, default=4)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--batch", type=int, default=1)
    return parser.parse_args()


def parse_csv_rows(stdout, expected_t, expected_q_heads, expected_kv_heads, expected_d):
    rows = []
    reader = csv.DictReader(stdout.splitlines(), fieldnames=FIELDS)
    for row in reader:
        if set(row) != set(FIELDS):
            raise RuntimeError(f"unexpected CSV row fields: {row}")
        if int(row["T"]) != expected_t:
            raise RuntimeError(f"unexpected T in CSV row: {row}")
        if int(row["q_heads"]) != expected_q_heads:
            raise RuntimeError(f"unexpected q_heads in CSV row: {row}")
        if int(row["kv_heads"]) != expected_kv_heads:
            raise RuntimeError(f"unexpected kv_heads in CSV row: {row}")
        if int(row["group_size"]) != expected_q_heads // expected_kv_heads:
            raise RuntimeError(f"unexpected group_size in CSV row: {row}")
        if int(row["D"]) != expected_d:
            raise RuntimeError(f"unexpected D in CSV row: {row}")
        rows.append(row)
    if not rows:
        raise RuntimeError("benchmark produced no CSV rows")
    return rows


def numeric(value):
    if value == "N/A":
        return math.inf
    return float(value)


def main():
    args = parse_args()
    binary = Path(args.binary)
    if not binary.exists():
        print(f"error: binary not found: {binary}", file=sys.stderr)
        return 1
    if args.q_heads <= 0 or args.kv_heads <= 0 or args.q_heads % args.kv_heads != 0:
        print("error: q_heads must be positive and divisible by kv_heads", file=sys.stderr)
        return 1

    if args.head_dim == 64:
        seq_lens = D64_T
    elif args.head_dim == 128:
        seq_lens = D128_T
    else:
        print("error: default sweep only supports head_dim 64 or 128", file=sys.stderr)
        return 1

    all_rows = []
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")

    for t in seq_lens:
        cmd = [
            str(binary),
            "--batch", str(args.batch),
            "--seq-len", str(t),
            "--q-heads", str(args.q_heads),
            "--kv-heads", str(args.kv_heads),
            "--head-dim", str(args.head_dim),
            "--warmup", str(args.warmup),
            "--iters", str(args.iters),
            "--csv",
        ]
        print(f"running: {' '.join(cmd)}", file=sys.stderr)
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
        )
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            print(proc.stdout, file=sys.stderr)
            return proc.returncode
        if proc.stderr.strip():
            print(proc.stderr, file=sys.stderr)
        try:
            rows = parse_csv_rows(proc.stdout, t, args.q_heads, args.kv_heads, args.head_dim)
        except Exception as exc:
            print(f"error: failed to parse benchmark output for T={t}: {exc}", file=sys.stderr)
            print(proc.stdout, file=sys.stderr)
            return 1
        all_rows.extend(rows)

    output = Path(args.output)
    with output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"wrote {output}")
    print("Fastest correct supported kernel per shape:")
    for t in seq_lens:
        candidates = [
            row for row in all_rows
            if int(row["T"]) == t
            and row["supported"] == "true"
            and numeric(row["max_abs_error"]) <= 1e-5
        ]
        if not candidates:
            print(f"T={t}: none")
            continue
        best = min(candidates, key=lambda row: numeric(row["avg_ms"]))
        default = next(row for row in candidates if row["kernel"] == "default_dispatch")
        gap = (numeric(default["avg_ms"]) / numeric(best["avg_ms"]) - 1.0) * 100.0
        print(
            f"T={t}: best={best['kernel']} {best['avg_ms']} ms, "
            f"default={default['avg_ms']} ms, gap={gap:.2f}%"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
