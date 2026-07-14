#!/usr/bin/env python3
import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

CACHE_LENS = [1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384]
FIELDS = [
    "B", "cache_len", "max_seq_len", "q_heads", "kv_heads", "group_size", "D",
    "kernel", "split_size", "num_splits", "avg_us", "max_abs_error",
    "speedup_vs_three_stage", "supported",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--binary", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--max-seq-len", type=int, default=16384)
    p.add_argument("--q-heads", type=int, required=True)
    p.add_argument("--kv-heads", type=int, required=True)
    p.add_argument("--head-dim", type=int, required=True)
    p.add_argument("--split-sizes", default="128,256,512,1024,2048")
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--repeat", type=int, default=3)
    return p.parse_args()


def numeric(v):
    return math.inf if v == "N/A" else float(v)


def parse_rows(stdout, expected, args):
    rows = []
    reader = csv.DictReader(stdout.splitlines(), fieldnames=FIELDS)
    for row in reader:
        if set(row) != set(FIELDS):
            raise RuntimeError(f"unexpected row fields: {row}")
        if int(row["cache_len"]) != expected:
            raise RuntimeError(f"unexpected cache_len: {row}")
        if int(row["q_heads"]) != args.q_heads or int(row["kv_heads"]) != args.kv_heads:
            raise RuntimeError(f"unexpected heads: {row}")
        if int(row["D"]) != args.head_dim:
            raise RuntimeError(f"unexpected D: {row}")
        rows.append(row)
    if not rows:
        raise RuntimeError("no rows")
    return rows


def main():
    args = parse_args()
    binary = Path(args.binary)
    if not binary.exists():
        print(f"error: binary not found: {binary}", file=sys.stderr)
        return 1
    if args.q_heads <= 0 or args.kv_heads <= 0 or args.q_heads % args.kv_heads != 0:
        print("error: q_heads must be divisible by kv_heads", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    all_rows = []
    for cache_len in CACHE_LENS:
        if cache_len > args.max_seq_len:
            continue
        cmd = [
            str(binary),
            "--batch", str(args.batch),
            "--cache-len", str(cache_len),
            "--max-seq-len", str(args.max_seq_len),
            "--q-heads", str(args.q_heads),
            "--kv-heads", str(args.kv_heads),
            "--head-dim", str(args.head_dim),
            "--split-sizes", args.split_sizes,
            "--warmup", str(args.warmup),
            "--iters", str(args.iters),
            "--repeat", str(args.repeat),
            "--csv",
        ]
        print("running: " + " ".join(cmd), file=sys.stderr)
        proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        if proc.returncode != 0:
            print(proc.stderr, file=sys.stderr)
            print(proc.stdout, file=sys.stderr)
            return proc.returncode
        if proc.stderr.strip():
            print(proc.stderr, file=sys.stderr)
        rows = parse_rows(proc.stdout, cache_len, args)
        all_rows.extend(rows)

    out = Path(args.output)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"wrote {out}")
    print("Fastest correct kernel per cache_len:")
    for cache_len in sorted({int(r["cache_len"]) for r in all_rows}):
        candidates = [r for r in all_rows if int(r["cache_len"]) == cache_len and r["supported"] == "true" and numeric(r["max_abs_error"]) <= 1e-5]
        if not candidates:
            print(f"cache_len={cache_len}: none")
            continue
        best = min(candidates, key=lambda r: numeric(r["avg_us"]))
        default = next(r for r in candidates if r["kernel"] == "default_dispatch")
        print(
            f"cache_len={cache_len}: best={best['kernel']} {best['avg_us']} us, "
            f"default={default['kernel']} {default['avg_us']} us"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
