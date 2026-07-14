#!/usr/bin/env python3
import argparse
import csv
import math
import os
import subprocess
import sys
from pathlib import Path

FIELDS = [
    "B", "cache_len", "max_seq_len", "q_heads", "kv_heads", "group_size", "D",
    "kernel", "split_size", "num_splits", "avg_us", "max_abs_error",
    "speedup_vs_three_stage", "supported",
]
TAIL_CACHE_LENS = [
    127, 128, 129, 255, 256, 257, 511, 512, 513, 1023, 1024, 1025,
    2047, 2048, 2049, 4095, 4096, 4097, 8191, 8192, 8193,
]
SPLIT_SIZES = [128, 256, 512, 1024, 2048]
SHAPES = [
    (1, 8, 2, 64),
    (1, 8, 1, 64),
    (1, 8, 2, 128),
    (1, 32, 8, 128),
]
SMOKE = [(1, 513, 8192, 8, 2, 128, [256])]
THRESHOLD = 1e-5


def numeric(v):
    return math.inf if v == "N/A" else float(v)


def run_case(binary, b, cache_len, max_seq_len, qh, kvh, d, split_sizes, args, env):
    cmd = [
        str(binary),
        "--batch", str(b),
        "--cache-len", str(cache_len),
        "--max-seq-len", str(max_seq_len),
        "--q-heads", str(qh),
        "--kv-heads", str(kvh),
        "--head-dim", str(d),
        "--split-sizes", ",".join(str(x) for x in split_sizes),
        "--warmup", str(args.warmup),
        "--iters", str(args.iters),
        "--repeat", str(args.repeat),
        "--csv",
    ]
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    if proc.returncode != 0:
        print(proc.stderr, file=sys.stderr)
        print(proc.stdout, file=sys.stderr)
        raise RuntimeError("benchmark command failed")
    rows = list(csv.DictReader(proc.stdout.splitlines(), fieldnames=FIELDS))
    if not rows:
        raise RuntimeError("no csv rows")
    return rows


def check_rows(rows, split_sizes):
    failed = False
    max_err = 0.0
    for split_size in split_sizes:
        name = f"split_kv_{split_size}"
        row = next((r for r in rows if r["kernel"] == name), None)
        if row is None:
            print(f"missing {name}", file=sys.stderr)
            failed = True
            continue
        if row["supported"] != "true":
            print(f"{name} unsupported", file=sys.stderr)
            failed = True
            continue
        err = numeric(row["max_abs_error"])
        max_err = max(max_err, err)
        if err > THRESHOLD:
            print(f"{name} max_abs_error {err:.6e} > {THRESHOLD:.1e}", file=sys.stderr)
            failed = True
    return failed, max_err


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--all", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()

    binary = Path(args.binary)
    if not binary.exists():
        print(f"error: binary not found: {binary}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    cases = SMOKE
    if args.all:
        cases = []
        for b, qh, kvh, d in SHAPES:
            for cache_len in TAIL_CACHE_LENS:
                cases.append((b, cache_len, 16384, qh, kvh, d, SPLIT_SIZES))

    failed = False
    summary = []
    for idx, (b, cache_len, max_seq_len, qh, kvh, d, split_sizes) in enumerate(cases, 1):
        print(f"[{idx}/{len(cases)}] B={b} cache_len={cache_len} QH={qh} KVH={kvh} D={d} splits={split_sizes}")
        rows = run_case(binary, b, cache_len, max_seq_len, qh, kvh, d, split_sizes, args, env)
        case_failed, max_err = check_rows(rows, split_sizes)
        failed = failed or case_failed
        status = "FAIL" if case_failed else "PASS"
        summary.append((cache_len, qh, kvh, d, max_err, status))
        print(f"  max_split_error={max_err:.6e} {status}")

    print("\nSummary:")
    print("cache_len,q_heads,kv_heads,D,max_split_error,status")
    for row in summary:
        print(f"{row[0]},{row[1]},{row[2]},{row[3]},{row[4]:.6e},{row[5]}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
