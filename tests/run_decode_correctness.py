#!/usr/bin/env python3
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ROOT / "tools" / "compare_decode_torch.py"
ARTIFACTS = ROOT / "artifacts_decode"

SHAPES = [
    ("mha_decode", 1, 16, 2, 256, 4, 4, 1024, 128),
    ("gqa_decode", 1, 16, 2, 512, 8, 2, 2048, 128),
    ("mqa_decode", 1, 16, 2, 512, 8, 1, 2048, 128),
    ("gqa_d128", 1, 16, 2, 1024, 8, 2, 4096, 128),
    ("cache_tail_127", 1, 127, 2, 512, 8, 2, 2048, 129),
    ("cache_tail_128", 1, 128, 2, 512, 8, 2, 2048, 130),
    ("batch2_gqa", 2, 8, 2, 512, 8, 2, 2048, 64),
]
SMOKE_SHAPES = [SHAPES[1]]

INVALID_SHAPES = [
    ("overflow_cache", 1, 16, 2, 512, 8, 2, 2048, 17),
    ("bad_divisibility", 1, 16, 2, 384, 6, 4, 1024, 128),
    ("bad_hidden", 1, 16, 2, 500, 8, 2, 1024, 128),
]


def run(cmd, env):
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return proc.returncode, proc.stdout


def parse_decode_max(output):
    values = {}
    pattern = re.compile(r"^(Prefill K Cache|Prefill V Cache|QKV|Q|K|V|Attention|Block|K Cache|V Cache)\s+max_abs=([0-9.eE+-]+)")
    for line in output.splitlines():
        m = pattern.search(line)
        if m:
            values.setdefault(m.group(1), m.group(2))
    return values


def command(binary, b, prefill, steps, h, qh, kvh, inter, max_seq):
    return [
        str(binary),
        "--batch", str(b),
        "--prefill-len", str(prefill),
        "--decode-steps", str(steps),
        "--hidden", str(h),
        "--q-heads", str(qh),
        "--kv-heads", str(kvh),
        "--intermediate", str(inter),
        "--max-seq-len", str(max_seq),
    ]


def run_valid(binary, shapes, env):
    rows = []
    failed = False
    for idx, (name, b, prefill, steps, h, qh, kvh, inter, max_seq) in enumerate(shapes, 1):
        d = h // qh if qh else 0
        print(f"[{idx}/{len(shapes)}] {name}: B={b} prefill={prefill} steps={steps} H={h} QH={qh} KVH={kvh} D={d} max_seq={max_seq}")
        shutil.rmtree(ARTIFACTS, ignore_errors=True)
        rc_demo, out_demo = run(command(binary, b, prefill, steps, h, qh, kvh, inter, max_seq), env)
        print(out_demo, end="" if out_demo.endswith("\n") else "\n")
        rc_cmp = 1
        out_cmp = ""
        if rc_demo == 0:
            rc_cmp, out_cmp = run([sys.executable, str(COMPARE)], env)
            print(out_cmp, end="" if out_cmp.endswith("\n") else "\n")
        ok = rc_demo == 0 and rc_cmp == 0
        failed = failed or not ok
        rows.append((name, parse_decode_max(out_cmp), "PASS" if ok else "FAIL"))
    return rows, failed


def run_invalid(binary, env):
    failed = False
    rows = []
    for name, b, prefill, steps, h, qh, kvh, inter, max_seq in INVALID_SHAPES:
        print(f"[invalid] {name}: expect failure")
        shutil.rmtree(ARTIFACTS, ignore_errors=True)
        rc, out = run(command(binary, b, prefill, steps, h, qh, kvh, inter, max_seq), env)
        print(out, end="" if out.endswith("\n") else "\n")
        ok = rc != 0
        failed = failed or not ok
        rows.append((name, "PASS" if ok else "FAIL"))
    return rows, failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--all", action="store_true")
    args = parser.parse_args()
    binary = Path(args.binary)
    if not binary.exists():
        print(f"error: binary not found: {binary}", file=sys.stderr)
        return 1

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env.setdefault("MINI_LLAMA_LOG_DECODE_ATTENTION_DISPATCH", "1")
    shapes = SMOKE_SHAPES if args.smoke else SHAPES
    rows, failed = run_valid(binary, shapes, env)
    invalid_rows = []
    if args.all:
        invalid_rows, invalid_failed = run_invalid(binary, env)
        failed = failed or invalid_failed

    print("\nSummary:")
    print("name,PrefillK,PrefillV,QKV,Q,K,V,Attention,Block,KCache,VCache,status")
    for name, vals, status in rows:
        print(
            f"{name},{vals.get('Prefill K Cache','N/A')},{vals.get('Prefill V Cache','N/A')},"
            f"{vals.get('QKV','N/A')},{vals.get('Q','N/A')},{vals.get('K','N/A')},{vals.get('V','N/A')},"
            f"{vals.get('Attention','N/A')},{vals.get('Block','N/A')},{vals.get('K Cache','N/A')},"
            f"{vals.get('V Cache','N/A')},{status}"
        )
    if invalid_rows:
        print("\nInvalid shape checks:")
        for name, status in invalid_rows:
            print(f"{name},{status}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
