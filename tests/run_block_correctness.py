#!/usr/bin/env python3
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ROOT / "tools" / "compare_torch.py"
ARTIFACTS = ROOT / "artifacts"

SHAPES = [
    ("fallback_t16", 1, 16, 64, 4, 128),
    ("bm4_t64", 1, 64, 256, 4, 1024),
    ("bm8_t128", 1, 128, 256, 4, 1024),
    ("bm16_t512", 1, 512, 256, 4, 1024),
    ("tail_t65", 1, 65, 256, 4, 1024),
    ("tail_t127", 1, 127, 256, 4, 1024),
    ("tail_t129", 1, 129, 256, 4, 1024),
    ("tail_t511", 1, 511, 256, 4, 1024),
    ("tail_t513", 1, 513, 256, 4, 1024),
    ("d128_t128", 1, 128, 512, 4, 2048),
    ("d128_tail_t129", 1, 129, 512, 4, 2048),
    ("d128_long_t512", 1, 512, 512, 4, 2048),
]

SMOKE_SHAPES = [SHAPES[0]]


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


def parse_max_abs(output):
    values = {}
    pattern = re.compile(r"^(QKV|Attention|MLP|Block)\s+max_abs=([0-9.eE+-]+)")
    for line in output.splitlines():
        m = pattern.search(line)
        if m:
            values[m.group(1)] = m.group(2)
    return values


def dispatch_for(t, heads, d):
    if d == 128:
        if t >= 128 or heads >= 8:
            return "warp_tiled_d128"
        return "naive_fallback"
    if t < 64 or d > 64:
        return "naive_fallback"
    if heads >= 8 and t >= 512:
        return "tiled_bm16"
    if t >= 256 or (heads >= 8 and t >= 128):
        return "tiled_bm8"
    return "tiled_bm4"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("block_prefill", help="path to block_prefill executable")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="run only fast smoke shape")
    mode.add_argument("--all", action="store_true", help="run all configured shapes")
    args = parser.parse_args()

    block = Path(args.block_prefill)
    if not block.exists():
        print(f"error: block_prefill not found: {block}", file=sys.stderr)
        return 1

    selected = SMOKE_SHAPES if args.smoke else SHAPES
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env["MINI_LLAMA_LOG_ATTENTION_DISPATCH"] = "1"

    rows = []
    failed = False

    for idx, (name, b, t, h, heads, inter) in enumerate(selected, 1):
        d = h // heads
        print(f"[{idx}/{len(selected)}] {name}: B={b} T={t} H={h} heads={heads} D={d} I={inter}")
        shutil.rmtree(ARTIFACTS, ignore_errors=True)

        block_cmd = [
            str(block),
            "--batch", str(b),
            "--seq-len", str(t),
            "--hidden", str(h),
            "--heads", str(heads),
            "--intermediate", str(inter),
            "--max-seq-len", str(t),
        ]
        rc_block, out_block = run(block_cmd, env)
        print(out_block, end="" if out_block.endswith("\n") else "\n")

        rc_compare = 1
        out_compare = ""
        if rc_block == 0:
            rc_compare, out_compare = run([sys.executable, str(COMPARE)], env)
            print(out_compare, end="" if out_compare.endswith("\n") else "\n")

        ok = rc_block == 0 and rc_compare == 0
        if not ok:
            failed = True

        max_abs = parse_max_abs(out_compare)
        rows.append({
            "name": name,
            "B": b,
            "T": t,
            "H": h,
            "heads": heads,
            "D": d,
            "I": inter,
            "dispatch": dispatch_for(t, heads, d),
            "status": "PASS" if ok else "FAIL",
            "max_abs": max_abs,
        })

    print("\nSummary:")
    print("name,B,T,H,heads,D,I,dispatch,QKV,Attention,MLP,Block,status")
    for row in rows:
        vals = row["max_abs"]
        print(
            f"{row['name']},{row['B']},{row['T']},{row['H']},"
            f"{row['heads']},{row['D']},{row['I']},{row['dispatch']},"
            f"{vals.get('QKV', 'N/A')},{vals.get('Attention', 'N/A')},"
            f"{vals.get('MLP', 'N/A')},{vals.get('Block', 'N/A')},"
            f"{row['status']}"
        )

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
