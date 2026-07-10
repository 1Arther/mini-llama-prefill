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
    ("fallback_t16", 1, 16, 64, 4, 4, 128),
    ("mha_d64_t128", 1, 128, 256, 4, 4, 1024),
    ("gqa_2to1_d64", 1, 128, 512, 8, 4, 2048),
    ("gqa_4to1_tail", 1, 129, 512, 8, 2, 2048),
    ("mqa_d64", 1, 128, 512, 8, 1, 2048),
    ("gqa_8to1_long", 1, 512, 2048, 32, 4, 4096),
    ("gqa_4to1_d128", 1, 128, 1024, 8, 2, 4096),
    ("gqa_d128_tail", 1, 129, 1024, 8, 2, 4096),
]

INVALID_SHAPES = [
    ("invalid_not_divisible", 1, 32, 384, 6, 4, 1024),
    ("invalid_hidden", 1, 32, 500, 8, 4, 1024),
    ("invalid_zero_q_heads", 1, 32, 512, 0, 4, 1024),
    ("invalid_zero_kv_heads", 1, 32, 512, 8, 0, 1024),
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
    pattern = re.compile(r"^(Packed QKV|Q|K|V|Attention|MLP|Block)\s+max_abs=([0-9.eE+-]+)")
    for line in output.splitlines():
        m = pattern.search(line)
        if m:
            values[m.group(1)] = m.group(2)
    return values


def dispatch_for(t, q_heads, d):
    if d == 128:
        if t >= 128 or q_heads >= 8:
            return "warp_tiled_d128"
        return "naive_fallback"
    if t < 64 or d > 64:
        return "naive_fallback"
    if q_heads >= 8 and t >= 512:
        return "tiled_bm16"
    if t >= 256 or (q_heads >= 8 and t >= 128):
        return "tiled_bm8"
    return "tiled_bm4"


def block_command(block, b, t, h, q_heads, kv_heads, inter):
    return [
        str(block),
        "--batch", str(b),
        "--seq-len", str(t),
        "--hidden", str(h),
        "--q-heads", str(q_heads),
        "--kv-heads", str(kv_heads),
        "--intermediate", str(inter),
        "--max-seq-len", str(t),
    ]


def run_valid_shapes(block, shapes, env):
    rows = []
    failed = False

    for idx, (name, b, t, h, q_heads, kv_heads, inter) in enumerate(shapes, 1):
        d = h // q_heads if q_heads else 0
        group = q_heads // kv_heads if kv_heads else 0
        print(
            f"[{idx}/{len(shapes)}] {name}: B={b} T={t} H={h} "
            f"q_heads={q_heads} kv_heads={kv_heads} group={group} D={d} I={inter}"
        )
        shutil.rmtree(ARTIFACTS, ignore_errors=True)

        rc_block, out_block = run(block_command(block, b, t, h, q_heads, kv_heads, inter), env)
        print(out_block, end="" if out_block.endswith("\n") else "\n")

        rc_compare = 1
        out_compare = ""
        if rc_block == 0:
            rc_compare, out_compare = run([sys.executable, str(COMPARE)], env)
            print(out_compare, end="" if out_compare.endswith("\n") else "\n")

        ok = rc_block == 0 and rc_compare == 0
        if not ok:
            failed = True

        rows.append({
            "name": name,
            "B": b,
            "T": t,
            "H": h,
            "q_heads": q_heads,
            "kv_heads": kv_heads,
            "group": group,
            "D": d,
            "I": inter,
            "dispatch": dispatch_for(t, q_heads, d),
            "status": "PASS" if ok else "FAIL",
            "max_abs": parse_max_abs(out_compare),
        })

    return rows, failed


def run_invalid_shapes(block, env):
    rows = []
    failed = False
    for name, b, t, h, q_heads, kv_heads, inter in INVALID_SHAPES:
        print(f"[invalid] {name}: expect failure")
        shutil.rmtree(ARTIFACTS, ignore_errors=True)
        rc, out = run(block_command(block, b, t, h, q_heads, kv_heads, inter), env)
        print(out, end="" if out.endswith("\n") else "\n")
        ok = rc != 0
        failed = failed or not ok
        rows.append((name, "PASS" if ok else "FAIL"))
    return rows, failed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("block_prefill", help="path to block_prefill executable")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="run only fast smoke shape")
    mode.add_argument("--all", action="store_true", help="run all configured shapes and invalid-shape checks")
    args = parser.parse_args()

    block = Path(args.block_prefill)
    if not block.exists():
        print(f"error: block_prefill not found: {block}", file=sys.stderr)
        return 1

    selected = SMOKE_SHAPES if args.smoke else SHAPES
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")
    env["MINI_LLAMA_LOG_ATTENTION_DISPATCH"] = "1"

    rows, failed = run_valid_shapes(block, selected, env)
    invalid_rows = []
    if args.all:
        invalid_rows, invalid_failed = run_invalid_shapes(block, env)
        failed = failed or invalid_failed

    print("\nSummary:")
    print("name,B,T,H,q_heads,kv_heads,group_size,D,I,dispatch,Packed QKV,Q,K,V,Attention,MLP,Block,status")
    for row in rows:
        vals = row["max_abs"]
        print(
            f"{row['name']},{row['B']},{row['T']},{row['H']},"
            f"{row['q_heads']},{row['kv_heads']},{row['group']},{row['D']},{row['I']},"
            f"{row['dispatch']},{vals.get('Packed QKV', 'N/A')},{vals.get('Q', 'N/A')},"
            f"{vals.get('K', 'N/A')},{vals.get('V', 'N/A')},{vals.get('Attention', 'N/A')},"
            f"{vals.get('MLP', 'N/A')},{vals.get('Block', 'N/A')},{row['status']}"
        )

    if invalid_rows:
        print("\nInvalid shape checks:")
        for name, status in invalid_rows:
            print(f"{name},{status}")

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
