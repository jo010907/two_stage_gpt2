# plot_results.py
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


def read_rows(path: str, exclude_warmup: bool = True) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            # 숫자 필드 캐스팅
            r["k"] = int(r["k"])
            r["prompt_len"] = int(r["prompt_len"])
            r["trial"] = int(r["trial"])
            r["is_warmup"] = int(r.get("is_warmup", "0"))
            r["ttft_s"] = float(r["ttft_s"])
            r["decode_tps"] = float(r["decode_tps"])

            if exclude_warmup and r["is_warmup"] == 1:
                continue

            rows.append(r)
    return rows


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results.csv")
    ap.add_argument("--out_prefix", default="gpt2")
    ap.add_argument("--include_warmup", action="store_true")  # 기본은 warmup 제외
    args = ap.parse_args()

    rows = read_rows(args.csv, exclude_warmup=not args.include_warmup)

    # (k, L) -> [ttft], [decode_tps]
    ttft: Dict[Tuple[int, int], List[float]] = defaultdict(list)
    tps: Dict[Tuple[int, int], List[float]] = defaultdict(list)

    ks = set()
    Ls = set()

    for r in rows:
        key = (r["k"], r["prompt_len"])
        ttft[key].append(r["ttft_s"])
        tps[key].append(r["decode_tps"])
        ks.add(r["k"])
        Ls.add(r["prompt_len"])

    ks = sorted(ks)
    Ls = sorted(Ls)

    if not rows:
        print("No rows to plot. (Maybe you dropped warmup and only had warmup rows?)")
        return

    # --- Plot 1: TTFT vs Prompt length (k별 라인) ---
    plt.figure()
    for k in ks:
        xs, ys = [], []
        for L in Ls:
            key = (k, L)
            if key in ttft:
                xs.append(L)
                ys.append(mean(ttft[key]))
        if xs:
            plt.plot(xs, ys, marker="o", label=f"k={k}")
    plt.xlabel("Prompt length (tokens)")
    plt.ylabel("TTFT (seconds)")
    plt.title("TTFT vs Prompt Length" + ("" if not args.include_warmup else " (incl. warmup)"))
    plt.legend()
    out1 = f"{args.out_prefix}_ttft.png"
    plt.savefig(out1, dpi=150, bbox_inches="tight")
    print("Saved:", out1)

    # --- Plot 2: Decode tok/s vs Prompt length (k별 라인) ---
    plt.figure()
    for k in ks:
        xs, ys = [], []
        for L in Ls:
            key = (k, L)
            if key in tps:
                xs.append(L)
                ys.append(mean(tps[key]))
        if xs:
            plt.plot(xs, ys, marker="o", label=f"k={k}")
    plt.xlabel("Prompt length (tokens)")
    plt.ylabel("Decode speed (tokens/sec)")
    plt.title("Decode Speed vs Prompt Length" + ("" if not args.include_warmup else " (incl. warmup)"))
    plt.legend()
    out2 = f"{args.out_prefix}_decode_tps.png"
    plt.savefig(out2, dpi=150, bbox_inches="tight")
    print("Saved:", out2)


if __name__ == "__main__":
    main()
