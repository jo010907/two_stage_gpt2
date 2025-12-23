# plot_network.py
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt


def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def read_rows(path: str, exclude_warmup: bool = True) -> List[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            # 필수 컬럼 캐스팅
            r["k"] = int(r["k"])
            r["prompt_len"] = int(r["prompt_len"])
            r["is_warmup"] = int(r.get("is_warmup", "0"))
            r["sim_rtt_ms"] = float(r.get("sim_rtt_ms", "0"))
            r["sim_bw_mbps"] = float(r.get("sim_bw_mbps", "-1"))
            r["ttft_s"] = float(r["ttft_s"])
            r["decode_tps"] = float(r["decode_tps"])

            if exclude_warmup and r["is_warmup"] == 1:
                continue
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results.csv")
    ap.add_argument("--out_prefix", default="net")
    ap.add_argument("--prompt_len", type=int, default=512)  # 고정 L에서 RTT 효과 보기
    ap.add_argument("--bw_mbps", type=float, default=-1.0)  # -1이면 bw=None(제한없음)만 사용
    ap.add_argument("--include_warmup", action="store_true")
    args = ap.parse_args()

    rows = read_rows(args.csv, exclude_warmup=not args.include_warmup)

    # 필터: prompt_len, bw_mbps
    rows = [r for r in rows if r["prompt_len"] == args.prompt_len and r["sim_bw_mbps"] == args.bw_mbps]

    if not rows:
        print("No rows after filtering. 체크:")
        print("1) benchmark 실행 시 prompt_len에 해당 L이 있었는지")
        print("2) bw_mbps 값 (-1.0=무제한, 1000,100,20 등)이 CSV에 어떻게 저장됐는지")
        return

    ks = sorted(set(r["k"] for r in rows))
    rtts = sorted(set(r["sim_rtt_ms"] for r in rows))

    # (k, rtt) -> metric list
    ttft: Dict[Tuple[int, float], List[float]] = defaultdict(list)
    tps: Dict[Tuple[int, float], List[float]] = defaultdict(list)

    for r in rows:
        key = (r["k"], r["sim_rtt_ms"])
        ttft[key].append(r["ttft_s"])
        tps[key].append(r["decode_tps"])

    # Plot 1: TTFT vs RTT
    plt.figure()
    for k in ks:
        xs, ys = [], []
        for rtt in rtts:
            key = (k, rtt)
            if key in ttft:
                xs.append(rtt)
                ys.append(mean(ttft[key]))
        plt.plot(xs, ys, marker="o", label=f"k={k}")
    plt.xlabel("RTT (ms)")
    plt.ylabel("TTFT (seconds)")
    plt.title(f"TTFT vs RTT (L={args.prompt_len}, bw={args.bw_mbps})")
    plt.legend()
    out1 = f"{args.out_prefix}_ttft_vs_rtt_L{args.prompt_len}_bw{args.bw_mbps}.png"
    plt.savefig(out1, dpi=150, bbox_inches="tight")
    print("Saved:", out1)

    # Plot 2: Decode tok/s vs RTT
    plt.figure()
    for k in ks:
        xs, ys = [], []
        for rtt in rtts:
            key = (k, rtt)
            if key in tps:
                xs.append(rtt)
                ys.append(mean(tps[key]))
        plt.plot(xs, ys, marker="o", label=f"k={k}")
    plt.xlabel("RTT (ms)")
    plt.ylabel("Decode speed (tokens/sec)")
    plt.title(f"Decode Speed vs RTT (L={args.prompt_len}, bw={args.bw_mbps})")
    plt.legend()
    out2 = f"{args.out_prefix}_decode_tps_vs_rtt_L{args.prompt_len}_bw{args.bw_mbps}.png"
    plt.savefig(out2, dpi=150, bbox_inches="tight")
    print("Saved:", out2)


if __name__ == "__main__":
    main()
