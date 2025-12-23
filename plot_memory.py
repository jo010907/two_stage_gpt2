# plot_memory.py
from __future__ import annotations
import argparse, csv
from collections import defaultdict
from typing import Dict, List
import matplotlib.pyplot as plt

def mean(xs: List[float]) -> float:
    return sum(xs)/len(xs) if xs else 0.0

def read_rows(path: str, mode: str):
    rows=[]
    with open(path,"r",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("mode","") != mode:
                continue
            r["k"]=int(r["k"])
            r["prompt_len"]=int(r["prompt_len"])
            r["is_warmup"]=int(r.get("is_warmup","0"))
            r["sim_rtt_ms"]=float(r.get("sim_rtt_ms","0"))
            r["sim_bw_mbps"]=float(r.get("sim_bw_mbps","-1"))
            r["s0_peak_rss_mb"]=float(r.get("s0_peak_rss_mb","0"))
            r["s1_peak_rss_mb"]=float(r.get("s1_peak_rss_mb","0"))
            rows.append(r)
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--csv", default="results_net_mem_tp.csv")
    ap.add_argument("--out", default="memory_vs_k.png")
    ap.add_argument("--mode", default="latency")  # latency or throughput
    ap.add_argument("--prompt_len", type=int, default=512)
    ap.add_argument("--rtt_ms", type=float, default=0.0)
    ap.add_argument("--bw_mbps", type=float, default=-1.0)
    ap.add_argument("--include_warmup", action="store_true")
    args=ap.parse_args()

    rows=read_rows(args.csv, mode=args.mode)
    if not args.include_warmup:
        rows=[r for r in rows if r["is_warmup"]==0]

    rows=[r for r in rows
          if r["prompt_len"]==args.prompt_len
          and r["sim_rtt_ms"]==args.rtt_ms
          and r["sim_bw_mbps"]==args.bw_mbps]

    if not rows:
        print("No rows after filtering.")
        return

    ks=sorted(set(r["k"] for r in rows))
    s0: Dict[int, List[float]] = defaultdict(list)
    s1: Dict[int, List[float]] = defaultdict(list)
    for r in rows:
        s0[r["k"]].append(r["s0_peak_rss_mb"])
        s1[r["k"]].append(r["s1_peak_rss_mb"])

    xs=ks
    y0=[mean(s0[k]) for k in ks]
    y1=[mean(s1[k]) for k in ks]

    plt.figure()
    plt.plot(xs, y0, marker="o", label="stage0 peak RSS (MB)")
    plt.plot(xs, y1, marker="o", label="stage1 peak RSS (MB)")
    plt.xlabel("k (stage0 blocks)")
    plt.ylabel("Peak RSS (MB)")
    plt.title(f"Memory vs k ({args.mode}, L={args.prompt_len}, RTT={args.rtt_ms}ms, BW={args.bw_mbps})")
    plt.legend()
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print("Saved:", args.out)

if __name__=="__main__":
    main()
