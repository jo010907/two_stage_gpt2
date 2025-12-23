# plot_throughput.py
from __future__ import annotations
import argparse, csv
from collections import defaultdict
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt

def mean(xs: List[float]) -> float:
    return sum(xs)/len(xs) if xs else 0.0

def read_rows(path: str):
    rows=[]
    with open(path,"r",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("mode","") != "throughput":
                continue
            r["k"]=int(r["k"])
            r["prompt_len"]=int(r["prompt_len"])
            r["batch_size"]=int(r["batch_size"])
            r["is_warmup"]=int(r.get("is_warmup","0"))
            r["sim_rtt_ms"]=float(r.get("sim_rtt_ms","0"))
            r["sim_bw_mbps"]=float(r.get("sim_bw_mbps","-1"))
            r["throughput_tps"]=float(r.get("throughput_tps","0"))
            rows.append(r)
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--csv", default="results_net_mem_tp.csv")
    ap.add_argument("--out", default="throughput_vs_k.png")
    ap.add_argument("--prompt_len", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--rtt_ms", type=float, default=0.0)
    ap.add_argument("--bw_mbps", type=float, default=-1.0)  # -1.0=unlimited(None)
    ap.add_argument("--include_warmup", action="store_true")
    args=ap.parse_args()

    rows=read_rows(args.csv)
    if not args.include_warmup:
        rows=[r for r in rows if r["is_warmup"]==0]

    rows=[r for r in rows
          if r["prompt_len"]==args.prompt_len
          and r["batch_size"]==args.batch_size
          and r["sim_rtt_ms"]==args.rtt_ms
          and r["sim_bw_mbps"]==args.bw_mbps]

    if not rows:
        print("No throughput rows after filtering.")
        return

    ks=sorted(set(r["k"] for r in rows))
    byk: Dict[int, List[float]] = defaultdict(list)
    for r in rows:
        byk[r["k"]].append(r["throughput_tps"])

    xs=[k for k in ks]
    ys=[mean(byk[k]) for k in ks]

    plt.figure()
    plt.plot(xs, ys, marker="o")
    plt.xlabel("k (stage0 blocks)")
    plt.ylabel("Throughput (tokens/sec) [end-to-end]")
    plt.title(f"Throughput vs k (L={args.prompt_len}, B={args.batch_size}, RTT={args.rtt_ms}ms, BW={args.bw_mbps})")
    plt.savefig(args.out, dpi=150, bbox_inches="tight")
    print("Saved:", args.out)

if __name__=="__main__":
    main()
