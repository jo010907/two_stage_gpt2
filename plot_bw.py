# plot_bw.py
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
            if r.get("mode","") != "latency":
                continue
            r["k"]=int(r["k"])
            r["prompt_len"]=int(r["prompt_len"])
            r["is_warmup"]=int(r.get("is_warmup","0"))
            r["sim_rtt_ms"]=float(r.get("sim_rtt_ms","0"))
            r["sim_bw_mbps"]=float(r.get("sim_bw_mbps","-1"))
            r["ttft_s"]=float(r["ttft_s"])
            r["decode_tps"]=float(r["decode_tps"])
            rows.append(r)
    return rows

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--csv", default="results_net_mem_tp.csv")
    ap.add_argument("--out_prefix", default="bw")
    ap.add_argument("--prompt_len", type=int, default=512)
    ap.add_argument("--rtt_ms", type=float, default=0.0)
    ap.add_argument("--include_warmup", action="store_true")
    args=ap.parse_args()

    rows=read_rows(args.csv)
    if not args.include_warmup:
        rows=[r for r in rows if r["is_warmup"]==0]
    rows=[r for r in rows if r["prompt_len"]==args.prompt_len and r["sim_rtt_ms"]==args.rtt_ms]

    # bw=None은 -1.0이라 그래프에 섞이면 보기 안 좋아서 제외
    rows=[r for r in rows if r["sim_bw_mbps"]>0]

    if not rows:
        print("No rows after filtering (mode=latency, prompt_len, rtt_ms, bw>0).")
        return

    ks=sorted(set(r["k"] for r in rows))
    bws=sorted(set(r["sim_bw_mbps"] for r in rows))

    ttft: Dict[Tuple[int,float], List[float]] = defaultdict(list)
    tps:  Dict[Tuple[int,float], List[float]] = defaultdict(list)

    for r in rows:
        key=(r["k"], r["sim_bw_mbps"])
        ttft[key].append(r["ttft_s"])
        tps[key].append(r["decode_tps"])

    # TTFT vs BW
    plt.figure()
    for k in ks:
        xs, ys = [], []
        for bw in bws:
            if (k,bw) in ttft:
                xs.append(bw); ys.append(mean(ttft[(k,bw)]))
        plt.plot(xs, ys, marker="o", label=f"k={k}")
    plt.xlabel("Bandwidth (Mbps)")
    plt.ylabel("TTFT (seconds)")
    plt.title(f"TTFT vs Bandwidth (L={args.prompt_len}, RTT={args.rtt_ms}ms)")
    plt.legend()
    out1=f"{args.out_prefix}_ttft_vs_bw_L{args.prompt_len}_rtt{args.rtt_ms}.png"
    plt.savefig(out1, dpi=150, bbox_inches="tight")
    print("Saved:", out1)

    # Decode speed vs BW
    plt.figure()
    for k in ks:
        xs, ys = [], []
        for bw in bws:
            if (k,bw) in tps:
                xs.append(bw); ys.append(mean(tps[(k,bw)]))
        plt.plot(xs, ys, marker="o", label=f"k={k}")
    plt.xlabel("Bandwidth (Mbps)")
    plt.ylabel("Decode speed (tokens/sec)")
    plt.title(f"Decode Speed vs Bandwidth (L={args.prompt_len}, RTT={args.rtt_ms}ms)")
    plt.legend()
    out2=f"{args.out_prefix}_decode_tps_vs_bw_L{args.prompt_len}_rtt{args.rtt_ms}.png"
    plt.savefig(out2, dpi=150, bbox_inches="tight")
    print("Saved:", out2)

if __name__=="__main__":
    main()
