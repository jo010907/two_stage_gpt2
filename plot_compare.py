# plot_compare.py
from __future__ import annotations
import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt


def _to_num(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_two_stage(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    # 숫자 컬럼 정리
    df = _to_num(df, ["prompt_len", "k", "ttft_s", "decode_tps", "is_warmup", "trial"])

    # warmup 제외 (컬럼 있으면)
    if "is_warmup" in df.columns:
        df = df[df["is_warmup"].fillna(0).astype(int) == 0]

    # 필수 컬럼만 남기기
    need = ["prompt_len", "k", "ttft_s", "decode_tps"]
    for c in need:
        if c not in df.columns:
            raise ValueError(f"[two-stage] CSV에 '{c}' 컬럼이 없습니다. 현재 컬럼: {list(df.columns)}")

    # 그룹 평균(트라이얼 평균)
    agg = (
        df.groupby(["prompt_len", "k"], as_index=False)
          .agg(ttft_s=("ttft_s", "mean"),
               decode_tps=("decode_tps", "mean"))
          .sort_values(["prompt_len", "k"])
    )
    return agg


def load_baseline(path: str, mode: str = "latency") -> pd.DataFrame:
    df = pd.read_csv(path)

    df = _to_num(df, ["prompt_len", "k", "ttft_s", "decode_tps"])

    # baseline CSV는 mode가 있으니 기본 latency만 씀
    if "mode" in df.columns:
        df = df[df["mode"] == mode]

    need = ["prompt_len", "ttft_s", "decode_tps"]
    for c in need:
        if c not in df.columns:
            raise ValueError(f"[baseline] CSV에 '{c}' 컬럼이 없습니다. 현재 컬럼: {list(df.columns)}")

    agg = (
        df.groupby(["prompt_len"], as_index=False)
          .agg(ttft_s=("ttft_s", "mean"),
               decode_tps=("decode_tps", "mean"))
          .sort_values(["prompt_len"])
    )
    return agg


def plot_decode(two: pd.DataFrame, base: pd.DataFrame, out_png: str, title: str):
    plt.figure()
    for k in sorted(two["k"].unique()):
        sub = two[two["k"] == k].sort_values("prompt_len")
        plt.plot(sub["prompt_len"], sub["decode_tps"], marker="o", label=f"k={k}")

    # baseline: prompt_len별 점(=single 곡선)
    plt.plot(base["prompt_len"], base["decode_tps"], marker="x", linestyle="--", label="baseline (single)")

    plt.title(title)
    plt.xlabel("Prompt length (tokens)")
    plt.ylabel("Decode speed (tokens/sec)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def plot_ttft(two: pd.DataFrame, base: pd.DataFrame, out_png: str, title: str):
    plt.figure()
    for k in sorted(two["k"].unique()):
        sub = two[two["k"] == k].sort_values("prompt_len")
        plt.plot(sub["prompt_len"], sub["ttft_s"], marker="o", label=f"k={k}")

    plt.plot(base["prompt_len"], base["ttft_s"], marker="x", linestyle="--", label="baseline (single)")

    plt.title(title)
    plt.xlabel("Prompt length (tokens)")
    plt.ylabel("TTFT (seconds)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--two_stage_csv", required=True, help="e.g., results_v2.csv")
    ap.add_argument("--baseline_csv", required=True, help="e.g., baseline_results.csv")
    ap.add_argument("--out_prefix", default="gpt2_compare", help="output filename prefix")
    ap.add_argument("--baseline_mode", default="latency", choices=["latency", "throughput"])
    args = ap.parse_args()

    two = load_two_stage(args.two_stage_csv)
    base = load_baseline(args.baseline_csv, mode=args.baseline_mode)

    # 안전장치: 둘 다 데이터가 있어야 함
    if len(two) == 0:
        raise RuntimeError("two-stage 데이터가 0개입니다(필터링 후 비었을 가능성). results_v2.csv를 확인하세요.")
    if len(base) == 0:
        raise RuntimeError("baseline 데이터가 0개입니다(모드 필터링/파일 확인). baseline_results.csv를 확인하세요.")

    out1 = f"{args.out_prefix}_decode_vs_len.png"
    out2 = f"{args.out_prefix}_ttft_vs_len.png"

    plot_decode(two, base, out1, "Decode Speed vs Prompt Length (2-stage + baseline)")
    plot_ttft(two, base, out2, "TTFT vs Prompt Length (2-stage + baseline)")

    print(f"[OK] Saved: {out1}")
    print(f"[OK] Saved: {out2}")


if __name__ == "__main__":
    main()
