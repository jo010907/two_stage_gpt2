# baseline_benchmark.py
from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime

import torch
from transformers import GPT2LMHeadModel, AutoTokenizer

try:
    import psutil
except Exception:
    psutil = None


def now_ts() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def rss_mb() -> float:
    if psutil is None:
        return float("nan")
    p = psutil.Process(os.getpid())
    return p.memory_info().rss / (1024 * 1024)


@torch.no_grad()
def run_latency_trial(
    model: GPT2LMHeadModel,
    tokenizer,
    prompt_len: int,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    device: torch.device,
    max_pos: int,
) -> dict:
    """
    latency mode:
      - TTFT: prefill + first token sampling까지 걸린 시간
      - Decode TPS: 첫 토큰 이후 (max_new_tokens-1)개를 생성하는 속도
    """
    # prompt를 길이 prompt_len으로 맞추기: "hello " 반복으로 토큰을 채움
    # (완전 동일한 텍스트가 아니어도, 길이 스윕 목적이라 괜찮음)
    text = ("hello " * (prompt_len + 10)).strip()
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=min(prompt_len, max_pos))
    input_ids = enc["input_ids"].to(device)
    # 혹시 토큰 수가 덜 나오면 pad 대신 추가 생성
    if input_ids.shape[1] < min(prompt_len, max_pos):
        # 부족하면 그냥 반복 텍스트를 더 붙여 재인코딩
        text2 = ("hello " * (prompt_len * 3)).strip()
        enc = tokenizer(text2, return_tensors="pt", truncation=True, max_length=min(prompt_len, max_pos))
        input_ids = enc["input_ids"].to(device)

    B, L = input_ids.shape
    assert B == 1, "baseline은 B=1 latency 기준"

    # ===== TTFT: prefill + 첫 토큰 샘플링 =====
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, use_cache=True)
    logits_last = out.logits[:, -1, :]  # [1, vocab]
    past = out.past_key_values

    # sampling (temperature + top_k)
    if temperature <= 0:
        next_id = torch.argmax(logits_last, dim=-1, keepdim=True)
    else:
        logits = logits_last / temperature
        if top_k > 0:
            v, _ = torch.topk(logits, top_k)
            kth = v[:, -1].unsqueeze(-1)
            logits = torch.where(logits < kth, torch.tensor(-1e10, device=device), logits)
        probs = torch.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)

    t1 = time.perf_counter()
    ttft_s = t1 - t0

    # ===== decode remaining =====
    # 첫 토큰은 TTFT에서 이미 뽑았으니, 남은 개수 = max_new_tokens-1
    remain = max_new_tokens - 1
    if remain <= 0:
        decode_s = 0.0
        decode_tps = float("inf")
        return {
            "ttft_s": ttft_s,
            "decode_s": decode_s,
            "decode_tps": decode_tps,
        }

    td0 = time.perf_counter()
    cur = next_id  # [1,1]
    for _ in range(remain):
        out = model(input_ids=cur, past_key_values=past, use_cache=True)
        logits = out.logits[:, -1, :]
        past = out.past_key_values

        if temperature <= 0:
            cur = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k > 0:
                v, _ = torch.topk(logits, top_k)
                kth = v[:, -1].unsqueeze(-1)
                logits = torch.where(logits < kth, torch.tensor(-1e10, device=device), logits)
            probs = torch.softmax(logits, dim=-1)
            cur = torch.multinomial(probs, num_samples=1)

    td1 = time.perf_counter()
    decode_s = td1 - td0
    decode_tps = remain / max(decode_s, 1e-9)

    return {
        "ttft_s": ttft_s,
        "decode_s": decode_s,
        "decode_tps": decode_tps,
    }


@torch.no_grad()
def run_throughput_trial(
    model: GPT2LMHeadModel,
    tokenizer,
    prompt_len: int,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device,
    max_pos: int,
) -> dict:
    """
    throughput mode:
      - 배치(B)로 prompt_len prefill + max_new_tokens decode를 돌려서
        end-to-end tokens/sec를 측정
    """
    text = ("hello " * (prompt_len + 10)).strip()
    enc = tokenizer(
        [text] * batch_size,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=min(prompt_len, max_pos),
    )
    input_ids = enc["input_ids"].to(device)

    # E2E: prefill + decode max_new_tokens
    t0 = time.perf_counter()
    out = model(input_ids=input_ids, use_cache=True)
    past = out.past_key_values
    cur = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)  # greedy

    for _ in range(max_new_tokens):
        out = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        cur = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)

    t1 = time.perf_counter()
    e2e_s = t1 - t0

    # "생성 토큰 수" 기준 throughput (배치 전체)
    total_gen_tokens = batch_size * max_new_tokens
    throughput_tps = total_gen_tokens / max(e2e_s, 1e-9)
    return {"e2e_s": e2e_s, "throughput_tps": throughput_tps}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default="gpt2")
    ap.add_argument("--device", type=str, default="cpu")  # cpu / cuda
    ap.add_argument("--max_pos", type=int, default=1024)
    ap.add_argument("--prompt_lens", type=int, nargs="+", default=[32, 128, 512])
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=50)
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--out", type=str, default="baseline_results.csv")

    # throughput 옵션
    ap.add_argument("--throughput_prompt_len", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=8)

    args = ap.parse_args()

    dev = torch.device(args.device)
    torch.set_grad_enabled(False)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = GPT2LMHeadModel.from_pretrained(args.model)
    model.config.use_cache = True
    model.eval().to(dev)

    # CSV header (비교/플롯 스크립트가 이 칼럼들을 자동 탐색함)
    fieldnames = [
        "ts",
        "impl",          # "baseline"
        "mode",          # "latency" or "throughput"
        "model",
        "k",             # baseline은 -1 고정
        "prompt_len",
        "batch_size",
        "max_new_tokens",
        "temperature",
        "top_k",
        "ttft_s",
        "decode_tps",
        "throughput_tps",
        "rss_mb",
        "peak_rss_mb",
    ]

    # peak RSS 추적(대충): trial 시작 전/후 최대를 갱신
    peak = rss_mb()

    write_header = not os.path.exists(args.out)
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            w.writeheader()

        # ===== warmup (latency) =====
        for _ in range(args.warmup):
            _ = run_latency_trial(
                model, tokenizer, prompt_len=min(32, args.max_pos),
                max_new_tokens=8, temperature=args.temperature, top_k=args.top_k,
                device=dev, max_pos=args.max_pos
            )

        # ===== latency sweep =====
        for L in args.prompt_lens:
            for t in range(args.trials):
                before = rss_mb()
                peak = max(peak, before)

                met = run_latency_trial(
                    model, tokenizer,
                    prompt_len=L,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    device=dev,
                    max_pos=args.max_pos,
                )

                after = rss_mb()
                peak = max(peak, after)

                row = {
                    "ts": now_ts(),
                    "impl": "baseline",
                    "mode": "latency",
                    "model": args.model,
                    "k": -1,
                    "prompt_len": L,
                    "batch_size": 1,
                    "max_new_tokens": args.max_new_tokens,
                    "temperature": args.temperature,
                    "top_k": args.top_k,
                    "ttft_s": met["ttft_s"],
                    "decode_tps": met["decode_tps"],
                    "throughput_tps": "",
                    "rss_mb": after,
                    "peak_rss_mb": peak,
                }
                w.writerow(row)
                f.flush()

        # ===== throughput =====
        # warmup
        for _ in range(args.warmup):
            _ = run_throughput_trial(
                model, tokenizer,
                prompt_len=min(args.throughput_prompt_len, args.max_pos),
                batch_size=max(1, args.batch_size),
                max_new_tokens=min(8, args.max_new_tokens),
                device=dev,
                max_pos=args.max_pos,
            )

        for t in range(args.trials):
            before = rss_mb()
            peak = max(peak, before)

            met = run_throughput_trial(
                model, tokenizer,
                prompt_len=args.throughput_prompt_len,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                device=dev,
                max_pos=args.max_pos,
            )

            after = rss_mb()
            peak = max(peak, after)

            row = {
                "ts": now_ts(),
                "impl": "baseline",
                "mode": "throughput",
                "model": args.model,
                "k": -1,
                "prompt_len": args.throughput_prompt_len,
                "batch_size": args.batch_size,
                "max_new_tokens": args.max_new_tokens,
                "temperature": "",
                "top_k": "",
                "ttft_s": "",
                "decode_tps": "",
                "throughput_tps": met["throughput_tps"],
                "rss_mb": after,
                "peak_rss_mb": peak,
            }
            w.writerow(row)
            f.flush()

    print(f"[OK] wrote baseline csv -> {args.out}")


if __name__ == "__main__":
    main()
