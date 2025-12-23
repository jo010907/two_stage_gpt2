# benchmark.py
from __future__ import annotations

import argparse
import csv
import os
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import psutil
import torch
import torch.multiprocessing as mp
from transformers import AutoConfig, AutoTokenizer

from rpc.mp_rpc import MPChannel, NetSim
from stages.worker_stage0 import stage0_worker
from stages.worker_stage1 import stage1_worker


# ---------- helpers ----------
def mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def get_max_positions(model_name: str) -> int:
    cfg = AutoConfig.from_pretrained(model_name)
    cand = [
        getattr(cfg, "n_positions", None),
        getattr(cfg, "max_position_embeddings", None),
    ]
    for v in cand:
        if isinstance(v, int) and v > 0:
            return int(v)
    return 1024


def parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def parse_bw_list(s: str) -> List[Optional[float]]:
    out: List[Optional[float]] = []
    items = [x.strip() for x in s.split(",") if x.strip()]
    for x in items:
        if x.lower() in ("none", "null", "off"):
            out.append(None)
        else:
            out.append(float(x))
    return out


def make_prompt_of_len(tok, target_len: int) -> torch.Tensor:
    # 너무 긴 텍스트를 만들지 않게 “근처 길이”만 생성
    base = "Hello"
    chunk = " the"
    text = base + (chunk * max(1, target_len * 2))
    ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if ids.size(1) < target_len:
        text = text + (chunk * target_len)
        ids = tok(text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    return ids[:, :target_len].contiguous()


def sample_next_token_batch(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
) -> torch.Tensor:
    """
    logits: [B, V] (CPU tensor 권장)
    return: [B, 1] long
    """
    if temperature <= 0:
        # greedy
        return torch.argmax(logits, dim=-1, keepdim=True)

    x = logits / float(temperature)
    probs = torch.softmax(x, dim=-1)

    # top-k
    if top_k is not None and top_k > 0 and top_k < probs.size(-1):
        topk_vals, topk_idx = torch.topk(probs, k=top_k, dim=-1)
        mask = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_vals)
        probs = mask
        probs = probs / probs.sum(dim=-1, keepdim=True)

    # top-p (nucleus)
    if top_p is not None and 0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        cutoff = cumsum > top_p
        cutoff[..., 0] = False  # 최소 1개는 남김
        sorted_probs[cutoff] = 0.0
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
        # sample on sorted then map back
        sampled_sorted = torch.multinomial(sorted_probs, num_samples=1)  # [B,1]
        sampled = torch.gather(sorted_idx, -1, sampled_sorted)  # [B,1]
        return sampled.long()

    sampled = torch.multinomial(probs, num_samples=1)
    return sampled.long()


# ---------- result schema ----------
@dataclass
class RunResult:
    ts: str
    mode: str  # "latency" or "throughput"
    model: str
    max_pos: int

    sim_rtt_ms: float
    sim_bw_mbps: float  # None -> -1.0

    k: int
    prompt_len: int
    batch_size: int

    max_new_tokens_req: int
    max_new_tokens_used: int

    temperature: float
    top_k: int
    top_p: float

    device0: str
    device1: str

    trial: int
    is_warmup: int

    # latency metrics
    ttft_s: float
    decode_tokens: int
    decode_tps: float
    total_time_s: float

    # throughput metrics
    throughput_total_tokens: int
    throughput_tps: float

    # memory metrics (MB)
    orch_rss_mb: float
    s0_rss_mb: float
    s0_peak_rss_mb: float
    s0_cuda_mb: float
    s0_cuda_peak_mb: float
    s1_rss_mb: float
    s1_peak_rss_mb: float
    s1_cuda_mb: float
    s1_cuda_peak_mb: float


def start_workers(
    model: str,
    k: int,
    device0: str,
    device1: str,
    rtt_ms: float,
    bw_mbps: Optional[float],
):
    net = NetSim(rtt_ms=rtt_ms, bw_mbps=bw_mbps)
    ch0 = MPChannel(net=net)
    ch1 = MPChannel(net=net)

    p0 = mp.Process(target=stage0_worker, args=(ch0.in_q, ch0.out_q, model, k, device0), daemon=True)
    p1 = mp.Process(target=stage1_worker, args=(ch1.in_q, ch1.out_q, model, k, device1), daemon=True)
    p0.start()
    p1.start()
    return ch0, ch1, p0, p1


def stop_workers(ch0: MPChannel, ch1: MPChannel, p0: mp.Process, p1: mp.Process):
    ch0.send({"op": "shutdown"})
    ch1.send({"op": "shutdown"})
    ch0.recv()
    ch1.recv()
    p0.join(timeout=2)
    p1.join(timeout=2)


def get_mem_snapshot(ch0: MPChannel, ch1: MPChannel) -> Tuple[dict, dict]:
    ch0.send({"op": "mem"})
    m0 = ch0.recv()
    ch1.send({"op": "mem"})
    m1 = ch1.recv()
    return m0, m1


def run_latency_one(
    tok,
    ch0: MPChannel,
    ch1: MPChannel,
    model: str,
    max_pos: int,
    sim_rtt_ms: float,
    sim_bw_mbps: Optional[float],
    k: int,
    device0: str,
    device1: str,
    prompt_len: int,
    max_new_tokens_req: int,
    temperature: float,
    top_k: int,
    top_p: float,
    trial: int,
    is_warmup: int,
) -> RunResult:
    request_id = str(uuid.uuid4())

    # clamp
    if prompt_len >= max_pos:
        raise RuntimeError(f"prompt_len {prompt_len} >= max_pos {max_pos}")
    max_new_used = min(max_new_tokens_req, max_pos - prompt_len)
    if max_new_used < 1:
        raise RuntimeError(f"No room for decode: L={prompt_len}, max_pos={max_pos}")

    # batch=1 latency
    input_ids = make_prompt_of_len(tok, prompt_len)  # [1,L] CPU

    proc = psutil.Process(os.getpid())
    orch_rss_mb = proc.memory_info().rss / (1024 * 1024)

    t_start = time.perf_counter()

    # PREFILL
    t0 = time.perf_counter()
    ch0.send({"op": "prefill", "request_id": request_id, "payload": {"input_ids": input_ids}})
    r0 = ch0.recv()
    hidden = r0["hidden"]

    ch1.send({"op": "prefill", "request_id": request_id, "payload": {"hidden": hidden}})
    r1 = ch1.recv()
    logits = r1["logits"]  # [1, V] (device may be cpu/gpu tensor)

    # 샘플링은 CPU로
    logits_cpu = logits.detach().to("cpu")
    next_id = sample_next_token_batch(logits_cpu, temperature, top_k, top_p)  # [1,1]
    generated = [int(next_id.item())]

    t_first = time.perf_counter()
    ttft = t_first - t0

    # DECODE
    t_decode0 = time.perf_counter()
    for _ in range(max(0, max_new_used - 1)):
        ch0.send({"op": "decode", "request_id": request_id, "payload": {"input_id": next_id}})
        r0 = ch0.recv()
        hidden = r0["hidden"]

        ch1.send({"op": "decode", "request_id": request_id, "payload": {"hidden": hidden}})
        r1 = ch1.recv()
        logits = r1["logits"]

        logits_cpu = logits.detach().to("cpu")
        next_id = sample_next_token_batch(logits_cpu, temperature, top_k, top_p)
        generated.append(int(next_id.item()))

        if tok.eos_token_id is not None and int(next_id.item()) == tok.eos_token_id:
            break

    t_decode1 = time.perf_counter()
    decode_time = t_decode1 - t_decode0
    decode_tokens = max(0, len(generated) - 1)
    decode_tps = (decode_tokens / decode_time) if decode_time > 0 else 0.0

    total_time = time.perf_counter() - t_start

    # cleanup
    ch0.send({"op": "reset", "payload": {"request_id": request_id}})
    ch1.send({"op": "reset", "payload": {"request_id": request_id}})
    ch0.recv()
    ch1.recv()

    # mem snapshot (after request)
    m0, m1 = get_mem_snapshot(ch0, ch1)

    return RunResult(
        ts=time.strftime("%Y-%m-%d %H:%M:%S"),
        mode="latency",
        model=model,
        max_pos=max_pos,
        sim_rtt_ms=float(sim_rtt_ms),
        sim_bw_mbps=(-1.0 if sim_bw_mbps is None else float(sim_bw_mbps)),
        k=k,
        prompt_len=prompt_len,
        batch_size=1,
        max_new_tokens_req=max_new_tokens_req,
        max_new_tokens_used=max_new_used,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        device0=device0,
        device1=device1,
        trial=trial,
        is_warmup=is_warmup,
        ttft_s=ttft,
        decode_tokens=decode_tokens,
        decode_tps=decode_tps,
        total_time_s=total_time,
        throughput_total_tokens=0,
        throughput_tps=0.0,
        orch_rss_mb=orch_rss_mb,
        s0_rss_mb=float(m0.get("rss_mb", 0.0)),
        s0_peak_rss_mb=float(m0.get("peak_rss_mb", 0.0)),
        s0_cuda_mb=float(m0.get("cuda_mb", 0.0)),
        s0_cuda_peak_mb=float(m0.get("cuda_peak_mb", 0.0)),
        s1_rss_mb=float(m1.get("rss_mb", 0.0)),
        s1_peak_rss_mb=float(m1.get("peak_rss_mb", 0.0)),
        s1_cuda_mb=float(m1.get("cuda_mb", 0.0)),
        s1_cuda_peak_mb=float(m1.get("cuda_peak_mb", 0.0)),
    )


def run_throughput_one(
    tok,
    ch0: MPChannel,
    ch1: MPChannel,
    model: str,
    max_pos: int,
    sim_rtt_ms: float,
    sim_bw_mbps: Optional[float],
    k: int,
    device0: str,
    device1: str,
    prompt_len: int,
    batch_size: int,
    max_new_tokens_req: int,
    temperature: float,
    top_k: int,
    top_p: float,
    trial: int,
    is_warmup: int,
) -> RunResult:
    request_id = str(uuid.uuid4())

    if prompt_len >= max_pos:
        raise RuntimeError(f"prompt_len {prompt_len} >= max_pos {max_pos}")
    max_new_used = min(max_new_tokens_req, max_pos - prompt_len)
    if max_new_used < 1:
        raise RuntimeError(f"No room for decode: L={prompt_len}, max_pos={max_pos}")

    # batch input
    base_ids = make_prompt_of_len(tok, prompt_len)  # [1,L]
    input_ids = base_ids.expand(batch_size, -1).contiguous()  # [B,L]

    proc = psutil.Process(os.getpid())
    orch_rss_mb = proc.memory_info().rss / (1024 * 1024)

    t_start = time.perf_counter()

    # PREFILL
    t0 = time.perf_counter()
    ch0.send({"op": "prefill", "request_id": request_id, "payload": {"input_ids": input_ids}})
    r0 = ch0.recv()
    hidden = r0["hidden"]

    ch1.send({"op": "prefill", "request_id": request_id, "payload": {"hidden": hidden}})
    r1 = ch1.recv()
    logits = r1["logits"]  # [B,V]

    t_first = time.perf_counter()
    ttft = t_first - t0

    # 첫 토큰 (배치 샘플)
    logits_cpu = logits.detach().to("cpu")
    next_ids = sample_next_token_batch(logits_cpu, temperature, top_k, top_p)  # [B,1]

    # DECODE: B개 토큰을 step마다 생성 → total generated = B*(steps)
    t_decode0 = time.perf_counter()
    steps = max(0, max_new_used - 1)
    for _ in range(steps):
        ch0.send({"op": "decode", "request_id": request_id, "payload": {"input_id": next_ids}})
        r0 = ch0.recv()
        hidden = r0["hidden"]

        ch1.send({"op": "decode", "request_id": request_id, "payload": {"hidden": hidden}})
        r1 = ch1.recv()
        logits = r1["logits"]

        logits_cpu = logits.detach().to("cpu")
        next_ids = sample_next_token_batch(logits_cpu, temperature, top_k, top_p)

    t_decode1 = time.perf_counter()
    total_time = time.perf_counter() - t_start

    decode_time = t_decode1 - t_decode0
    decode_tokens_total = batch_size * steps
    decode_tps = (decode_tokens_total / decode_time) if decode_time > 0 else 0.0

    # throughput: (prefill 제외/포함 논쟁이 있는데) 보통 end-to-end로 total 기준도 함께 제시
    total_generated_tokens = batch_size * max_new_used
    throughput_tps = (total_generated_tokens / total_time) if total_time > 0 else 0.0

    # cleanup
    ch0.send({"op": "reset", "payload": {"request_id": request_id}})
    ch1.send({"op": "reset", "payload": {"request_id": request_id}})
    ch0.recv()
    ch1.recv()

    # mem snapshot
    m0, m1 = get_mem_snapshot(ch0, ch1)

    return RunResult(
        ts=time.strftime("%Y-%m-%d %H:%M:%S"),
        mode="throughput",
        model=model,
        max_pos=max_pos,
        sim_rtt_ms=float(sim_rtt_ms),
        sim_bw_mbps=(-1.0 if sim_bw_mbps is None else float(sim_bw_mbps)),
        k=k,
        prompt_len=prompt_len,
        batch_size=batch_size,
        max_new_tokens_req=max_new_tokens_req,
        max_new_tokens_used=max_new_used,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        device0=device0,
        device1=device1,
        trial=trial,
        is_warmup=is_warmup,
        ttft_s=ttft,
        decode_tokens=decode_tokens_total,
        decode_tps=decode_tps,
        total_time_s=total_time,
        throughput_total_tokens=total_generated_tokens,
        throughput_tps=throughput_tps,
        orch_rss_mb=orch_rss_mb,
        s0_rss_mb=float(m0.get("rss_mb", 0.0)),
        s0_peak_rss_mb=float(m0.get("peak_rss_mb", 0.0)),
        s0_cuda_mb=float(m0.get("cuda_mb", 0.0)),
        s0_cuda_peak_mb=float(m0.get("cuda_peak_mb", 0.0)),
        s1_rss_mb=float(m1.get("rss_mb", 0.0)),
        s1_peak_rss_mb=float(m1.get("peak_rss_mb", 0.0)),
        s1_cuda_mb=float(m1.get("cuda_mb", 0.0)),
        s1_cuda_peak_mb=float(m1.get("cuda_peak_mb", 0.0)),
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--device0", default="cpu")
    ap.add_argument("--device1", default="cpu")

    ap.add_argument("--k_list", default="4,6,8")

    # latency sweep prompt lens
    ap.add_argument("--prompt_lens", default="32,128,512")
    ap.add_argument("--trials", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--drop_warmup", action="store_true")

    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.9)

    # network sweeps
    ap.add_argument("--rtt_ms_list", default="0,5,20,50,100")
    ap.add_argument("--bw_mbps_list", default="None")  # ex "1000,100,20,None"

    # throughput mode (batch)
    ap.add_argument("--run_throughput", action="store_true")
    ap.add_argument("--tp_prompt_len", type=int, default=128)
    ap.add_argument("--tp_batch_size", type=int, default=8)
    ap.add_argument("--tp_max_new_tokens", type=int, default=32)

    ap.add_argument("--out_csv", default="results_net_mem_tp.csv")

    args = ap.parse_args()

    mp.set_start_method("spawn", force=True)

    k_list = parse_int_list(args.k_list)
    prompt_lens = parse_int_list(args.prompt_lens)
    rtt_list = parse_float_list(args.rtt_ms_list)
    bw_list = parse_bw_list(args.bw_mbps_list)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    max_pos = get_max_positions(args.model)
    print("Model max positions:", max_pos)
    print("RTT sweep:", rtt_list)
    print("BW sweep:", bw_list)
    print("Throughput enabled:", args.run_throughput)

    out_path = Path(args.out_csv)
    write_header = not out_path.exists()

    # CSV header from dataclass
    dummy = RunResult(
        ts="",
        mode="",
        model="",
        max_pos=0,
        sim_rtt_ms=0.0,
        sim_bw_mbps=-1.0,
        k=0,
        prompt_len=0,
        batch_size=0,
        max_new_tokens_req=0,
        max_new_tokens_used=0,
        temperature=0.0,
        top_k=0,
        top_p=0.0,
        device0="",
        device1="",
        trial=0,
        is_warmup=0,
        ttft_s=0.0,
        decode_tokens=0,
        decode_tps=0.0,
        total_time_s=0.0,
        throughput_total_tokens=0,
        throughput_tps=0.0,
        orch_rss_mb=0.0,
        s0_rss_mb=0.0,
        s0_peak_rss_mb=0.0,
        s0_cuda_mb=0.0,
        s0_cuda_peak_mb=0.0,
        s1_rss_mb=0.0,
        s1_peak_rss_mb=0.0,
        s1_cuda_mb=0.0,
        s1_cuda_peak_mb=0.0,
    )
    fieldnames = list(asdict(dummy).keys())

    with out_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for k in k_list:
            for bw in bw_list:
                for rtt in rtt_list:
                    print(f"\n=== Start workers k={k} rtt={rtt}ms bw={bw} ===")
                    ch0, ch1, p0, p1 = start_workers(
                        args.model, k, args.device0, args.device1, rtt_ms=rtt, bw_mbps=bw
                    )
                    try:
                        # ----- latency experiments -----
                        for L in prompt_lens:
                            if L >= max_pos:
                                print(f"[skip] L={L} >= max_pos={max_pos}")
                                continue

                            for t in range(1, args.trials + 1):
                                is_warmup = 1 if t <= args.warmup else 0
                                res = run_latency_one(
                                    tok, ch0, ch1,
                                    model=args.model,
                                    max_pos=max_pos,
                                    sim_rtt_ms=rtt,
                                    sim_bw_mbps=bw,
                                    k=k,
                                    device0=args.device0,
                                    device1=args.device1,
                                    prompt_len=L,
                                    max_new_tokens_req=args.max_new_tokens,
                                    temperature=args.temperature,
                                    top_k=args.top_k,
                                    top_p=args.top_p,
                                    trial=t,
                                    is_warmup=is_warmup,
                                )

                                if not (args.drop_warmup and is_warmup == 1):
                                    writer.writerow(asdict(res))
                                    f.flush()

                                print(
                                    f"[latency] k={k} rtt={rtt} bw={bw} L={L} "
                                    f"trial={t}{' warmup' if is_warmup else ''} "
                                    f"TTFT={res.ttft_s:.3f}s decode={res.decode_tps:.2f} tok/s "
                                    f"mem(s0_peak={res.s0_peak_rss_mb:.1f}MB s1_peak={res.s1_peak_rss_mb:.1f}MB)"
                                )

                        # ----- throughput experiment (optional) -----
                        if args.run_throughput:
                            for t in range(1, args.trials + 1):
                                is_warmup = 1 if t <= args.warmup else 0
                                res = run_throughput_one(
                                    tok, ch0, ch1,
                                    model=args.model,
                                    max_pos=max_pos,
                                    sim_rtt_ms=rtt,
                                    sim_bw_mbps=bw,
                                    k=k,
                                    device0=args.device0,
                                    device1=args.device1,
                                    prompt_len=args.tp_prompt_len,
                                    batch_size=args.tp_batch_size,
                                    max_new_tokens_req=args.tp_max_new_tokens,
                                    temperature=args.temperature,
                                    top_k=args.top_k,
                                    top_p=args.top_p,
                                    trial=t,
                                    is_warmup=is_warmup,
                                )

                                if not (args.drop_warmup and is_warmup == 1):
                                    writer.writerow(asdict(res))
                                    f.flush()

                                print(
                                    f"[throughput] k={k} rtt={rtt} bw={bw} "
                                    f"L={args.tp_prompt_len} B={args.tp_batch_size} "
                                    f"trial={t}{' warmup' if is_warmup else ''} "
                                    f"TP={res.throughput_tps:.2f} tok/s (total={res.throughput_total_tokens}) "
                                    f"decode_step_tps={res.decode_tps:.2f} tok/s"
                                )

                    finally:
                        stop_workers(ch0, ch1, p0, p1)
                        print(f"=== Stop workers k={k} rtt={rtt}ms bw={bw} ===")

    print(f"\nSaved: {out_path.resolve()}")


if __name__ == "__main__":
    main()
