# stages/worker_stage0.py
from __future__ import annotations

import os
import psutil
import torch
from transformers import GPT2LMHeadModel

from cache.kv_cache import KVCacheManager
from stages.gpt2_stages import GPT2Stage0
from rpc.messages import Msg


def stage0_worker(in_q, out_q, model_name: str, k: int, device: str):
    torch.set_grad_enabled(False)
    dev = torch.device(device)

    proc = psutil.Process(os.getpid())
    peak_rss = 0

    def update_peak():
        nonlocal peak_rss
        rss = proc.memory_info().rss
        if rss > peak_rss:
            peak_rss = rss

    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.config.use_cache = True
    model.transformer.config.use_cache = True
    model.eval().to(dev)

    stage = GPT2Stage0(model, k).eval().to(dev)
    cache = KVCacheManager()

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    while True:
        msg: Msg = in_q.get()
        op = msg["op"]

        if op == "shutdown":
            update_peak()
            out_q.put({"op": "shutdown", "ok": True})
            return

        if op == "mem":
            update_peak()
            rss_mb = proc.memory_info().rss / (1024 * 1024)
            peak_rss_mb = peak_rss / (1024 * 1024)
            cuda_mb = 0.0
            cuda_peak_mb = 0.0
            if dev.type == "cuda":
                cuda_mb = torch.cuda.memory_allocated(dev) / (1024 * 1024)
                cuda_peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 * 1024)
            out_q.put({
                "op": "mem",
                "ok": True,
                "rss_mb": rss_mb,
                "peak_rss_mb": peak_rss_mb,
                "cuda_mb": cuda_mb,
                "cuda_peak_mb": cuda_peak_mb,
            })
            continue

        if op == "reset":
            rid = msg["payload"]["request_id"]
            cache.clear(rid)
            update_peak()
            out_q.put({"op": "reset", "ok": True, "request_id": rid})
            continue

        rid = msg["request_id"]

        if op == "prefill":
            input_ids = msg["payload"]["input_ids"].to(dev)
            hidden, past = stage.forward_prefill(input_ids)
            cache.set(rid, past)
            update_peak()
            out_q.put({"op": "prefill", "ok": True, "request_id": rid, "hidden": hidden})
            continue

        if op == "decode":
            input_id = msg["payload"]["input_id"].to(dev)  # [B,1]
            past = cache.get(rid)
            if past is None:
                raise RuntimeError(f"Stage0 cache missing for request_id={rid}. Did you prefill?")
            hidden, new_past = stage.forward_decode(input_id, past)
            cache.set(rid, new_past)
            update_peak()
            out_q.put({"op": "decode", "ok": True, "request_id": rid, "hidden": hidden})
            continue

        raise ValueError(f"Unknown op: {op}")
