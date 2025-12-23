# main.py
from __future__ import annotations
import argparse, time, uuid
import torch
import torch.multiprocessing as mp
from transformers import AutoTokenizer

from rpc.mp_rpc import MPChannel
from stages.worker_stage0 import stage0_worker
from stages.worker_stage1 import stage1_worker
from sampling.sampler import sample_next_token

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--k", type=int, default=6)
    ap.add_argument("--device0", default="cpu")
    ap.add_argument("--device1", default="cpu")
    ap.add_argument("--prompt", default="Hello, I am")
    ap.add_argument("--max_new_tokens", type=int, default=30)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=40)
    ap.add_argument("--top_p", type=float, default=0.9)
    args = ap.parse_args()

    mp.set_start_method("spawn", force=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    ch0 = MPChannel()
    ch1 = MPChannel()

    p0 = mp.Process(target=stage0_worker, args=(ch0.in_q, ch0.out_q, args.model, args.k, args.device0), daemon=True)
    p1 = mp.Process(target=stage1_worker, args=(ch1.in_q, ch1.out_q, args.model, args.k, args.device1), daemon=True)
    p0.start(); p1.start()

    request_id = str(uuid.uuid4())
    input_ids = tok(args.prompt, return_tensors="pt")["input_ids"]  # [1,L]

    # PREFILL
    t0 = time.perf_counter()
    ch0.send({"op": "prefill", "request_id": request_id, "payload": {"input_ids": input_ids}})
    r0 = ch0.recv()
    hidden = r0["hidden"]  # [1,L,H]

    ch1.send({"op": "prefill", "request_id": request_id, "payload": {"hidden": hidden}})
    r1 = ch1.recv()
    logits = r1["logits"]  # [1,V]

    first_token_t = time.perf_counter()
    ttft = first_token_t - t0

    next_id = sample_next_token(logits, args.temperature, args.top_k, args.top_p)  # [1,1]
    generated = [next_id.item()]

    # DECODE
    t_decode0 = time.perf_counter()
    for _ in range(args.max_new_tokens - 1):
        ch0.send({"op": "decode", "request_id": request_id, "payload": {"input_id": next_id}})
        r0 = ch0.recv()
        hidden = r0["hidden"]  # [1,1,H]

        ch1.send({"op": "decode", "request_id": request_id, "payload": {"hidden": hidden}})
        r1 = ch1.recv()
        logits = r1["logits"]  # [1,V]

        next_id = sample_next_token(logits, args.temperature, args.top_k, args.top_p)
        generated.append(next_id.item())

        if next_id.item() == tok.eos_token_id:
            break

    t_decode1 = time.perf_counter()
    decode_time = t_decode1 - t_decode0
    decode_tps = (len(generated) - 1) / decode_time if decode_time > 0 else 0.0

    text = tok.decode(generated, skip_special_tokens=True)

    print("=== RESULT ===")
    print("TTFT(s):", round(ttft, 4))
    print("Decode tokens:", len(generated) - 1)
    print("Decode tok/s:", round(decode_tps, 2))
    print("---")
    print(args.prompt + text)

    # cleanup
    ch0.send({"op": "reset", "payload": {"request_id": request_id}})
    ch1.send({"op": "reset", "payload": {"request_id": request_id}})
    ch0.recv(); ch1.recv()

    ch0.send({"op": "shutdown"})
    ch1.send({"op": "shutdown"})
    ch0.recv(); ch1.recv()

    p0.join(timeout=2); p1.join(timeout=2)

if __name__ == "__main__":
    main()
