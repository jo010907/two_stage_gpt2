# sampling/sampler.py
from __future__ import annotations
import torch

def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """
    logits: [B,V]
    return: token_id [B,1]
    """
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k and top_k > 0:
        v, _ = torch.topk(logits, k=top_k, dim=-1)
        kth = v[:, -1].unsqueeze(-1)
        logits = torch.where(logits < kth, torch.full_like(logits, -1e10), logits)

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        cumsum = torch.cumsum(probs, dim=-1)

        mask = cumsum > top_p
        mask[:, 0] = False
        sorted_logits = torch.where(mask, torch.full_like(sorted_logits, -1e10), sorted_logits)

        logits = torch.zeros_like(logits).scatter(-1, sorted_idx, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    token = torch.multinomial(probs, num_samples=1)
    return token
