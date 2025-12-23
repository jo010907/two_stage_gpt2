# stages/gpt2_stages.py
from __future__ import annotations
from typing import List, Tuple
import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel

Past = List[Tuple[torch.Tensor, torch.Tensor]]  # [(k,v) per layer]


def _to_additive_attn_mask(attn_mask_1d: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """
    attn_mask_1d: [B, S] with 1 for keep, 0 for pad
    return: [B, 1, 1, S] additive mask (0 or -inf)
    """
    m = attn_mask_1d[:, None, None, :].to(dtype=dtype)
    return (1.0 - m) * torch.finfo(dtype).min


def _require_present(out, who: str):
    present = out[1] if (isinstance(out, (tuple, list)) and len(out) > 1) else None
    if present is None:
        raise RuntimeError(
            f"[{who}] KV cache(present)가 반환되지 않았습니다.\n"
            f"1) worker_stage0/1에서 model.config.use_cache=True 설정했는지 확인\n"
            f"2) 그래도 안 되면 transformers 버전을 4.39.3으로 고정: pip install transformers==4.39.3"
        )
    return present


class GPT2Stage0(nn.Module):
    def __init__(self, model: GPT2LMHeadModel, k: int):
        super().__init__()
        tr = model.transformer
        self.wte = tr.wte
        self.wpe = tr.wpe
        self.drop = tr.drop
        self.blocks = nn.ModuleList(tr.h[:k])
        self.k = k

    @torch.no_grad()
    def forward_prefill(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, Past]:
        B, L = input_ids.shape
        device = input_ids.device

        pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        hidden = self.wte(input_ids) + self.wpe(pos)
        hidden = self.drop(hidden)

        attn_1d = torch.ones((B, L), device=device, dtype=torch.long)
        attn = _to_additive_attn_mask(attn_1d, hidden.dtype)

        past_out: Past = []
        for blk in self.blocks:
            out = blk(hidden_states=hidden, layer_past=None, attention_mask=attn, use_cache=True)
            hidden = out[0]
            present = _require_present(out, "stage0/prefill")
            past_out.append(present)

        return hidden, past_out

    @torch.no_grad()
    def forward_decode(self, input_id: torch.Tensor, past: Past) -> tuple[torch.Tensor, Past]:
        B, one = input_id.shape
        assert one == 1
        device = input_id.device

        past_len = past[0][0].size(-2) if past is not None else 0
        pos = torch.full((B, 1), past_len, device=device, dtype=torch.long)

        hidden = self.wte(input_id) + self.wpe(pos)
        hidden = self.drop(hidden)

        total_len = past_len + 1
        attn_1d = torch.ones((B, total_len), device=device, dtype=torch.long)
        attn = _to_additive_attn_mask(attn_1d, hidden.dtype)

        new_past: Past = []
        for i, blk in enumerate(self.blocks):
            layer_past = past[i] if past is not None else None
            out = blk(hidden_states=hidden, layer_past=layer_past, attention_mask=attn, use_cache=True)
            hidden = out[0]
            present = _require_present(out, "stage0/decode")
            new_past.append(present)

        return hidden, new_past


class GPT2Stage1(nn.Module):
    def __init__(self, model: GPT2LMHeadModel, k: int):
        super().__init__()
        tr = model.transformer
        self.blocks = nn.ModuleList(tr.h[k:])  # stage1: k..end
        self.ln_f = tr.ln_f
        self.lm_head = model.lm_head

    @torch.no_grad()
    def forward_prefill(self, hidden: torch.Tensor) -> tuple[torch.Tensor, Past]:
        B, L, _ = hidden.shape
        device = hidden.device

        attn_1d = torch.ones((B, L), device=device, dtype=torch.long)
        attn = _to_additive_attn_mask(attn_1d, hidden.dtype)

        past_out: Past = []
        for blk in self.blocks:
            out = blk(hidden_states=hidden, layer_past=None, attention_mask=attn, use_cache=True)
            hidden = out[0]
            present = _require_present(out, "stage1/prefill")
            past_out.append(present)

        hidden = self.ln_f(hidden)
        logits = self.lm_head(hidden)          # [B,L,V]
        logits_last = logits[:, -1, :]         # [B,V]
        return logits_last, past_out

    @torch.no_grad()
    def forward_decode(self, hidden: torch.Tensor, past: Past) -> tuple[torch.Tensor, Past]:
        B, one, _ = hidden.shape
        assert one == 1
        device = hidden.device

        past_len = past[0][0].size(-2) if past is not None else 0
        total_len = past_len + 1
        attn_1d = torch.ones((B, total_len), device=device, dtype=torch.long)
        attn = _to_additive_attn_mask(attn_1d, hidden.dtype)

        new_past: Past = []
        for i, blk in enumerate(self.blocks):
            layer_past = past[i] if past is not None else None
            out = blk(hidden_states=hidden, layer_past=layer_past, attention_mask=attn, use_cache=True)
            hidden = out[0]
            present = _require_present(out, "stage1/decode")
            new_past.append(present)

        hidden = self.ln_f(hidden)
        logits = self.lm_head(hidden)          # [B,1,V]
        logits = logits[:, -1, :]              # [B,V]
        return logits, new_past
