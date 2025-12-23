# cache/kv_cache.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import torch

Past = List[Tuple[torch.Tensor, torch.Tensor]]  # [(k,v) per layer]

@dataclass
class KVCacheEntry:
    past_key_values: Optional[Past] = None

class KVCacheManager:
    def __init__(self):
        self._store: Dict[str, KVCacheEntry] = {}

    def get(self, request_id: str) -> Optional[Past]:
        ent = self._store.get(request_id)
        return None if ent is None else ent.past_key_values

    def set(self, request_id: str, past: Past) -> None:
        self._store[request_id] = KVCacheEntry(past_key_values=past)

    def clear(self, request_id: str) -> None:
        if request_id in self._store:
            del self._store[request_id]

    def clear_all(self) -> None:
        self._store.clear()
