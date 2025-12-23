# rpc/mp_rpc.py
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict

import torch
import torch.multiprocessing as mp


def _estimate_tensor_bytes(t: torch.Tensor) -> int:
    # 텐서가 GPU에 있어도 numel/element_size는 메타정보라 안전
    return int(t.numel() * t.element_size())


def _estimate_obj_bytes(obj: Any) -> int:
    """
    메시지 안에 들어있는 텐서들의 총 바이트수를 대략 추정해서,
    bandwidth 시뮬레이션의 전송시간을 계산하는 데 사용.
    """
    if obj is None:
        return 0
    if isinstance(obj, torch.Tensor):
        return _estimate_tensor_bytes(obj)
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, str):
        return len(obj.encode("utf-8"))
    if isinstance(obj, (int, float, bool)):
        return 8
    if isinstance(obj, dict):
        return sum(_estimate_obj_bytes(k) + _estimate_obj_bytes(v) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return sum(_estimate_obj_bytes(x) for x in obj)
    # 기타 객체(파이썬 오버헤드)는 무시(대부분 텐서가 지배)
    return 0


@dataclass
class NetSim:
    """
    rtt_ms: 왕복 지연(ms). (한 방향 지연은 rtt_ms/2)
    bw_mbps: 대역폭(Megabits/sec). None이면 bandwidth 시뮬 off.
    """
    rtt_ms: float = 0.0
    bw_mbps: float | None = None

    def one_way_latency_s(self) -> float:
        return max(0.0, self.rtt_ms) / 2000.0  # rtt/2, ms->s

    def tx_time_s(self, n_bytes: int) -> float:
        if self.bw_mbps is None or self.bw_mbps <= 0:
            return 0.0
        # bytes -> bits -> seconds
        return (n_bytes * 8.0) / (self.bw_mbps * 1_000_000.0)


class MPChannel:
    """
    multiprocessing Queue 기반 RPC 채널.
    네트워크 시뮬레이션을 위해 send/recv에 delay 주입 가능.
    """
    def __init__(self, net: NetSim | None = None):
        self.in_q = mp.Queue()
        self.out_q = mp.Queue()
        self.net = net or NetSim()

    def _sleep_outbound(self, msg: Dict[str, Any]) -> None:
        # caller -> worker 로 나가는 메시지: send()에서 지연을 한 번 준다
        delay = self.net.one_way_latency_s()
        delay += self.net.tx_time_s(_estimate_obj_bytes(msg))
        if delay > 0:
            time.sleep(delay)

    def _sleep_inbound(self, msg: Dict[str, Any]) -> None:
        # worker -> caller 로 들어오는 메시지: recv()에서 지연을 한 번 준다
        delay = self.net.one_way_latency_s()
        delay += self.net.tx_time_s(_estimate_obj_bytes(msg))
        if delay > 0:
            time.sleep(delay)

    def send(self, msg: Dict[str, Any]) -> None:
        self._sleep_outbound(msg)
        self.in_q.put(msg)

    def recv(self) -> Dict[str, Any]:
        msg = self.out_q.get()
        self._sleep_inbound(msg)
        return msg
