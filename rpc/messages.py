# rpc/messages.py
from typing import TypedDict, Literal, Any

Op = Literal["prefill", "decode", "reset", "shutdown", "ping"]

class Msg(TypedDict, total=False):
    op: Op
    request_id: str
    payload: dict[str, Any]
