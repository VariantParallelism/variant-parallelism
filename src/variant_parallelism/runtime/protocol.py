"""Wire format: a fixed header, a small JSON object, then raw bytes.

No pickling, so a malicious peer cannot execute code through a message.
"""

from __future__ import annotations

import json
import socket
import struct
from enum import IntEnum

import numpy as np

MAGIC = b"VP01"
_HEADER = struct.Struct("!4sBIQ")
MAX_META = 1 << 20
MAX_BODY = 1 << 30


class Msg(IntEnum):
    HELLO = 1
    LOAD = 2
    LOADED = 3
    INFER = 4
    RESULT = 5
    PING = 6
    PONG = 7
    ERROR = 8


class ProtocolError(ConnectionError):
    pass


def _recv_exact(sock: socket.socket, n: int) -> bytearray:
    buf = bytearray(n)
    view = memoryview(buf)
    while view:
        got = sock.recv_into(view)
        if got == 0:
            raise ConnectionError("peer closed the connection")
        view = view[got:]
    return buf


def send(sock: socket.socket, kind: Msg, meta: dict | None = None, body: bytes = b"") -> int:
    raw = json.dumps(meta or {}, separators=(",", ":")).encode()
    sock.sendall(_HEADER.pack(MAGIC, kind, len(raw), len(body)) + raw + body)
    return _HEADER.size + len(raw) + len(body)


def recv(sock: socket.socket) -> tuple[Msg, dict, bytearray]:
    magic, kind, meta_len, body_len = _HEADER.unpack(_recv_exact(sock, _HEADER.size))
    if magic != MAGIC or meta_len > MAX_META or body_len > MAX_BODY:
        raise ProtocolError("not a variant-parallelism message")
    try:
        meta = json.loads(_recv_exact(sock, meta_len))
        return Msg(kind), meta, _recv_exact(sock, body_len)
    except ValueError as e:
        raise ProtocolError(str(e)) from e


def pack_topk(values: np.ndarray, indices: np.ndarray, num_classes: int) -> bytes:
    """Eq. (3) layout: k indices, then k float32 values. k=1 sends the index alone."""
    idx = indices.astype("u1" if num_classes <= 256 else "<u2").tobytes()
    return idx if len(indices) == 1 else idx + values.astype("<f4").tobytes()


def unpack_topk(body: bytes, k: int, num_classes: int) -> tuple[np.ndarray, np.ndarray]:
    dtype = np.dtype("u1" if num_classes <= 256 else "<u2")
    expected = k * dtype.itemsize + (0 if k == 1 else 4 * k)
    if not 1 <= k <= num_classes or len(body) != expected:
        raise ProtocolError("malformed result")
    idx = np.frombuffer(body, dtype, k).astype(np.int64)
    if idx.max() >= num_classes:
        raise ProtocolError("class index out of range")
    val = np.ones(1, "f4") if k == 1 else np.frombuffer(body, "<f4", k, k * dtype.itemsize)
    return val, idx
