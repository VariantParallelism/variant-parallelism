"""Worker node: receives a TFLite variant from the requester and answers inference requests.

Needs only NumPy and a TFLite interpreter, so it runs on a Raspberry Pi or similar.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import platform
import random
import socket
import threading
import time

import numpy as np

from ..aggregate import compress
from . import protocol
from .protocol import Msg

log = logging.getLogger("vp.worker")


def _interpreter_class():
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite import Interpreter
    return Interpreter


class TFLiteModel:
    def __init__(self, content: bytes, threads: int = 1):
        self._it = _interpreter_class()(model_content=bytes(content), num_threads=threads)
        self._it.allocate_tensors()
        self._in = self._it.get_input_details()[0]
        self._out = self._it.get_output_details()[0]
        self.input_shape = tuple(int(x) for x in self._in["shape"][1:])
        self.num_classes = int(self._out["shape"][-1])

    def __call__(self, image: np.ndarray) -> np.ndarray:
        self._it.set_tensor(self._in["index"], image[None].astype(self._in["dtype"]))
        self._it.invoke()
        return self._it.get_tensor(self._out["index"])[0].copy()


class Worker:
    """Serves one requester at a time per connection; every connection has its own model.

    `delay_ms`, `jitter_ms` and `drop_rate` emulate slow, irregular or failing devices.
    """

    def __init__(self, host="0.0.0.0", port=7700, name=None, threads=1, token=None,
                 delay_ms=0.0, jitter_ms=0.0, drop_rate=0.0):
        self.name = name or socket.gethostname()
        self.threads, self.token = threads, token or ""
        self.delay_ms, self.jitter_ms, self.drop_rate = delay_ms, jitter_ms, drop_rate
        self._sock = socket.create_server((host, port))
        self.port = self._sock.getsockname()[1]
        self._conns: set[socket.socket] = set()
        self._closed = False

    def serve_forever(self) -> None:
        log.info("%s listening on port %d", self.name, self.port)
        while not self._closed:
            try:
                conn, addr = self._sock.accept()
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._conns.add(conn)
            threading.Thread(target=self._serve, args=(conn, addr), daemon=True).start()

    def start(self) -> Worker:
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self

    def close(self) -> None:
        self._closed = True
        for s in (self._sock, *self._conns):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            s.close()

    def _serve(self, conn: socket.socket, addr) -> None:
        # The reader keeps only the newest request: when this device falls behind, answering
        # requests whose deadline has passed would only make it later for the next one.
        newest: list = []
        ready = threading.Condition()
        write_lock = threading.Lock()
        done = threading.Event()
        model: TFLiteModel | None = None
        settings: dict = {}

        def reply(kind, meta=None, body=b""):
            with write_lock:
                protocol.send(conn, kind, meta, body)

        def compute():
            while True:
                with ready:
                    ready.wait_for(lambda: newest or done.is_set())
                    if done.is_set():
                        return
                    current, k, meta, image = newest.pop()
                if random.random() < self.drop_rate:
                    continue
                t0 = time.perf_counter()
                try:
                    probs = current(np.frombuffer(image, np.uint8).reshape(current.input_shape))
                    pause = self.delay_ms + random.uniform(0, self.jitter_ms)
                    if pause:
                        time.sleep(pause / 1000)
                    val, idx = compress(probs, k)
                    ms = (time.perf_counter() - t0) * 1000
                    reply(Msg.RESULT, {"id": meta["id"], "k": len(idx), "ms": round(ms, 3)},
                          protocol.pack_topk(val, idx, current.num_classes))
                except OSError:
                    return
                except Exception as e:  # report a bad request instead of dying
                    log.exception("inference failed")
                    try:
                        reply(Msg.ERROR, {"id": meta.get("id"), "error": str(e)})
                    except OSError:
                        return

        threading.Thread(target=compute, daemon=True).start()
        try:
            kind, meta, _ = protocol.recv(conn)
            if kind != Msg.HELLO or not hmac.compare_digest(
                str(meta.get("token", "")).encode(), self.token.encode()
            ):
                reply(Msg.ERROR, {"error": "authentication failed"})
                return
            reply(Msg.HELLO, {"name": self.name, "machine": platform.machine(),
                              "cpus": os.cpu_count()})
            while True:
                kind, meta, body = protocol.recv(conn)
                if kind == Msg.PING:
                    reply(Msg.PONG)
                elif kind == Msg.LOAD:
                    try:
                        if hashlib.sha256(body).hexdigest() != meta["sha256"]:
                            raise ValueError("checksum mismatch")
                        model, settings = TFLiteModel(body, self.threads), meta
                    except Exception as e:
                        log.exception("could not load model")
                        reply(Msg.ERROR, {"error": f"load failed: {e}"})
                        continue
                    log.info("loaded %s (%.2f MB) from %s", meta["variant"], len(body) / 1e6, addr)
                    reply(Msg.LOADED, {"variant": meta["variant"],
                                       "num_classes": model.num_classes})
                elif kind == Msg.INFER:
                    if model is None:
                        reply(Msg.ERROR, {"id": meta.get("id"), "error": "no model loaded"})
                        continue
                    with ready:
                        newest[:] = [(model, int(settings.get("k", 2)), meta, body)]
                        ready.notify()
        except OSError as e:
            log.info("connection from %s ended: %s", addr, e)
        finally:
            done.set()
            with ready:
                ready.notify_all()
            self._conns.discard(conn)
            conn.close()
