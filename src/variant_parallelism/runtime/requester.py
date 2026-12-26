"""Requester node: deploys variants, multicasts inputs and aggregates whatever arrives in time."""

from __future__ import annotations

import hashlib
import json
import logging
import socket
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..aggregate import aggregate, decompress
from . import protocol
from .protocol import Msg

log = logging.getLogger("vp.requester")


class NoAnswer(RuntimeError):
    """No variant answered before the deadline."""


@dataclass(frozen=True)
class Deployment:
    """One variant placed on one node."""

    host: str
    port: int
    variant: str
    model: bytes = field(repr=False)
    weight: float
    num_classes: int


@dataclass
class Prediction:
    probs: np.ndarray
    answered: list[str]
    latency_ms: float
    worker_ms: dict[str, float]
    votes: dict[str, np.ndarray] = field(default_factory=dict)  # per node: its top-k, else 0

    @property
    def label(self) -> int:
        return int(self.probs.argmax())


class _Link(threading.Thread):
    """Keeps one worker connected and loaded; reconnects for as long as the requester lives."""

    def __init__(self, requester: Requester, slot: int, dep: Deployment):
        super().__init__(daemon=True)
        self.requester, self.slot, self.dep = requester, slot, dep
        self.key = f"{dep.variant}@{dep.host}:{dep.port}"
        self.sock: socket.socket | None = None
        self.ready = threading.Event()
        self.last_error = "not connected yet"
        self._send_lock = threading.Lock()

    def run(self) -> None:
        while not self.requester.closed.is_set():
            try:
                self._session()
            except (OSError, KeyError, ValueError) as e:
                self.last_error = str(e) or type(e).__name__
            if self.ready.is_set() and not self.requester.closed.is_set():
                log.warning("lost %s: %s", self.key, self.last_error)
            self.ready.clear()
            self.requester._changed()
            self.requester.closed.wait(self.requester.retry_s)

    def _session(self) -> None:
        dep, m = self.dep, self.requester
        with socket.create_connection((dep.host, dep.port), timeout=m.connect_timeout_s) as s:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            # Silent peers (power loss, cable pulled) are found by missing PONGs.
            s.settimeout(m.heartbeat_s * 3)
            protocol.send(s, Msg.HELLO, {"token": m.token})
            self._expect(s, Msg.HELLO)
            digest = hashlib.sha256(dep.model).hexdigest()
            protocol.send(s, Msg.LOAD, {"variant": dep.variant, "k": m.k, "sha256": digest},
                          dep.model)
            if self._expect(s, Msg.LOADED)["num_classes"] != dep.num_classes:
                raise ValueError("model and manifest disagree on the number of classes")
            self.sock = s
            self.ready.set()
            m._changed()
            log.info("%s ready", self.key)
            threading.Thread(target=self._heartbeat, args=(s,), daemon=True).start()
            while True:
                kind, meta, body = protocol.recv(s)
                if kind == Msg.RESULT:
                    val, idx = protocol.unpack_topk(body, meta["k"], dep.num_classes)
                    vec = decompress(val, idx, dep.num_classes)
                    m._on_result(self.slot, meta["id"], vec, float(meta["ms"]))
                elif kind == Msg.ERROR:
                    log.warning("%s: %s", self.key, meta.get("error"))

    @staticmethod
    def _expect(sock, wanted: Msg) -> dict:
        kind, meta, _ = protocol.recv(sock)
        if kind != wanted:
            raise ConnectionError(meta.get("error", f"expected {wanted.name}, got {kind.name}"))
        return meta

    def _heartbeat(self, sock) -> None:
        while self.sock is sock and self.ready.is_set() and not self.requester.closed.is_set():
            self.send(Msg.PING, {}, b"", sock)
            time.sleep(self.requester.heartbeat_s)

    def send(self, kind: Msg, meta: dict, body: bytes, sock=None) -> bool:
        sock = sock or self.sock
        try:
            with self._send_lock:
                protocol.send(sock, kind, meta, body)
            return True
        except (OSError, AttributeError):
            return False


class Requester:
    def __init__(self, deployments: list[Deployment], k: int = 2, token: str | None = None,
                 heartbeat_s: float = 1.0, retry_s: float = 0.5, connect_timeout_s: float = 3.0):
        if not deployments:
            raise ValueError("no deployments given")
        if len({d.num_classes for d in deployments}) != 1:
            raise ValueError("all variants must predict the same classes")
        self.k, self.token = k, token or ""
        self.heartbeat_s, self.retry_s = heartbeat_s, retry_s
        self.connect_timeout_s = connect_timeout_s
        self.closed = threading.Event()
        self._cond = threading.Condition()
        self._infer_lock = threading.Lock()
        self._req = 0
        self._results: dict[int, tuple[np.ndarray, float]] = {}
        self.links = [_Link(self, i, d) for i, d in enumerate(deployments)]
        for link in self.links:
            link.start()

    def __enter__(self) -> Requester:
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        self.closed.set()
        for link in self.links:
            if link.sock:
                try:
                    link.sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def alive(self) -> list[str]:
        return [link.key for link in self.links if link.ready.is_set()]

    def wait_ready(self, count: int | None = None, timeout: float = 60) -> list[str]:
        """Block until `count` workers (default: all) are loaded, or the timeout passes."""
        want = len(self.links) if count is None else count
        with self._cond:
            self._cond.wait_for(lambda: len(self.alive()) >= want, timeout)
        return self.alive()

    def _changed(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def _on_result(self, slot: int, req: int, vec: np.ndarray, ms: float) -> None:
        with self._cond:
            if req == self._req:  # answers to older requests missed their deadline
                self._results[slot] = (vec, ms)
                self._cond.notify_all()

    def infer(self, image: np.ndarray, deadline_ms: float = 200.0) -> Prediction:
        """Multicast one uint8 image; aggregate the answers that arrive before the deadline."""
        body = np.ascontiguousarray(image, dtype=np.uint8).tobytes()
        with self._infer_lock:
            t0 = time.perf_counter()
            with self._cond:
                self._req += 1
                req = self._req
                self._results = {}
            # The largest variant needs the most time, so its device gets the image first.
            targets = sorted((link for link in self.links if link.ready.is_set()),
                             key=lambda link: -link.dep.weight)
            senders = [threading.Thread(target=link.send, args=(Msg.INFER, {"id": req}, body),
                                        daemon=True) for link in targets]
            for t in senders:  # in parallel, so that one congested link cannot delay the rest
                t.start()
            with self._cond:
                self._cond.wait_for(
                    lambda: all(x.slot in self._results or not x.ready.is_set() for x in targets),
                    max(0.0, deadline_ms / 1000 - (time.perf_counter() - t0)),
                )
                results = dict(self._results)
                self._req += 1  # anything later is stale
            if not results:
                raise NoAnswer(f"0 of {len(self.links)} variants answered in {deadline_ms} ms")
            slots = sorted(results)
            probs = aggregate(np.stack([results[s][0] for s in slots]),
                              np.array([self.links[s].dep.weight for s in slots]))
            return Prediction(
                probs=probs,
                answered=[self.links[s].dep.variant for s in slots],
                latency_ms=(time.perf_counter() - t0) * 1000,
                worker_ms={self.links[s].key: results[s][1] for s in slots},
                votes={self.links[s].key: results[s][0] for s in slots},
            )


def load_deployments(manifest: str | Path, nodes: list[dict]) -> list[Deployment]:
    """Match exported models (manifest.json from `vp export`) with a list of nodes.

    A node is {"host": ..., "port": ..., "variant": ...}. Several nodes may run the same
    variant (replication); a node without a variant gets the next unassigned one.
    """
    manifest = Path(manifest)
    info = json.loads(manifest.read_text())
    models = {v["name"]: v for v in info["variants"]}
    free = [n for n in models if n not in {x.get("variant") for x in nodes}]
    out = []
    for node in nodes:
        name = node.get("variant")
        if name is None:
            if not free:
                raise ValueError("more nodes than variants; set `variant` to replicate one")
            name = free.pop(0)
        if name not in models:
            raise ValueError(f"variant {name!r} not in {manifest}; available: {sorted(models)}")
        out.append(Deployment(
            host=node["host"], port=int(node.get("port", 7700)), variant=name,
            model=(manifest.parent / models[name]["file"]).read_bytes(),
            weight=float(models[name]["weight"]), num_classes=int(info["num_classes"]),
        ))
    return out
