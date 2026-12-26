"""The real requester and workers over real sockets, with a stand-in for the TFLite model."""

import socket
import threading
import time

import numpy as np
import pytest

from variant_parallelism.runtime import protocol, worker
from variant_parallelism.runtime.requester import Deployment, NoAnswer, Requester
from variant_parallelism.runtime.worker import Worker

IMAGE = np.zeros((4, 4, 3), np.uint8)


class FakeModel:
    """The 'model file' is a class index: this model always predicts that class."""

    input_shape, num_classes = (4, 4, 3), 10

    def __init__(self, content, threads=1):
        self.label = int(bytes(content))

    def __call__(self, image):
        p = np.full(10, 0.01, "f4")
        p[self.label] = 0.91
        return p


@pytest.fixture(autouse=True)
def fake_model(monkeypatch):
    monkeypatch.setattr(worker, "TFLiteModel", FakeModel)


@pytest.fixture
def workers():
    running = []

    def start(**kw):
        w = Worker("127.0.0.1", kw.pop("port", 0), **kw).start()
        running.append(w)
        return w

    yield start
    for w in running:
        w.close()


def deploy(ws, labels, weights=None):
    weights = weights or [1.0] * len(ws)
    return [Deployment("127.0.0.1", w.port, f"m{i}", str(y).encode(), wt, 10)
            for i, (w, y, wt) in enumerate(zip(ws, labels, weights, strict=True))]


def fast(deps, **kw):
    return Requester(deps, heartbeat_s=0.1, retry_s=0.05, **kw)


def test_weighted_vote(workers):
    ws = [workers() for _ in range(3)]
    with fast(deploy(ws, [3, 3, 7], [0.4, 0.4, 0.7])) as m:
        assert len(m.wait_ready(timeout=5)) == 3
        p = m.infer(IMAGE, 1000)
        assert p.label == 3 and len(p.answered) == 3
        assert [int(v.argmax()) for v in p.votes.values()] == [3, 3, 7]
        assert p.votes.keys() == p.worker_ms.keys()


def test_survives_n_minus_1_failures_and_recovers(workers):
    ws = [workers() for _ in range(4)]
    with fast(deploy(ws, [1, 1, 1, 5])) as m:
        m.wait_ready(timeout=5)
        for w in ws[:3]:
            w.close()
        time.sleep(0.2)
        p = m.infer(IMAGE, 500)
        assert p.answered == ["m3"] and p.label == 5
        workers(port=ws[0].port)  # the device comes back and gets its model again
        assert len(m.wait_ready(2, timeout=5)) == 2
        assert len(m.infer(IMAGE, 1000).answered) == 2


def test_deadline_ignores_stragglers(workers):
    ws = [workers(), workers(delay_ms=600)]
    with fast(deploy(ws, [2, 8], [1, 5])) as m:
        m.wait_ready(timeout=5)
        t0 = time.perf_counter()
        p = m.infer(IMAGE, 150)
        assert time.perf_counter() - t0 < 0.4
        assert p.answered == ["m0"] and p.label == 2
        # The late answer to request 1 must not leak into a later request.
        time.sleep(0.6)
        assert m.infer(IMAGE, 100).answered == ["m0"]


def test_no_answer_raises(workers):
    ws = [workers(drop_rate=1.0)]
    with fast(deploy(ws, [0])) as m:
        m.wait_ready(timeout=5)
        with pytest.raises(NoAnswer):
            m.infer(IMAGE, 100)


def test_silent_node_is_detected(workers):
    """A peer that accepts connections but never speaks, like a hung device."""
    srv = socket.create_server(("127.0.0.1", 0))
    good = workers()
    dead = Deployment("127.0.0.1", srv.getsockname()[1], "dead", b"0", 1, 10)
    deps = [*deploy([good], [4]), dead]
    with fast(deps) as m:
        assert m.wait_ready(1, timeout=5)
        assert m.infer(IMAGE, 500).label == 4
    srv.close()


def test_wrong_token_is_rejected(workers):
    w = workers(token="secret")
    with fast(deploy([w], [1]), token="wrong") as m:
        assert m.wait_ready(timeout=0.5) == []
        assert "authentication" in m.links[0].last_error
    with fast(deploy([w], [1]), token="secret") as m:
        assert len(m.wait_ready(timeout=5)) == 1


def test_worker_survives_garbage(workers):
    w = workers()
    with socket.create_connection(("127.0.0.1", w.port)) as s:
        s.sendall(b"GET / HTTP/1.1\r\nHost: x\r\n\r\n")
    with fast(deploy([w], [6])) as m:
        m.wait_ready(timeout=5)
        assert m.infer(IMAGE, 1000).label == 6


@pytest.mark.parametrize("k,classes", [(1, 10), (2, 100), (5, 1000)])
def test_result_packing(k, classes):
    from variant_parallelism.aggregate import payload_bytes

    idx = np.arange(classes - k, classes)
    val = np.linspace(0.9, 0.1, k, dtype="f4")
    body = protocol.pack_topk(val, idx, classes)
    assert len(body) == payload_bytes(k, classes)
    v, i = protocol.unpack_topk(body, k, classes)
    assert i.tolist() == idx.tolist()
    if k > 1:
        np.testing.assert_array_equal(v, val)
    with pytest.raises(protocol.ProtocolError):
        protocol.unpack_topk(body + b"x", k, classes)


def test_concurrent_callers(workers):
    ws = [workers() for _ in range(2)]
    with fast(deploy(ws, [9, 9])) as m:
        m.wait_ready(timeout=5)
        out = []
        ts = [threading.Thread(target=lambda: out.append(m.infer(IMAGE, 2000).label))
              for _ in range(20)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert out == [9] * 20
