"""Kill real worker processes one by one while the requester keeps answering (Section IV-G).

    python scripts/fault_tolerance.py MANIFEST SAMPLES.npz --out faults.json

Phases: all nodes; one node 10x too slow for the deadline; nodes killed with SIGKILL one at a
time, largest variant first, down to one; all nodes restarted. No request may go unanswered
while at least one node is alive.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

from variant_parallelism.runtime.requester import NoAnswer, Requester, load_deployments


def start(port, cpu, *extra):
    cmd = [sys.executable, "-m", "variant_parallelism.cli", "worker", "--host", "127.0.0.1",
           "--port", str(port), *extra]
    pin = (lambda: os.sched_setaffinity(0, {cpu})) if hasattr(os, "sched_setaffinity") else None
    return subprocess.Popen(cmd, preexec_fn=pin, stderr=subprocess.DEVNULL)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest")
    p.add_argument("samples")
    p.add_argument("--requests", type=int, default=300, help="per phase")
    p.add_argument("--deadline-ms", type=float, default=100)
    p.add_argument("--base-port", type=int, default=7730)
    p.add_argument("--out")
    a = p.parse_args()
    names = [v["name"] for v in json.load(open(a.manifest))["variants"]]
    z = np.load(a.samples)
    images, labels = z["images"][: a.requests], z["labels"][: a.requests]
    cores = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]
    ports = [a.base_port + i for i in range(len(names))]
    procs = [start(q, cores[(i + 1) % len(cores)]) for i, q in enumerate(ports)]
    nodes = [{"host": "127.0.0.1", "port": q, "variant": n}
             for q, n in zip(ports, names, strict=True)]
    rows = []

    def measure(m, phase):
        hits = missed = 0
        lat, got = [], []
        for x, y in zip(images, labels, strict=True):
            try:
                r = m.infer(x, a.deadline_ms)
            except NoAnswer:
                missed += 1
                continue
            hits += r.label == y
            lat.append(r.latency_ms)
            got.append(len(r.answered))
        rows.append({"phase": phase, "alive": len(m.alive()), "answers": float(np.mean(got or [0])),
                     "unanswered": missed, "top1": 100 * hits / len(images),
                     "p50_ms": float(np.median(lat)) if lat else None,
                     "p99_ms": float(np.percentile(lat, 99)) if lat else None})
        print("| {phase} | {alive} | {answers:.2f} | {unanswered} | {top1:.1f} | {p50_ms:.1f} | "
              "{p99_ms:.1f} |".format(**rows[-1]), flush=True)

    try:
        with Requester(load_deployments(a.manifest, nodes)) as m:
            if len(m.wait_ready(timeout=60)) < len(names):
                raise SystemExit("not all workers came up")
            print("| phase | alive | mean answers | unanswered | top-1 | p50 ms | p99 ms |")
            print("|---|---|---|---|---|---|---|")
            measure(m, "all nodes")
            last = len(names) - 1
            procs[last].kill()
            procs[last].wait()
            procs[last] = start(ports[last], cores[(last + 1) % len(cores)],
                                "--delay-ms", str(10 * a.deadline_ms))
            time.sleep(3)
            m.wait_ready(timeout=30)
            measure(m, f"{names[last]} too slow")
            for i in reversed(range(1, len(names))):
                procs[i].kill()
                procs[i].wait()
                measure(m, f"{names[i]} killed")
            for i in range(1, len(names)):
                procs[i] = start(ports[i], cores[(i + 1) % len(cores)])
            m.wait_ready(timeout=30)
            measure(m, "all restarted")
    finally:
        for q in procs:
            q.kill()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=2)


if __name__ == "__main__":
    main()
