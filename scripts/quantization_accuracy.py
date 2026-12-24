"""Accuracy of exported TFLite models on a whole test set, for each quantisation of a run.

    python scripts/quantization_accuracy.py RUN [RUN ...] --out results/quantization.json

Runs on the CPU with one process per core. Each RUN needs its `tflite-*` folders (`vp export`).
"""

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from variant_parallelism.runtime.worker import TFLiteModel


def work(job):
    file, images, start, stop = job
    model, x = TFLiteModel(Path(file).read_bytes()), np.load(images, mmap_mode="r")
    return file, start, np.stack([model(np.asarray(im)) for im in x[start:stop]])


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--data", default=os.environ.get("VP_DATA", "data"))
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    manifests = [m for r in a.runs for m in sorted(r.glob("tflite-*/manifest.json"))]
    infos = {m: json.loads(m.read_text()) for m in manifests}

    from variant_parallelism import data, report  # TensorFlow, only needed in this process

    labels, jobs, probs = {}, [], {}
    for m, info in infos.items():
        d = info["dataset"]
        if d not in labels:
            labels[d] = data.load_arrays(d, "test", a.data)[1]
        images = Path(a.data) / "vp_cache" / f"{d}-test-{info['input_size']}-x.npy"
        n = len(labels[d])
        for v in info["variants"]:
            file = str(m.parent / v["file"])
            probs[file] = np.empty((n, info["num_classes"]), np.float32)
            jobs += [(file, str(images), i, min(i + 500, n)) for i in range(0, n, 500)]
    with mp.get_context("spawn").Pool(a.jobs) as pool:
        for file, start, part in pool.imap_unordered(work, jobs):
            probs[file][start:start + len(part)] = part

    out = {}
    print("| run | quantisation | single models | combined |\n|---|---|---|---|")
    for m, info in infos.items():
        y, run, quant = labels[info["dataset"]], m.parent.parent.name, info["quant"]
        p_all = np.stack([probs[str(m.parent / v["file"])] for v in info["variants"]])
        single = {v["name"]: report.topm_accuracy(q, y)
                  for v, q in zip(info["variants"], p_all, strict=True)}
        weights = np.array([v["weight"] for v in info["variants"]])
        both = report.topm_accuracy(report.ensemble(p_all, weights, a.k), y) if len(
            single) > 1 else None
        out.setdefault(run, {})[quant] = {"single": single, "ensemble": both, "k": a.k}
        print(f"| {run} | {quant} | {' / '.join(f'{s:.2f}' for s in single.values())} | "
              f"{'–' if both is None else f'{both:.2f}'} |", flush=True)
    if a.out:
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
