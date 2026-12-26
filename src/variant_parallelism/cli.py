"""Command line interface. Heavy imports happen inside the commands, so `vp worker` stays light."""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import yaml


def _train(a):
    from . import config

    cfg = config.load(a.config, a.set)
    out = Path(a.runs) / cfg.name
    if isinstance(cfg, config.VIPConfig):
        from . import vip

        i, n = (int(x) for x in a.shard.split("/"))
        vip.train(cfg, a.data, out, a.limit_steps, shard=(i, n),
                  teacher_only=a.teacher_only)
    else:
        from .train import train

        if a.baseline:
            cfg.variants, out = ["mobilenetv2"], out.with_name(out.name + "-baseline")
        train(cfg, a.data, out, a.limit_steps)
    print(out)


def _evaluate(a):
    from . import config, report

    run = Path(a.run)
    cfg = config.load(run / "config.yaml")
    is_vip = isinstance(cfg, config.VIPConfig)
    if a.fresh or not (run / "predictions.npz").exists():
        if is_vip:
            from . import vip

            vip.predict(run, cfg, a.data)
        else:
            from .predict import predict_run

            predict_run(run, cfg.dataset, cfg.variants, a.data, cfg.legacy_view)
    z = np.load(run / "predictions.npz")
    names = [str(n) for n in z["names"]]
    if is_vip:
        r = report.vip_report(names, z["probs"], z["labels"], cfg.dataset, cfg.diversity_slice)
    else:
        base, path = None, run.with_name(run.name + "-baseline")
        if (path / "variants" / "mobilenetv2.keras").exists():
            if a.fresh or not (path / "predictions.npz").exists():
                from .predict import predict_run

                predict_run(path, cfg.dataset, ["mobilenetv2"], a.data)
            base = np.load(path / "predictions.npz")["probs"][0]
        top_m = 5 if z["probs"].shape[-1] >= 100 else 2
        r = report.vp_report(names, z["probs"], z["labels"], cfg.dataset, cfg.k, cfg.alpha, top_m,
                             base)
    print(report.write(r, a.out or run).read_text())


def _download(a):
    from . import data

    for name in a.datasets:
        print(name, data.download(name, a.data), flush=True)


def _sizes(a):
    from . import models, vip
    from .variants import BASELINE, IMAGENET, SMALL

    rows = []
    for spec in (BASELINE, *SMALL, *IMAGENET):
        net = models.build_network(spec, 1000 if spec in IMAGENET else 10, weights=None)
        rows.append({"name": spec.name, "macs": models.count_macs(net),
                     "params": net.count_params()})
    teacher = vip.build_teacher(224, 10, weights=None)
    nets = [teacher, *(vip.build_student(teacher, i, f"s{i}") for i in vip.SLICES)]
    Path(a.out).write_text(json.dumps(
        {"vp": rows, "vip": [{"name": n.name, "params": n.count_params()} for n in nets]},
        indent=1))
    print(a.out)


def _figures(a):
    from .figures import draw

    print(draw(a.paper, a.runs, a.out or Path(a.runs) / "figures" / a.paper, a.note))


def _export(a):
    from .export import export_run

    print(export_run(a.run, a.data, a.quant, a.variants, a.out))


def _worker(a):
    from .runtime.worker import Worker

    w = Worker(a.host, a.port, a.name, a.threads, a.token, a.delay_ms, a.jitter_ms, a.drop_rate)
    signal.signal(signal.SIGTERM, lambda *_: w.close())
    try:
        w.serve_forever()
    except KeyboardInterrupt:
        w.close()


def _requester(a):
    from .runtime.requester import NoAnswer, Requester, load_deployments

    cluster = yaml.safe_load(Path(a.cluster).read_text())
    deployments = load_deployments(a.manifest, cluster["nodes"])
    size = json.loads(Path(a.manifest).read_text())["input_size"]
    if a.images.endswith(".npz"):
        z = np.load(a.images)
        images, labels = z["images"], z["labels"] if "labels" in z else None
    else:
        raise SystemExit("--images must be an .npz with `images` (uint8, NHWC) and `labels`")
    if images.shape[1:] != (size, size, 3) or images.dtype != np.uint8:
        raise SystemExit(f"expected uint8 images of {size}x{size}x3, got {images.shape[1:]}")
    images = images[: a.limit]
    deadline = a.deadline_ms or cluster.get("deadline_ms", 200)
    with Requester(deployments, cluster.get("k", 2), a.token) as m:
        ready = m.wait_ready(a.min_nodes, a.wait)
        print(f"{len(ready)}/{len(deployments)} nodes ready: {', '.join(ready) or 'none'}")
        if not ready:
            for link in m.links:
                print(f"  {link.key}: {link.last_error}")
            raise SystemExit(1)
        hits, lat, answers, missed, per = 0, [], [], 0, {}
        for i, img in enumerate(images):
            try:
                p = m.infer(img, deadline)
            except NoAnswer:
                missed += 1
                time.sleep(deadline / 1000)
                continue
            lat.append(p.latency_ms)
            answers.append(len(p.answered))
            for key, ms in p.worker_ms.items():
                per.setdefault(key, []).append(ms)
            if labels is not None:
                hits += p.label == labels[i]
    out = {"requests": len(images), "unanswered": missed, "deadline_ms": deadline,
           "mean_answers": round(float(np.mean(answers)), 3) if answers else 0,
           "latency_ms": {q: round(float(np.percentile(lat, p)), 2) for q, p in
                          (("p50", 50), ("p95", 95), ("p99", 99))} if lat else None,
           "accuracy": round(100 * hits / len(images), 2) if labels is not None else None,
           "nodes": {k: {"answered": len(v), "median_compute_ms": round(float(np.median(v)), 2)}
                     for k, v in sorted(per.items())}}
    print(json.dumps(out, indent=2))
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=2))


def _samples(a):
    from . import data

    info = data.DATASETS[a.dataset]
    images, labels = [], []
    for x, y in data.eval_batches(a.dataset, "test", a.data, 256).take(-(-a.count // 256)):
        images.append(x.numpy())
        labels.append(y.numpy())
    np.savez(a.out, images=np.concatenate(images)[: a.count],
             labels=np.concatenate(labels)[: a.count])
    print(f"{a.out}: {a.count} images of {info.size}x{info.size}")


def _bench(a):
    from .runtime.worker import TFLiteModel

    root = Path(a.manifest).parent
    info = json.loads(Path(a.manifest).read_text())
    image = np.random.default_rng(0).integers(0, 256, (info["input_size"],) * 2 + (3,), np.uint8)
    rows = []
    print(f"| variant | MB | median ms | p95 ms |\n|---|---|---|---|  ({a.threads} thread(s))")
    for v in info["variants"]:
        model = TFLiteModel((root / v["file"]).read_bytes(), a.threads)
        times = []
        for i in range(a.runs + 5):
            t0 = time.perf_counter()
            model(image)
            if i >= 5:  # warm-up
                times.append(1000 * (time.perf_counter() - t0))
        print(f"| {v['name']} | {v['bytes'] / 1e6:.2f} | {np.median(times):.2f} | "
              f"{np.percentile(times, 95):.2f} |", flush=True)
        rows.append({"name": v["name"], "bytes": v["bytes"], "median_ms": float(np.median(times)),
                     "p95_ms": float(np.percentile(times, 95))})
    if a.out:
        Path(a.out).write_text(json.dumps(
            {"quant": info["quant"], "threads": a.threads, "variants": rows}, indent=1))


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="vp", description="Variant Parallelism and VIP")
    sub = p.add_subparsers(dest="command", required=True)
    data_dir = os.environ.get("VP_DATA", "data")
    token = os.environ.get("VP_TOKEN", "")

    def add(name, fn, text):
        s = sub.add_parser(name, help=text, description=text)
        s.set_defaults(fn=fn)
        return s

    s = add("train", _train, "Train the models of an experiment file")
    s.add_argument("config")
    s.add_argument("--baseline", action="store_true", help="train the MobileNetV2 baseline instead")
    s.add_argument("--runs", default="runs")
    s.add_argument("--data", default=data_dir, help="TFDS directory (default: $VP_DATA or data)")
    s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    s.add_argument("--shard", default="0/1", help="VIP only: I/N trains every N-th student")
    s.add_argument("--teacher-only", action="store_true", help="VIP only")
    s.add_argument("--limit-steps", type=int, help="steps per epoch, for smoke tests")

    s = add("evaluate", _evaluate, "Evaluate a run and write report.md and report.json")
    s.add_argument("run")
    s.add_argument("--data", default=data_dir)
    s.add_argument("--out")
    s.add_argument("--fresh", action="store_true", help="ignore cached predictions")

    s = add("download", _download, "Download and prepare datasets")
    s.add_argument("datasets", nargs="+")
    s.add_argument("--data", default=data_dir)

    s = add("sizes", _sizes, "Write MACs and parameters of all models as JSON")
    s.add_argument("--out", default="model-sizes.json")

    s = add("figures", _figures, "Draw all figures and tables of a paper from finished reports")
    s.add_argument("paper", choices=("vp", "vip"))
    s.add_argument("--runs", default="runs", help="folder with the vp-* or vip-* reports")
    s.add_argument("--out", help="default: RUNS/figures/PAPER")
    s.add_argument("--note", default="", help="watermark")

    s = add("export", _export, "Convert a run to TFLite models plus a manifest")
    s.add_argument("run")
    s.add_argument("--quant", choices=("float32", "dynamic", "int8"), default="dynamic")
    s.add_argument("--variants", nargs="+")
    s.add_argument("--data", default=data_dir)
    s.add_argument("--out")

    s = add("samples", _samples, "Save test images to an .npz file for `vp requester`")
    s.add_argument("dataset")
    s.add_argument("--count", type=int, default=500)
    s.add_argument("--data", default=data_dir)
    s.add_argument("--out", default="samples.npz")

    s = add("bench", _bench, "Measure single-model latency on this machine")
    s.add_argument("manifest")
    s.add_argument("--threads", type=int, default=1)
    s.add_argument("--runs", type=int, default=100)
    s.add_argument("--out", help="also write the results as JSON")

    s = add("worker", _worker, "Run a worker node; the requester sends it a model")
    s.add_argument("--host", default="0.0.0.0")
    s.add_argument("--port", type=int, default=7700)
    s.add_argument("--name")
    s.add_argument("--threads", type=int, default=1)
    s.add_argument("--token", default=token, help="shared secret (default: $VP_TOKEN)")
    s.add_argument("--delay-ms", type=float, default=0, help="emulate a slower device")
    s.add_argument("--jitter-ms", type=float, default=0)
    s.add_argument("--drop-rate", type=float, default=0, help="emulate lost answers")

    s = add("requester", _requester, "Deploy variants to the workers and classify images")
    s.add_argument("cluster", help="YAML file with the nodes, k and deadline_ms")
    s.add_argument("--manifest", required=True)
    s.add_argument("--images", required=True)
    s.add_argument("--limit", type=int)
    s.add_argument("--deadline-ms", type=float)
    s.add_argument("--min-nodes", type=int, help="start as soon as this many nodes are ready")
    s.add_argument("--wait", type=float, default=30, help="seconds to wait for nodes")
    s.add_argument("--token", default=token)
    s.add_argument("--out")

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s",
                        stream=sys.stderr)
    logging.getLogger("fontTools").setLevel(logging.WARNING)
    a.fn(a)


if __name__ == "__main__":
    main()
