"""Reproduce the papers: datasets, training, evaluation, latency, then every figure and table.

    ./reproduce.sh vp                    # Variant Parallelism, IEEE Internet of Things Journal 2024
    ./reproduce.sh vip                   # VIP, Globecom 2025
    ./reproduce.sh vp --quick            # minutes instead of hours; checks that everything runs

Finished jobs are skipped, so an interrupted run continues when it is started again. Figures and
tables end up in RUNS/figures/PAPER, logs in RUNS/logs.

ImageNet needs files you must request yourself (docs/datasets.md). --imagenet decides what to do:
  auto     (default) VP: evaluate the released 2023 weights if the validation set is there
  weights  the same, but stop if the validation set is missing
  train    train on ImageNet too: many GPU-days, and never tested at full length
  off      leave its panels empty
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VP = ["food101", "svhn", "cifar100", "cifar10", "fashion_mnist", "mnist"]  # longest first
VIP = ["cifar10", "cifar100"]
WEIGHTS_URL = ("https://github.com/VariantParallelism/variant-parallelism/releases/download/"
               "v0.1.0/vp-imagenet-2023.tar.gz")
QUICK = {"vp": ["--limit-steps", "2"],
         "vip": ["--limit-steps", "2", "--set", "input_size=64", "--set", "frozen_epochs=1",
                 "--set", "finetune_epochs=1", "--set", "teacher_frozen_epochs=1",
                 "--set", "teacher_finetune_epochs=1"]}


@dataclass
class Job:
    name: str
    args: list[str]
    needs: list[str] = field(default_factory=list)
    done_file: Path | None = None


def prepared(data: Path, tfds_name: str) -> set[str]:
    """Splits of an already prepared TFDS dataset whose files are really there."""
    for f in sorted(data.glob(f"{tfds_name}/*/dataset_info.json"), reverse=True):
        return {s["name"] for s in json.loads(f.read_text())["splits"]
                if any(f.parent.glob(f"{tfds_name}-{s['name']}.*"))}
    return set()


def plan(paper: str, runs: Path, data: Path, shards: int, quick: bool, imagenet: str) -> list[Job]:
    jobs, extra = [], QUICK if quick else {"vp": [], "vip": []}

    def dataset(d):
        name = {"svhn": "svhn_cropped", "imagenet": "imagenet2012"}.get(d, d)
        cached = d == "imagenet" or any((data / "vp_cache").glob(f"{d}-train-*-y.npy"))
        jobs.append(Job(f"data-{d}", ["download", d]))
        if prepared(data, name) and cached:
            jobs[-1].done_file = data
        return [f"data-{d}"]

    if paper == "vip":
        for d in ["cifar10"] if quick else VIP + ["imagenet"] * (imagenet == "train"):
            run, cfg = runs / f"vip-{d}", str(ROOT / f"configs/vip/{d}.yaml")
            teacher = Job(f"vip-{d}-teacher", ["train", cfg, "--teacher-only", *extra["vip"]],
                          dataset(d), run / "variants" / "teacher.keras")
            parts = [Job(f"vip-{d}-students{i}",
                         ["train", cfg, "--shard", f"{i}/{shards}", *extra["vip"]],
                         [teacher.name]) for i in range(shards)]
            jobs += [teacher, *parts, Job(f"vip-{d}-evaluate", ["evaluate", str(run)],
                                          [p.name for p in parts], run / "report.md")]
        return jobs
    if imagenet == "weights":
        run = runs / "vp-imagenet-2023"
        jobs.append(Job("vp-imagenet-2023-evaluate", ["evaluate", str(run)], dataset("imagenet"),
                        run / "report.md"))
    for d in ["cifar10"] if quick else ["imagenet"] * (imagenet == "train") + VP:
        run, cfg = runs / f"vp-{d}", str(ROOT / f"configs/vp/{d}.yaml")
        base = runs / f"vp-{d}-baseline"
        a = Job(f"vp-{d}-variants", ["train", cfg, *extra["vp"]], dataset(d), run / "history.json")
        b = Job(f"vp-{d}-baseline", ["train", cfg, "--baseline", *extra["vp"]], [f"data-{d}"],
                base / "history.json")
        jobs += [a, b, Job(f"vp-{d}-evaluate", ["evaluate", str(run)], [a.name, b.name],
                           run / "report.md")]
    return jobs


def fetch_weights(runs: Path, url: str) -> None:
    if (runs / "vp-imagenet-2023" / "variants" / "vim7.keras").exists():
        return
    print(f"fetching the 2023 ImageNet weights from {url}", flush=True)
    with urllib.request.urlopen(url) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        t.extractall(runs, filter="data")


def gpus() -> dict[str, int]:
    """Visible GPUs and their memory in MB."""
    if not shutil.which("nvidia-smi"):
        return {}
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total",
                        "--format=csv,noheader,nounits"], capture_output=True, text=True)
    rows = [line.split(", ") for line in r.stdout.splitlines()] if r.returncode == 0 else []
    return {i: int(mb) for i, mb in rows}


def jobs_per_gpu(memory_mb: list[int], count: int) -> int:
    """About 9 GB of GPU memory and 12 GB of RAM per job; at most 5."""
    ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1e9
    return max(1, min(5, min(memory_mb, default=0) // 9000, int(ram / 12 / count)))


def run_jobs(jobs: list[Job], slots: list[str], runs: Path, env: dict, stagger: float) -> set[str]:
    """Run all jobs, several at a time. Returns the names of those that failed."""
    log_dir = runs / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    done = {j.name for j in jobs if j.done_file and j.done_file.exists()}
    failed: set[str] = set()
    running: dict[str, tuple[subprocess.Popen, str, float]] = {}
    waiting = [j for j in jobs if j.name not in done]
    print(f"{len(done)} jobs already done, {len(waiting)} to run", flush=True)
    while waiting or running:
        for name, (proc, gpu, t0) in list(running.items()):
            if proc.poll() is None:
                continue
            del running[name]
            slots.append(gpu)
            (done if proc.returncode == 0 else failed).add(name)
            state = "done" if proc.returncode == 0 else f"FAILED, see {log_dir / name}.log"
            print(f"{time.strftime('%H:%M:%S')} {name}: {state} "
                  f"after {(time.time() - t0) / 60:.0f} min", flush=True)
        for j in [j for j in waiting if failed & set(j.needs)]:
            failed.add(j.name)
            waiting.remove(j)
            print(f"{j.name}: skipped, a job it needs failed", flush=True)
        job = next((j for j in waiting if set(j.needs) <= done), None)
        if job is None or not slots:
            time.sleep(1)
            continue
        waiting.remove(job)
        gpu = max(set(slots), key=slots.count)  # the GPU with most free slots
        slots.remove(gpu)
        extra = ["--runs", str(runs)] if job.args[0] == "train" else []
        visible = "" if job.args[0] == "download" else gpu
        with open(log_dir / f"{job.name}.log", "w") as log:
            proc = subprocess.Popen(
                [sys.executable, "-m", "variant_parallelism.cli", *job.args, *extra],
                stdout=log, stderr=subprocess.STDOUT, env={**env, "CUDA_VISIBLE_DEVICES": visible})
        running[job.name] = (proc, gpu, time.time())
        print(f"{time.strftime('%H:%M:%S')} {job.name}: started"
              f"{f' on GPU {visible}' if visible else ''}", flush=True)
        time.sleep(stagger)
    return failed


def finish(paper: str, runs: Path, env: dict, quick: bool) -> bool:
    """Everything that must not run next to other jobs: latency, model sizes, figures."""
    env, ok = {**env, "CUDA_VISIBLE_DEVICES": ""}, True

    def vp(*args):
        nonlocal ok
        with open(runs / "logs" / f"finish-{args[0]}.log", "a") as log:
            r = subprocess.run([sys.executable, "-m", "variant_parallelism.cli", *map(str, args)],
                               stdout=log, stderr=subprocess.STDOUT, env=env)
        ok &= r.returncode == 0
        print(f"{' '.join(map(str, args[:2]))}: {'done' if r.returncode == 0 else 'FAILED'}",
              flush=True)

    if not (runs / "model-sizes.json").exists():
        vp("sizes", "--out", runs / "model-sizes.json")
    if paper == "vp":
        d = "cifar10" if quick else "food101"  # Table VI uses the Food-101 models
        for run in (runs / f"vp-{d}", runs / f"vp-{d}-baseline"):
            out = runs / f"bench-{run.name.removeprefix('vp-')}.json"
            if (run / "history.json").exists() and not out.exists():
                vp("export", run, "--quant", "float32")
                vp("bench", run / "tflite-float32" / "manifest.json", "--out", out)
    out = runs / "figures" / paper
    vp("figures", paper, "--runs", runs, "--out", out,
       *(["--note", "QUICK CHECK, NOT RESULTS"] if quick else []))
    if ok:
        print(f"\nfigures and tables: {out}")
    return ok


def main():
    p = argparse.ArgumentParser(prog="reproduce.sh", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("paper", choices=("vp", "vip"))
    p.add_argument("--quick", action="store_true", help="CIFAR-10 only, 2 steps per epoch")
    p.add_argument("--imagenet", choices=("auto", "weights", "train", "off"), default="auto")
    p.add_argument("--gpus", help="comma-separated, default: all")
    p.add_argument("--jobs-per-gpu", type=int, help="default: from GPU memory and RAM")
    p.add_argument("--runs", type=Path, default=os.environ.get("VP_RUNS", ROOT / "runs"))
    p.add_argument("--data", type=Path, default=os.environ.get("VP_DATA", ROOT / "data"))
    p.add_argument("--only", nargs="+", default=[""], metavar="PREFIX",
                   help="run only jobs whose name starts like this")
    p.add_argument("--stagger", type=float, default=5, help="seconds between job starts")
    p.add_argument("--weights-url", default=os.environ.get("VP_WEIGHTS_URL", WEIGHTS_URL))
    p.add_argument("--dry-run", action="store_true", help="list the jobs and stop")
    a = p.parse_args()
    runs, data = a.runs.resolve() / ("quick" if a.quick else ""), a.data.resolve()

    found = gpus()
    ids = a.gpus.split(",") if a.gpus else list(found)
    if not ids and not (a.quick or a.dry_run):
        raise SystemExit("no NVIDIA GPU found. Full training on a CPU would take months; "
                         "use --quick to check the setup.")
    per_gpu = a.jobs_per_gpu or jobs_per_gpu([found[i] for i in ids if i in found],
                                             max(1, len(ids)))
    slots = (ids or [""]) * per_gpu

    imagenet = "off" if a.quick else a.imagenet
    splits = prepared(data, "imagenet2012")
    manual = data / "downloads" / "manual"
    have_val = "validation" in splits or (manual / "ILSVRC2012_img_val.tar").exists()
    if imagenet == "auto":
        imagenet = "weights" if a.paper == "vp" and have_val else "off"
        if imagenet == "off":
            print("ImageNet: skipped, its panels stay empty (docs/datasets.md)")
    elif imagenet == "weights" and a.paper == "vip":
        raise SystemExit("there are no released VIP weights for ImageNet; use --imagenet train")
    elif imagenet == "weights" and not have_val:
        raise SystemExit(f"put ILSVRC2012_img_val.tar into {manual}")
    elif imagenet == "train" and not (have_val and (
            "train" in splits or (manual / "ILSVRC2012_img_train.tar").exists())):
        raise SystemExit(f"put ILSVRC2012_img_train.tar and ILSVRC2012_img_val.tar into {manual}")

    jobs = [j for j in plan(a.paper, runs, data, max(1, len(slots)), a.quick, imagenet)
            if j.name.startswith(tuple(a.only))]
    names = {j.name for j in jobs}
    for j in jobs:
        j.needs = [n for n in j.needs if n in names]
    print(f"{a.paper}: {len(jobs)} jobs, GPUs {','.join(ids) or 'none'}, {per_gpu} jobs per GPU, "
          f"data {data}, runs {runs}", flush=True)
    if a.dry_run:
        for j in jobs:
            print(f"  {j.name}{' (done)' if j.done_file and j.done_file.exists() else ''}")
        return
    runs.mkdir(parents=True, exist_ok=True)
    if imagenet == "weights" and "vp-imagenet-2023-evaluate" in names:
        fetch_weights(runs, a.weights_url)
    env = {**os.environ, "VP_DATA": str(data), "TF_FORCE_GPU_ALLOW_GROWTH": "true",
           "TF_CPP_MIN_LOG_LEVEL": "2"}
    failed = run_jobs(jobs, slots, runs, env, a.stagger)
    ok = finish(a.paper, runs, env, a.quick)
    if failed:
        print(f"{len(failed)} jobs failed: {' '.join(sorted(failed))}")
    sys.exit(bool(failed) or not ok)


if __name__ == "__main__":
    main()
