"""Train and evaluate everything in both papers, several jobs per GPU.

    python scripts/reproduce.py --gpus 0,1 --jobs-per-gpu 5
    python scripts/reproduce.py --only vp-cifar10 vip-cifar10

Finished jobs are skipped, so the script can simply be started again after an interruption.
Logs go to RUNS/logs. ImageNet is not included; see docs/reproduction.md.
"""

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VP = ["food101", "svhn", "cifar100", "cifar10", "fashion_mnist", "mnist"]  # longest first
VIP = ["cifar10", "cifar100"]


@dataclass
class Job:
    name: str
    args: list[str]
    needs: list[str] = field(default_factory=list)
    done_file: Path | None = None


def plan(runs: Path, shards: int) -> list[Job]:
    jobs = []
    for d in VIP:
        run, cfg = runs / f"vip-{d}", str(ROOT / f"configs/vip/{d}.yaml")
        teacher = Job(f"vip-{d}-teacher", ["train", cfg, "--teacher-only"],
                      done_file=run / "variants" / "teacher.keras")
        parts = [Job(f"vip-{d}-students{i}", ["train", cfg, "--shard", f"{i}/{shards}"],
                     [teacher.name]) for i in range(shards)]
        jobs += [teacher, *parts, Job(f"vip-{d}-evaluate", ["evaluate", str(run)],
                                      [p.name for p in parts], run / "report.md")]
    for d in VP:
        run, cfg = runs / f"vp-{d}", str(ROOT / f"configs/vp/{d}.yaml")
        a = Job(f"vp-{d}-variants", ["train", cfg], done_file=run / "history.json")
        b = Job(f"vp-{d}-baseline", ["train", cfg, "--baseline"],
                done_file=runs / f"vp-{d}-baseline" / "history.json")
        jobs += [a, b, Job(f"vp-{d}-evaluate", ["evaluate", str(run)], [a.name, b.name],
                           run / "report.md")]
    return jobs


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gpus", default="0")
    p.add_argument("--jobs-per-gpu", type=int, default=2)
    p.add_argument("--vip-shards", type=int, default=4)
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--data", default=os.environ.get("VP_DATA", str(ROOT / "data")))
    p.add_argument("--only", nargs="+", default=[""], help="prefixes of job names")
    p.add_argument("--stagger", type=float, default=15, help="seconds between job starts")
    a = p.parse_args()

    jobs = [j for j in plan(a.runs, a.vip_shards) if j.name.startswith(tuple(a.only))]
    log_dir = a.runs / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    done = {j.name for j in jobs if j.done_file and j.done_file.exists()}
    failed: set[str] = set()
    running: dict[str, tuple[subprocess.Popen, str, float]] = {}
    slots = a.gpus.split(",") * a.jobs_per_gpu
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
        blocked = [j for j in waiting if failed & set(j.needs)]
        for j in blocked:
            failed.add(j.name)
            waiting.remove(j)
            print(f"{j.name}: skipped, a job it needs failed", flush=True)
        job = next((j for j in waiting if set(j.needs) <= done), None)
        if job is None or not slots:
            time.sleep(2)
            continue
        waiting.remove(job)
        gpu = max(set(slots), key=slots.count)  # the GPU with most free slots
        slots.remove(gpu)
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "TF_FORCE_GPU_ALLOW_GROWTH": "true",
               "TF_CPP_MIN_LOG_LEVEL": "2"}
        runs = ["--runs", str(a.runs)] if job.args[0] == "train" else []
        with open(log_dir / f"{job.name}.log", "w") as log:
            proc = subprocess.Popen(
                [sys.executable, "-m", "variant_parallelism.cli", *job.args, *runs,
                 "--data", str(a.data)], stdout=log, stderr=subprocess.STDOUT, env=env)
        running[job.name] = (proc, gpu, time.time())
        print(f"{time.strftime('%H:%M:%S')} {job.name}: started on GPU {gpu}", flush=True)
        time.sleep(a.stagger)
    print(f"finished: {len(done)} done, {len(failed)} failed {sorted(failed) or ''}")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
