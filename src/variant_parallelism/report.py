"""Rebuild the papers' tables and figures from cached predictions. NumPy only."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

from .aggregate import aggregate, compress, decompress, payload_bytes, scale_factors, topm_accuracy
from .variants import get_variant

# Table V of the VP paper: baseline, then V1..V5 or V1..V7 (top-1 accuracy).
PAPER_TABLE_V = {
    "cifar10": [95.16, 91.76, 93.07, 93.81, 94.43, 94.62],
    "mnist": [99.37, 99.38, 99.41, 99.41, 99.42, 99.46],
    "cifar100": [80.51, 69.62, 73.57, 74.46, 74.67, 75.20],
    "svhn": [95.52, 93.81, 95.16, 95.34, 95.89, 95.91],
    "fashion_mnist": [94.41, 93.38, 94.16, 94.60, 94.67, 94.55],
    "food101": [79.68, 58.78, 65.35, 70.13, 71.43, 74.23, 74.64, 75.79],
    "imagenet": [67.5, 48.8, 54.7, 57.9, 61.0, 62.25, 63.2, 64.9],
}
# Figure 5: ensemble top-1 for each k.
PAPER_FIG_5 = {
    "cifar10": {1: 95.61, 2: 95.74, 5: 95.85, 10: 95.9},
    "cifar100": {1: 79.23, 2: 79.94, 5: 80.0, 10: 80.08, 20: 80.22, 50: 80.3, 100: 80.56},
    "food101": {1: 76.91, 2: 77.62, 5: 77.76, 25: 77.92, 50: 78.0, 101: 78.09},
    "imagenet": {1: 68.5, 2: 69.0, 5: 69.0, 10: 69.0, 100: 69.05, 1000: 69.1},
}
PAPER_FIG_5_TOPM = {  # top-2 for CIFAR-10, top-5 otherwise
    "cifar10": {1: 99.05, 2: 98.84, 5: 98.86, 10: 98.95},
    "cifar100": {1: 99.32, 2: 96.04, 5: 95.76, 10: 95.84, 20: 95.72, 50: 96.03, 100: 95.92},
    "food101": {1: 98.98, 2: 94.14, 5: 93.87, 25: 93.61, 50: 93.89, 101: 93.56},
    "imagenet": {1: 93.1, 2: 88.0, 5: 88.0, 10: 88.0, 100: 88.0, 1000: 88.0},
}
# Table II: millions of multiply-accumulates.
PAPER_MACS = dict(zip(
    ["mobilenetv2", *(f"v{i}" for i in range(1, 8)), *(f"vim{i}" for i in range(1, 8))],
    [300, 10, 17, 27, 40, 54, 71, 112, 17, 30, 47, 69, 95, 125, 196], strict=True))
# Figures 2 to 4 of the VIP paper: (baseline B, ensemble E, teacher T), then Figures 1 and 5.
PAPER_VIP = {
    "cifar10": {"filter": (85.0, 90.8, 95.4), "crop": (85.0, 90.9, 95.4),
                "imbalance": (85.0, 90.0, 95.4)},
    "cifar100": {"filter": (76.8, 80.6, 83.6), "crop": (76.8, 81.6, 83.6),
                 "imbalance": (76.8, 81.6, 83.6)},
    "imagenet": {"filter": (64.1, 65.9, 70.5), "crop": (64.1, 65.6, 70.5),
                 "imbalance": (64.1, 65.6, 70.5)},
    "fig1": {"without": [45, 56.6, 72.4, 79.2, 87.5, 92.9, 94.6],
             "with": [50, 66, 82.3, 89, 93.5, 94.3, 94.9]},
    "fig5": {"without": [80.6, 72.3, 81.1, 73.1, 75.8, 75.6, 79, 80, 74.3, 79.2, 80.2],
             "with": [82.7, 75.9, 83, 74, 79.8, 78.6, 82.6, 85.1, 76.4, 81.5, 90]},
}


def ensemble(probs: np.ndarray, weights: np.ndarray, k: int) -> np.ndarray:
    """Exactly what the requester computes, for a whole test set. `probs` is (V, N, C)."""
    c = probs.shape[-1]
    if k < c:
        probs = np.stack([decompress(*compress(p, k), c) for p in probs])
    return aggregate(probs, weights)


def standard_error(accuracy: float, n: int) -> float:
    """Sampling error of an accuracy in percentage points."""
    p = accuracy / 100
    return float(100 * np.sqrt(p * (1 - p) / n))


def vp_report(names, probs, labels, dataset: str, k: int = 2, alpha: float = 2.0, top_m: int = 2,
              baseline: np.ndarray | None = None) -> dict:
    specs = [get_variant(n) for n in names]
    w = scale_factors(specs, alpha)
    v, n, c = probs.shape
    sent = np.stack([decompress(*compress(p, k), c) for p in probs]) * w[:, None, None]

    def acc(members, m=1):
        return topm_accuracy(sent[list(members)].sum(0), labels, m)

    paper = PAPER_TABLE_V.get(dataset, [])
    single = {}
    for i, name in enumerate(names):
        single[name] = {"top1": topm_accuracy(probs[i], labels),
                        f"top{top_m}": topm_accuracy(probs[i], labels, top_m),
                        "paper_top1": paper[i + 1] if i + 1 < len(paper) else None}
    out = {"dataset": dataset, "num_test": n, "k": k, "top_m": top_m, "single": single}
    if baseline is not None:
        out["baseline"] = {"top1": topm_accuracy(baseline, labels),
                           f"top{top_m}": topm_accuracy(baseline, labels, top_m),
                           "paper_top1": paper[0] if paper else None}
    sweep = {}
    for kk in sorted({1, 2, 5, 10, 20, 50, 100, c} & set(range(1, c + 1))):
        e = ensemble(probs, w, kk)
        sweep[kk] = {"top1": topm_accuracy(e, labels),
                     f"top{top_m}": topm_accuracy(e, labels, top_m),
                     f"top{top_m}_keras_ties": topm_accuracy(e, labels, top_m, "keras"),
                     "bytes_per_node": payload_bytes(kk, c),
                     "paper_top1": PAPER_FIG_5.get(dataset, {}).get(kk)}
    out["k_sweep"] = sweep
    everyone = range(v)
    out["ensemble"] = {"top1": acc(everyone), f"top{top_m}": acc(everyone, top_m)}
    out["standard_error"] = standard_error(out["ensemble"]["top1"], n)
    subsets = {s: acc(s) for r in range(1, v + 1) for s in combinations(everyone, r)}
    out["subsets"] = {"+".join(names[i] for i in s): a for s, a in subsets.items()}
    out["leave_one_out"] = {names[i]: subsets[tuple(j for j in everyone if j != i)]
                            for i in everyone}
    out["alive"] = {r: {"mean": float(np.mean(a)), "worst": min(a), "best": max(a)}
                    for r in range(1, v + 1)
                    for a in [[x for s, x in subsets.items() if len(s) == r]]}
    return out


def vip_report(names, probs, labels, dataset: str, base_slice: int = 3) -> dict:
    table = dict(zip(names, probs, strict=True))

    def acc(p):
        return topm_accuracy(p, labels)

    out = {"dataset": dataset, "num_test": len(labels), "teacher": acc(table["teacher"]),
           "slices": {n: acc(p) for n, p in table.items() if n[0] == "s" and n[1:].isdigit()},
           "slices_no_kd": {n: acc(p) for n, p in table.items()
                            if n.endswith("-nokd") and n[1:-5].isdigit()},
           "ensembles": {}}
    for strategy in ("filter", "crop", "imbalance"):
        for suffix, title in (("", ""), ("-nokd", " without KD"), ("+view", " with view")):
            members = {}
            for n in names:
                if not n.startswith(f"s{base_slice}-{strategy}"):
                    continue
                stem = n.removesuffix("+view").removesuffix("-nokd")
                if suffix == "+view":
                    if "-nokd" not in n:
                        members[stem] = table.get(f"{stem}+view", table[stem])
                elif n == stem + suffix:
                    members[stem] = table[n]
            if len(members) < 2 or (suffix == "+view" and strategy == "imbalance"):
                continue
            single = [acc(p) for p in members.values()]
            e = acc(aggregate(np.stack(list(members.values()))))
            out["ensembles"][strategy + title] = {
                "members": single, "ensemble": e, "standard_error": standard_error(e, len(labels)),
                "paper_B_E_T": PAPER_VIP.get(dataset, {}).get(strategy) if not suffix else None}
    return out


def _fmt(x) -> str:
    return "–" if x is None else f"{x:.2f}"


def vp_markdown(r: dict) -> str:
    m = f"top{r['top_m']}"
    lines = [f"## {r['dataset']}", "",
             f"{r['num_test']} test images; sampling error of the ensemble "
             f"±{r['standard_error']:.2f} points (one standard error).", "",
             f"| model | top-1 | paper | difference | {m.replace('top', 'top-')} |",
             "|---|---|---|---|---|"]
    rows = ([("MobileNetV2", r["baseline"])] if "baseline" in r else []) + list(r["single"].items())
    for name, x in rows:
        diff = None if x["paper_top1"] is None else x["top1"] - x["paper_top1"]
        lines.append(f"| {name} | {x['top1']:.2f} | {_fmt(x['paper_top1'])} | "
                     f"{'–' if diff is None else f'{diff:+.2f}'} | {x[m]:.2f} |")
    e, p = r["ensemble"], r["k_sweep"].get(r["k"], {}).get("paper_top1")
    diff = "–" if p is None else f"{e['top1'] - p:+.2f}"
    lines.append(f"| **all variants, k={r['k']}** | **{e['top1']:.2f}** | {_fmt(p)} | "
                 f"{diff} | {e[m]:.2f} |")
    lines += ["", "Compression (Fig. 5):", "",
              f"| k | bytes per node | top-1 | paper | {m} | {m}, ties counted as hits |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {k} | {x['bytes_per_node']} | {x['top1']:.2f} | {_fmt(x['paper_top1'])} | "
              f"{x[m]:.2f} | {x[m + '_keras_ties']:.2f} |" for k, x in r["k_sweep"].items()]
    lines += ["", "Leaving one variant out (Fig. 7):", "", "| without | top-1 | change |",
              "|---|---|---|"]
    lines += [f"| {n} | {a:.2f} | {a - e['top1']:+.2f} |" for n, a in r["leave_one_out"].items()]
    lines += ["", "Variants still alive (Section IV-G):", "",
              "| alive | mean top-1 | worst case | best case |", "|---|---|---|---|"]
    lines += [f"| {n} | {a['mean']:.2f} | {a['worst']:.2f} | {a['best']:.2f} |"
              for n, a in r["alive"].items()]
    return "\n".join(lines) + "\n"


def vip_markdown(r: dict) -> str:
    lines = [f"## {r['dataset']} (VIP)", "", f"Teacher: {r['teacher']:.2f}", ""]
    if r["slices"]:
        lines += ["| slice | with KD | without KD |", "|---|---|---|"]
        lines += [f"| {n} | {a:.2f} | {_fmt(r['slices_no_kd'].get(n + '-nokd'))} |"
                  for n, a in r["slices"].items()]
    lines += ["", "| strategy | members (min / mean / max) | ensemble | paper |",
              "|---|---|---|---|"]
    for name, x in r["ensembles"].items():
        s, p = x["members"], x["paper_B_E_T"]
        lines.append(f"| {name} | {min(s):.2f} / {np.mean(s):.2f} / {max(s):.2f} | "
                     f"**{x['ensemble']:.2f}** ± {x['standard_error']:.2f} | "
                     f"{_fmt(p[1] if p else None)} |")
    return "\n".join(lines) + "\n"


def write(report: dict, out: str | Path) -> Path:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    text = vip_markdown(report) if "teacher" in report else vp_markdown(report)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (out / "report.md").write_text(text)
    return out / "report.md"
