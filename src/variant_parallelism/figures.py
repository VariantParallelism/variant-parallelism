"""Draw the papers' figures and tables from `report.json` files. Needs only matplotlib.

VP: Fig. 5, 6, 7 and Tables II, V, VI. VIP: Fig. 1 to 5 and Table I. The remaining figures of the
papers are drawings without measurements. Our values are filled, the paper's hollow. A panel whose
experiment was not run says so, and VIP Fig. 4 is only drawn after a run on ImageNet.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .report import PAPER_FIG_5, PAPER_FIG_5_TOPM, PAPER_MACS, PAPER_TABLE_V, PAPER_VIP  # noqa: E402

PURPLE, BLUE, ORANGE = "#32127A", "#0067A5", "#D99058"
PALE, INK, MUTED, GRID = "#91A3B0", "#191919", "#4A4A4A", "#E4E4E4"
TITLES = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "food101": "Food-101",
          "imagenet": "ImageNet", "mnist": "MNIST", "fashion_mnist": "Fashion-MNIST",
          "svhn": "SVHN"}
FOUR = ("cifar10", "cifar100", "food101", "imagenet")
STYLE = {"font.size": 9, "axes.titlesize": 10, "axes.edgecolor": INK, "axes.linewidth": 1,
         "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
         "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
         "lines.linewidth": 1.5, "lines.markersize": 5, "pdf.fonttype": 42, "savefig.dpi": 200}


def _load(runs: Path, paper: str) -> dict[str, dict]:
    """Reports by dataset. A retrained ImageNet run wins over the 2023 weights."""
    out = {}
    for f in sorted(runs.glob(f"{paper}-*/report.json"), key=lambda f: len(f.parent.name),
                    reverse=True):
        r = json.loads(f.read_text())
        if f.parent.name.removeprefix(f"{paper}-") in (r["dataset"], "imagenet-2023"):
            out[r["dataset"]] = r
    return out


def _missing(ax, title):
    ax.set_title(title)
    ax.text(0.5, 0.5, "not run", ha="center", va="center", color=MUTED, transform=ax.transAxes)
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(False)


def _save(fig, out: Path, name: str, note: str):
    if note:
        fig.text(0.5, 0.5, note, ha="center", va="center", fontsize=26, color=MUTED, alpha=0.35,
                 rotation=20)
    for ax in fig.axes:
        if ax.spines["left"].get_visible():                       # arrowheads on both axes
            for x, y, head in ((1, 0, ">"), (0, 1, "^")):
                ax.plot(x, y, head, color=INK, ms=4, transform=ax.transAxes, clip_on=False)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)


def _span(ax, values, least: float):
    """An axis of at least `least` points, so that small differences look small."""
    low, high = min(values), max(values)
    room = max(least - (high - low), 0.16 * (high - low)) / 2
    top = min(high + room, 100.2)
    bottom = min(low - room, top - least)
    ax.set_ylim(bottom, top)
    ax.set_yticks([t for t in ax.get_yticks() if bottom <= t <= top - 0.04 * (top - bottom)])


def _paper_marks(ax, x, y, label="paper", ls="none"):
    ax.plot(x, y, "o", mfc="white", mec=INK, mew=1.1, ms=4.5, ls=ls, lw=1, color=MUTED, label=label,
            zorder=4)


def fig5(reports, out, note=""):
    """Top-m counts ties as hits, as in the paper. The reports also have the strict numbers."""
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.6), layout="constrained")
    for (top, low), d in zip(axes.T, FOUR, strict=True):
        if d not in reports:
            _missing(top, TITLES[d])
            _missing(low, "")
            continue
        r = reports[d]
        m, sweep = f"top{r['top_m']}", {int(k): v for k, v in r["k_sweep"].items()}
        ks = sorted(sweep)
        for ax, key, paper, least in ((top, "top1", PAPER_FIG_5[d], 4),
                                      (low, m + "_keras_ties", PAPER_FIG_5_TOPM[d], 4)):
            ours = [sweep[k][key] for k in ks]
            ax.plot(ks, ours, "-o", color=PURPLE, label="our run")
            _paper_marks(ax, *zip(*paper.items(), strict=True), ls="--")
            _span(ax, [*ours, *paper.values()], least)
            ticks = [k for k in (1, 2, 5, 10, 100, 1000) if k <= max(ks)]
            ax.set_xscale("log")
            ax.set_xticks(ticks, [str(k) for k in ticks])
            ax.minorticks_off()
        top.set(title=TITLES[d], ylabel="top-1 accuracy (%)")
        low.set(xlabel="k in compression", ylabel=f"top-{r['top_m']} accuracy (%)")
    handles = next((ax.get_legend_handles_labels() for ax in axes[1] if ax.lines), None)
    if handles:
        fig.legend(*handles, loc="outside lower center", ncols=2)
    _save(fig, out, "fig5", note)


def _macs(name: str) -> float:
    return PAPER_MACS[name]


def _baseline(ax, r, d):
    if "baseline" in r:
        ax.plot(_macs("mobilenetv2"), r["baseline"]["top1"], "D", color=ORANGE, ms=6, ls="none",
                label="MobileNetV2, our run", zorder=3)
    ax.plot(_macs("mobilenetv2"), PAPER_TABLE_V[d][0], "D", mfc="white", mec=INK, mew=1.1, ms=6,
            ls="none", label="MobileNetV2, paper", zorder=4)


def fig6(reports, out, note=""):
    """Consecutive variants, as in the paper. The reports have every combination."""
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), layout="constrained")
    for ax, d in zip(axes, FOUR, strict=True):
        if d not in reports:
            _missing(ax, TITLES[d])
            continue
        r = reports[d]
        names = list(r["single"])
        n = len(names)
        x = {(i, j): sum(map(_macs, names[i:j])) / (j - i) for i in range(n)
             for j in range(i + 1, n + 1)}
        y = {(i, j): r["subsets"]["+".join(names[i:j])] for i, j in x}
        for size, color, marker, name in ((1, PALE, "o", "one variant"),
                                          (2, BLUE, "s", "consecutive variants")):
            some = [s for s in x if min(s[1] - s[0], 2) == size and s != (0, n)]
            ax.plot([x[s] for s in some], [y[s] for s in some], marker, color=color, mec="white",
                    mew=0.5, ms=6, label=name)
        ax.plot(x[0, n], y[0, n], "o", color=PURPLE, mec="white", mew=0.5, ms=9,
                label=f"all variants (k = {r['k']})", zorder=3)
        _baseline(ax, r, d)
        for i in (0, 1, n - 1):
            ax.annotate(f"V{i + 1}", (x[i, i + 1], y[i, i + 1]), xytext=(6, -3),
                        textcoords="offset points", fontsize=8, color=MUTED)
        ax.annotate(f"V1 to V{n}", (x[0, n], y[0, n]), xytext=(-5, 8), textcoords="offset points",
                    ha="left", fontsize=8, color=PURPLE)
        ax.annotate("better", (0.56, 0.42), (0.9, 0.16), xycoords="axes fraction", color=MUTED,
                    ha="center", va="center", arrowprops={"arrowstyle": "-|>", "color": MUTED})
        ax.set(title=TITLES[d], xlabel="average MACs per device (M)", xlim=(0, 330))
        ax.margins(y=0.14)
    axes[0].set_ylabel("top-1 accuracy (%)")
    handles = max((ax.get_legend_handles_labels() for ax in axes), key=lambda h: len(h[0]))
    if handles[0]:
        fig.legend(*handles, loc="outside lower center", ncols=5)
    _save(fig, out, "fig6", note)


def fig7(reports, out, note=""):
    """Same data as the paper's scatter plot, with one column per missing variant."""
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.7), layout="constrained")
    for ax, d in zip(axes, FOUR, strict=True):
        if d not in reports:
            _missing(ax, TITLES[d])
            continue
        r = reports[d]
        full, without = r["ensemble"]["top1"], [*r["leave_one_out"].values()]
        x = range(1, len(without) + 1)
        base = [r["baseline"]["top1"]] if "baseline" in r else []
        ax.axhline(full, color=PURPLE, lw=1, ls=":")
        for b in base:
            ax.axhline(b, color=ORANGE, ls="--", label="MobileNetV2")
        ax.plot(0, full, "o", color=PURPLE, ms=8, label="all variants")
        ax.plot(x, without, "s", color=BLUE, ms=6, label="without one variant")
        ax.set_xticks([0, *x], ["all", *(f"V{i}" for i in x)])
        ax.set(title=TITLES[d], xlabel="missing variant", xlim=(-0.6, len(without) + 0.6))
        ax.grid(axis="x", visible=False)
        _span(ax, [full, *without, *base], 4)
    axes[0].set_ylabel("top-1 accuracy (%)")
    handles = max((ax.get_legend_handles_labels() for ax in axes), key=lambda h: len(h[0]))
    if handles[0]:
        fig.legend(*handles, loc="outside lower center", ncols=3)
    _save(fig, out, "fig7", note)


def _bars(ax, x, y, color, label=None, width=0.6):
    ax.bar(x, y, width, color=color, label=label, edgecolor="white", linewidth=1)


def _finish_bars(ax, xs, ys, colors):
    """The axis starts at zero, and the values are at the foot of the bars."""
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    for x, y, color in zip(xs, ys, colors, strict=True):
        ax.annotate(f"{y:.1f}", (x, 0), xytext=(0, 4), textcoords="offset points", ha="center",
                    va="bottom", rotation=90, fontsize=8, zorder=5,
                    color="white" if color in (BLUE, PURPLE) else INK)


def _pairs(ax, without, with_kd, paper_without, paper_with, labels):
    x = range(len(labels))
    for side, ys, paper, color, name in ((-0.2, without, paper_without, PALE, "without KD"),
                                         (0.2, with_kd, paper_with, BLUE, "with KD")):
        xs = [i + side for i in x]
        _bars(ax, xs, ys, color, name, 0.4)
        _paper_marks(ax, xs, paper, "paper" if side > 0 else None)
    n = len(labels)
    _finish_bars(ax, [i + side for side in (-0.2, 0.2) for i in x], [*without, *with_kd],
                 [PALE] * n + [BLUE] * n)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("test accuracy (%)")


def vip_fig1(reports, out, note=""):
    fig, ax = plt.subplots(figsize=(5, 2.8), layout="constrained")
    r = reports.get("cifar10")
    if r and r["slices_no_kd"]:
        ids = [n for n in r["slices"] if f"{n}-nokd" in r["slices_no_kd"]]
        paper = PAPER_VIP["fig1"]
        _pairs(ax, [r["slices_no_kd"][f"{n}-nokd"] for n in ids], [r["slices"][n] for n in ids],
               [paper["without"][int(n[1:]) - 1] for n in ids],
               [paper["with"][int(n[1:]) - 1] for n in ids], [f"V{n[1:]}" for n in ids])
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
        ax.set_title("ResNet50 slices on CIFAR-10")
    else:
        _missing(ax, "ResNet50 slices on CIFAR-10")
    _save(fig, out, "fig1", note)


def vip_strategies(reports, out, number: int, dataset: str, note=""):
    """Figures 2 to 4: members, single model without diversity (B), ensemble (E), teacher (T)."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), layout="constrained",
                             width_ratios=(8, 11, 13))
    r = reports.get(dataset)
    for ax, (key, title) in zip(axes, (("filter", "filter-based"), ("crop", "crop-based"),
                                       ("imbalance", "class-imbalanced")), strict=True):
        if not r or key not in r["ensembles"]:
            _missing(ax, f"{TITLES[dataset]}, {title}")
            continue
        e = r["ensembles"][key]
        n = len(e["members"])
        summary = [r["slices"]["s3"], e["ensemble"], r["teacher"]]
        paper = PAPER_VIP[dataset][key]
        _bars(ax, range(n), e["members"], BLUE, "variants")
        for i, (y, color, name) in enumerate(zip(summary, (PALE, PURPLE, ORANGE), (
                "B: single model", "E: ensemble", "T: teacher"), strict=True)):
            _bars(ax, [n + i], [y], color, name)
        _paper_marks(ax, [n, n + 1, n + 2], paper)
        _finish_bars(ax, range(n + 3), [*e["members"], *summary],
                     [BLUE] * n + [PALE, PURPLE, ORANGE])
        ax.set_xticks(range(n + 3), [*(f"V{i + 1}" for i in range(n)), "B", "E", "T"],
                      fontsize=8)
        ax.set(title=f"{TITLES[dataset]}, {title}", ylabel="accuracy (%)")
    handles = axes[2].get_legend_handles_labels()
    if handles[0]:
        fig.legend(*handles, loc="outside lower center", ncols=5)
    _save(fig, out, f"fig{number}", note)


def vip_fig5(reports, out, note=""):
    fig, ax = plt.subplots(figsize=(7, 2.8), layout="constrained")
    e = reports.get("cifar10", {}).get("ensembles", {})
    title = "Class-imbalanced variants of V3 on CIFAR-10"
    if "imbalance" in e and "imbalance without KD" in e:
        a, b, paper = e["imbalance without KD"], e["imbalance"], PAPER_VIP["fig5"]
        _pairs(ax, [*a["members"], a["ensemble"]], [*b["members"], b["ensemble"]],
               paper["without"], paper["with"],
               [*(str(i + 1) for i in range(len(b["members"]))), "ensemble"])
        fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=3)
        ax.set(title=title, xlabel="variant")
    else:
        _missing(ax, title)
    _save(fig, out, "fig5", note)


def _row(cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(title, head, rows) -> str:
    return "\n".join([f"## {title}", "", _row(head), _row(["---"] * len(head)), *map(_row, rows),
                      ""])


def vp_tables(reports, runs: Path) -> str:
    parts = []
    sizes = runs / "model-sizes.json"
    if sizes.exists():
        rows = [(s["name"], f"{s['macs'] / 1e6:.1f}", PAPER_MACS[s["name"]],
                 f"{s['params'] / 1e6:.3f}") for s in json.loads(sizes.read_text())["vp"]]
        parts.append(_table("Table II: model characteristics",
                            ["model", "MACs (M)", "paper", "parameters (M)"], rows))
    rows = []
    for d in PAPER_TABLE_V:
        if d in reports:
            r = reports[d]
            base = f"{r['baseline']['top1']:.2f}" if "baseline" in r else "not run"
            cells = [base] + [f"{x['top1']:.2f}" for x in r["single"].values()]
            rows.append([TITLES[d], *(f"{c} ({p:.2f})" for c, p in zip(cells, PAPER_TABLE_V[d],
                                                                      strict=True)),
                         *["–"] * (8 - len(cells))])
    parts.append(_table("Table V: top-1 accuracy of single models, ours (paper)",
                        ["dataset", "MobileNetV2", *(f"V{i}" for i in range(1, 8))], rows))
    bench = [json.loads(f.read_text()) for f in sorted(runs.glob("bench-*.json"))]
    rows = {v["name"]: v for b in bench for v in b["variants"]}
    if "mobilenetv2" in rows:
        t0 = rows["mobilenetv2"]["median_ms"]
        parts.append(_table(
            f"Table VI: latency on this machine, one thread, {bench[0]['quant']}",
            ["model", "median ms", "p95 ms", "speedup", "MB"],
            [(n, f"{v['median_ms']:.2f}", f"{v['p95_ms']:.2f}", f"{t0 / v['median_ms']:.1f}x",
              f"{v['bytes'] / 1e6:.2f}") for n, v in rows.items()]))
    return "\n".join(parts)


def vip_tables(runs: Path) -> str:
    sizes = runs / "model-sizes.json"
    if not sizes.exists():
        return ""
    paper = {"teacher": (90, 23.5), **{f"s{i}": v for i, v in enumerate(
        [("0.4-0.5", 0.12), (3, 0.75), (12, 3.2), (21, 5.8), (35, 9.1), (58, 15.2), (76, 19.8)],
        1)}}
    rows = [(s["name"], f"{s['params'] * 4 / 2**20:.1f}", paper[s["name"]][0],
             f"{s['params'] / 1e6:.2f}", paper[s["name"]][1])
            for s in json.loads(sizes.read_text())["vip"]]
    return _table("Table I: model sizes on CIFAR-10",
                  ["model", "MB", "paper", "parameters (M)", "paper"], rows)


def draw(paper: str, runs: str | Path, out: str | Path, note: str = "") -> Path:
    runs, out = Path(runs), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reports = _load(runs, paper)
    if not reports:
        raise SystemExit(f"no {paper}-*/report.json in {runs}")
    with plt.rc_context(STYLE):
        if paper == "vp":
            for f in (fig5, fig6, fig7):
                f(reports, out, note)
            tables = vp_tables(reports, runs)
        else:
            vip_fig1(reports, out, note)
            for number, d in ((2, "cifar10"), (3, "cifar100"), (4, "imagenet")):
                if d == "imagenet" and d not in reports:
                    continue
                vip_strategies(reports, out, number, d, note)
            vip_fig5(reports, out, note)
            tables = vip_tables(runs)
    (out / "tables.md").write_text((f"**{note}**\n\n" if note else "") + tables)
    return out
