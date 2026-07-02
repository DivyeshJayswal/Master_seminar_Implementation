"""Run and evaluate Anytime Multi-start Greedy on a paper benchmark scale."""
from __future__ import annotations

import argparse
import csv
import logging
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from planar_stories.generators import benchmark
from .solver import anytime_snapshots


DEFAULT_BUDGETS = [0.1, 1.0, 5.0]


FIELDS = [
    "cls",
    "iid",
    "nV",
    "nE",
    "algo",
    "mu",
    "runtime",
    "status",
    "attempts",
    "best_variant",
    "improvements",
]


def _algo_name(budget):
    return f"AT-AG-{budget:g}s"


def _comparison_methods(summary):
    anytime = sorted(
        [m for m in summary.method if str(m).startswith("AT-AG-")],
        key=lambda name: float(str(name).removeprefix("AT-AG-").removesuffix("s")),
    )
    return ["Best-Original-AG"] + anytime


def _completed_keys(path: Path):
    if not path.exists() or path.stat().st_size == 0:
        return set()
    out = set()
    with path.open("r", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            out.add((row["cls"], row["iid"], row["algo"]))
    return out


def _paths(scale):
    scale_key = scale.replace("-", "_")
    outdir = ROOT / "results" / f"anytime_multistart_{scale_key}"
    return {
        "outdir": outdir,
        "results": outdir / f"anytime_results_{scale}.csv",
        "comparison": outdir / "comparison_summary.csv",
        "baseline": ROOT / "results" / f"results_{scale}.csv",
        "log": outdir / f"anytime_{scale}.log",
        "metadata": outdir / "run_metadata.json",
    }


def _setup_logger(log_path):
    logger = logging.getLogger("anytime_multistart")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)
    return logger


def run_anytime(scale, budgets):
    paths = _paths(scale)
    paths["outdir"].mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(paths["log"])
    instances = list(benchmark(scale))
    completed = _completed_keys(paths["results"])
    need_header = not paths["results"].exists() or paths["results"].stat().st_size == 0
    metadata = {
        "scale": scale,
        "budgets_seconds": budgets,
        "instances": len(instances),
        "results_csv": str(paths["results"]),
        "baseline_csv": str(paths["baseline"]),
        "log": str(paths["log"]),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "resume_completed_rows": len(completed),
        "phase1a_policy": "included only when |V(X)| <= 120",
        "seed_rule": "seed = 1009 + 1-based instance index",
    }
    paths["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Anytime run metadata: %s", json.dumps(metadata, sort_keys=True))

    with paths["results"].open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if need_header:
            writer.writeheader()
            fh.flush()
            os.fsync(fh.fileno())

        t0 = time.time()
        for index, (cls, iid, X) in enumerate(instances, start=1):
            names = {_algo_name(b) for b in budgets}
            if all((cls, iid, name) in completed for name in names):
                logger.info("[%d/%d] SKIP %s/%s already complete", index, len(instances), cls, iid)
                continue

            logger.info(
                "[%d/%d] START %s/%s |V(X)|=%d |E(X)|=%d budgets=%s",
                index, len(instances), cls, iid, X.number_of_nodes(), X.number_of_edges(), budgets,
            )
            snapshots = anytime_snapshots(
                X,
                budgets=budgets,
                seed=1009 + index,
                include_phase1a_small=True,
                phase1a_max_nodes=120,
            )
            row_summaries = []
            for budget in budgets:
                name = _algo_name(budget)
                if (cls, iid, name) in completed:
                    continue
                result = snapshots[float(budget)]
                writer.writerow({
                    "cls": cls,
                    "iid": iid,
                    "nV": X.number_of_nodes(),
                    "nE": X.number_of_edges(),
                    "algo": name,
                    "mu": result.mu,
                    "runtime": result.runtime,
                    "status": "ok",
                    "attempts": result.attempts,
                    "best_variant": result.best_variant,
                    "improvements": json.dumps(result.improvements),
                })
                row_summaries.append(
                    f"{name}:mu={result.mu},attempts={result.attempts},"
                    f"best={result.best_variant},runtime={result.runtime:.3f}s"
                )
            fh.flush()
            os.fsync(fh.fileno())
            elapsed = time.time() - t0
            logger.info(
                "[%d/%d] DONE %s/%s eta %.1f min; %s",
                index,
                len(instances),
                cls,
                iid,
                (elapsed / index) * (len(instances) - index) / 60,
                "; ".join(row_summaries),
            )


def _prepare_method_table(baseline: pd.DataFrame, anytime: pd.DataFrame):
    baseline = baseline.copy()
    anytime = anytime.copy()
    baseline["runtime"] = pd.to_numeric(baseline["runtime"], errors="coerce")
    anytime["runtime"] = pd.to_numeric(anytime["runtime"], errors="coerce")
    baseline["mu"] = pd.to_numeric(baseline["mu"], errors="coerce")
    anytime["mu"] = pd.to_numeric(anytime["mu"], errors="coerce")

    heur = baseline[baseline.algo != "ILP"].copy()
    methods = []

    for algo, group in heur.groupby("algo"):
        methods.append(group[["cls", "iid", "algo", "mu", "runtime"]])

    best_rows = []
    for key, group in heur.groupby(["cls", "iid"]):
        ok = group[group.mu.notna()]
        if ok.empty:
            continue
        best_rows.append({
            "cls": key[0],
            "iid": key[1],
            "algo": "Best-Original-AG",
            "mu": ok.mu.max(),
            "runtime": ok.runtime.sum(),
        })
    methods.append(pd.DataFrame(best_rows))
    methods.append(anytime[["cls", "iid", "algo", "mu", "runtime"]])
    return pd.concat(methods, ignore_index=True)


def make_comparison_assets(scale):
    paths = _paths(scale)
    if not paths["baseline"].exists():
        raise FileNotFoundError(
            f"baseline results not found: {paths['baseline']}. "
            f"Run scripts/run_experiments.py {scale} first."
        )
    baseline = pd.read_csv(paths["baseline"])
    anytime = pd.read_csv(paths["results"])
    methods = _prepare_method_table(baseline, anytime)

    ilp_opt = baseline[(baseline.algo == "ILP") & (baseline.status == "optimal")][["cls", "iid", "mu"]]
    ilp_opt = ilp_opt.rename(columns={"mu": "opt_mu"})
    methods_opt = methods.merge(ilp_opt, on=["cls", "iid"], how="inner")
    methods_opt = methods_opt[methods_opt.opt_mu > 0].copy()
    methods_opt["ratio"] = methods_opt.mu / methods_opt.opt_mu

    best_ag = methods[methods.algo == "Best-Original-AG"][["cls", "iid", "mu"]]
    best_ag = best_ag.rename(columns={"mu": "best_ag_mu"})
    methods_vs_best = methods.merge(best_ag, on=["cls", "iid"], how="left")
    methods_vs_best["delta_best_ag"] = methods_vs_best.mu - methods_vs_best.best_ag_mu

    rows = []
    for algo, group in methods.groupby("algo"):
        opt_group = methods_opt[methods_opt.algo == algo]
        cmp_group = methods_vs_best[methods_vs_best.algo == algo]
        rows.append({
            "method": algo,
            "n": len(group),
            "avg_mu_all": group.mu.mean(),
            "avg_runtime": group.runtime.mean(),
            "median_runtime": group.runtime.median(),
            "avg_ratio_on_ilp_opt": opt_group.ratio.mean() * 100 if len(opt_group) else None,
            "pct_opt_on_ilp_opt": (opt_group.ratio >= 1 - 1e-9).mean() * 100 if len(opt_group) else None,
            "improved_vs_best_ag": (cmp_group.delta_best_ag > 0).sum(),
            "equal_best_ag": (cmp_group.delta_best_ag == 0).sum(),
            "worse_than_best_ag": (cmp_group.delta_best_ag < 0).sum(),
        })
    summary = pd.DataFrame(rows)
    order = [
        "AG-1a2a",
        "AG-1a2b",
        "AG-1b2a",
        "AG-1b2b",
        "AG-1c2a",
        "AG-1c2b",
        "Best-Original-AG",
        "AT-AG-0.1s",
        "AT-AG-1s",
        "AT-AG-5s",
        "AT-AG-30s",
    ]
    summary["order"] = summary.method.map({name: i for i, name in enumerate(order)}).fillna(999)
    summary = summary.sort_values(["order", "method"]).drop(columns=["order"])
    summary.to_csv(paths["comparison"], index=False)

    slide = summary[summary.method.isin(_comparison_methods(summary))].copy()
    slide.to_csv(paths["outdir"] / "comparison_table_slide.csv", index=False)

    _plot_quality(summary, paths["outdir"])
    _plot_improvements(summary, paths["outdir"])
    _plot_runtime_attempts(anytime, paths["outdir"])
    _write_readme(scale, summary, paths)


def _plot_quality(summary, outdir):
    sub = summary[summary.method.isin(_comparison_methods(summary))].copy()
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    colors = ["#64748b", "#2563eb", "#16a34a", "#dc2626", "#9333ea"][:len(sub)]
    ax.bar(sub.method, sub.avg_ratio_on_ilp_opt, color=colors)
    ax.set_ylabel("Avg. ratio to ILP optimum [%]")
    ax.set_title("Anytime Multi-start Quality")
    ax.set_ylim(0, 105)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(outdir / "01_quality_comparison.png", dpi=300)
    plt.close(fig)


def _plot_improvements(summary, outdir):
    methods = [m for m in _comparison_methods(summary) if m != "Best-Original-AG"]
    sub = summary[summary.method.isin(methods)].copy()
    x = range(len(sub))
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    ax.bar(x, sub.improved_vs_best_ag, label="improved", color="#16a34a")
    ax.bar(x, sub.equal_best_ag, bottom=sub.improved_vs_best_ag, label="equal", color="#64748b")
    bottom = sub.improved_vs_best_ag + sub.equal_best_ag
    ax.bar(x, sub.worse_than_best_ag, bottom=bottom, label="worse", color="#dc2626")
    ax.set_xticks(list(x), sub.method)
    ax.set_ylabel("Instances")
    ax.set_title("Comparison Against Best Original AG")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(outdir / "02_improvement_counts.png", dpi=300)
    plt.close(fig)


def _plot_runtime_attempts(anytime, outdir):
    anytime = anytime.copy()
    anytime["runtime"] = pd.to_numeric(anytime["runtime"], errors="coerce")
    anytime["attempts"] = pd.to_numeric(anytime["attempts"], errors="coerce")
    grouped = anytime.groupby("algo").agg(avg_runtime=("runtime", "mean"), avg_attempts=("attempts", "mean")).reset_index()
    grouped["order"] = grouped.algo.map(lambda name: float(str(name).removeprefix("AT-AG-").removesuffix("s")))
    grouped = grouped.sort_values("order")
    fig, ax1 = plt.subplots(figsize=(7.0, 3.6))
    ax1.bar(grouped.algo, grouped.avg_attempts, color="#2563eb")
    ax1.set_ylabel("Avg. attempts")
    ax1.set_title("Anytime Search Effort")
    ax1.tick_params(axis="x", rotation=20)
    ax2 = ax1.twinx()
    ax2.plot(grouped.algo, grouped.avg_runtime, color="#dc2626", marker="o")
    ax2.set_ylabel("Avg. runtime [s]")
    fig.tight_layout()
    fig.savefig(outdir / "03_runtime_attempts.png", dpi=300)
    plt.close(fig)


def _write_readme(scale, summary, paths):
    best = summary[summary.method == "Best-Original-AG"].iloc[0]
    final = summary[summary.method == "AT-AG-5s"].iloc[0]
    text = f"""# Anytime Multi-start Greedy Evaluation

Source benchmark: `{scale}`

Baseline results: `{paths["baseline"]}`

Anytime results: `{paths["results"]}`

The anytime solver repeatedly runs randomized Advanced Greedy starts and keeps
the story with the largest minimum frame size `mu`. The budget rows are
snapshots from one cumulative run per instance, up to the largest requested
budget.

Main comparison:

- Best original AG average ratio on ILP-optimal instances: {best.avg_ratio_on_ilp_opt:.2f}%
- AT-AG-5s average ratio on ILP-optimal instances: {final.avg_ratio_on_ilp_opt:.2f}%
- AT-AG-5s improved over the best original AG on {int(final.improved_vs_best_ag)} instances
- AT-AG-5s matched the best original AG on {int(final.equal_best_ag)} instances
- AT-AG-5s was below the best original AG on {int(final.worse_than_best_ag)} instances

Files:

1. `{paths["results"].name}` - raw anytime runs.
2. `comparison_summary.csv` - original AG, best original AG, and anytime comparison.
3. `comparison_table_slide.csv` - compact table for presentation.
4. `01_quality_comparison.png` - average ratio to ILP optimum.
5. `02_improvement_counts.png` - improved/equal/worse against best original AG.
6. `03_runtime_attempts.png` - average attempts and runtime by budget.
7. `{paths["log"].name}` - detailed run log.
8. `run_metadata.json` - scale, budget, environment, and resume metadata.
"""
    (paths["outdir"] / "README.md").write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scale", default="paper-small", choices=["paper-small", "paper-medium", "paper"])
    parser.add_argument("--budgets", nargs="+", type=float, default=DEFAULT_BUDGETS)
    args = parser.parse_args()
    run_anytime(args.scale, args.budgets)
    make_comparison_assets(args.scale)
    print(f"Done. Assets written to {_paths(args.scale)['outdir']}")


if __name__ == "__main__":
    main()
