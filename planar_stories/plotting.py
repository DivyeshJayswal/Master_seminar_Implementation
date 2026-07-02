"""Reproduce the paper's figures and tables from results/results.csv.

Fig. 8  : crossing-graph sizes scatter (random graphs)
Fig. 9  : % instances solved optimally by the ILP vs time, per class
Fig. 10 : optimality gap vs number of crossings, per class
Table 2/4: %Opt, avg/min/max/SD approximation ratio per heuristic
Fig. 13 : heuristic runtimes vs number of crossings
Fig. 14a: tie-break filtering analysis for Variant 2b
Fig. 14b + Table 5: D(G) = mu_2b - mu_2a histograms + bootstrap CI
"""
from __future__ import annotations
from pathlib import Path
import random
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

CLASS_ORDER = ["random", "real", "caterpillars", "trees", "series-parallel", "planar"]
ALGO_ORDER = ["AG-1a2a", "AG-1a2b", "AG-1b2a", "AG-1b2b", "AG-1c2a", "AG-1c2b"]
ALGO_STYLE = {
    "AG-1a2a": ("#1f77b4", "o"),
    "AG-1a2b": ("#17becf", "s"),
    "AG-1b2a": ("#ff7f0e", "^"),
    "AG-1b2b": ("#d62728", "v"),
    "AG-1c2a": ("#2ca02c", "D"),
    "AG-1c2b": ("#9467bd", "P"),
}


def _set_research_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#d9dee8",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.75,
        "lines.linewidth": 1.4,
        "patch.edgecolor": "#334155",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def _ordered_classes(values):
    return [c for c in CLASS_ORDER if c in set(values)] + sorted(set(values) - set(CLASS_ORDER))


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig8_sizes(instances, path):
    _set_research_style()
    xs, ys = [], []
    for cls, _, X in instances:
        if cls == "random":
            xs.append(X.number_of_nodes()); ys.append(X.number_of_edges())
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    ax.scatter(xs, ys, marker="o", s=28, color="#2563eb",
               edgecolor="white", linewidth=0.4, alpha=0.85)
    ax.set_xlabel("Vertices of crossing graph\n(crossing edges in drawing)")
    ax.set_ylabel("Edges of crossing graph\n(edge crossings in drawing)")
    ax.set_title("Random Geometric Instances")
    _save(fig, path)


def fig9_solved(df, path):
    _set_research_style()
    ilp = df[df.algo == "ILP"]
    classes = _ordered_classes(ilp.cls.unique())
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.1), squeeze=False)
    max_runtime = pd.to_numeric(df.runtime, errors="coerce").max()
    xmax = max(float(max_runtime) if pd.notna(max_runtime) else 0.0, 1.0)
    for ax, cls in zip(axes.flat, classes):
        sub = ilp[ilp.cls == cls]
        total = len(sub)
        solved = sub[sub.status == "optimal"].sort_values("runtime")
        xs = [0] + list(solved.runtime) + [xmax]
        ys = [0] + list(100 * (pd.RangeIndex(1, len(solved) + 1)) / total)
        ys = ys + [ys[-1] if ys else 0]
        ax.step(xs, ys, where="post", color="#2563eb", linewidth=1.8)
        pct = 100 * len(solved) / total if total else 0
        ax.axhline(pct, color="#64748b", lw=0.8, linestyle=":")
        ax.set_title(cls); ax.set_ylim(0, 105); ax.set_xlim(left=0, right=xmax)
        ax.text(0.03 * xmax, min(pct + 4, 98), f"{pct:.1f}%", fontsize=8, color="#334155")
    for ax in axes.flat[len(classes):]:
        ax.axis("off")
    fig.supxlabel("Runtime [s]"); fig.supylabel("Instances solved optimally [%]")
    _save(fig, path)


def fig10_gap(df, path):
    _set_research_style()
    ilp = df[(df.algo == "ILP") & (df.gap.notna())]
    classes = _ordered_classes(ilp.cls.unique())
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.1), squeeze=False)
    for ax, cls in zip(axes.flat, classes):
        sub = ilp[ilp.cls == cls].sort_values("nE")
        optimal = sub[sub.status == "optimal"]
        nonoptimal = sub[sub.status != "optimal"]
        if not nonoptimal.empty:
            ax.scatter(nonoptimal.nE, 100 * nonoptimal.gap, marker="o", s=24,
                       color="#7c3aed", edgecolor="white", linewidth=0.35, alpha=0.82,
                       label="gap")
        if not optimal.empty:
            ax.scatter(optimal.nE, 100 * optimal.gap, marker="o", s=24,
                       color="#16a34a", edgecolor="white", linewidth=0.35, alpha=0.9,
                       label="optimal")
        ax.set_title(cls)
    for ax in axes.flat[len(classes):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 1.02))
    fig.supxlabel("Number of crossings"); fig.supylabel("ILP optimality gap [%]")
    _save(fig, path)


def fig10_gap_old(df, path):
    _set_research_style()
    ilp = df[df.algo == "ILP"]
    classes = _ordered_classes(ilp.cls.unique())
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.1), squeeze=False)
    for ax, cls in zip(axes.flat, classes):
        sub = ilp[ilp.cls == cls].sort_values("nE")
        ax.scatter(sub.nE, 100 * sub.gap.fillna(0), marker="o", s=24,
                   color="#7c3aed", edgecolor="white", linewidth=0.35, alpha=0.82)
        ax.set_title(cls)
    for ax in axes.flat[len(classes):]:
        ax.axis("off")
    fig.supxlabel("Number of crossings"); fig.supylabel("ILP optimality gap [%]")
    _save(fig, path)


def table_approx(df, path):
    """Tables 2 & 4: heuristics vs exact, on optimally solved instances."""
    ilp = df[(df.algo == "ILP") & (df.status == "optimal")][["cls", "iid", "mu"]]
    ilp = ilp.rename(columns={"mu": "opt"})
    rows = []
    heur = df[df.algo != "ILP"].merge(ilp, on=["cls", "iid"])
    heur = heur[heur.mu.notna() & (heur.opt > 0)]
    heur["ratio"] = heur.mu / heur.opt
    for scope, g in [("ALL", heur)] + list(heur.groupby("cls")):
        for algo, gg in g.groupby("algo"):
            rows.append(dict(scope=scope, algo=algo,
                             pct_opt=100 * (gg.ratio >= 1 - 1e-9).mean(),
                             n=len(gg),
                             avg=100 * gg.ratio.mean(),
                             mn=100 * gg.ratio.min(),
                             mx=100 * gg.ratio.max(),
                             sd=100 * gg.ratio.std(ddof=0)))
    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return out


def table_approx_latex(table, path, scope="ALL"):
    """Write a compact LaTeX table for the evaluation section."""
    sub = table[table.scope == scope].copy()
    sub = sub.sort_values("algo")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Variant & Opt. (\%) & Avg. ratio (\%) & Min--Max ratio (\%) & SD (\%) \\",
        r"\midrule",
    ]
    for _, row in sub.iterrows():
        lines.append(
            f"{row.algo} & {row.pct_opt:.1f} & {row.avg:.2f} & "
            f"{row.mn:.2f}--{row.mx:.2f} & {row.sd:.2f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\caption{Heuristic quality on instances solved optimally by the ILP. "
        r"The ratio is $\mu_{\mathrm{heuristic}}/\mu_{\mathrm{ILP}}$.}",
        r"\label{tab:heuristic-quality}",
        r"\end{table}",
        "",
    ])
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def fig13_runtime(df, path):
    _set_research_style()
    heur = df[(df.algo != "ILP") & df.runtime.notna()]
    classes = _ordered_classes(heur.cls.unique())
    fig, axes = plt.subplots(2, 3, figsize=(11.2, 6.3), squeeze=False)
    for ax, cls in zip(axes.flat, classes):
        for algo in ALGO_ORDER:
            g = heur[(heur.cls == cls) & (heur.algo == algo)]
            if g.empty:
                continue
            g = g.sort_values("nE")
            color, marker = ALGO_STYLE.get(algo, ("#334155", "o"))
            ax.scatter(g.nE, g.runtime, s=20, marker=marker, color=color,
                       alpha=0.78, linewidth=0.2, edgecolor="white", label=algo)
        ax.set_title(cls); ax.set_yscale("log")
        ax.set_xlabel("")
    for ax in axes.flat[len(classes):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, 1.02))
    fig.supxlabel("Number of crossings"); fig.supylabel("Runtime [s], log scale")
    _save(fig, path)


def fig14_tiebreak(instances, path_a, path_b, table_path, seed=0):
    _set_research_style()
    """Run AG-1c2a vs AG-1c2b on all instances; record tie filtering and
    D(G) = mu_2b - mu_2a; bootstrap a 95% CI for the medians (Appendix B)."""
    import networkx as nx
    from .greedy import advanced_greedy
    from .story import mu as mu_of
    curves, d_trees, d_graphs = [], [], []
    for cls, _, X in instances:
        ties = []
        s_b, _ = advanced_greedy(X, "c", "b", seed=seed, record_ties=ties)
        s_a, _ = advanced_greedy(X, "c", "a", seed=seed)
        D = mu_of(s_b) - mu_of(s_a)
        (d_trees if cls in ("trees", "caterpillars") else d_graphs).append(D)
        if ties:
            frac = [1 - epp / ep if ep else 0 for ep, epp in ties]
            curves.append(frac)
    # Fig 14a: median filtered fraction per normalized step
    K = 40
    grid = [[] for _ in range(K)]
    for c in curves:
        for i, v in enumerate(c):
            grid[min(K - 1, int(K * i / max(1, len(c))))].append(v)
    med = [pd.Series(g).median() if g else 0 for g in grid]
    sd = [pd.Series(g).std() if len(g) > 1 else 0 for g in grid]
    xs = [i / K for i in range(K)]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.plot(xs, med, "-o", ms=3.5, color="#2563eb", label="median")
    ax.fill_between(xs, [m - s for m, s in zip(med, sd)],
                    [m + s for m, s in zip(med, sd)], alpha=0.18, color="#2563eb",
                    label="±1 std. dev.")
    ax.set_xlabel("Normalized greedy step")
    ax.set_ylabel("Filtered candidate fraction")
    ax.set_title("Effect of Phase-2b Candidate Filtering")
    ax.legend(frameon=False)
    _save(fig, path_a)
    # Fig 14b: histograms
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.2, 3.2))
    a1.hist(d_graphs, bins=11, color="#2563eb", edgecolor="white")
    a1.set_title("Non-tree instances")
    a2.hist(d_trees, bins=11, color="#16a34a", edgecolor="white")
    a2.set_title("Tree/caterpillar instances")
    fig.supxlabel("mu(AG-1c2b) - mu(AG-1c2a)")
    fig.supylabel("Number of instances")
    _save(fig, path_b)
    # Table 5 + bootstrap CI
    rng = random.Random(0)

    def boot_ci(data, B=10000):
        if not data:
            return (None, None)
        meds = []
        for _ in range(B):
            sample = [rng.choice(data) for _ in data]
            meds.append(pd.Series(sample).median())
        s = pd.Series(meds)
        return (s.quantile(0.025), s.quantile(0.975))

    rows = []
    for name, data in [("non-trees", d_graphs), ("trees", d_trees)]:
        lo, hi = boot_ci(data)
        rows.append(dict(group=name, n=len(data),
                         zeros=sum(1 for d in data if d == 0),
                         prop_zero=(sum(1 for d in data if d == 0) / len(data)) if data else None,
                         ci_lo=lo, ci_hi=hi))
    pd.DataFrame(rows).to_csv(table_path, index=False)


def evaluation_summary(path, results_csv, n_instances, classes):
    """Write a short guide explaining how to use the generated assets."""
    text = f"""# Evaluation Assets

Source results file: `{results_csv}`

Instances loaded for plotting: {n_instances}

Classes: {", ".join(classes)}

Recommended report assets:

1. `01_crossing_graph_sizes.png` - benchmark difficulty for random geometric graphs.
2. `02_ilp_solved_over_time.png` - exact solver scalability.
3. `03_ilp_optimality_gap.png` - ILP gap versus number of crossings.
4. `heuristic_quality_table.tex` - LaTeX table for heuristic quality.
5. `04_heuristic_runtime.png` - heuristic runtime comparison.
6. `05_phase2_filtering.png` and `06_phase2_difference_hist.png` - Phase-2 tie-breaking analysis.

Suggested evaluation narrative:

- Start with the benchmark size/difficulty plot.
- Then discuss the exact ILP: solved-over-time and optimality-gap plots.
- Then compare heuristic quality using the LaTeX table.
- Finally discuss runtime and the weak effect of Phase-2 tie-breaking.
"""
    Path(path).write_text(text, encoding="utf-8")


def make_all(results_csv, instances, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    assets = outdir / "evaluation_assets"
    assets.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(results_csv)
    instances = list(instances)
    classes = sorted({cls for cls, _, _ in instances})

    # Original paper-style filenames.
    fig8_sizes(instances, outdir / "fig8_sizes.png")
    fig9_solved(df, outdir / "fig9_solved.png")
    fig10_gap(df, outdir / "fig10_gap.png")
    approx = table_approx(df, outdir / "table2_4_approx.csv")
    fig13_runtime(df, outdir / "fig13_runtime.png")
    fig14_tiebreak(instances, outdir / "fig14a_tiebreak.png",
                   outdir / "fig14b_hist.png", outdir / "table5_ci.csv")

    # Report-ready asset names. Copy plots to avoid recomputing expensive
    # tie-breaking statistics on large benchmarks.
    shutil.copyfile(outdir / "fig8_sizes.png", assets / "01_crossing_graph_sizes.png")
    shutil.copyfile(outdir / "fig9_solved.png", assets / "02_ilp_solved_over_time.png")
    shutil.copyfile(outdir / "fig10_gap.png", assets / "03_ilp_optimality_gap.png")
    shutil.copyfile(outdir / "fig13_runtime.png", assets / "04_heuristic_runtime.png")
    shutil.copyfile(outdir / "fig14a_tiebreak.png", assets / "05_phase2_filtering.png")
    shutil.copyfile(outdir / "fig14b_hist.png", assets / "06_phase2_difference_hist.png")
    shutil.copyfile(outdir / "table5_ci.csv", assets / "phase2_tiebreak_ci.csv")
    approx.to_csv(assets / "heuristic_quality_table.csv", index=False)
    table_approx_latex(approx, assets / "heuristic_quality_table.tex")
    evaluation_summary(assets / "README.md", results_csv, len(instances), classes)
