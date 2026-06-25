# Planar Stories of Graph Drawings — Master Seminar Implementation

> **Reproducing:** Binucci, C., Cornelsen, S., Didimo, W., Hong, S.-H., Katsanou, E., Patrignani, M., Symvonis, A., & Wolf, S. (2025).
> *Planar Stories of Graph Drawings: Algorithms and Experiments.*
> Proc. 33rd International Symposium on Graph Drawing and Network Visualization, **GD 2025**, LIPIcs, Volume 357.

This repository contains a clean re-implementation of the algorithms and experiments from the above paper, developed as part of a course: Master Seminar at TUM. The companion benchmark data from the original authors lives in [`external/edge-based-graph-stories/`](external/edge-based-graph-stories/).

---

## Overview

A **planar story** of a graph drawing is a sequence of *frames* — each frame being a planar sub-drawing — such that:

1. Every frame is an independent set in the crossing graph *X*.
2. Every edge of *G* (i.e., every vertex of *X*) appears in a contiguous sub-sequence of frames.
3. Each successive frame adds exactly one new vertex to the crossing graph and removes its neighbours.

The paper studies the **MaxMinFramePlanarStory** problem: find a planar story that maximises the minimum frame size *μ*. This implementation provides both an exact ILP solver and a family of six *Advanced Greedy* heuristics for that problem.

---

## Repository Structure

```
.
├── planar_stories/          # Core Python package
│   ├── story.py             # Story definition, μ metric, validation
│   ├── geometry.py          # Crossing graph construction
│   ├── greedy.py            # Simple Greedy & Advanced Greedy (AG-1x2y) heuristics
│   ├── ilp.py               # Exact ILP solver (python-mip / CBC)
│   ├── pareto_pair.py       # FPT DP for Pareto-optimal maximum pair (Phase 1a)
│   ├── generators.py        # Benchmark instance loaders
│   ├── experiments.py       # Experiment runner (Section 7 protocol)
│   └── plotting.py          # Figure & table reproduction (Figs. 8–14, Tables 2/4/5)
│
├── scripts/
│   ├── run_experiments.py        # Main entry point (runs benchmark + plots)
│   ├── run_paper_small_pipeline.py
│   ├── run_chunk.py              # Chunked / parallel runs
│   ├── animate_story.py          # Visualise a single story as animation
│   └── animate_all_solvers.py
│
├── external/
│   └── edge-based-graph-stories/ # Original authors' benchmark data & code (submodule)
│
├── tests/
│   └── test_basic.py
│
└── requirements.txt
```

---

## Algorithms Implemented

### Exact Solver
| Name | Description |
|------|-------------|
| **ILP** | Mixed-integer linear program (Section 6). Maximises *μ* subject to independence, coverage, and transition constraints. Uses CBC via `python-mip`; the paper uses Gurobi 12 — results are structurally identical, absolute runtimes differ. Time limit: 900 s (full) / 15 s (paper-small). |

### Advanced Greedy Heuristics (Section 5)
Six variants named **AG-1x2y**, with Phase-1 variant *x* ∈ {a, b, c} and Phase-2 variant *y* ∈ {a, b}:

| Phase | Variant | Strategy |
|-------|---------|----------|
| **Phase 1a** | `a` | Pareto-optimal maximum independent-set pair via FPT DP (Theorem 6) |
| **Phase 1b** | `b` | Greedy IS of size ≤ \|V(X)\|/2, then maximal IS of remainder |
| **Phase 1c** | `c` | Alternating min-degree growth of *I₁* and *I_τ* |
| **Phase 2a** | `a` | Greedy insertion without tie-breaking |
| **Phase 2b** | `b` | Tie-breaking via local frame-size optimisation |

---

## Setup

**Requirements:** Python 3.10+

```bash
pip install -r requirements.txt
```

`requirements.txt` installs: `networkx`, `mip` (CBC solver), `pandas`, `matplotlib`, `imageio-ffmpeg`.

The benchmark data requires the submodule:

```bash
git submodule update --init --recursive
```

---

## Running Experiments

```bash
# Quick smoke test on generated graphs (~seconds)
python scripts/run_experiments.py demo

# Scaled-down paper benchmark — 121 instances, short ILP limits (recommended)
python scripts/run_experiments.py paper-small

# Full 637-instance benchmark with paper-accurate time limits (hours)
python scripts/run_experiments.py paper
```

Results are written to `results/results_<scale>.csv` (locally generated, not tracked in git). Figures and tables are generated automatically alongside the CSV.

### Resume Support

Runs are crash-safe and resumable. If interrupted, re-run the same command; already-completed instances are skipped.

---

## Tests

```bash
pytest tests/
```

---

## Reference

```bibtex
@inproceedings{binucci2025planar,
  author    = {Binucci, Carla and Cornelsen, Sabine and Didimo, Walter and
               Hong, Seok-Hee and Katsanou, Evangelia and Patrignani, Maurizio and
               Symvonis, Antonios and Wolf, Stephan},
  title     = {Planar Stories of Graph Drawings: Algorithms and Experiments},
  booktitle = {Proc. 33rd International Symposium on Graph Drawing and Network Visualization (GD 2025)},
  series    = {LIPIcs},
  volume    = {357},
  year      = {2025},
}
```

---

## License

The original benchmark data in `external/edge-based-graph-stories/` is subject to its own [LICENSE](external/edge-based-graph-stories/LICENSE). The re-implementation code in `planar_stories/` and `scripts/` is released under the [MIT License](LICENSE).
