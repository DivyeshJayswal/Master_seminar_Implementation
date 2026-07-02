"""Visualize how Step 2's crossing graph becomes Step 3's F1/Ftau frames.

This script traces Phase 1c, the Phase-1 variant used by the default
AG-1c2a story generated in ``generate_step_io_example.py``.

At every transition it records:
    * which frame is being grown: F1 or Ftau
    * the candidate set C = V(X) - used - N(current frame)
    * the selected minimum-degree candidate
    * the new sizes of F1 and Ftau

Usage:
    python scripts/explain_step2_to_step3.py
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
import networkx as nx

from planar_stories.generators import read_hog

from scripts.generate_step_io_example import (
    DEFAULT_GRAPH,
    build_full_crossing_graph,
    canonical_edge,
    edge_label,
    edge_list_text,
    set_axes_to_pos,
)


DEFAULT_OUTDIR = Path("results") / "step2_to_step3_g_er_30_24_1"


def trace_phase1c(X):
    """Trace the exact Phase 1c logic from planar_stories.greedy.phase1_c."""
    F1, Ftau = set(), set()
    used = set()
    rows = []
    snapshots = []

    def candidates(frame):
        cand = set(X.nodes) - used
        for edge in frame:
            cand -= set(X.neighbors(edge))
        return cand

    turn = 0
    pick = 0
    while True:
        target_name = "F1" if turn == 0 else "Ftau"
        target = F1 if turn == 0 else Ftau
        other = Ftau if turn == 0 else F1
        cand = candidates(target)

        if not cand:
            if not candidates(other):
                break
            rows.append(
                {
                    "pick": "",
                    "action": "skip",
                    "target": target_name,
                    "candidate_count": 0,
                    "selected_edge": "",
                    "selected_degree_inside_candidates": "",
                    "F1_size_after": len(F1),
                    "Ftau_size_after": len(Ftau),
                    "F1_edges_after": edge_list_text(F1),
                    "Ftau_edges_after": edge_list_text(Ftau),
                    "candidate_edges": "",
                }
            )
            turn ^= 1
            continue

        sub_degree = {
            edge: sum(1 for neighbor in X.neighbors(edge) if neighbor in cand)
            for edge in cand
        }
        selected = min(cand, key=lambda edge: (sub_degree[edge], str(edge)))
        pick += 1
        target.add(selected)
        used.add(selected)

        row = {
            "pick": pick,
            "action": "select",
            "target": target_name,
            "candidate_count": len(cand),
            "selected_edge": edge_label(selected),
            "selected_degree_inside_candidates": sub_degree[selected],
            "F1_size_after": len(F1),
            "Ftau_size_after": len(Ftau),
            "F1_edges_after": edge_list_text(F1),
            "Ftau_edges_after": edge_list_text(Ftau),
            "candidate_edges": edge_list_text(cand),
        }
        rows.append(row)
        snapshots.append(
            {
                "pick": pick,
                "target": target_name,
                "selected": selected,
                "candidate_set": set(cand),
                "selected_degree": sub_degree[selected],
                "F1": set(F1),
                "Ftau": set(Ftau),
            }
        )
        turn ^= 1

    if len(F1) > len(Ftau):
        F1, Ftau = Ftau, F1
        rows.append(
            {
                "pick": "",
                "action": "swap",
                "target": "F1/Ftau",
                "candidate_count": "",
                "selected_edge": "",
                "selected_degree_inside_candidates": "",
                "F1_size_after": len(F1),
                "Ftau_size_after": len(Ftau),
                "F1_edges_after": edge_list_text(F1),
                "Ftau_edges_after": edge_list_text(Ftau),
                "candidate_edges": "",
            }
        )
    return rows, snapshots, F1, Ftau


def write_csv(path, rows):
    fieldnames = [
        "pick",
        "action",
        "target",
        "candidate_count",
        "selected_edge",
        "selected_degree_inside_candidates",
        "F1_size_after",
        "Ftau_size_after",
        "F1_edges_after",
        "Ftau_edges_after",
        "candidate_edges",
    ]
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def draw_original_step(G, pos, all_edges, crossing_free_edges, snapshot, path):
    F1 = {canonical_edge(edge) for edge in snapshot["F1"]}
    Ftau = {canonical_edge(edge) for edge in snapshot["Ftau"]}
    selected = canonical_edge(snapshot["selected"])
    candidates = {canonical_edge(edge) for edge in snapshot["candidate_set"]}
    crossing_free = {canonical_edge(edge) for edge in crossing_free_edges}

    fig, ax = plt.subplots(figsize=(7.4, 5.6), dpi=150)
    inactive = sorted(set(all_edges) - crossing_free - candidates - F1 - Ftau - {selected})
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=inactive, edge_color="#d7dde8", width=0.5, alpha=0.18)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(crossing_free), edge_color="#94a3b8", width=0.75, alpha=0.35)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(candidates - {selected}), edge_color="#f59e0b", width=0.8, alpha=0.42)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(F1 - {selected}), edge_color="#2563eb", width=1.55, alpha=0.88)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(Ftau - {selected}), edge_color="#7c3aed", width=1.55, alpha=0.88)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[selected], edge_color="#16a34a", width=3.0, alpha=1.0)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=86, node_color="#f8fafc", edgecolors="#0f172a", linewidths=0.65)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=6, font_color="#0f172a")
    ax.set_title(
        f"Pick {snapshot['pick']}: grow {snapshot['target']} with {edge_label(selected)} "
        f"(candidate degree {snapshot['selected_degree']})",
        fontsize=9,
    )
    set_axes_to_pos(ax, pos)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def draw_crossing_graph_step(X, snapshot, layout, path):
    F1 = set(snapshot["F1"])
    Ftau = set(snapshot["Ftau"])
    selected = snapshot["selected"]
    candidates = set(snapshot["candidate_set"])
    unused_non_candidates = set(X.nodes) - F1 - Ftau - candidates

    fig, ax = plt.subplots(figsize=(7.4, 6.0), dpi=150)
    nx.draw_networkx_edges(X, layout, ax=ax, edge_color="#cbd5e1", width=0.55, alpha=0.38)
    if unused_non_candidates:
        nx.draw_networkx_nodes(X, layout, nodelist=sorted(unused_non_candidates), ax=ax, node_size=36, node_color="#d7dde8", linewidths=0)
    nx.draw_networkx_nodes(X, layout, nodelist=sorted(candidates - {selected}), ax=ax, node_size=48, node_color="#f59e0b", linewidths=0)
    nx.draw_networkx_nodes(X, layout, nodelist=sorted(F1 - {selected}), ax=ax, node_size=58, node_color="#2563eb", linewidths=0)
    nx.draw_networkx_nodes(X, layout, nodelist=sorted(Ftau - {selected}), ax=ax, node_size=58, node_color="#7c3aed", linewidths=0)
    nx.draw_networkx_nodes(X, layout, nodelist=[selected], ax=ax, node_size=95, node_color="#16a34a", edgecolors="#064e3b", linewidths=0.8)
    ax.set_title(
        f"Crossing graph selection {snapshot['pick']}: C has {len(candidates)} vertices; "
        f"chosen {edge_label(selected)}",
        fontsize=9,
    )
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def draw_contact_sheet(G, pos, all_edges, crossing_free_edges, snapshots, path, max_panels):
    chosen = snapshots[:max_panels]
    cols = 5
    rows = (len(chosen) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 2.4), dpi=145)
    axes = list(axes.flat) if hasattr(axes, "flat") else [axes]
    crossing_free = {canonical_edge(edge) for edge in crossing_free_edges}

    for idx, ax in enumerate(axes):
        if idx >= len(chosen):
            ax.axis("off")
            continue
        snap = chosen[idx]
        F1 = {canonical_edge(edge) for edge in snap["F1"]}
        Ftau = {canonical_edge(edge) for edge in snap["Ftau"]}
        selected = canonical_edge(snap["selected"])
        inactive = sorted(set(all_edges) - crossing_free - F1 - Ftau - {selected})
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=inactive, edge_color="#d7dde8", width=0.35, alpha=0.16)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(crossing_free), edge_color="#94a3b8", width=0.45, alpha=0.35)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(F1 - {selected}), edge_color="#2563eb", width=0.9, alpha=0.86)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(Ftau - {selected}), edge_color="#7c3aed", width=0.9, alpha=0.86)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[selected], edge_color="#16a34a", width=1.8)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=18, node_color="#f8fafc", edgecolors="#0f172a", linewidths=0.25)
        ax.set_title(f"{snap['pick']}: {snap['target']} + {edge_label(selected)}", fontsize=7)
        set_axes_to_pos(ax, pos)

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def configure_ffmpeg():
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "MP4 export needs imageio-ffmpeg. Install requirements.txt in the venv first."
        ) from exc
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


def draw_original_snapshot_ax(ax, G, pos, all_edges, crossing_free_edges, snapshot):
    F1 = {canonical_edge(edge) for edge in snapshot["F1"]}
    Ftau = {canonical_edge(edge) for edge in snapshot["Ftau"]}
    selected = canonical_edge(snapshot["selected"])
    candidates = {canonical_edge(edge) for edge in snapshot["candidate_set"]}
    crossing_free = {canonical_edge(edge) for edge in crossing_free_edges}
    inactive = sorted(set(all_edges) - crossing_free - candidates - F1 - Ftau - {selected})

    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=inactive, edge_color="#d7dde8", width=0.55, alpha=0.16)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(crossing_free), edge_color="#94a3b8", width=0.8, alpha=0.35)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(candidates - {selected}), edge_color="#f59e0b", width=0.75, alpha=0.38)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(F1 - {selected}), edge_color="#2563eb", width=1.65, alpha=0.9)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(Ftau - {selected}), edge_color="#7c3aed", width=1.65, alpha=0.9)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[selected], edge_color="#16a34a", width=3.2, alpha=1.0)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=78, node_color="#f8fafc", edgecolors="#0f172a", linewidths=0.6)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=6, font_color="#0f172a")
    ax.set_title("Original drawing", fontsize=10)
    set_axes_to_pos(ax, pos)


def draw_crossing_snapshot_ax(ax, X, layout, snapshot):
    F1 = set(snapshot["F1"])
    Ftau = set(snapshot["Ftau"])
    selected = snapshot["selected"]
    candidates = set(snapshot["candidate_set"])
    unused_non_candidates = set(X.nodes) - F1 - Ftau - candidates

    nx.draw_networkx_edges(X, layout, ax=ax, edge_color="#cbd5e1", width=0.55, alpha=0.32)
    if unused_non_candidates:
        nx.draw_networkx_nodes(X, layout, nodelist=sorted(unused_non_candidates), ax=ax, node_size=35, node_color="#d7dde8", linewidths=0)
    nx.draw_networkx_nodes(X, layout, nodelist=sorted(candidates - {selected}), ax=ax, node_size=46, node_color="#f59e0b", linewidths=0)
    nx.draw_networkx_nodes(X, layout, nodelist=sorted(F1 - {selected}), ax=ax, node_size=60, node_color="#2563eb", linewidths=0)
    nx.draw_networkx_nodes(X, layout, nodelist=sorted(Ftau - {selected}), ax=ax, node_size=60, node_color="#7c3aed", linewidths=0)
    nx.draw_networkx_nodes(X, layout, nodelist=[selected], ax=ax, node_size=105, node_color="#16a34a", edgecolors="#064e3b", linewidths=0.85)
    ax.set_title("Crossing graph X", fontsize=10)
    ax.axis("off")


def create_phase1c_animation(G, pos, all_edges, crossing_free_edges, X, snapshots, path, fps):
    configure_ffmpeg()
    layout = nx.spring_layout(X, seed=7, k=0.52)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.0, 5.8), dpi=150)

    def update(frame_index):
        snapshot = snapshots[frame_index]
        left.clear()
        right.clear()
        draw_original_snapshot_ax(left, G, pos, all_edges, crossing_free_edges, snapshot)
        draw_crossing_snapshot_ax(right, X, layout, snapshot)
        fig.suptitle(
            f"Phase 1c pick {snapshot['pick']}/{len(snapshots)}: "
            f"add {edge_label(snapshot['selected'])} to {snapshot['target']} | "
            f"candidates={len(snapshot['candidate_set'])}, degree={snapshot['selected_degree']} | "
            f"|F1|={len(snapshot['F1'])}, |Ftau|={len(snapshot['Ftau'])}",
            fontsize=11,
        )
        return []

    anim = FuncAnimation(fig, update, frames=len(snapshots), interval=1000 / fps, blit=False)
    writer = FFMpegWriter(fps=fps, bitrate=1800)
    anim.save(path, writer=writer)
    plt.close(fig)


def create_original_only_animation(G, pos, all_edges, crossing_free_edges, snapshots, path, fps):
    configure_ffmpeg()
    fig, ax = plt.subplots(figsize=(7.8, 5.9), dpi=150)

    def update(frame_index):
        snapshot = snapshots[frame_index]
        ax.clear()
        draw_original_snapshot_ax(ax, G, pos, all_edges, crossing_free_edges, snapshot)
        fig.suptitle(
            f"Phase 1c pick {snapshot['pick']}/{len(snapshots)}: "
            f"add {edge_label(snapshot['selected'])} to {snapshot['target']} | "
            f"|F1|={len(snapshot['F1'])}, |Ftau|={len(snapshot['Ftau'])}",
            fontsize=11,
        )
        return []

    anim = FuncAnimation(fig, update, frames=len(snapshots), interval=1000 / fps, blit=False)
    writer = FFMpegWriter(fps=fps, bitrate=1800)
    anim.save(path, writer=writer)
    plt.close(fig)


def write_readme(path, graph_path, X, crossing_free_edges, snapshots, F1, Ftau):
    text = f"""# Step 2 to Step 3 Transition

This folder explains how the crossing graph from Step 2 is converted into
the initial and final frames from Step 3 for `{graph_path}`.

The traced variant is Phase 1c, used by `AG-1c2a`.

## Meaning

Step 2 gives the reduced crossing graph `X`:

- vertices of `X`: {X.number_of_nodes()} crossing original edges
- edges of `X`: {X.number_of_edges()} crossing conflicts
- crossing-free original edges kept visible separately: {len(crossing_free_edges)}

Step 3 builds two independent sets in `X`:

- `F1`: the first frame, size {len(F1)} crossing edges
- `Ftau`: the intended final frame, size {len(Ftau)} crossing edges

## Rule Used At Each Pick

When growing `F1` or `Ftau`, the algorithm computes:

```text
C = V(X) - used - N(current frame)
```

Then it selects:

```text
e = argmin degree inside X[C]
```

So each selected edge is:

1. not used before,
2. not crossing the frame currently being grown,
3. minimum-conflict among the currently allowed candidates.

## Files

- `phase1c_build_log.csv`: exact pick-by-pick transition table.
- `phase1c_selection_animation.mp4`: animation of F1/Ftau construction.
- `phase1c_original_only_animation.mp4`: same animation on only the original drawing.
- `original_drawing_steps/`: choices drawn on the original geometric graph.
- `crossing_graph_steps/`: choices drawn on the crossing graph.
- `phase1c_original_contact_sheet.png`: compact overview of the first picks.

Color key in images:

- blue: edges already in `F1`
- purple: edges already in `Ftau`
- green: edge selected at this pick
- orange: currently allowed candidates
- light gray: inactive or blocked edges
"""
    path.write_text(text, encoding="utf-8")


def generate(graph_path, outdir, max_step_images, max_contact_panels, fps):
    graph_path = Path(graph_path)
    outdir = Path(outdir)
    original_dir = outdir / "original_drawing_steps"
    crossing_dir = outdir / "crossing_graph_steps"
    original_dir.mkdir(parents=True, exist_ok=True)
    crossing_dir.mkdir(parents=True, exist_ok=True)

    G, pos = read_hog(graph_path)
    all_edges = sorted(canonical_edge(edge) for edge in G.edges())
    X_full, _ = build_full_crossing_graph(G, pos)
    crossing_free_edges = sorted(node for node in X_full.nodes if X_full.degree(node) == 0)
    X = X_full.copy()
    X.remove_nodes_from(crossing_free_edges)

    rows, snapshots, F1, Ftau = trace_phase1c(X)
    write_csv(outdir / "phase1c_build_log.csv", rows)

    layout = nx.spring_layout(X, seed=7, k=0.52)
    for snap in snapshots[:max_step_images]:
        draw_original_step(
            G,
            pos,
            all_edges,
            crossing_free_edges,
            snap,
            original_dir / f"pick_{snap['pick']:03d}_{snap['target']}_{edge_label(snap['selected'])}.png",
        )
        draw_crossing_graph_step(
            X,
            snap,
            layout,
            crossing_dir / f"pick_{snap['pick']:03d}_{snap['target']}_{edge_label(snap['selected'])}.png",
        )

    draw_contact_sheet(
        G,
        pos,
        all_edges,
        crossing_free_edges,
        snapshots,
        outdir / "phase1c_original_contact_sheet.png",
        max_contact_panels,
    )
    create_phase1c_animation(
        G,
        pos,
        all_edges,
        crossing_free_edges,
        X,
        snapshots,
        outdir / "phase1c_selection_animation.mp4",
        fps,
    )
    create_original_only_animation(
        G,
        pos,
        all_edges,
        crossing_free_edges,
        snapshots,
        outdir / "phase1c_original_only_animation.mp4",
        fps,
    )
    write_readme(outdir / "README.md", graph_path, X, crossing_free_edges, snapshots, F1, Ftau)
    return {
        "outdir": outdir,
        "picks": len(snapshots),
        "F1_size": len(F1),
        "Ftau_size": len(Ftau),
        "step_images": min(max_step_images, len(snapshots)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", default=DEFAULT_GRAPH, type=Path)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR, type=Path)
    parser.add_argument("--max-step-images", default=41, type=int)
    parser.add_argument("--max-contact-panels", default=25, type=int)
    parser.add_argument("--fps", default=2, type=int)
    args = parser.parse_args()

    summary = generate(args.graph, args.outdir, args.max_step_images, args.max_contact_panels, args.fps)
    print(f"Wrote Step 2 -> Step 3 explanation to: {summary['outdir']}")
    print(
        f"Phase 1c picks={summary['picks']}; "
        f"F1={summary['F1_size']}; Ftau={summary['Ftau_size']}; "
        f"per-pick images={summary['step_images']}"
    )


if __name__ == "__main__":
    main()
