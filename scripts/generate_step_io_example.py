"""Generate step-by-step planar-story inputs and outputs for one graph.

Default instance:
    external/edge-based-graph-stories/graphgenerator/er_random_graphs_v2/g_er_30_24_1.txt

The generated folder contains:
    * original geometric graph input
    * full and reduced crossing graph data
    * Phase-1 initial/final frame outputs
    * Phase-2 add/remove transition log
    * final planar story frames and report-ready images

Usage:
    python scripts/generate_step_io_example.py
    python scripts/generate_step_io_example.py --algo AG-1c2b --max-transition-images 12
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
import networkx as nx

from planar_stories.generators import read_hog
from planar_stories.geometry import segments_cross
from planar_stories.greedy import PHASE1
from planar_stories.story import mu, validate_story


DEFAULT_GRAPH = (
    Path("external")
    / "edge-based-graph-stories"
    / "graphgenerator"
    / "er_random_graphs_v2"
    / "g_er_30_24_1.txt"
)
DEFAULT_OUTDIR = Path("results") / "step_io_g_er_30_24_1"


def canonical_edge(edge):
    u, v = edge
    return tuple(sorted((int(u), int(v))))


def edge_label(edge):
    u, v = canonical_edge(edge)
    return f"{u}-{v}"


def edge_from_label(label):
    u, v = label.split("-")
    return canonical_edge((int(u), int(v)))


def edge_list_text(edges):
    return " ".join(edge_label(e) for e in sorted(edges))


def build_full_crossing_graph(G, pos):
    """Build the paper's crossing graph with one node per original edge."""
    edges = sorted(canonical_edge(e) for e in G.edges())
    X = nx.Graph()
    X.add_nodes_from(edges)
    crossings = []
    for i, e1 in enumerate(edges):
        a, b = e1
        for e2 in edges[i + 1 :]:
            c, d = e2
            if len({a, b, c, d}) < 4:
                continue
            if segments_cross(pos[a], pos[b], pos[c], pos[d]):
                X.add_edge(e1, e2)
                crossings.append((e1, e2))
    return X, crossings


def parse_algo(algo):
    if len(algo) != 7 or not algo.startswith("AG-1") or algo[4] not in "abc" or algo[5] != "2" or algo[6] not in "ab":
        raise ValueError("algo must be one of AG-1a2a, AG-1a2b, ..., AG-1c2b")
    return algo[4], algo[6]


def traced_advanced_greedy_phase2(X, I1, Itau, variant2, seed):
    """Same transition rule as planar_stories.greedy, with a detailed log."""
    rng = random.Random(seed)
    current = set(I1)
    future = set(X.nodes) - current
    story = [frozenset(current)]
    log = []
    step = 0
    while future:
        step += 1
        admissible = []
        for e in future:
            if e not in Itau:
                admissible.append(e)
            elif all(u not in future for u in X.neighbors(e)):
                admissible.append(e)
        cur_deg = {e: sum(1 for u in X.neighbors(e) if u in current) for e in admissible}
        dmin = min(cur_deg.values())
        E_prime = [e for e in admissible if cur_deg[e] == dmin]
        pool = E_prime
        benefit_values = {}
        if variant2 == "b" and len(E_prime) > 1:
            for e in E_prime:
                crossed_current = [u for u in X.neighbors(e) if u in current]
                future_crossings = set()
                for u in crossed_current:
                    future_crossings |= {w for w in X.neighbors(u) if w in future and w != e}
                benefit_values[e] = len(future_crossings)
            bmax = max(benefit_values.values())
            pool = [e for e in E_prime if benefit_values[e] == bmax]

        chosen = rng.choice(sorted(pool, key=str))
        removed = set(X.neighbors(chosen)) & current
        before = set(current)
        current -= removed
        current.add(chosen)
        future.discard(chosen)
        story.append(frozenset(current))
        log.append(
            {
                "step": step,
                "frame_index": step,
                "future_before": len(future) + 1,
                "current_size_before": len(before),
                "admissible_count": len(admissible),
                "min_current_degree": dmin,
                "min_degree_candidate_count": len(E_prime),
                "selected_pool_count": len(pool),
                "selected_edge": edge_label(chosen),
                "selected_edge_current_degree": cur_deg[chosen],
                "selected_edge_future_benefit": benefit_values.get(chosen, ""),
                "removed_count": len(removed),
                "removed_edges": edge_list_text(removed),
                "crossing_frame_size_after": len(current),
            }
        )
    return story, log


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def configure_ffmpeg():
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "MP4 export needs imageio-ffmpeg. Install requirements.txt in the venv first."
        ) from exc
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


def set_axes_to_pos(ax, pos):
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    pad_x = max(0.04, 0.08 * (max(xs) - min(xs)))
    pad_y = max(0.04, 0.08 * (max(ys) - min(ys)))
    ax.set_xlim(min(xs) - pad_x, max(xs) + pad_x)
    ax.set_ylim(min(ys) - pad_y, max(ys) + pad_y)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_original_graph(G, pos, path, title):
    fig, ax = plt.subplots(figsize=(7.4, 5.6), dpi=160)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#64748b", width=0.9, alpha=0.72)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=95, node_color="#f8fafc", edgecolors="#0f172a", linewidths=0.7)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=6, font_color="#0f172a")
    ax.set_title(title, fontsize=10)
    set_axes_to_pos(ax, pos)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def draw_crossing_overlay(G, pos, crossing_edges, path):
    fig, ax = plt.subplots(figsize=(7.4, 5.6), dpi=160)
    all_edges = {canonical_edge(e) for e in G.edges()}
    crossing_edge_set = {canonical_edge(e) for e in crossing_edges}
    quiet_edges = sorted(all_edges - crossing_edge_set)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=quiet_edges, edge_color="#cbd5e1", width=0.8, alpha=0.55)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(crossing_edge_set), edge_color="#dc2626", width=1.35, alpha=0.82)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=90, node_color="#f8fafc", edgecolors="#0f172a", linewidths=0.7)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=6, font_color="#0f172a")
    ax.set_title("Step 2 output on original drawing: edges participating in crossings", fontsize=10)
    set_axes_to_pos(ax, pos)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def draw_crossing_graph(X_full, crossing_free_edges, path):
    fig, ax = plt.subplots(figsize=(8.2, 6.6), dpi=160)
    layout = nx.spring_layout(X_full, seed=4, k=0.7)
    crossing_free = {canonical_edge(e) for e in crossing_free_edges}
    crossing_nodes = [n for n in X_full.nodes if n not in crossing_free]
    nx.draw_networkx_edges(X_full, layout, ax=ax, edge_color="#94a3b8", width=0.65, alpha=0.52)
    nx.draw_networkx_nodes(X_full, layout, nodelist=crossing_nodes, ax=ax, node_size=48, node_color="#2563eb", linewidths=0)
    if crossing_free:
        nx.draw_networkx_nodes(
            X_full,
            layout,
            nodelist=sorted(crossing_free),
            ax=ax,
            node_size=58,
            node_color="#f59e0b",
            edgecolors="#92400e",
            linewidths=0.35,
        )
    ax.set_title("Step 2 output: crossing graph X (orange nodes are isolated)", fontsize=10)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def draw_phase2_frame_ax(ax, G, pos, all_edges, crossing_free_edges, frame, title, new_edge=None, removed_edges=None):
    frame = {canonical_edge(e) for e in frame}
    persistent = {canonical_edge(e) for e in crossing_free_edges}
    displayed = frame | persistent
    inactive = sorted(set(all_edges) - displayed)
    active = sorted(frame - ({canonical_edge(new_edge)} if new_edge else set()))
    removed_edges = {canonical_edge(e) for e in (removed_edges or [])}

    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=inactive, edge_color="#cbd5e1", width=0.6, alpha=0.16)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(persistent), edge_color="#64748b", width=0.9, alpha=0.42)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=active, edge_color="#1e293b", width=1.35, alpha=0.9)
    if removed_edges:
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(removed_edges), edge_color="#dc2626", width=2.5, alpha=0.9)
    if new_edge is not None:
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[canonical_edge(new_edge)], edge_color="#16a34a", width=3.2, alpha=1.0)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=88, node_color="#f8fafc", edgecolors="#0f172a", linewidths=0.65)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=6, font_color="#0f172a")
    ax.set_title(title, fontsize=9)
    set_axes_to_pos(ax, pos)


def draw_frame(G, pos, all_edges, crossing_free_edges, frame, path, title, new_edge=None, removed_edges=None):
    frame = {canonical_edge(e) for e in frame}
    persistent = {canonical_edge(e) for e in crossing_free_edges}
    displayed = frame | persistent
    inactive = sorted(set(all_edges) - displayed)
    active = sorted(frame - ({canonical_edge(new_edge)} if new_edge else set()))
    removed_edges = {canonical_edge(e) for e in (removed_edges or [])}

    fig, ax = plt.subplots(figsize=(7.4, 5.6), dpi=160)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=inactive, edge_color="#cbd5e1", width=0.55, alpha=0.18)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(persistent), edge_color="#64748b", width=0.9, alpha=0.46)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=active, edge_color="#1e293b", width=1.4, alpha=0.9)
    if removed_edges:
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(removed_edges), edge_color="#dc2626", width=2.2, alpha=0.9)
    if new_edge is not None:
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[canonical_edge(new_edge)], edge_color="#16a34a", width=2.8, alpha=1.0)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=88, node_color="#f8fafc", edgecolors="#0f172a", linewidths=0.65)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=6, font_color="#0f172a")
    ax.set_title(title, fontsize=9)
    set_axes_to_pos(ax, pos)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def draw_phase1_frames(G, pos, all_edges, crossing_free_edges, phase1_rows, outdir):
    variants = [row["variant"] for row in phase1_rows]
    fig, axes = plt.subplots(len(variants), 2, figsize=(9.6, 3.3 * len(variants)), dpi=150)
    if len(variants) == 1:
        axes = [axes]
    persistent = {canonical_edge(e) for e in crossing_free_edges}
    for row_idx, row in enumerate(phase1_rows):
        for col, key in enumerate(("F1_edges", "Ftau_edges")):
            ax = axes[row_idx][col]
            frame = {edge_from_label(label) for label in row[key].split() if label}
            displayed = frame | persistent
            inactive = sorted(set(all_edges) - displayed)
            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=inactive, edge_color="#cbd5e1", width=0.5, alpha=0.16)
            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(persistent), edge_color="#64748b", width=0.75, alpha=0.42)
            frame_color = "#2563eb" if key == "F1_edges" else "#7c3aed"
            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(frame), edge_color=frame_color, width=1.35, alpha=0.9)
            nx.draw_networkx_nodes(G, pos, ax=ax, node_size=42, node_color="#f8fafc", edgecolors="#0f172a", linewidths=0.45)
            if key == "F1_edges":
                title = "initial F1"
                frame_label = "F1"
                frame_size = row["F1_crossing_size"]
            else:
                title = "final Ftau"
                frame_label = "Ftau"
                frame_size = row["Ftau_crossing_size"]
            ax.set_title(
                f"{row['variant']}: {title}\n"
                f"displayed = {frame_size} {frame_label} + {len(persistent)} crossing-free = {len(displayed)}",
                fontsize=8,
            )
            set_axes_to_pos(ax, pos)
    fig.tight_layout()
    fig.savefig(outdir / "step3_phase1_initial_final_frames.png", bbox_inches="tight")
    plt.close(fig)


def create_phase2_animation(G, pos, all_edges, crossing_free_edges, story, transition_log, path, fps):
    configure_ffmpeg()
    fig, ax = plt.subplots(figsize=(8.0, 6.0), dpi=150)

    def update(frame_idx):
        ax.clear()
        if frame_idx == 0:
            title = (
                f"Phase 2 start: Frame 0 = F1 | displayed={len(set(story[0]) | set(crossing_free_edges))}"
            )
            draw_phase2_frame_ax(ax, G, pos, all_edges, crossing_free_edges, story[0], title)
            fig.suptitle("Phase 2: start from the initial frame F1", fontsize=11)
            return []

        row = transition_log[frame_idx - 1]
        selected = edge_from_label(row["selected_edge"])
        removed = [edge_from_label(label) for label in row["removed_edges"].split() if label]
        title = (
            f"Frame {frame_idx}: add {row['selected_edge']} | "
            f"remove {row['removed_count']} edge(s) | displayed={row['displayed_frame_size_after']}"
        )
        draw_phase2_frame_ax(
            ax,
            G,
            pos,
            all_edges,
            crossing_free_edges,
            story[frame_idx],
            title,
            selected,
            removed,
        )
        fig.suptitle(
            f"Phase 2 step {row['step']}/{len(transition_log)}: "
            "add one new edge and delete currently crossing edges",
            fontsize=11,
        )
        return []

    anim = FuncAnimation(fig, update, frames=len(story), interval=1000 / fps, blit=False)
    writer = FFMpegWriter(fps=fps, bitrate=1800)
    anim.save(path, writer=writer)
    plt.close(fig)


def draw_contact_sheet(G, pos, all_edges, crossing_free_edges, story, transition_log, path):
    n = len(story)
    cols = 5
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.0, rows * 2.4), dpi=145)
    axes = list(axes.flat) if hasattr(axes, "flat") else [axes]
    persistent = {canonical_edge(e) for e in crossing_free_edges}
    log_by_frame = {row["frame_index"]: row for row in transition_log}
    for idx, ax in enumerate(axes):
        if idx >= n:
            ax.axis("off")
            continue
        frame = {canonical_edge(e) for e in story[idx]}
        displayed = frame | persistent
        inactive = sorted(set(all_edges) - displayed)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=inactive, edge_color="#cbd5e1", width=0.35, alpha=0.12)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(persistent), edge_color="#64748b", width=0.45, alpha=0.36)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(frame), edge_color="#1e293b", width=0.85, alpha=0.88)
        if idx in log_by_frame:
            row = log_by_frame[idx]
            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[edge_from_label(row["selected_edge"])], edge_color="#16a34a", width=1.75)
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=18, node_color="#f8fafc", edgecolors="#0f172a", linewidths=0.25)
        ax.set_title(f"F{idx}: |F|={len(displayed)}", fontsize=7)
        set_axes_to_pos(ax, pos)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def make_summary(outdir, graph_path, algo, G, X_full, X_story, crossing_free_edges, story, phase1_rows):
    min_crossing_frame = mu(story)
    min_displayed_frame = min(len(set(frame) | set(crossing_free_edges)) for frame in story)
    lines = [
        "# Step-by-Step Planar Story I/O",
        "",
        f"Instance: `{graph_path}`",
        f"Algorithm used for Steps 4-6: `{algo}`",
        "",
        "## Step 1 - Input geometric graph",
        "",
        f"- Original vertices: {G.number_of_nodes()}",
        f"- Original edges: {G.number_of_edges()}",
        "- Output image: `step1_input_original_graph.png`",
        "- Machine-readable input: `step1_input_graph.json`",
        "",
        "## Step 2 - Crossing graph",
        "",
        f"- Full crossing graph vertices: {X_full.number_of_nodes()}",
        f"- Full crossing graph edges / crossings: {X_full.number_of_edges()}",
        f"- Crossing-free original edges / isolated crossing-graph vertices: {len(crossing_free_edges)}",
        f"- Reduced crossing graph used for the story: {X_story.number_of_nodes()} vertices, {X_story.number_of_edges()} edges",
        "- Outputs: `step2_output_crossing_graph.png`, `step2_output_crossing_overlay.png`, `step2_output_crossings.csv`",
        "",
        "## Step 3 - Phase 1 initial and final frames",
        "",
        "| Variant | F1 crossing edges | Ftau crossing edges | F1 displayed | Ftau displayed |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in phase1_rows:
        lines.append(
            f"| {row['variant']} | {row['F1_crossing_size']} | {row['Ftau_crossing_size']} | "
            f"{row['F1_displayed_size']} | {row['Ftau_displayed_size']} |"
        )
    lines.extend(
        [
            "",
            "- Outputs: `step3_phase1_frames.csv`, `step3_phase1_initial_final_frames.png`",
            "",
            "## Steps 4 and 5 - Add one edge and remove conflicts",
            "",
            "- Output log: `step4_step5_transition_log.csv`",
            "- Individual Phase 2 frame images: `step4_step6_phase2_frames/`",
            "- Transition images: `step4_step5_transitions/`",
            "- Animation: `step4_step6_phase2_animation.mp4`",
            "",
            "## Step 6 - Final planar story",
            "",
            f"- Story frames: {len(story)}",
            f"- Objective on reduced crossing graph, mu: {min_crossing_frame}",
            f"- Minimum displayed edges including crossing-free edges: {min_displayed_frame}",
            "- Outputs: `step6_story_frames.json`, `step6_planar_story_contact_sheet.png`, `step6_frames/`",
            "",
            "Note: crossing-free original edges are isolated in the full crossing graph. The paper's implementation remark allows removing them from the crossing graph; here they are kept visible in every geometric frame.",
            "",
        ]
    )
    (outdir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def make_latex_snippet(outdir):
    snippet = r"""\begin{figure}[t]
\centering
\includegraphics[width=.48\linewidth]{results/step_io_g_er_30_24_1/step1_input_original_graph.png}
\includegraphics[width=.48\linewidth]{results/step_io_g_er_30_24_1/step2_output_crossing_overlay.png}
\includegraphics[width=.98\linewidth]{results/step_io_g_er_30_24_1/step3_phase1_initial_final_frames.png}
\includegraphics[width=.98\linewidth]{results/step_io_g_er_30_24_1/step6_planar_story_contact_sheet.png}
\caption{Inputs and outputs of the planar-story pipeline on $g\_er\_30\_24\_1$.}
\label{fig:planar-story-step-io}
\end{figure}
"""
    (outdir / "latex_snippet.tex").write_text(snippet, encoding="utf-8")


def generate(graph_path, outdir, algo, seed, max_transition_images, phase2_fps):
    graph_path = Path(graph_path)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    frames_dir = outdir / "step6_frames"
    phase2_frames_dir = outdir / "step4_step6_phase2_frames"
    transitions_dir = outdir / "step4_step5_transitions"
    frames_dir.mkdir(parents=True, exist_ok=True)
    phase2_frames_dir.mkdir(parents=True, exist_ok=True)
    transitions_dir.mkdir(parents=True, exist_ok=True)

    G, pos = read_hog(graph_path)
    all_edges = sorted(canonical_edge(e) for e in G.edges())
    X_full, crossings = build_full_crossing_graph(G, pos)
    crossing_free_edges = sorted(n for n in X_full.nodes if X_full.degree(n) == 0)
    X_story = X_full.copy()
    X_story.remove_nodes_from(crossing_free_edges)

    variant1, variant2 = parse_algo(algo)
    phase1_results = {}
    phase1_rows = []
    for phase1_variant in "abc":
        I1, Itau = PHASE1[phase1_variant](X_story, random.Random(seed))
        phase1_results[phase1_variant] = (I1, Itau)
        phase1_rows.append(
            {
                "variant": f"1{phase1_variant}",
                "F1_crossing_size": len(I1),
                "Ftau_crossing_size": len(Itau),
                "F1_displayed_size": len(I1) + len(crossing_free_edges),
                "Ftau_displayed_size": len(Itau) + len(crossing_free_edges),
                "F1_edges": edge_list_text(I1),
                "Ftau_edges": edge_list_text(Itau),
            }
        )

    I1, Itau = phase1_results[variant1]
    story, transition_log = traced_advanced_greedy_phase2(X_story, I1, Itau, variant2, seed)
    validate_story(X_story, story)

    for row in transition_log:
        row["displayed_frame_size_after"] = row["crossing_frame_size_after"] + len(crossing_free_edges)

    draw_original_graph(G, pos, outdir / "step1_input_original_graph.png", "Step 1 input: original geometric graph")
    draw_crossing_overlay(G, pos, X_story.nodes, outdir / "step2_output_crossing_overlay.png")
    draw_crossing_graph(X_full, crossing_free_edges, outdir / "step2_output_crossing_graph.png")
    draw_phase1_frames(G, pos, all_edges, crossing_free_edges, phase1_rows, outdir)

    draw_frame(
        G,
        pos,
        all_edges,
        crossing_free_edges,
        story[0],
        frames_dir / "frame_000.png",
        (
            "Phase 2 frame 0: initial F1\n"
            f"displayed = {len(story[0])} current + {len(crossing_free_edges)} crossing-free = "
            f"{len(story[0]) + len(crossing_free_edges)}"
        ),
    )
    draw_frame(
        G,
        pos,
        all_edges,
        crossing_free_edges,
        story[0],
        phase2_frames_dir / "phase2_frame_000_initial_F1.png",
        (
            "Phase 2 frame 0: initial F1\n"
            f"displayed = {len(story[0])} current + {len(crossing_free_edges)} crossing-free = "
            f"{len(story[0]) + len(crossing_free_edges)}"
        ),
    )
    for idx in range(1, len(story)):
        row = transition_log[idx - 1]
        selected = edge_from_label(row["selected_edge"])
        removed = [edge_from_label(label) for label in row["removed_edges"].split() if label]
        title = (
            f"Phase 2 frame {idx}: add {row['selected_edge']}, remove {row['removed_count']}\n"
            f"displayed = {len(story[idx])} current + {len(crossing_free_edges)} crossing-free = "
            f"{row['displayed_frame_size_after']}"
        )
        draw_frame(G, pos, all_edges, crossing_free_edges, story[idx], frames_dir / f"frame_{idx:03d}.png", title, selected, removed)
        draw_frame(
            G,
            pos,
            all_edges,
            crossing_free_edges,
            story[idx],
            phase2_frames_dir / f"phase2_frame_{idx:03d}.png",
            title,
            selected,
            removed,
        )
        if idx <= max_transition_images:
            draw_frame(G, pos, all_edges, crossing_free_edges, story[idx], transitions_dir / f"transition_{idx:03d}.png", title, selected, removed)

    draw_contact_sheet(G, pos, all_edges, crossing_free_edges, story, transition_log, outdir / "step6_planar_story_contact_sheet.png")
    create_phase2_animation(
        G,
        pos,
        all_edges,
        crossing_free_edges,
        story,
        transition_log,
        outdir / "step4_step6_phase2_animation.mp4",
        phase2_fps,
    )

    write_json(
        outdir / "step1_input_graph.json",
        {
            "source_file": str(graph_path),
            "vertices": [{"id": int(v), "x": pos[v][0], "y": pos[v][1]} for v in sorted(G.nodes())],
            "edges": [{"id": edge_label(e), "u": e[0], "v": e[1]} for e in all_edges],
        },
    )
    write_csv(
        outdir / "step2_output_crossings.csv",
        ["crossing_id", "edge_a", "edge_b"],
        [{"crossing_id": i + 1, "edge_a": edge_label(a), "edge_b": edge_label(b)} for i, (a, b) in enumerate(crossings)],
    )
    write_json(
        outdir / "step2_output_crossing_graph.json",
        {
            "full_crossing_graph": {
                "vertices": [edge_label(e) for e in sorted(X_full.nodes())],
                "edges": [{"source": edge_label(a), "target": edge_label(b)} for a, b in sorted(X_full.edges())],
            },
            "reduced_story_crossing_graph": {
                "vertices": [edge_label(e) for e in sorted(X_story.nodes())],
                "edges": [{"source": edge_label(a), "target": edge_label(b)} for a, b in sorted(X_story.edges())],
            },
            "crossing_free_edges": [edge_label(e) for e in crossing_free_edges],
        },
    )
    write_csv(
        outdir / "step3_phase1_frames.csv",
        ["variant", "F1_crossing_size", "Ftau_crossing_size", "F1_displayed_size", "Ftau_displayed_size", "F1_edges", "Ftau_edges"],
        phase1_rows,
    )
    transition_fields = [
        "step",
        "frame_index",
        "future_before",
        "current_size_before",
        "admissible_count",
        "min_current_degree",
        "min_degree_candidate_count",
        "selected_pool_count",
        "selected_edge",
        "selected_edge_current_degree",
        "selected_edge_future_benefit",
        "removed_count",
        "removed_edges",
        "crossing_frame_size_after",
        "displayed_frame_size_after",
    ]
    write_csv(outdir / "step4_step5_transition_log.csv", transition_fields, transition_log)
    write_json(
        outdir / "step6_story_frames.json",
        {
            "algorithm": algo,
            "seed": seed,
            "mu_reduced_crossing_graph": mu(story),
            "crossing_free_edges_visible_in_every_frame": [edge_label(e) for e in crossing_free_edges],
            "frames": [
                {
                    "frame_index": i,
                    "crossing_edges": [edge_label(e) for e in sorted(frame)],
                    "displayed_edges": [edge_label(e) for e in sorted(set(frame) | set(crossing_free_edges))],
                }
                for i, frame in enumerate(story)
            ],
        },
    )
    make_summary(outdir, graph_path, algo, G, X_full, X_story, crossing_free_edges, story, phase1_rows)
    make_latex_snippet(outdir)
    return {
        "outdir": outdir,
        "vertices": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "crossing_graph_vertices_full": X_full.number_of_nodes(),
        "crossings": X_full.number_of_edges(),
        "crossing_graph_vertices_reduced": X_story.number_of_nodes(),
        "story_frames": len(story),
        "mu": mu(story),
        "min_displayed": min(len(set(frame) | set(crossing_free_edges)) for frame in story),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", default=DEFAULT_GRAPH, type=Path)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR, type=Path)
    parser.add_argument("--algo", default="AG-1c2a")
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--max-transition-images", default=12, type=int)
    parser.add_argument("--phase2-fps", default=1, type=int)
    args = parser.parse_args()

    summary = generate(args.graph, args.outdir, args.algo, args.seed, args.max_transition_images, args.phase2_fps)
    print(f"Wrote step I/O artifacts to: {summary['outdir']}")
    print(
        "Graph: "
        f"|V|={summary['vertices']}, |E|={summary['edges']}; "
        f"X_full vertices={summary['crossing_graph_vertices_full']}, crossings={summary['crossings']}; "
        f"X_reduced vertices={summary['crossing_graph_vertices_reduced']}"
    )
    print(
        "Story: "
        f"frames={summary['story_frames']}, mu={summary['mu']}, "
        f"minimum displayed edges={summary['min_displayed']}"
    )


if __name__ == "__main__":
    main()
