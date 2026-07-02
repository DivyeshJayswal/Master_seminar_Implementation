"""Generate a presentation-friendly Phase 2 animation.

The left panel keeps the initial frame F1 fixed in blue, the right panel keeps
the target frame F_tau fixed in violet, and the center panel animates the
Phase 2 story construction.

Usage:
    python scripts/generate_phase2_reference_animation.py
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation
import networkx as nx

from planar_stories.generators import read_hog
from planar_stories.greedy import PHASE1
from planar_stories.story import validate_story
from scripts.generate_step_io_example import (
    DEFAULT_GRAPH,
    build_full_crossing_graph,
    canonical_edge,
    configure_ffmpeg,
    edge_from_label,
    set_axes_to_pos,
    traced_advanced_greedy_phase2,
)


DEFAULT_OUTDIR = Path("results") / "phase2_reference_animation_g_er_30_24_1"

BLUE = "#2563eb"
VIOLET = "#7c3aed"
GREEN = "#16a34a"
RED = "#dc2626"
INK = "#0f172a"
MUTED = "#cbd5e1"
PERSISTENT = "#64748b"


def _draw_base(ax, G, pos):
    nx.draw_networkx_nodes(
        G,
        pos,
        ax=ax,
        node_size=72,
        node_color="#f8fafc",
        edgecolors="#334155",
        linewidths=0.65,
    )
    set_axes_to_pos(ax, pos)


def _draw_reference_panel(ax, G, pos, all_edges, crossing_free_edges, frame, color, title):
    frame = {canonical_edge(e) for e in frame}
    crossing_free = {canonical_edge(e) for e in crossing_free_edges}
    displayed = frame | crossing_free
    inactive = sorted(set(all_edges) - displayed)

    ax.clear()
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=inactive, edge_color=MUTED, width=0.55, alpha=0.18)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(crossing_free), edge_color=PERSISTENT, width=0.85, alpha=0.45)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(frame), edge_color=color, width=1.85, alpha=0.95)
    _draw_base(ax, G, pos)
    ax.set_title(
        f"displayed = {len(frame)} {title} + {len(crossing_free)} crossing-free = {len(displayed)}\n{title}",
        fontsize=10,
    )


def _draw_current_panel(
    ax,
    G,
    pos,
    all_edges,
    crossing_free_edges,
    frame,
    I1,
    Itau,
    frame_idx,
    total_frames,
    selected=None,
    removed=None,
):
    frame = {canonical_edge(e) for e in frame}
    I1 = {canonical_edge(e) for e in I1}
    Itau = {canonical_edge(e) for e in Itau}
    crossing_free = {canonical_edge(e) for e in crossing_free_edges}
    selected = canonical_edge(selected) if selected is not None else None
    removed = {canonical_edge(e) for e in (removed or [])}

    displayed = frame | crossing_free
    inactive = sorted(set(all_edges) - displayed)
    base_current = frame - I1 - Itau

    ax.clear()
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=inactive, edge_color=MUTED, width=0.5, alpha=0.13)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(crossing_free), edge_color=PERSISTENT, width=0.8, alpha=0.38)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(base_current), edge_color=INK, width=1.25, alpha=0.88)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(frame & I1), edge_color=BLUE, width=1.9, alpha=0.96)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(frame & Itau), edge_color=VIOLET, width=1.9, alpha=0.96)
    if removed:
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(removed), edge_color=RED, width=2.25, alpha=0.9)
    if selected is not None:
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[selected], edge_color=GREEN, width=2.8, alpha=1.0)
    _draw_base(ax, G, pos)
    ax.set_title(
        f"Phase 2 frame {frame_idx}/{total_frames - 1}\n"
        f"displayed = {len(frame)} current + {len(crossing_free)} crossing-free = {len(displayed)}",
        fontsize=10,
    )


def create_animation(graph_path, outdir, phase1_variant, phase2_variant, seed, fps):
    configure_ffmpeg()
    outdir.mkdir(parents=True, exist_ok=True)

    G, pos = read_hog(graph_path)
    all_edges = sorted(canonical_edge(e) for e in G.edges())
    X_full, _ = build_full_crossing_graph(G, pos)
    crossing_free_edges = sorted(n for n in X_full.nodes if X_full.degree(n) == 0)
    X_story = X_full.copy()
    X_story.remove_nodes_from(crossing_free_edges)

    I1, Itau = PHASE1[phase1_variant](X_story, random.Random(seed))
    story, transition_log = traced_advanced_greedy_phase2(X_story, I1, Itau, phase2_variant, seed)
    validate_story(X_story, story)

    video_path = outdir / f"phase2_reference_AG-1{phase1_variant}2{phase2_variant}.mp4"
    poster_path = outdir / f"phase2_reference_AG-1{phase1_variant}2{phase2_variant}_poster.png"

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.9), dpi=150)

    def update(frame_idx):
        _draw_reference_panel(axes[0], G, pos, all_edges, crossing_free_edges, I1, BLUE, "F1")
        _draw_reference_panel(axes[2], G, pos, all_edges, crossing_free_edges, Itau, VIOLET, "F_tau")

        if frame_idx == 0:
            selected = None
            removed = []
        else:
            row = transition_log[frame_idx - 1]
            selected = edge_from_label(row["selected_edge"])
            removed = [edge_from_label(label) for label in row["removed_edges"].split() if label]

        _draw_current_panel(
            axes[1],
            G,
            pos,
            all_edges,
            crossing_free_edges,
            story[frame_idx],
            I1,
            Itau,
            frame_idx,
            len(story),
            selected,
            removed,
        )
        fig.suptitle(
            "Phase 2: fixed initial frame in blue, target final frame in violet",
            fontsize=13,
        )
        fig.tight_layout()
        return []

    update(0)
    fig.savefig(poster_path, bbox_inches="tight", dpi=220)

    anim = FuncAnimation(fig, update, frames=len(story), interval=1000 / fps, blit=False)
    writer = FFMpegWriter(fps=fps, bitrate=2200)
    anim.save(video_path, writer=writer)
    plt.close(fig)
    return video_path, poster_path, len(story), len(I1), len(Itau), len(crossing_free_edges)


def create_single_graph_animation(graph_path, outdir, phase1_variant, phase2_variant, seed, fps):
    configure_ffmpeg()
    outdir.mkdir(parents=True, exist_ok=True)

    G, pos = read_hog(graph_path)
    all_edges = sorted(canonical_edge(e) for e in G.edges())
    X_full, _ = build_full_crossing_graph(G, pos)
    crossing_free_edges = sorted(n for n in X_full.nodes if X_full.degree(n) == 0)
    X_story = X_full.copy()
    X_story.remove_nodes_from(crossing_free_edges)

    I1, Itau = PHASE1[phase1_variant](X_story, random.Random(seed))
    story, transition_log = traced_advanced_greedy_phase2(X_story, I1, Itau, phase2_variant, seed)
    validate_story(X_story, story)

    video_path = outdir / f"phase2_single_graph_AG-1{phase1_variant}2{phase2_variant}.mp4"
    poster_path = outdir / f"phase2_single_graph_AG-1{phase1_variant}2{phase2_variant}_poster.png"

    fig, ax = plt.subplots(figsize=(7.4, 5.4), dpi=170)

    def draw_two_color_frame(frame_idx):
        frame = {canonical_edge(e) for e in story[frame_idx]}
        Itau_edges = {canonical_edge(e) for e in Itau}
        crossing_free = {canonical_edge(e) for e in crossing_free_edges}
        displayed = frame | crossing_free
        inactive = sorted(set(all_edges) - displayed)
        violet_edges = sorted(frame & Itau_edges)
        blue_edges = sorted(frame - Itau_edges)
        if frame_idx == 0:
            selected = None
            removed = set()
        else:
            row = transition_log[frame_idx - 1]
            selected = edge_from_label(row["selected_edge"])
            removed = {edge_from_label(label) for label in row["removed_edges"].split() if label}

        ax.clear()
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=inactive, edge_color=MUTED, width=0.5, alpha=0.13)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(crossing_free), edge_color=PERSISTENT, width=0.8, alpha=0.38)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=blue_edges, edge_color=BLUE, width=1.9, alpha=0.96)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=violet_edges, edge_color=VIOLET, width=1.9, alpha=0.96)
        if removed:
            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=sorted(removed), edge_color=RED, width=2.25, alpha=0.9)
        if selected is not None:
            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=[canonical_edge(selected)], edge_color=GREEN, width=2.8, alpha=1.0)
        _draw_base(ax, G, pos)
        ax.set_title(
            f"Phase 2 frame {frame_idx}/{len(story) - 1}\n"
            f"blue/violet = current frame, green = added, red = removed",
            fontsize=12,
        )

    def update(frame_idx):
        draw_two_color_frame(frame_idx)
        fig.tight_layout()
        return []

    update(0)
    fig.savefig(poster_path, bbox_inches="tight", dpi=220)

    anim = FuncAnimation(fig, update, frames=len(story), interval=1000 / fps, blit=False)
    writer = FFMpegWriter(fps=fps, bitrate=2200)
    anim.save(video_path, writer=writer)
    plt.close(fig)
    return video_path, poster_path, len(story), len(I1), len(Itau), len(crossing_free_edges)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", default=DEFAULT_GRAPH, type=Path)
    parser.add_argument("--outdir", default=DEFAULT_OUTDIR, type=Path)
    parser.add_argument("--phase1", default="c", choices=["a", "b", "c"])
    parser.add_argument("--phase2", default="a", choices=["a", "b"])
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--fps", default=1, type=int)
    parser.add_argument("--single", action="store_true", help="write a one-panel graph animation")
    args = parser.parse_args()

    if args.single:
        video, poster, frames, f1_size, ftau_size, crossing_free = create_single_graph_animation(
            args.graph,
            args.outdir,
            args.phase1,
            args.phase2,
            args.seed,
            args.fps,
        )
    else:
        video, poster, frames, f1_size, ftau_size, crossing_free = create_animation(
            args.graph,
            args.outdir,
            args.phase1,
            args.phase2,
            args.seed,
            args.fps,
        )
    print(f"Video: {video}")
    print(f"Poster: {poster}")
    print(f"Frames: {frames}; F1={f1_size}; F_tau={ftau_size}; crossing-free={crossing_free}")


if __name__ == "__main__":
    main()
