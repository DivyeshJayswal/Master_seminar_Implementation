"""Create an MP4 planar-story animation for a geometric paper instance.

This script implements "Option 1": animate the original graph drawing.
It works for the paper benchmark's random and real instances because those
files contain original vertex coordinates. Crossing-graph-only classes such
as trees/caterpillars do not have an original geometric graph to animate.

Usage:
    python scripts/animate_story.py paper-small random g_er_20_24_1 AG-1c2a
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
import networkx as nx

from planar_stories.generators import _paper_files, _paper_small_files, read_hog
from planar_stories.geometry import crossing_graph
from planar_stories.greedy import advanced_greedy
from planar_stories.ilp import solve_story_ilp
from planar_stories.story import mu, validate_story


def _configure_ffmpeg():
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "MP4 export needs ffmpeg. Install imageio-ffmpeg in the venv "
            "or add ffmpeg to PATH."
        ) from exc
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()


def _find_geometric_instance(scale, cls, iid):
    if cls not in {"random", "real"}:
        raise ValueError("Option 1 animation only supports geometric classes: random or real")
    files = _paper_files(cls)
    if scale == "paper-small":
        files = _paper_small_files(cls, files)
    for path in files:
        if path.stem == iid:
            return path
    available = ", ".join(p.stem for p in files[:10])
    raise FileNotFoundError(f"instance {cls}/{iid} not found; examples: {available}")


def _parse_algo(algo):
    if algo == "ILP":
        return None
    if len(algo) != 7 or not algo.startswith("AG-1") or algo[4] not in "abc" or algo[5] != "2" or algo[6] not in "ab":
        raise ValueError("algo must be ILP or one of AG-1a2a, AG-1a2b, ..., AG-1c2b")
    return algo[4], algo[6]


def _story_for_algo(X, algo, seed, ilp_limit):
    parsed = _parse_algo(algo)
    if parsed is None:
        res = solve_story_ilp(X, time_limit=ilp_limit)
        if res["story"] is None:
            raise RuntimeError(f"ILP did not return a story; status={res['status']}")
        story = res["story"]
    else:
        story, _ = advanced_greedy(X, parsed[0], parsed[1], seed=seed)
    validate_story(X, story)
    return story


def _sample_story(story, max_frames):
    if max_frames is None or len(story) <= max_frames:
        return list(story)
    if max_frames < 2:
        raise ValueError("max_frames must be at least 2")
    idxs = sorted({round(i * (len(story) - 1) / (max_frames - 1)) for i in range(max_frames)})
    return [story[i] for i in idxs]


def _draw_original(ax, G, pos, title):
    ax.clear()
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=90, node_color="#f8fafc",
                           edgecolors="#334155", linewidths=0.7)
    nx.draw_networkx_edges(G, pos, ax=ax, edgelist=list(G.edges),
                           edge_color="#94a3b8", width=0.9, alpha=0.75)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    ax.axis("off")


def create_animation(scale, cls, iid, algo, fps=2, max_frames=None, seed=0, ilp_limit=120):
    _configure_ffmpeg()
    path = _find_geometric_instance(scale, cls, iid)
    G, pos = read_hog(path)
    X = crossing_graph(G, pos)
    story = _story_for_algo(X, algo, seed=seed, ilp_limit=ilp_limit)
    sampled_story = _sample_story(story, max_frames)

    graph_dir = Path("results") / "story_visualizations" / cls / iid
    graph_dir.mkdir(parents=True, exist_ok=True)

    image_path = graph_dir / "original_graph.png"
    video_path = graph_dir / f"{algo}.mp4"

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    _draw_original(ax, G, pos, f"Original graph: {cls}/{iid}")
    fig.tight_layout()
    fig.savefig(image_path, dpi=180)
    plt.close(fig)

    all_edges = {tuple(sorted(e)) for e in G.edges}
    crossing_edges = {tuple(sorted(e)) for e in X.nodes}
    crossing_free_edges = all_edges - crossing_edges
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)

    def update(frame_idx):
        frame = {tuple(sorted(e)) for e in sampled_story[frame_idx]}
        prev = ({tuple(sorted(e)) for e in sampled_story[frame_idx - 1]}
                if frame_idx > 0 else set())
        displayed = frame | crossing_free_edges
        new_edges = sorted(frame - prev)
        removed_edges = sorted(prev - frame)
        inactive = sorted(all_edges - displayed)
        persistent = sorted(crossing_free_edges)
        active = sorted((frame - set(new_edges)) - crossing_free_edges)

        ax.clear()
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=90, node_color="#f8fafc",
                               edgecolors="#334155", linewidths=0.7)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=inactive,
                               edge_color="#cbd5e1", width=0.6, alpha=0.18)
        if persistent:
            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=persistent,
                                   edge_color="#64748b", width=1.0, alpha=0.55)
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=active,
                               edge_color="#1e293b", width=1.4, alpha=0.9)
        if removed_edges:
            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=removed_edges,
                                   edge_color="#dc2626", width=2.2, alpha=0.85)
        if new_edges:
            nx.draw_networkx_edges(G, pos, ax=ax, edgelist=new_edges,
                                   edge_color="#16a34a", width=2.8, alpha=1.0)
        ax.set_title(
            f"{algo} on {cls}/{iid} | frame {frame_idx + 1}/{len(sampled_story)} "
            f"| displayed edges {len(displayed)} | crossing-edge mu={mu(story)}",
            fontsize=9,
        )
        ax.set_aspect("equal")
        ax.axis("off")

    anim = FuncAnimation(fig, update, frames=len(sampled_story), interval=1000 / fps)
    writer = FFMpegWriter(fps=fps, bitrate=1800)
    anim.save(video_path, writer=writer)
    plt.close(fig)
    return image_path, video_path, len(story), len(sampled_story), mu(story)


def main():
    scale = sys.argv[1] if len(sys.argv) > 1 else "paper-small"
    cls = sys.argv[2] if len(sys.argv) > 2 else "random"
    iid = sys.argv[3] if len(sys.argv) > 3 else "g_er_20_24_1"
    algo = sys.argv[4] if len(sys.argv) > 4 else "AG-1c2a"
    fps = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    max_frames = int(sys.argv[6]) if len(sys.argv) > 6 else None

    image_path, video_path, story_frames, rendered_frames, objective = create_animation(
        scale, cls, iid, algo, fps=fps, max_frames=max_frames
    )
    print(f"Original graph image: {image_path}")
    print(f"Story animation MP4: {video_path}")
    print(f"Story frames: {story_frames}; rendered frames: {rendered_frames}; mu={objective}")


if __name__ == "__main__":
    main()
