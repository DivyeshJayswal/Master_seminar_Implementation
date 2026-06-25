"""Create Option-1 MP4 animations for all solvers on geometric instances.

Folder layout:
    results/story_visualizations_by_solver/<solver>/<class>_<instance>/
        original_graph.png
        story.mp4

Only random and real paper instances can be animated in the original graph
drawing, because the other benchmark classes are crossing graphs directly.

Usage:
    python scripts/animate_all_solvers.py paper-small 2 50

Arguments:
    scale       paper-small or paper
    fps         video frames per second
    max_frames 0 means render the full story; otherwise sample at most this many
    max_instances optional integer cap for quick tests
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.animate_story import create_animation
from planar_stories.generators import _paper_files, _paper_small_files


ALGOS = ["ILP", "AG-1a2a", "AG-1a2b", "AG-1b2a", "AG-1b2b", "AG-1c2a", "AG-1c2b"]
GEOMETRIC_CLASSES = ["random", "real"]


def _geometric_instance_ids(scale):
    for cls in GEOMETRIC_CLASSES:
        files = _paper_files(cls)
        if scale == "paper-small":
            files = _paper_small_files(cls, files)
        for path in files:
            yield cls, path.stem


def main():
    scale = sys.argv[1] if len(sys.argv) > 1 else "paper-small"
    fps = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    max_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    max_frames_arg = None if max_frames == 0 else max_frames
    max_instances = int(sys.argv[4]) if len(sys.argv) > 4 else None

    instances = list(_geometric_instance_ids(scale))
    if max_instances is not None:
        instances = instances[:max_instances]

    total = len(instances) * len(ALGOS)
    done = 0
    out_root = Path("results") / "story_visualizations_by_solver"
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / f"animate_{scale}.log"
    video_name = "story_full.mp4" if max_frames_arg is None else f"story_max{max_frames}.mp4"

    with log_path.open("a", encoding="utf-8") as log:
        print(f"Animating {len(instances)} geometric instances x {len(ALGOS)} solvers = {total} videos")
        print(f"Folder: {out_root}")
        print(f"Log: {log_path}")
        for cls, iid in instances:
            instance_name = f"{cls}_{iid}"
            for algo in ALGOS:
                done += 1
                target_dir = out_root / algo / instance_name
                target_video = target_dir / video_name
                target_image = target_dir / "original_graph.png"
                if target_video.exists() and target_image.exists():
                    msg = f"[{done}/{total}] SKIP {algo}/{instance_name}"
                    print(msg, flush=True)
                    log.write(msg + "\n")
                    log.flush()
                    continue

                msg = f"[{done}/{total}] START {algo}/{instance_name}"
                print(msg, flush=True)
                log.write(msg + "\n")
                log.flush()
                try:
                    image_path, video_path, story_frames, rendered_frames, objective = create_animation(
                        scale, cls, iid, algo, fps=fps, max_frames=max_frames_arg
                    )
                    target_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(image_path, target_image)
                    shutil.copyfile(video_path, target_video)
                    msg = (
                        f"[{done}/{total}] DONE {algo}/{instance_name} "
                        f"story_frames={story_frames} rendered_frames={rendered_frames} mu={objective}"
                    )
                    print(msg, flush=True)
                    log.write(msg + "\n")
                    log.flush()
                except Exception as exc:  # noqa: BLE001
                    msg = f"[{done}/{total}] FAILED {algo}/{instance_name}: {type(exc).__name__}: {exc}"
                    print(msg, flush=True)
                    log.write(msg + "\n")
                    log.flush()


if __name__ == "__main__":
    main()
