"""One-command pipeline for the seminar evaluation.

Hardcoded choice:
    benchmark scale: paper-small

This runs the experiments and creates the evaluation plots/tables. Animation
scripts are kept separate and are not called by this pipeline.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SCALE = "paper-small"


def run_step(args):
    print("\n" + "=" * 80, flush=True)
    print("Running:", " ".join(args), flush=True)
    print("=" * 80, flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def main():
    python = sys.executable
    run_step([python, "scripts/run_experiments.py", SCALE])
    scale_key = SCALE.replace("-", "_")
    print("\nPipeline complete.")
    print(f"Results CSV: {ROOT / 'results' / f'results_{SCALE}.csv'}")
    print(f"Evaluation assets: {ROOT / 'results' / f'evaluation_{scale_key}' / 'evaluation_assets'}")


if __name__ == "__main__":
    main()
