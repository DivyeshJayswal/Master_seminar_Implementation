"""Run the benchmark and produce all figures/tables.

Usage:
    python scripts/run_experiments.py paper-small  # scaled-down exact released benchmark
    python scripts/run_experiments.py paper        # full released 637-instance benchmark
    python scripts/run_experiments.py demo         # generated smoke-test benchmark
"""
import argparse
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from planar_stories.generators import benchmark
from planar_stories.experiments import run_benchmark
from planar_stories.plotting import make_all

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scale", nargs="?", default="demo")
    parser.add_argument("csv_path", nargs="?")
    parser.add_argument("--ilp-limit", type=int)
    parser.add_argument("--h1a-limit", type=int)
    parser.add_argument("--ilp-max-nv", type=int)
    args = parser.parse_args()

    scale = args.scale
    if scale in ("paper", "paper-medium"):
        ilp_limit, h1a_limit = 900, 600
    else:
        ilp_limit, h1a_limit = 15, 45
    if args.ilp_limit is not None:
        ilp_limit = args.ilp_limit
    if args.h1a_limit is not None:
        h1a_limit = args.h1a_limit
    # CBC can abort inside native code on some larger/dense medium instances.
    # Keep paper time limits where ILP is run, but skip exact solving above
    # this guard so the heuristic evaluation can finish reproducibly.
    ilp_max_nv = 59 if scale == "paper-medium" else None
    if args.ilp_max_nv is not None:
        ilp_max_nv = args.ilp_max_nv
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)
    csv_path = args.csv_path or os.path.join(results_dir, f"results_{scale}.csv")
    log_path = os.path.splitext(csv_path)[0] + ".log"
    asset_dir = os.path.join(results_dir, f"evaluation_{scale.replace('-', '_')}")
    os.makedirs(asset_dir, exist_ok=True)

    instances = list(benchmark(scale))
    print(f"{len(instances)} instances, ILP limit {ilp_limit}s, 1a limit {h1a_limit}s")
    print(f"ILP max |V(X)| guard: {ilp_max_nv}")
    print(f"CSV: {csv_path}")
    print(f"Log: {log_path}")
    print(f"Evaluation assets: {asset_dir}")
    run_benchmark(instances, csv_path, ilp_limit=ilp_limit,
                  h1a_limit=h1a_limit, log_path=log_path, resume=True,
                  ilp_max_nv=ilp_max_nv)
    make_all(csv_path, instances, asset_dir)
    print("Done. See", asset_dir)


if __name__ == "__main__":
    main()
