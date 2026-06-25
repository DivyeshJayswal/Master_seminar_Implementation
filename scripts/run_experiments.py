"""Run the benchmark and produce all figures/tables.

Usage:
    python scripts/run_experiments.py paper-small  # scaled-down exact released benchmark
    python scripts/run_experiments.py paper        # full released 637-instance benchmark
    python scripts/run_experiments.py demo         # generated smoke-test benchmark
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from planar_stories.generators import benchmark
from planar_stories.experiments import run_benchmark
from planar_stories.plotting import make_all

def main():
    scale = sys.argv[1] if len(sys.argv) > 1 else "demo"
    ilp_limit = 900 if scale == "paper" else 15
    h1a_limit = 600 if scale == "paper" else 45
    outdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(outdir, exist_ok=True)
    csv_path = sys.argv[2] if len(sys.argv) > 2 else os.path.join(outdir, f"results_{scale}.csv")
    log_path = os.path.splitext(csv_path)[0] + ".log"

    instances = list(benchmark(scale))
    print(f"{len(instances)} instances, ILP limit {ilp_limit}s, 1a limit {h1a_limit}s")
    print(f"CSV: {csv_path}")
    print(f"Log: {log_path}")
    run_benchmark(instances, csv_path, ilp_limit=ilp_limit,
                  h1a_limit=h1a_limit, log_path=log_path, resume=True)
    make_all(csv_path, instances, outdir)
    print("Done. See", outdir)


if __name__ == "__main__":
    main()
