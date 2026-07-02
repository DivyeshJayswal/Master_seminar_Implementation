import argparse
import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from planar_stories.generators import benchmark
from planar_stories.experiments import run_benchmark

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("scale", nargs="?", default="paper-small")
    parser.add_argument("csv_path", nargs="?")
    parser.add_argument("--ilp-limit", type=int)
    parser.add_argument("--h1a-limit", type=int)
    parser.add_argument("--ilp-max-nv", type=int)
    args = parser.parse_args()
    start, end, scale = args.start, args.end, args.scale
    csv_path = args.csv_path or f"results/results_{scale}.csv"
    log_path = os.path.splitext(csv_path)[0] + ".log"
    instances = list(benchmark(scale))
    if scale in ("paper", "paper-medium"):
        ilp_limit, h1a_limit = 900, 600
    else:
        ilp_limit, h1a_limit = 15, 45
    if args.ilp_limit is not None:
        ilp_limit = args.ilp_limit
    if args.h1a_limit is not None:
        h1a_limit = args.h1a_limit
    ilp_max_nv = 59 if scale == "paper-medium" else None
    if args.ilp_max_nv is not None:
        ilp_max_nv = args.ilp_max_nv
    chunk = instances[start:min(end, len(instances))]
    print(f"Chunk {start}:{end} from {scale}: {len(chunk)} instances")
    print(f"CSV: {csv_path}")
    print(f"Log: {log_path}")
    print(f"ILP max |V(X)| guard: {ilp_max_nv}")
    run_benchmark(chunk, csv_path, ilp_limit=ilp_limit,
                  h1a_limit=h1a_limit, log_path=log_path, resume=True,
                  ilp_max_nv=ilp_max_nv)
    print("chunk done")


if __name__ == "__main__":
    main()
