import sys, os, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from planar_stories.generators import benchmark
from planar_stories.experiments import run_benchmark

def main():
    start, end = int(sys.argv[1]), int(sys.argv[2])
    scale = sys.argv[3] if len(sys.argv) > 3 else "paper-small"
    csv_path = sys.argv[4] if len(sys.argv) > 4 else f"results/results_{scale}.csv"
    log_path = os.path.splitext(csv_path)[0] + ".log"
    instances = list(benchmark(scale))
    ilp_limit = 900 if scale == "paper" else 15
    h1a_limit = 600 if scale == "paper" else 45
    chunk = instances[start:min(end, len(instances))]
    print(f"Chunk {start}:{end} from {scale}: {len(chunk)} instances")
    print(f"CSV: {csv_path}")
    print(f"Log: {log_path}")
    run_benchmark(chunk, csv_path, ilp_limit=ilp_limit,
                  h1a_limit=h1a_limit, log_path=log_path, resume=True)
    print("chunk done")


if __name__ == "__main__":
    main()
