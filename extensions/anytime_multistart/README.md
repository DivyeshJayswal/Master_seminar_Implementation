# Anytime Multi-start Greedy Extension

This folder contains an experimental extension of the original Advanced Greedy
heuristics.  It repeatedly runs randomized greedy constructions under a time
budget and returns the best story found so far.

Run the `paper-small` comparison:

```bash
python -m extensions.anytime_multistart.run_paper_small --scale paper-small
```

Outputs are written to:

```text
results/anytime_multistart_paper_small/
```

For the medium subset, first create the baseline CSV and then run the anytime
comparison:

```bash
python scripts/run_experiments.py paper-medium
python -m extensions.anytime_multistart.run_paper_small --scale paper-medium --budgets 0.1 1 5
```

The original implementation under `planar_stories/` is not modified.
