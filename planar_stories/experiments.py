"""Experiment runner (Section 7 protocol).

For every benchmark instance we run the 6 Advanced Greedy variants and the
exact ILP, record runtimes / objective values / optimality gaps, and write
everything to results/results.csv for the plotting module.

Protocol details mirrored from the paper:
  - exact ILP time limit T (paper: 900 s),
  - Variant-1a heuristics get their own limit T' (paper: 600 s); instances
    where Phase 1a exceeds T' are marked unfeasible for AG-1a2*,
  - approximation ratio = heuristic mu / exact mu, on instances the ILP
    solved optimally within T.
"""
from __future__ import annotations
import csv
import logging
import os
from pathlib import Path
import time
import multiprocessing as mp
import networkx as nx

from .greedy import advanced_greedy
from .ilp import solve_story_ilp
from .story import mu, validate_story

VARIANTS = [("a", "a"), ("a", "b"), ("b", "a"), ("b", "b"), ("c", "a"), ("c", "b")]
FIELDS = ["cls", "iid", "nV", "nE", "algo", "mu", "runtime", "status", "gap"]
EXPECTED_ALGOS = {"ILP"} | {f"AG-1{v1}2{v2}" for v1, v2 in VARIANTS}


def _setup_logger(log_path):
    logger = logging.getLogger("planar_stories.experiments")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    if log_path:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(formatter)
        logger.addHandler(fh)
    return logger


def _completed_instances(out_csv):
    """Instances with all expected algorithm rows already written."""
    path = Path(out_csv)
    if not path.exists() or path.stat().st_size == 0:
        return set()
    by_instance = {}
    try:
        with path.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                key = (row.get("cls"), row.get("iid"))
                by_instance.setdefault(key, set()).add(row.get("algo"))
    except csv.Error:
        return set()
    return {key for key, algos in by_instance.items() if EXPECTED_ALGOS <= algos}


def _run_heuristic(args):
    X_data, v1, v2, seed = args
    X = nx.Graph(X_data)
    t0 = time.time()
    story, _ = advanced_greedy(X, v1, v2, seed=seed)
    rt = time.time() - t0
    validate_story(X, story)
    return mu(story), rt


def run_instance(cls, iid, X, ilp_limit=900, h1a_limit=600, seed=0, ilp_max_nv=None):
    rows = []
    edges = list(X.edges)
    nV, nE = X.number_of_nodes(), X.number_of_edges()

    if ilp_max_nv is not None and nV > ilp_max_nv:
        rows.append(dict(cls=cls, iid=iid, nV=nV, nE=nE, algo="ILP",
                         mu=None, runtime=None, status="not_run_large", gap=None))
    else:
        res = solve_story_ilp(X, time_limit=ilp_limit)
        rows.append(dict(cls=cls, iid=iid, nV=nV, nE=nE, algo="ILP",
                         mu=res["mu"], runtime=res["runtime"],
                         status=res["status"], gap=res["gap"]))
        if res["status"] == "optimal" and res["story"]:
            validate_story(X, res["story"])

    for v1, v2 in VARIANTS:
        name = f"AG-1{v1}2{v2}"
        limit = h1a_limit if v1 == "a" else None
        try:
            if limit:
                with mp.Pool(1) as pool:
                    r = pool.apply_async(_run_heuristic, ((list(edges), v1, v2, seed),))
                    m, rt = r.get(timeout=limit)
            else:
                m, rt = _run_heuristic((list(edges), v1, v2, seed))
            rows.append(dict(cls=cls, iid=iid, nV=nV, nE=nE, algo=name,
                             mu=m, runtime=rt, status="ok", gap=None))
        except (mp.TimeoutError, Exception) as exc:  # noqa: BLE001
            rows.append(dict(cls=cls, iid=iid, nV=nV, nE=nE, algo=name,
                             mu=None, runtime=None,
                             status=f"timeout/{type(exc).__name__}", gap=None))
    return rows


def run_benchmark(instances, out_csv, ilp_limit=900, h1a_limit=600,
                  verbose=True, log_path=None, resume=True, ilp_max_nv=None):
    """Run instances and append results without overwriting existing CSV data.

    Results for an instance are buffered in memory and appended only after all
    algorithms for that instance have finished. The file is flushed and fsynced
    after each instance, so an interrupted run can be resumed safely.
    """
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    logger = _setup_logger(log_path)
    instances = [(cls, iid, X) for cls, iid, X in instances if X.number_of_nodes() > 0]
    completed = _completed_instances(out_path) if resume else set()
    total = len(instances)
    done_at_start = sum(1 for cls, iid, _ in instances if (cls, iid) in completed)
    need_header = not out_path.exists() or out_path.stat().st_size == 0

    logger.info("CSV path: %s", out_path)
    logger.info("ILP limit: %ss; AG-1a limit: %ss; ILP max |V(X)|: %s",
                ilp_limit, h1a_limit, ilp_max_nv)
    logger.info("Resume enabled: %s; completed at start: %d/%d", resume, done_at_start, total)

    with out_path.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if need_header:
            w.writeheader()
            fh.flush()
            os.fsync(fh.fileno())

        finished = done_at_start
        t0 = time.time()
        for k, (cls, iid, X) in enumerate(instances, start=1):
            remaining = total - finished
            if resume and (cls, iid) in completed:
                if verbose:
                    print(f"[{k}/{total}] SKIP {cls}/{iid} already complete "
                          f"({finished}/{total} complete, {remaining} remaining)", flush=True)
                continue

            msg = (f"[{k}/{total}] START {cls}/{iid} |V(X)|={X.number_of_nodes()} "
                   f"|E(X)|={X.number_of_edges()} ({finished}/{total} complete, "
                   f"{remaining} remaining)")
            if verbose:
                print(msg, flush=True)
            logger.info(msg)

            try:
                rows = run_instance(cls, iid, X, ilp_limit, h1a_limit,
                                    ilp_max_nv=ilp_max_nv)
            except Exception:  # noqa: BLE001
                logger.exception("Fatal failure on instance %s/%s", cls, iid)
                if verbose:
                    print(f"[{k}/{total}] FAILED {cls}/{iid}; see log {log_path}", flush=True)
                continue

            for row in rows:
                w.writerow(row)
            fh.flush()
            os.fsync(fh.fileno())

            finished += 1
            elapsed = time.time() - t0
            avg = elapsed / max(1, finished - done_at_start)
            eta = avg * (total - finished)
            statuses = ", ".join(f"{r['algo']}={r['status']}" for r in rows)
            msg = (f"[{k}/{total}] DONE {cls}/{iid} ({finished}/{total} complete, "
                   f"{total - finished} remaining, eta {eta/60:.1f} min)")
            if verbose:
                print(msg, flush=True)
            logger.info("%s; %s", msg, statuses)
