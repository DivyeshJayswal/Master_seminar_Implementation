"""Benchmark instance loaders and small smoke-test generators.

For report experiments, use ``benchmark("paper")``, ``benchmark("paper-medium")``
or ``benchmark("paper-small")``. These modes load the released companion
benchmark for the paper:

* geometric graph drawings: random and real graphs, converted to crossing
  graphs locally;
* crossing-graph benchmark classes: caterpillars, trees, series-parallel
  graphs, and planar graphs, read directly as crossing graphs.

The ``demo`` mode at the bottom of this file remains only as a quick
generated smoke test for development.
"""
from __future__ import annotations
from pathlib import Path
import random
import re
import networkx as nx
from .geometry import crossing_graph


PAPER_BENCHMARK_ROOT = (
    Path(__file__).resolve().parent.parent
    / "external"
    / "edge-based-graph-stories"
    / "graphgenerator"
)


def read_hog(path):
    """Read the benchmark .txt format used by the paper repository.

    The first line is the number of vertices. Each following line stores
    x-coordinate, y-coordinate, and the adjacency list of that vertex.
    """
    graph = nx.Graph()
    pos = {}
    with open(path, "r", encoding="utf-8") as fh:
        n = int(fh.readline().strip())
        graph.add_nodes_from(range(n))
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            x, y, *neighbors = line.strip().split()
            pos[i] = (float(x), float(y))
            for u in neighbors:
                graph.add_edge(i, int(u))
    return graph, pos


def _natural_key(path):
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", Path(path).name)]


def geometric_from_graph(G: nx.Graph, seed=0):
    """Force-directed (Fruchterman-Reingold) drawing -> crossing graph."""
    G = nx.Graph(G)
    G.remove_edges_from(nx.selfloop_edges(G))
    pos = nx.spring_layout(G, seed=seed)  # FR algorithm
    return crossing_graph(G, pos)


def random_geometric_instance(n, d, seed):
    """random graphs class: ER G(n, m=d*n) + FR drawing -> crossing graph."""
    m = int(round(d * n))
    G = nx.gnm_random_graph(n, m, seed=seed)
    return geometric_from_graph(G, seed=seed)


def random_caterpillar(n, seed):
    rng = random.Random(seed)
    if n < 3:
        return nx.path_graph(n)
    s = rng.randint(2, max(2, n - 1))           # spine length
    G = nx.path_graph(s)
    for leaf in range(s, n):
        G.add_edge(leaf, rng.randrange(s))
    return G


def random_tree(n, seed):
    return nx.random_labeled_tree(n, seed=seed)  # uniform via Pruefer


def random_series_parallel(n, d, seed):
    """Random partial 2-tree with ~d*n edges (series-parallel graphs are
    exactly the graphs of treewidth <= 2 w/o K4 minors; partial 2-trees)."""
    rng = random.Random(seed)
    G = nx.Graph([(0, 1), (0, 2), (1, 2)])
    for v in range(3, n):
        u, w = rng.choice(list(G.edges))
        G.add_edge(v, u); G.add_edge(v, w)
    target = int(round(d * n))
    edges = list(G.edges)
    rng.shuffle(edges)
    for e in edges:
        if G.number_of_edges() <= target:
            break
        G.remove_edge(*e)
        if not nx.is_connected(G):
            G.add_edge(*e)
    return G


def random_planar(n, d, seed):
    """Random connected planar graph with ~d*n edges: random tree + greedy
    planarity-preserving edge insertions."""
    rng = random.Random(seed)
    G = nx.random_labeled_tree(n, seed=seed)
    target = int(round(d * n))
    tries = 0
    while G.number_of_edges() < target and tries < 50 * target:
        u, v = rng.randrange(n), rng.randrange(n)
        tries += 1
        if u == v or G.has_edge(u, v):
            continue
        G.add_edge(u, v)
        ok, _ = nx.check_planarity(G)
        if not ok:
            G.remove_edge(u, v)
    return G


def _paper_txt_graph(path):
    graph, _ = read_hog(path)
    return graph


def _paper_geometric_crossing_graph(path):
    graph, pos = read_hog(path)
    return crossing_graph(graph, pos)


def _paper_files(class_name, root=PAPER_BENCHMARK_ROOT):
    root = Path(root)
    if class_name == "random":
        return sorted((root / "er_random_graphs_v2").glob("*.txt"), key=_natural_key)
    if class_name == "real":
        return sorted((root / "real_graphs").glob("*.txt"), key=_natural_key)
    if class_name == "caterpillars":
        return sorted((root / "caterpillar").glob("*.txt"), key=_natural_key)
    if class_name == "trees":
        return sorted((root / "trees").glob("*.txt"), key=_natural_key)
    if class_name == "series-parallel":
        files = sorted((root / "series-parallel" / "series-parallel-drawings").glob("*.txt"), key=_natural_key)
        # The released repository contains 10 additional n=80 drawings.
        # The paper reports n in {10,20,...,70}, i.e. 105 instances.
        return [p for p in files if int(p.stem.split("_")[1]) <= 70]
    if class_name == "planar":
        return sorted((root / "planar_graphs" / "planar_drawings").glob("*.txt"), key=_natural_key)
    raise ValueError(f"unknown paper benchmark class: {class_name}")


def _paper_small_files(class_name, files):
    """Deterministic representative subset of the released benchmark."""
    out = []
    if class_name == "random":
        wanted_n = {10, 20, 30}
        wanted_d = {12, 16, 20, 24}
        wanted_rep = {1, 2}
        for p in files:
            _, _, n, d, rep = p.stem.split("_")
            if int(n) in wanted_n and int(d) in wanted_d and int(rep) in wanted_rep:
                out.append(p)
        return out
    if class_name == "real":
        return files
    if class_name == "caterpillars":
        for p in files:
            _, n, rep = p.stem.split("-")
            if int(n) in {10, 20, 30} and int(rep) < 4:
                out.append(p)
        return out
    if class_name == "trees":
        by_n = {}
        for p in files:
            _, n, _ = p.stem.split("_")
            by_n.setdefault(int(n), []).append(p)
        for n in (10, 20, 30, 40, 50, 60, 70, 80):
            out.extend(by_n.get(n, [])[:2])
        return out
    if class_name == "series-parallel":
        wanted_n = {10, 20, 30, 40, 50, 60, 70}
        wanted_d = {12, 14, 16}
        for p in files:
            _, n, d, rep = p.stem.split("_")
            if int(n) in wanted_n and int(d) in wanted_d and int(rep) == 1:
                out.append(p)
        return out
    if class_name == "planar":
        wanted_n = {10, 20, 30}
        wanted_d = {12, 16, 20, 24}
        wanted_rep = {1, 2, 3}
        for p in files:
            _, n, d, rep = p.stem.split("_")
            if int(n) in wanted_n and int(d) in wanted_d and int(rep) in wanted_rep:
                out.append(p)
        return out
    raise ValueError(f"unknown paper benchmark class: {class_name}")


def _paper_medium_files(class_name, files):
    """Larger deterministic subset for extension experiments.

    This scale is intended to sit between ``paper-small`` and the full paper
    benchmark: it keeps all real-world drawings, includes more sizes and
    repetitions for generated classes, and remains practical for local runs.
    """
    out = []
    if class_name == "random":
        wanted_n = {10, 20, 30, 40, 50}
        wanted_d = {12, 16, 20, 24}
        wanted_rep = {1, 2, 3}
        for p in files:
            _, _, n, d, rep = p.stem.split("_")
            if int(n) in wanted_n and int(d) in wanted_d and int(rep) in wanted_rep:
                out.append(p)
        return out
    if class_name == "real":
        return files
    if class_name == "caterpillars":
        for p in files:
            _, n, rep = p.stem.split("-")
            if int(n) in {10, 20, 30, 40, 50} and int(rep) < 5:
                out.append(p)
        return out
    if class_name == "trees":
        by_n = {}
        for p in files:
            _, n, _ = p.stem.split("_")
            by_n.setdefault(int(n), []).append(p)
        for n in (10, 20, 30, 40, 50, 60, 70, 80):
            out.extend(by_n.get(n, [])[:4])
        return out
    if class_name == "series-parallel":
        wanted_n = {10, 20, 30, 40, 50, 60, 70}
        wanted_d = {12, 14, 16}
        wanted_rep = {1, 2, 3}
        for p in files:
            _, n, d, rep = p.stem.split("_")
            if int(n) in wanted_n and int(d) in wanted_d and int(rep) in wanted_rep:
                out.append(p)
        return out
    if class_name == "planar":
        wanted_n = {10, 20, 30, 40, 50}
        wanted_d = {12, 16, 20, 24}
        wanted_rep = {1, 2, 3}
        for p in files:
            _, n, d, rep = p.stem.split("_")
            if int(n) in wanted_n and int(d) in wanted_d and int(rep) in wanted_rep:
                out.append(p)
        return out
    raise ValueError(f"unknown paper benchmark class: {class_name}")


def paper_benchmark(scale="paper", root=PAPER_BENCHMARK_ROOT):
    """Yield instances from the released benchmark accompanying the paper.

    For random and real graph classes the files are geometric graph drawings,
    so we construct the crossing graph. For caterpillars, trees,
    series-parallel graphs, and planar graphs the files are already the
    crossing graphs used in the paper's Crossing Graphs benchmark.

    scale='paper' yields the 637 instances described in the paper.
    scale='paper-medium' yields a larger deterministic subset of those files.
    scale='paper-small' yields a compact deterministic subset of those files.
    """
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(
            f"paper benchmark not found at {root}. Clone "
            "https://github.com/ekatsanou/edge-based-graph-stories "
            "under external/edge-based-graph-stories first."
        )

    classes = ["random", "real", "caterpillars", "trees", "series-parallel", "planar"]
    for cls in classes:
        files = _paper_files(cls, root)
        if scale == "paper-small":
            files = _paper_small_files(cls, files)
        elif scale == "paper-medium":
            files = _paper_medium_files(cls, files)
        for path in files:
            if cls in ("random", "real"):
                X = _paper_geometric_crossing_graph(path)
            else:
                X = _paper_txt_graph(path)
            if X.number_of_nodes() > 0:
                yield cls, path.stem, X


# --------------------------------------------------------------------------
# Benchmark suites. Use paper/paper-small for experiments; demo is synthetic
# and intended only for quick development checks.
# --------------------------------------------------------------------------
def benchmark(scale="demo"):
    """Yield (class_name, instance_id, X) where X is the crossing graph."""
    if scale in ("paper", "paper-medium", "paper-small"):
        yield from paper_benchmark(scale)
        return

    if scale == "paper":
        rand_ns, rand_reps = range(10, 101, 10), 5
        cat_ns, tree_ns = range(10, 61, 10), range(10, 81, 10)
        sp_ns, pl_ns = range(10, 71, 10), range(10, 91, 10)
        reps = 10; sp_reps = pl_reps = 5
    else:  # demo
        rand_ns, rand_reps = (10, 20, 30), 2
        cat_ns, tree_ns = (10, 20, 30), (10, 20, 30)
        sp_ns, pl_ns = (10, 20, 30), (10, 20, 30)
        reps = 3; sp_reps = pl_reps = 2

    for n in rand_ns:
        for d in (1.2, 1.6, 2.0, 2.4):
            for s in range(rand_reps):
                X = random_geometric_instance(n, d, seed=1000 * n + int(10 * d) + s)
                if X.number_of_nodes() > 0:
                    yield "random", f"rand_n{n}_d{d}_s{s}", X
    for n in cat_ns:
        for s in range(reps):
            yield "caterpillars", f"cat_n{n}_s{s}", random_caterpillar(n, seed=n * 100 + s)
    for n in tree_ns:
        for s in range(reps):
            yield "trees", f"tree_n{n}_s{s}", random_tree(n, seed=n * 100 + s)
    for n in sp_ns:
        for d in (1.2, 1.4, 1.6):
            for s in range(sp_reps):
                yield "series-parallel", f"sp_n{n}_d{d}_s{s}", random_series_parallel(n, d, seed=n * 100 + s)
    for n in pl_ns:
        for d in (1.2, 1.6, 2.0, 2.4):
            for s in range(pl_reps):
                yield "planar", f"pl_n{n}_d{d}_s{s}", random_planar(n, d, seed=n * 100 + s)
