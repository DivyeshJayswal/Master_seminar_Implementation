"""Exact ILP for MaxMinFramePlanarStory (Section 6), translated to the
crossing-graph domain: edges of G == vertices of X, crossings == edges of X.

Implemented with python-mip (CBC). The paper uses Gurobi 12; CBC is
open-source so absolute runtimes will be slower, but the model is
identical (constraints (1)-(10)).
"""
from __future__ import annotations
import time
import networkx as nx
import mip


def solve_story_ilp(X: nx.Graph, time_limit=900, tau=None):
    """Solve the ILP from Section 6.

    Returns dict with: status ('optimal'|'feasible'|'infeasible'),
    mu (incumbent objective), bound (best upper bound), gap, runtime,
    and the story (list of frozensets) reconstructed from x-variables.
    """
    nodes = list(X.nodes)
    nV = len(nodes)
    if nV == 0:
        return {"status": "optimal", "mu": 0, "bound": 0, "gap": 0.0,
                "runtime": 0.0, "story": [frozenset()]}
    tau = tau or nV
    idx = {v: i for i, v in enumerate(nodes)}

    m = mip.Model(sense=mip.MAXIMIZE)
    m.verbose = 0
    x = [[m.add_var(var_type=mip.BINARY) for _ in range(tau)] for _ in nodes]
    z = [[m.add_var(var_type=mip.BINARY) for _ in range(tau)] for _ in nodes]
    ymin = m.add_var(var_type=mip.INTEGER, lb=0)
    m.objective = ymin                                            # (1)

    for t in range(tau):
        for u, v in X.edges:                                      # (2)
            m += x[idx[u]][t] + x[idx[v]][t] <= 1
        m += mip.xsum(x[i][t] for i in range(nV)) >= ymin         # (4)
    for i in range(nV):
        m += mip.xsum(x[i][t] for t in range(tau)) >= 1           # (3)
        m += mip.xsum(z[i][t] for t in range(tau)) == 1           # (5)
        m += z[i][0] >= x[i][0]                                   # (7)
        for t in range(1, tau):
            m += z[i][t] + x[i][t - 1] >= x[i][t]                 # (6)
    for t in range(1, tau):
        m += mip.xsum(z[i][t] for i in range(nV)) <= 1            # (8)

    t0 = time.time()
    status = m.optimize(max_seconds=time_limit)
    rt = time.time() - t0

    if status in (mip.OptimizationStatus.OPTIMAL,):
        st = "optimal"
    elif status in (mip.OptimizationStatus.FEASIBLE,):
        st = "feasible"
    else:
        return {"status": "infeasible", "mu": None, "bound": m.objective_bound,
                "gap": None, "runtime": rt, "story": None}

    inc = int(round(m.objective_value))
    ub = m.objective_bound
    gap = 0.0 if st == "optimal" else max(0.0, (ub - inc) / max(ub, 1e-9))

    # Reconstruct a canonical story. The ILP allows edges to disappear even
    # when not crossed by the entering edge (never helps the objective, but
    # violates the strict definition). We therefore take F1 and the
    # insertion order from the solution and replay the deterministic rule
    # F_{i+1} = F_i - N(e) + e. By induction each replayed frame is a
    # superset of the ILP frame, so mu is preserved (and remains optimal).
    first = {}
    for v in nodes:
        for t in range(tau):
            if x[idx[v]][t].x >= 0.5:
                first[v] = t
                break
    F1 = {v for v in nodes if first.get(v, tau) == 0}
    order = sorted([v for v in nodes if first.get(v, 0) > 0], key=lambda v: first[v])
    cur, frames = set(F1), [frozenset(F1)]
    for e in order:
        cur -= set(X.neighbors(e))
        cur.add(e)
        frames.append(frozenset(cur))
    mu_repaired = min(len(f) for f in frames)
    return {"status": st, "mu": max(inc, mu_repaired), "bound": ub, "gap": gap,
            "runtime": rt, "story": frames}
