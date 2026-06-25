"""Simple Greedy and Advanced Greedy heuristics (Section 5).

All heuristics operate on the crossing graph X. Frames are independent
sets of X. Variant naming follows the paper: AG-1x2y, x in {a,b,c},
y in {a,b}.
"""
from __future__ import annotations
import random
import networkx as nx
from .pareto_pair import pareto_optimal_maximum_pair


# --------------------------------------------------------------------------
# Phase 1 variants: compute (I1, Itau)
# --------------------------------------------------------------------------
def _min_degree_greedy_is(X: nx.Graph, forbidden=frozenset(), limit=None):
    """Greedily build an independent set by repeatedly taking a minimum-degree
    vertex of the remaining candidate subgraph (candidates exclude `forbidden`
    and neighbours of already-chosen vertices)."""
    chosen = set()
    cand = set(X.nodes) - set(forbidden)
    while cand and (limit is None or len(chosen) < limit):
        sub_deg = {v: sum(1 for u in X.neighbors(v) if u in cand) for v in cand}
        v = min(cand, key=lambda u: (sub_deg[u], str(u)))
        chosen.add(v)
        cand.discard(v)
        cand -= set(X.neighbors(v))
    return chosen


def phase1_a(X: nx.Graph, rng=None):
    """Variant 1a: Pareto-optimal maximum pair via the FPT DP (Theorem 6)."""
    I1, It = pareto_optimal_maximum_pair(X)
    return I1, It


def phase1_b(X: nx.Graph, rng=None):
    """Variant 1b: large IS of size <= |V(X)|/2, then maximal IS of X - I1."""
    n = X.number_of_nodes()
    I1 = _min_degree_greedy_is(X, limit=n // 2)
    It = _min_degree_greedy_is(X, forbidden=I1)
    return I1, It


def phase1_c(X: nx.Graph, rng=None):
    """Variant 1c: alternately grow I1 and Itau by min-degree vertices."""
    I1, It = set(), set()
    used = set()

    def candidates(Ii):
        c = set(X.nodes) - used
        for v in Ii:
            c -= set(X.neighbors(v))
        return c

    turn = 0
    while True:
        Ii = I1 if turn == 0 else It
        cand = candidates(Ii)
        if not cand:
            other = It if turn == 0 else I1
            if not candidates(other):
                break
            turn ^= 1
            continue
        # Variant 1c chooses a minimum-degree vertex in
        # X - I1 - Itau - N(Ii), i.e. in the candidate subgraph itself.
        sub_deg = {v: sum(1 for u in X.neighbors(v) if u in cand) for v in cand}
        v = min(cand, key=lambda u: (sub_deg[u], str(u)))
        Ii.add(v)
        used.add(v)
        turn ^= 1
    if len(I1) > len(It):
        I1, It = It, I1
    return I1, It


PHASE1 = {"a": phase1_a, "b": phase1_b, "c": phase1_c}


# --------------------------------------------------------------------------
# Phase 2: insert remaining edges one at a time
# --------------------------------------------------------------------------
def advanced_greedy_phase2(X, I1, Itau, variant2="a", rng=None, record_ties=None):
    """Run Phase 2 of Advanced Greedy from initial frame I1 with target final
    frame Itau. Returns the full story (list of sets).

    variant2='a': pick uniformly among admissible min-current-degree edges E'.
    variant2='b': restrict E' to E'' (max #future edges crossing C(e)).
    record_ties: optional list collecting (|E'|, |E''|) per step (Fig. 14a).
    """
    rng = rng or random.Random(0)
    current = set(I1)
    future = set(X.nodes) - current
    story = [frozenset(current)]
    while future:
        # admissible: not in Itau, or not crossed by any other future edge
        admissible = []
        for e in future:
            if e not in Itau:
                admissible.append(e)
            elif all(u not in future for u in X.neighbors(e)):
                admissible.append(e)
        cur_deg = {e: sum(1 for u in X.neighbors(e) if u in current) for e in admissible}
        dmin = min(cur_deg.values())
        Ep = [e for e in admissible if cur_deg[e] == dmin]
        pool = Ep
        if variant2 == "b":
            def benefit(e):
                Ce = [u for u in X.neighbors(e) if u in current]
                fut_cross = set()
                for u in Ce:
                    fut_cross |= {w for w in X.neighbors(u) if w in future and w != e}
                return len(fut_cross)
            if len(Ep) > 1:
                bvals = {e: benefit(e) for e in Ep}
                bmax = max(bvals.values())
                pool = [e for e in Ep if bvals[e] == bmax]
        if record_ties is not None:
            record_ties.append((len(Ep), len(pool)))
        e = rng.choice(sorted(pool, key=str))
        current -= set(X.neighbors(e))
        current.add(e)
        future.discard(e)
        story.append(frozenset(current))
    return story


def advanced_greedy(X: nx.Graph, variant1="c", variant2="a", seed=0, record_ties=None):
    """Full Advanced Greedy AG-1x2y. Returns (story, (I1, Itau))."""
    rng = random.Random(seed)
    I1, Itau = PHASE1[variant1](X, rng)
    story = advanced_greedy_phase2(X, I1, Itau, variant2, rng, record_ties)
    return story, (I1, Itau)


def simple_greedy(X: nx.Graph, seed=0):
    """Simple Greedy (Section 5): maximal-IS initial frame, then always insert
    a future edge of minimum current degree."""
    rng = random.Random(seed)
    current = _min_degree_greedy_is(X)
    future = set(X.nodes) - current
    story = [frozenset(current)]
    while future:
        cur_deg = {e: sum(1 for u in X.neighbors(e) if u in current) for e in future}
        dmin = min(cur_deg.values())
        e = rng.choice(sorted([f for f in future if cur_deg[f] == dmin], key=str))
        current -= set(X.neighbors(e))
        current.add(e)
        future.discard(e)
        story.append(frozenset(current))
    return story
