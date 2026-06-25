"""Planar story representation & validation.

We work entirely in the *crossing graph* domain (Section 3 of the paper):
a planar frame of G  <->  an independent set of X,
a planar story of G  <->  a sequence of independent sets obeying
  (1) every frame independent,
  (2) every vertex of X appears in a non-empty consecutive subsequence,
  (3) frame i (i>=2) = frame i-1 + exactly one new vertex e, minus N(e).
"""
from __future__ import annotations
import networkx as nx


def mu(story) -> int:
    """Minimum frame size of a story (the objective)."""
    return min(len(f) for f in story)


def validate_story(X: nx.Graph, story) -> bool:
    """Check the three conditions of Definition (Section 3). Raises on failure."""
    n = X.number_of_nodes()
    seen = set()
    if not story:
        raise ValueError("empty story")
    # condition 1: independence
    for i, F in enumerate(story):
        F = set(F)
        for u in F:
            for v in F:
                if u != v and X.has_edge(u, v):
                    raise ValueError(f"frame {i} not independent: {u},{v}")
    # condition 3: one new vertex per step, neighbours removed
    prev = set(story[0])
    seen |= prev
    for i in range(1, len(story)):
        cur = set(story[i])
        new = cur - prev
        if len(new) != 1:
            raise ValueError(f"frame {i}: expected exactly 1 new vertex, got {len(new)}")
        e = next(iter(new))
        if e in seen:
            raise ValueError(f"frame {i}: vertex {e} re-enters the story")
        expected = (prev - set(X.neighbors(e))) | {e}
        if cur != expected:
            raise ValueError(f"frame {i}: frame does not equal prev - N(e) + e")
        seen.add(e)
        prev = cur
    # condition 2: coverage
    if len(seen) != n:
        raise ValueError(f"story covers {len(seen)}/{n} vertices of X")
    return True
