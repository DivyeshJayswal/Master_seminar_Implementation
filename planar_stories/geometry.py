"""Segment intersection tests and crossing-graph construction.

The crossing graph X of a geometric graph G has one vertex per edge of G,
and an edge between two vertices iff the corresponding segments cross.
Crossing-free edges of G correspond to isolated vertices of X and are
removed (Remark 1 in the paper).
"""
from __future__ import annotations
import networkx as nx


def _orient(p, q, r):
    v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    if v > 1e-12:
        return 1
    if v < -1e-12:
        return -1
    return 0


def _on_segment(p, q, r):
    return (min(p[0], q[0]) - 1e-12 <= r[0] <= max(p[0], q[0]) + 1e-12 and
            min(p[1], q[1]) - 1e-12 <= r[1] <= max(p[1], q[1]) + 1e-12)


def segments_cross(a1, a2, b1, b2) -> bool:
    """True iff open segments a1a2 and b1b2 intersect.

    Segments sharing an endpoint are NOT considered crossing (adjacent
    edges of a straight-line drawing never 'cross').
    """
    o1, o2 = _orient(a1, a2, b1), _orient(a1, a2, b2)
    o3, o4 = _orient(b1, b2, a1), _orient(b1, b2, a2)
    if o1 != o2 and o3 != o4 and 0 not in (o1, o2, o3, o4):
        return True
    # Collinear overlap cases (degenerate; treated as crossing)
    if o1 == 0 and _on_segment(a1, a2, b1) and b1 not in (a1, a2):
        return True
    if o2 == 0 and _on_segment(a1, a2, b2) and b2 not in (a1, a2):
        return True
    if o3 == 0 and _on_segment(b1, b2, a1) and a1 not in (b1, b2):
        return True
    if o4 == 0 and _on_segment(b1, b2, a2) and a2 not in (b1, b2):
        return True
    return False


def crossing_graph(G: nx.Graph, pos: dict) -> nx.Graph:
    """Build the crossing graph X of geometric graph (G, pos).

    O(m^2) pairwise test (sufficient for benchmark sizes; the paper cites
    Balaban's O(m log m + chi) algorithm but does not require it).
    Isolated vertices (crossing-free edges) are removed per Remark 1.
    """
    edges = [tuple(sorted(e)) for e in G.edges()]
    X = nx.Graph()
    X.add_nodes_from(edges)
    for i in range(len(edges)):
        u1, v1 = edges[i]
        for j in range(i + 1, len(edges)):
            u2, v2 = edges[j]
            if len({u1, v1, u2, v2}) < 4:
                continue  # share an endpoint -> never a crossing
            if segments_cross(pos[u1], pos[v1], pos[u2], pos[v2]):
                X.add_edge(edges[i], edges[j])
    X.remove_nodes_from([n for n in X.nodes if X.degree(n) == 0])
    return X
