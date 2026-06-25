"""Variant 1a (Theorem 6): Pareto-optimal maximum pair of independent sets.

Dynamic program over a *nice* tree decomposition with bag colourings
{white, red, blue}; for every (node, colouring) we store the list of
Pareto-optimal (alpha, beta) pairs together with backpointers so the
actual pair of sets (I1, I_tau) can be reconstructed.

Runtime O(3^w * poly), as in Theorem 6 of the paper. An exact ILP
formulation (`ilp_max_pair`) is included for unit-testing the DP.
"""
from __future__ import annotations
import sys
import networkx as nx
from networkx.algorithms.approximation import treewidth_min_fill_in

WHITE, RED, BLUE = 0, 1, 2


# --------------------------------------------------------------------------
# Nice tree decomposition
# --------------------------------------------------------------------------
class NiceNode:
    __slots__ = ("kind", "bag", "children", "vertex")

    def __init__(self, kind, bag, children=(), vertex=None):
        self.kind = kind              # 'leaf' | 'introduce' | 'forget' | 'join'
        self.bag = tuple(sorted(bag))  # canonical order
        self.children = list(children)
        self.vertex = vertex


def _intro_chain(target_bag, base_node, base_bag):
    node, cur = base_node, set(base_bag)
    for v in sorted(set(target_bag) - cur):
        cur.add(v)
        node = NiceNode("introduce", cur, [node], v)
    return node


def _forget_chain(target_bag, base_node, base_bag):
    node, cur = base_node, set(base_bag)
    for v in sorted(cur - set(target_bag)):
        cur.remove(v)
        node = NiceNode("forget", cur, [node], v)
    return node


def make_nice_td(X: nx.Graph) -> NiceNode:
    """Build a nice tree decomposition (empty-bag root) of X."""
    if X.number_of_nodes() == 0:
        return NiceNode("leaf", ())
    _, T = treewidth_min_fill_in(X)
    if T.number_of_nodes() == 0:           # single-bag corner case
        T = nx.Graph(); T.add_node(frozenset(X.nodes))
    root_bag = next(iter(T.nodes))
    order = list(nx.bfs_tree(T, root_bag).edges())
    children = {b: [] for b in T.nodes}
    for p, c in order:
        children[p].append(c)

    sys.setrecursionlimit(10000)

    def build(bag):
        kid_nodes = []
        for cb in children[bag]:
            sub = build(cb)                       # nice node with bag == cb
            sub = _forget_chain(set(cb) & set(bag), sub, cb)
            sub = _intro_chain(bag, sub, set(cb) & set(bag))
            kid_nodes.append(sub)
        if not kid_nodes:
            return _intro_chain(bag, NiceNode("leaf", ()), ())
        node = kid_nodes[0]
        for other in kid_nodes[1:]:
            node = NiceNode("join", bag, [node, other])
        return node

    top = build(root_bag)
    return _forget_chain((), top, root_bag)        # root has empty bag


# --------------------------------------------------------------------------
# Pareto-front utilities
# --------------------------------------------------------------------------
def _pareto(entries):
    """Keep Pareto-optimal (a, b, back) triples (maximize both a and b)."""
    entries.sort(key=lambda t: (-t[0], -t[1]))
    out, best_b = [], -1
    for a, b, back in entries:
        if b > best_b:
            out.append((a, b, back))
            best_b = b
    return out


# --------------------------------------------------------------------------
# The DP itself
# --------------------------------------------------------------------------
def _postorder(root):
    out, stack = [], [(root, False)]
    while stack:
        node, done = stack.pop()
        if done:
            out.append(node)
        else:
            stack.append((node, True))
            for ch in node.children:
                stack.append((ch, False))
    return out


def pareto_optimal_maximum_pair(X: nx.Graph):
    """Return (I1, I2) — a Pareto-optimal maximum pair of independent sets,
    ordered such that |I1| <= |I2|. Implements Theorem 6."""
    if X.number_of_nodes() == 0:
        return set(), set()
    root = make_nice_td(X)
    tables = {}            # id(node) -> {colouring: [(a, b, back), ...]}

    for node in _postorder(root):
        bag = node.bag
        if node.kind == "leaf":
            tables[id(node)] = {(): [(0, 0, None)]}

        elif node.kind == "introduce":
            child = node.children[0]
            v = node.vertex
            i = bag.index(v)
            ctab, tab = tables[id(child)], {}
            nbrs = set(X.neighbors(v))
            for cc, entries in ctab.items():
                for col in (WHITE, RED, BLUE):
                    if col != WHITE:
                        ok = True
                        for j, u in enumerate(child.bag):
                            if cc[j] == col and u in nbrs:
                                ok = False; break
                        if not ok:
                            continue
                    nc = cc[:i] + (col,) + cc[i:]
                    da, db = int(col == RED), int(col == BLUE)
                    lst = tab.setdefault(nc, [])
                    for k, (a, b, _) in enumerate(entries):
                        lst.append((a + da, b + db, ("i", cc, k)))
            tables[id(node)] = {c: _pareto(l) for c, l in tab.items()}

        elif node.kind == "forget":
            child = node.children[0]
            v = node.vertex
            i = child.bag.index(v)
            ctab, tab = tables[id(child)], {}
            for cc, entries in ctab.items():
                nc = cc[:i] + cc[i + 1:]
                lst = tab.setdefault(nc, [])
                for k, (a, b, _) in enumerate(entries):
                    lst.append((a, b, ("f", cc, k)))
            tables[id(node)] = {c: _pareto(l) for c, l in tab.items()}

        else:  # join
            l, r = node.children
            ltab, rtab, tab = tables[id(l)], tables[id(r)], {}
            for c, le in ltab.items():
                re = rtab.get(c)
                if re is None:
                    continue
                nr = sum(1 for x in c if x == RED)
                nb = sum(1 for x in c if x == BLUE)
                lst = []
                for kl, (a1, b1, _) in enumerate(le):
                    for kr, (a2, b2, _) in enumerate(re):
                        lst.append((a1 + a2 - nr, b1 + b2 - nb, ("j", c, kl, kr)))
                tab[c] = _pareto(lst)
            tables[id(node)] = tab

    # pick best pair at root: maximize min, then max (Pareto-optimal max pair)
    root_entries = tables[id(root)][()]
    best = max(root_entries, key=lambda t: (min(t[0], t[1]), max(t[0], t[1])))

    # ---------------- traceback -----------------
    I1, I2 = set(), set()
    stack = [(root, (), root_entries.index(best))]
    while stack:
        node, col, k = stack.pop()
        back = tables[id(node)][col][k][2]
        if node.kind == "introduce":
            v = node.vertex
            c = node.bag.index(v)
            if col[c] == RED:
                I1.add(v)
            elif col[c] == BLUE:
                I2.add(v)
        if back is None:
            continue
        if back[0] in ("i", "f"):
            stack.append((node.children[0], back[1], back[2]))
        else:
            stack.append((node.children[0], back[1], back[2]))
            stack.append((node.children[1], back[1], back[3]))

    if len(I1) > len(I2):
        I1, I2 = I2, I1
    return I1, I2


# --------------------------------------------------------------------------
# ILP reference implementation (for unit tests / Theorem 10 problem)
# --------------------------------------------------------------------------
def ilp_max_pair(X: nx.Graph, time_limit=60):
    """Exact maximum pair of independent sets via ILP (testing oracle).
    Returns (min_size, max_size)."""
    import mip
    nodes = list(X.nodes)

    def solve(extra_min=None, maximize_total=False):
        m = mip.Model(sense=mip.MAXIMIZE)
        m.verbose = 0
        r = {v: m.add_var(var_type=mip.BINARY) for v in nodes}
        b = {v: m.add_var(var_type=mip.BINARY) for v in nodes}
        for v in nodes:
            m += r[v] + b[v] <= 1
        for u, v in X.edges:
            m += r[u] + r[v] <= 1
            m += b[u] + b[v] <= 1
        if maximize_total:
            m += mip.xsum(r.values()) >= extra_min
            m += mip.xsum(b.values()) >= extra_min
            m.objective = mip.xsum(r.values()) + mip.xsum(b.values())
        else:
            y = m.add_var(var_type=mip.INTEGER, lb=0)
            m += y <= mip.xsum(r.values())
            m += y <= mip.xsum(b.values())
            m.objective = y
        m.optimize(max_seconds=time_limit)
        return int(round(m.objective_value))

    y_star = solve()
    total = solve(extra_min=y_star, maximize_total=True)
    return y_star, total - y_star
