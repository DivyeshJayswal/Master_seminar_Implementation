"""Correctness tests: DP vs ILP oracle, story validity, heuristic <= optimum,
and the 2-plane optimality claim (Theorem 8a)."""
import random, sys
sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent.parent))
import networkx as nx
from planar_stories.pareto_pair import pareto_optimal_maximum_pair, ilp_max_pair
from planar_stories.greedy import advanced_greedy, simple_greedy
from planar_stories.ilp import solve_story_ilp
from planar_stories.story import mu, validate_story

def rand_graph(n, p, seed):
    G = nx.gnp_random_graph(n, p, seed=seed)
    G.remove_nodes_from([v for v in G if G.degree(v) == 0])
    return G

def test_dp_matches_ilp():
    for seed in range(25):
        G = rand_graph(random.Random(seed).randint(4, 13), 0.3, seed)
        if G.number_of_nodes() == 0: continue
        I1, I2 = pareto_optimal_maximum_pair(G)
        # validity
        assert not (I1 & I2)
        for I in (I1, I2):
            for u in I:
                for v in I:
                    assert u == v or not G.has_edge(u, v)
        mn, mx = ilp_max_pair(G)
        assert min(len(I1), len(I2)) == mn, (seed, len(I1), len(I2), mn, mx)
        assert max(len(I1), len(I2)) == mx, (seed, len(I1), len(I2), mn, mx)
    print("DP == ILP oracle on 25 random graphs: OK")

def test_stories_valid_and_bounded():
    for seed in range(12):
        G = rand_graph(10, 0.35, 100 + seed)
        if G.number_of_nodes() < 3: continue
        opt = solve_story_ilp(G, time_limit=120)
        assert opt["status"] == "optimal"
        for v1 in "abc":
            for v2 in "ab":
                s, _ = advanced_greedy(G, v1, v2, seed=seed)
                validate_story(G, s)
                assert mu(s) <= opt["mu"], (v1, v2, mu(s), opt["mu"])
        s = simple_greedy(G, seed=seed)
        validate_story(G, s)
        assert mu(s) <= opt["mu"]
    print("All stories valid; heuristic mu <= ILP optimum: OK")

def test_2plane_paths_cycles():
    # crossing graph = disjoint paths/cycles (max degree 2) => AG-1a optimal (Thm 8a)
    for seed in range(8):
        rng = random.Random(seed)
        G = nx.Graph(); base = 0
        for _ in range(rng.randint(2, 4)):
            k = rng.randint(2, 7)
            if rng.random() < 0.5:
                G.add_edges_from((base + i, base + i + 1) for i in range(k - 1))
            else:
                if k < 3: k = 3
                G.add_edges_from((base + i, base + (i + 1) % k) for i in range(k))
            base += k
        opt = solve_story_ilp(G, time_limit=120)
        s, _ = advanced_greedy(G, "a", "a", seed=seed)
        validate_story(G, s)
        assert mu(s) == opt["mu"], (seed, mu(s), opt["mu"])
    print("AG-1a optimal on max-degree-2 crossing graphs (Thm 8a): OK")

if __name__ == "__main__":
    test_dp_matches_ilp()
    test_stories_valid_and_bounded()
    test_2plane_paths_cycles()
    print("ALL TESTS PASSED")
