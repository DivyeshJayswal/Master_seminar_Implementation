"""Anytime multi-start Advanced Greedy extension.

This module intentionally lives outside ``planar_stories`` so the original
paper reproduction stays unchanged.  The solver repeatedly builds randomized
Advanced Greedy stories and keeps the best bottleneck value seen so far.
"""
from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Iterable

import networkx as nx

from planar_stories.greedy import phase1_a
from planar_stories.story import mu, validate_story


DEFAULT_VARIANTS = (("b", "a"), ("b", "b"), ("c", "a"), ("c", "b"))


@dataclass(frozen=True)
class AnytimeResult:
    story: list[frozenset]
    mu: int
    runtime: float
    attempts: int
    best_variant: str
    improvements: tuple[tuple[float, int, str], ...]


def _choose_min_degree_random(X: nx.Graph, candidates: set, rng: random.Random):
    sub_deg = {v: sum(1 for u in X.neighbors(v) if u in candidates) for v in candidates}
    dmin = min(sub_deg.values())
    tied = [v for v, d in sub_deg.items() if d == dmin]
    return rng.choice(tied)


def _random_min_degree_is(
    X: nx.Graph,
    rng: random.Random,
    forbidden=frozenset(),
    limit: int | None = None,
):
    chosen = set()
    candidates = set(X.nodes) - set(forbidden)
    while candidates and (limit is None or len(chosen) < limit):
        v = _choose_min_degree_random(X, candidates, rng)
        chosen.add(v)
        candidates.discard(v)
        candidates -= set(X.neighbors(v))
    return chosen


def _phase1_b_random(X: nx.Graph, rng: random.Random):
    n = X.number_of_nodes()
    I1 = _random_min_degree_is(X, rng, limit=n // 2)
    It = _random_min_degree_is(X, rng, forbidden=I1)
    return I1, It


def _phase1_c_random(X: nx.Graph, rng: random.Random):
    I1, It = set(), set()
    used = set()

    def candidates(frame):
        out = set(X.nodes) - used
        for v in frame:
            out -= set(X.neighbors(v))
        return out

    turn = rng.randrange(2)
    while True:
        frame = I1 if turn == 0 else It
        cand = candidates(frame)
        if not cand:
            other = It if turn == 0 else I1
            if not candidates(other):
                break
            turn ^= 1
            continue
        v = _choose_min_degree_random(X, cand, rng)
        frame.add(v)
        used.add(v)
        turn ^= 1
    if len(I1) > len(It):
        I1, It = It, I1
    return I1, It


def _phase1(X: nx.Graph, variant1: str, rng: random.Random):
    if variant1 == "a":
        return phase1_a(X, rng)
    if variant1 == "b":
        return _phase1_b_random(X, rng)
    if variant1 == "c":
        return _phase1_c_random(X, rng)
    raise ValueError(f"unknown Phase-1 variant: {variant1}")


def _phase2_random(
    X: nx.Graph,
    I1: set,
    Itau: set,
    variant2: str,
    rng: random.Random,
):
    current = set(I1)
    future = set(X.nodes) - current
    story = [frozenset(current)]
    while future:
        admissible = []
        for e in future:
            if e not in Itau:
                admissible.append(e)
            elif all(u not in future for u in X.neighbors(e)):
                admissible.append(e)

        cur_deg = {e: sum(1 for u in X.neighbors(e) if u in current) for e in admissible}
        dmin = min(cur_deg.values())
        pool = [e for e in admissible if cur_deg[e] == dmin]

        if variant2 == "b" and len(pool) > 1:
            def benefit(e):
                removed_now = [u for u in X.neighbors(e) if u in current]
                future_crossed_by_removed = set()
                for u in removed_now:
                    future_crossed_by_removed |= {w for w in X.neighbors(u) if w in future and w != e}
                return len(future_crossed_by_removed)

            benefits = {e: benefit(e) for e in pool}
            bmax = max(benefits.values())
            pool = [e for e, b in benefits.items() if b == bmax]

        e = rng.choice(pool)
        current -= set(X.neighbors(e))
        current.add(e)
        future.discard(e)
        story.append(frozenset(current))
    return story


def _randomized_advanced_greedy(X: nx.Graph, variant1: str, variant2: str, rng: random.Random):
    I1, Itau = _phase1(X, variant1, rng)
    return _phase2_random(X, I1, Itau, variant2, rng)


def _variant_name(variant):
    return f"AG-1{variant[0]}2{variant[1]}"


def _scheduled_variants(
    X: nx.Graph,
    variants: Iterable[tuple[str, str]] | None,
    include_phase1a_small: bool,
    phase1a_max_nodes: int,
):
    scheduled = list(variants or DEFAULT_VARIANTS)
    if include_phase1a_small and X.number_of_nodes() <= phase1a_max_nodes:
        scheduled = [("a", "a"), ("a", "b")] + scheduled
    return scheduled


def anytime_multistart_greedy(
    X: nx.Graph,
    time_budget: float = 1.0,
    variants: Iterable[tuple[str, str]] | None = None,
    seed: int = 0,
    include_phase1a_small: bool = True,
    phase1a_max_nodes: int = 120,
    max_attempts: int | None = None,
) -> AnytimeResult:
    """Run randomized Advanced Greedy starts until the budget is exhausted."""
    snapshots = anytime_snapshots(
        X,
        budgets=[time_budget],
        variants=variants,
        seed=seed,
        include_phase1a_small=include_phase1a_small,
        phase1a_max_nodes=phase1a_max_nodes,
        max_attempts=max_attempts,
    )
    return snapshots[float(time_budget)]


def anytime_snapshots(
    X: nx.Graph,
    budgets: Iterable[float],
    variants: Iterable[tuple[str, str]] | None = None,
    seed: int = 0,
    include_phase1a_small: bool = True,
    phase1a_max_nodes: int = 120,
    max_attempts: int | None = None,
) -> dict[float, AnytimeResult]:
    """Run once up to ``max(budgets)`` and return best-so-far at each budget."""
    budgets = sorted(float(b) for b in budgets)
    if not budgets or budgets[0] <= 0:
        raise ValueError("budgets must contain positive values")

    rng = random.Random(seed)
    scheduled = _scheduled_variants(X, variants, include_phase1a_small, phase1a_max_nodes)
    t0 = time.perf_counter()
    max_budget = budgets[-1]
    attempts = 0
    best_story = None
    best_mu = -1
    best_variant = ""
    improvements: list[tuple[float, int, str]] = []
    timeline: list[tuple[float, int, list[frozenset], int, str, tuple[tuple[float, int, str], ...]]] = []

    # Always perform at least one attempt, even for very small budgets.
    while attempts == 0 or time.perf_counter() - t0 < max_budget:
        if max_attempts is not None and attempts >= max_attempts:
            break
        variant = scheduled[attempts % len(scheduled)]
        story = _randomized_advanced_greedy(X, variant[0], variant[1], rng)
        validate_story(X, story)
        value = mu(story)
        attempts += 1
        elapsed = time.perf_counter() - t0
        name = _variant_name(variant)
        if value > best_mu:
            best_story = story
            best_mu = value
            best_variant = name
            improvements.append((elapsed, value, name))
        timeline.append((elapsed, best_mu, best_story, attempts, best_variant, tuple(improvements)))

    if best_story is None:
        raise RuntimeError("anytime solver did not produce a story")

    out: dict[float, AnytimeResult] = {}
    final_elapsed = time.perf_counter() - t0
    for budget in budgets:
        chosen = None
        for entry in timeline:
            if entry[0] <= budget:
                chosen = entry
            else:
                break
        if chosen is None:
            chosen = timeline[0]
        elapsed, value, story, attempt_count, variant_name, imps = chosen
        out[budget] = AnytimeResult(
            story=story,
            mu=value,
            runtime=min(max(elapsed, budget), final_elapsed),
            attempts=attempt_count,
            best_variant=variant_name,
            improvements=imps,
        )
    return out
