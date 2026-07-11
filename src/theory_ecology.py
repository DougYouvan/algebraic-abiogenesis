from __future__ import annotations

from itertools import combinations
from typing import Iterable, Sequence


def identity_overlap_matrix(identity_sets: Sequence[set[tuple[int, int]]]) -> list[list[int]]:
    return [
        [len(left & right) for right in identity_sets]
        for left in identity_sets
    ]


def identity_jaccard_matrix(identity_sets: Sequence[set[tuple[int, int]]]) -> list[list[float]]:
    result: list[list[float]] = []
    for left in identity_sets:
        row: list[float] = []
        for right in identity_sets:
            union = left | right
            row.append(len(left & right) / len(union) if union else 1.0)
        result.append(row)
    return result


def maximal_overlap_cliques(
    identity_sets: Sequence[set[tuple[int, int]]],
    threshold: int,
) -> list[tuple[int, ...]]:
    """Brute-force maximal cliques for small theory ecologies."""

    count = len(identity_sets)
    edges = {
        (i, j)
        for i in range(count)
        for j in range(i + 1, count)
        if len(identity_sets[i] & identity_sets[j]) >= threshold
    }
    cliques: list[tuple[int, ...]] = []
    for size in range(2, count + 1):
        for candidate in combinations(range(count), size):
            if all((min(i, j), max(i, j)) in edges for i, j in combinations(candidate, 2)):
                cliques.append(candidate)
    return [
        clique
        for clique in cliques
        if not any(set(clique) < set(other) for other in cliques)
    ]


def cross_order(clique: Iterable[int], orders: Sequence[int]) -> bool:
    return len({orders[index] for index in clique}) > 1
