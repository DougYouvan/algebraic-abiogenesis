from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from core import (
    FiniteAlgebra,
    Signature,
    Term,
    essential_coordinates,
    exact_identity_intersection,
    normalized_entropy,
    semantic_partition,
)
from explanation import RewriteRule, normalize, subtract_explained_pairs


@dataclass(frozen=True)
class FertilityWeights:
    recurrent_pair: float = 1.0
    recurrent_block: float = 25.0
    depth_span: float = 5.0
    entropy: float = 10.0
    distinct_function: float = 0.05
    collapse_penalty: float = 2.0


@dataclass(frozen=True)
class SearchConfig:
    variables: tuple[str, ...]
    carrier_orders: tuple[int, ...]
    population_size: int = 40
    generations: int = 100
    elite_count: int = 8
    cell_mutation_probability: float = 0.05
    require_full_output_support: bool = True
    require_all_coordinates_essential: bool = True
    weights: FertilityWeights = field(default_factory=FertilityWeights)


@dataclass
class ScoredEcology:
    score: float
    algebras: list[FiniteAlgebra]
    residual_pairs: set[tuple[int, int]]
    exact_pairs: set[tuple[int, int]]
    diagnostics: dict


def random_algebra(signature: Signature, order: int, rng: np.random.Generator) -> FiniteAlgebra:
    tables = {
        op.name: rng.integers(0, order, size=(order,) * op.arity, dtype=np.int64)
        for op in signature.operations
    }
    return FiniteAlgebra(signature, order, tables)


def mutate_algebra(
    algebra: FiniteAlgebra,
    rng: np.random.Generator,
    cell_probability: float,
) -> FiniteAlgebra:
    tables: dict[str, np.ndarray] = {}
    changed = False
    for op in algebra.signature.operations:
        table = np.array(algebra.tables[op.name], copy=True)
        mask = rng.random(table.shape) < cell_probability
        if np.any(mask):
            changed = True
            coordinates = np.argwhere(mask)
            for coordinate in coordinates:
                index = tuple(int(value) for value in coordinate)
                old = int(table[index])
                replacement = int(rng.integers(0, algebra.order - 1))
                if replacement >= old:
                    replacement += 1
                table[index] = replacement
        tables[op.name] = table
    if not changed:
        op = algebra.signature.operations[int(rng.integers(0, len(algebra.signature.operations)))]
        table = tables[op.name]
        index = tuple(int(rng.integers(0, algebra.order)) for _ in range(op.arity))
        old = int(table[index])
        replacement = int(rng.integers(0, algebra.order - 1))
        if replacement >= old:
            replacement += 1
        table[index] = replacement
    return FiniteAlgebra(algebra.signature, algebra.order, tables)


def primitive_diagnostics(algebra: FiniteAlgebra) -> dict:
    result: dict[str, dict] = {}
    for op in algebra.signature.operations:
        table = np.asarray(algebra.tables[op.name])
        flat = table.reshape(-1)
        result[op.name] = {
            "support": int(len(np.unique(flat))),
            "entropy": normalized_entropy(flat, algebra.order),
            "essential_coordinates": essential_coordinates(flat, algebra.order, op.arity),
        }
    return result


def score_ecology(
    algebras: Sequence[FiniteAlgebra],
    terms: Sequence[Term],
    config: SearchConfig,
    explanation_rules: Sequence[RewriteRule] = (),
) -> ScoredEcology:
    if not algebras:
        raise ValueError("An ecology must contain at least one algebra")
    signature = algebras[0].signature
    if any(algebra.signature != signature for algebra in algebras):
        raise ValueError("All algebras in an ecology must share a signature")

    primitive = [primitive_diagnostics(algebra) for algebra in algebras]
    for diagnostic in primitive:
        for op_data in diagnostic.values():
            if config.require_full_output_support and op_data["support"] < algebras[0].order:
                return ScoredEcology(-1e12, list(algebras), set(), set(), {"primitive": primitive})
            if config.require_all_coordinates_essential and not all(op_data["essential_coordinates"]):
                return ScoredEcology(-1e12, list(algebras), set(), set(), {"primitive": primitive})

    exact_pairs = exact_identity_intersection(algebras, terms, config.variables)
    residual_pairs = (
        subtract_explained_pairs(terms, exact_pairs, explanation_rules, signature)
        if explanation_rules
        else set(exact_pairs)
    )

    # Count residual connected blocks in the pair graph.
    adjacency = {index: set() for index in range(len(terms))}
    for left, right in residual_pairs:
        adjacency[left].add(right)
        adjacency[right].add(left)
    visited: set[int] = set()
    blocks: list[set[int]] = []
    for node, neighbours in adjacency.items():
        if not neighbours or node in visited:
            continue
        stack = [node]
        block: set[int] = set()
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            block.add(current)
            stack.extend(adjacency[current] - visited)
        blocks.append(block)

    depth_span = sum(
        max(terms[index].operation_nodes for index in block)
        - min(terms[index].operation_nodes for index in block)
        for block in blocks
    )
    distinct_counts = []
    for algebra in algebras:
        values = algebra.evaluate_terms(terms, config.variables)
        distinct_counts.append(len(semantic_partition(values)))

    entropy_mean = float(
        np.mean(
            [
                op_data["entropy"]
                for diagnostic in primitive
                for op_data in diagnostic.values()
            ]
        )
    )
    collapse = max(0, len(terms) // 4 - min(distinct_counts))
    w = config.weights
    score = (
        w.recurrent_pair * len(residual_pairs)
        + w.recurrent_block * len(blocks)
        + w.depth_span * depth_span
        + w.entropy * entropy_mean
        + w.distinct_function * sum(distinct_counts)
        - w.collapse_penalty * collapse
    )
    diagnostics = {
        "primitive": primitive,
        "exact_pairs": len(exact_pairs),
        "residual_pairs": len(residual_pairs),
        "residual_blocks": len(blocks),
        "depth_span": depth_span,
        "distinct_term_functions": distinct_counts,
        "entropy_mean": entropy_mean,
    }
    return ScoredEcology(score, list(algebras), residual_pairs, exact_pairs, diagnostics)


def evolve_ecologies(
    signature: Signature,
    terms: Sequence[Term],
    config: SearchConfig,
    explanation_rules: Sequence[RewriteRule] = (),
    seed: int = 0,
) -> tuple[ScoredEcology, list[dict]]:
    """Evolve cross-order ecologies rather than isolated operation tables."""

    rng = np.random.default_rng(seed)
    population: list[list[FiniteAlgebra]] = [
        [random_algebra(signature, order, rng) for order in config.carrier_orders]
        for _ in range(config.population_size)
    ]
    best: ScoredEcology | None = None
    history: list[dict] = []

    for generation in range(config.generations):
        scored = [
            score_ecology(ecology, terms, config, explanation_rules)
            for ecology in population
        ]
        scored.sort(key=lambda item: item.score, reverse=True)
        if best is None or scored[0].score > best.score:
            best = ScoredEcology(
                scored[0].score,
                [
                    FiniteAlgebra(a.signature, a.order, {k: np.array(v, copy=True) for k, v in a.tables.items()})
                    for a in scored[0].algebras
                ],
                set(scored[0].residual_pairs),
                set(scored[0].exact_pairs),
                dict(scored[0].diagnostics),
            )
        history.append(
            {
                "generation": generation,
                "best": scored[0].score,
                "mean": float(np.mean([item.score for item in scored])),
                "residual_pairs": len(scored[0].residual_pairs),
            }
        )

        elites = scored[: config.elite_count]
        next_population = [
            [
                FiniteAlgebra(a.signature, a.order, {k: np.array(v, copy=True) for k, v in a.tables.items()})
                for a in item.algebras
            ]
            for item in elites
        ]
        while len(next_population) < config.population_size:
            parent = elites[int(rng.integers(0, len(elites)))]
            child = [
                FiniteAlgebra(a.signature, a.order, {k: np.array(v, copy=True) for k, v in a.tables.items()})
                for a in parent.algebras
            ]
            index = int(rng.integers(0, len(child)))
            child[index] = mutate_algebra(
                child[index], rng, config.cell_mutation_probability
            )
            next_population.append(child)
        population = next_population

    assert best is not None
    return best, history
