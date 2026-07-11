from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from typing import Dict, Iterable, Iterator, Mapping, Sequence, Tuple

import numpy as np


@dataclass(frozen=True, order=True)
class OperationSymbol:
    name: str
    arity: int

    def __post_init__(self) -> None:
        if self.arity < 0:
            raise ValueError("Operation arity must be nonnegative")


@dataclass(frozen=True)
class Signature:
    operations: Tuple[OperationSymbol, ...]

    def __post_init__(self) -> None:
        names = [op.name for op in self.operations]
        if len(names) != len(set(names)):
            raise ValueError("Operation names must be unique")

    def by_name(self) -> Dict[str, OperationSymbol]:
        return {op.name: op for op in self.operations}


@dataclass(frozen=True)
class Term:
    """A first-order term in a purely functional signature."""

    symbol: str
    children: Tuple["Term", ...] = ()
    is_variable: bool = False

    @staticmethod
    def variable(name: str) -> "Term":
        return Term(name, (), True)

    @staticmethod
    def operation(symbol: OperationSymbol, children: Sequence["Term"]) -> "Term":
        children_tuple = tuple(children)
        if len(children_tuple) != symbol.arity:
            raise ValueError(
                f"{symbol.name} expects {symbol.arity} children, got {len(children_tuple)}"
            )
        return Term(symbol.name, children_tuple, False)

    @property
    def operation_nodes(self) -> int:
        if self.is_variable:
            return 0
        return 1 + sum(child.operation_nodes for child in self.children)

    @property
    def tree_size(self) -> int:
        if self.is_variable:
            return 1
        return 1 + sum(child.tree_size for child in self.children)

    @property
    def variables(self) -> frozenset[str]:
        if self.is_variable:
            return frozenset((self.symbol,))
        result: set[str] = set()
        for child in self.children:
            result.update(child.variables)
        return frozenset(result)

    def __str__(self) -> str:
        if self.is_variable:
            return self.symbol
        return f"{self.symbol}({','.join(map(str, self.children))})"


@dataclass
class FiniteAlgebra:
    """A finite algebra represented by exact operation tables."""

    signature: Signature
    order: int
    tables: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        if self.order < 1:
            raise ValueError("The carrier order must be positive")
        sig = self.signature.by_name()
        missing = set(sig) - set(self.tables)
        extra = set(self.tables) - set(sig)
        if missing or extra:
            raise ValueError(f"Table mismatch; missing={missing}, extra={extra}")
        checked: Dict[str, np.ndarray] = {}
        for name, op in sig.items():
            table = np.asarray(self.tables[name], dtype=np.int64)
            expected = (self.order,) * op.arity
            if table.shape != expected:
                raise ValueError(f"{name} has shape {table.shape}, expected {expected}")
            if np.any(table < 0) or np.any(table >= self.order):
                raise ValueError(f"{name} contains values outside the carrier")
            checked[name] = table
        self.tables = checked

    def assignments(self, variables: Sequence[str]) -> np.ndarray:
        return np.asarray(list(product(range(self.order), repeat=len(variables))), dtype=np.int64)

    def evaluate_term(self, term: Term, variables: Sequence[str]) -> np.ndarray:
        assignment_matrix = self.assignments(variables)
        variable_index = {name: i for i, name in enumerate(variables)}
        sig = self.signature.by_name()

        @lru_cache(maxsize=None)
        def evaluate(node: Term) -> np.ndarray:
            if node.is_variable:
                try:
                    return assignment_matrix[:, variable_index[node.symbol]]
                except KeyError as exc:
                    raise ValueError(f"Unknown variable {node.symbol}") from exc
            op = sig[node.symbol]
            if len(node.children) != op.arity:
                raise ValueError(f"Malformed term {node}")
            child_values = [evaluate(child) for child in node.children]
            return self.tables[node.symbol][tuple(child_values)]

        return evaluate(term)

    def evaluate_terms(self, terms: Sequence[Term], variables: Sequence[str]) -> np.ndarray:
        return np.stack([self.evaluate_term(term, variables) for term in terms])


def enumerate_terms(
    signature: Signature,
    variables: Sequence[str],
    max_operation_nodes: int,
) -> list[Term]:
    """Enumerate all terms with at most ``max_operation_nodes`` operation nodes.

    This is exact and signature-independent. It is intended for bounded discovery
    universes; the number of terms can grow extremely rapidly.
    """

    if max_operation_nodes < 0:
        raise ValueError("max_operation_nodes must be nonnegative")
    exact: list[set[Term]] = [set() for _ in range(max_operation_nodes + 1)]
    exact[0].update(Term.variable(v) for v in variables)

    for nodes in range(1, max_operation_nodes + 1):
        for op in signature.operations:
            if op.arity == 0:
                exact[nodes].add(Term.operation(op, ()))
                continue
            # Distribute nodes-1 among the children.
            for composition in weak_compositions(nodes - 1, op.arity):
                child_pools = [tuple(exact[count]) for count in composition]
                if any(not pool for pool in child_pools):
                    continue
                for children in product(*child_pools):
                    exact[nodes].add(Term.operation(op, children))

    result: list[Term] = []
    for layer in exact:
        result.extend(sorted(layer, key=str))
    return result


def weak_compositions(total: int, parts: int) -> Iterator[Tuple[int, ...]]:
    if parts == 0:
        if total == 0:
            yield ()
        return
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in weak_compositions(total - first, parts - 1):
            yield (first,) + rest


def semantic_partition(values: np.ndarray) -> list[list[int]]:
    """Return exact term-function equivalence classes from a term-value matrix."""

    classes: Dict[bytes, list[int]] = {}
    for index, row in enumerate(values):
        classes.setdefault(np.ascontiguousarray(row).tobytes(), []).append(index)
    return list(classes.values())


def identity_pairs(values: np.ndarray) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for block in semantic_partition(values):
        for i, left in enumerate(block):
            for right in block[i + 1 :]:
                pairs.add((left, right))
    return pairs


def exact_identity_intersection(
    algebras: Sequence[FiniteAlgebra],
    terms: Sequence[Term],
    variables: Sequence[str],
) -> set[tuple[int, int]]:
    if not algebras:
        return set()
    common: set[tuple[int, int]] | None = None
    for algebra in algebras:
        pairs = identity_pairs(algebra.evaluate_terms(terms, variables))
        common = pairs if common is None else common & pairs
    return common or set()


def essential_coordinates(function_values: np.ndarray, order: int, arity: int) -> tuple[bool, ...]:
    tensor = np.asarray(function_values).reshape((order,) * arity)
    result: list[bool] = []
    for axis in range(arity):
        dependent = False
        for a in range(order):
            for b in range(a + 1, order):
                if np.any(np.take(tensor, a, axis=axis) != np.take(tensor, b, axis=axis)):
                    dependent = True
                    break
            if dependent:
                break
        result.append(dependent)
    return tuple(result)


def normalized_entropy(values: np.ndarray, order: int) -> float:
    counts = np.bincount(np.asarray(values, dtype=np.int64), minlength=order)
    probabilities = counts[counts > 0] / len(values)
    entropy = float(-(probabilities * np.log2(probabilities)).sum())
    return entropy / np.log2(order) if order > 1 else 0.0
