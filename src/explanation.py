from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Sequence, Tuple, Union

from core import OperationSymbol, Signature, Term


@dataclass(frozen=True)
class PatternVariable:
    name: str


Pattern = Union[PatternVariable, tuple]


@dataclass(frozen=True)
class RewriteRule:
    left: Pattern
    right: Pattern
    name: str = ""


def pvar(name: str) -> PatternVariable:
    return PatternVariable(name)


def pop(symbol: str, *children: Pattern) -> tuple:
    return (symbol,) + tuple(children)


def match(pattern: Pattern, term: Term, environment: Dict[str, Term] | None = None) -> Dict[str, Term] | None:
    env = {} if environment is None else dict(environment)
    if isinstance(pattern, PatternVariable):
        previous = env.get(pattern.name)
        if previous is None:
            env[pattern.name] = term
            return env
        return env if previous == term else None
    if term.is_variable:
        return None
    if not isinstance(pattern, tuple) or not pattern:
        raise TypeError(f"Invalid pattern: {pattern!r}")
    if pattern[0] != term.symbol or len(pattern) - 1 != len(term.children):
        return None
    for child_pattern, child_term in zip(pattern[1:], term.children):
        result = match(child_pattern, child_term, env)
        if result is None:
            return None
        env = result
    return env


def instantiate(pattern: Pattern, environment: Mapping[str, Term], signature: Signature) -> Term:
    if isinstance(pattern, PatternVariable):
        return environment[pattern.name]
    if not isinstance(pattern, tuple) or not pattern:
        raise TypeError(f"Invalid pattern: {pattern!r}")
    op = signature.by_name()[pattern[0]]
    return Term.operation(op, [instantiate(child, environment, signature) for child in pattern[1:]])


def rewrite_root(term: Term, rules: Sequence[RewriteRule], signature: Signature) -> Term | None:
    for rule in rules:
        environment = match(rule.left, term)
        if environment is not None:
            replacement = instantiate(rule.right, environment, signature)
            if replacement != term:
                return replacement
    return None


def normalize(term: Term, rules: Sequence[RewriteRule], signature: Signature) -> Term:
    """Bottom-up normalization for terminating size-decreasing systems.

    The function repeatedly normalizes children and applies root rules until a
    fixed point is reached. The methodology uses it only after termination and
    confluence have been separately certified or boundedly audited.
    """

    if term.is_variable:
        return term
    op = signature.by_name()[term.symbol]
    current = Term.operation(op, [normalize(child, rules, signature) for child in term.children])
    while True:
        replacement = rewrite_root(current, rules, signature)
        if replacement is None:
            return current
        current = normalize(replacement, rules, signature)


def subtract_explained_pairs(
    terms: Sequence[Term],
    pairs: Iterable[tuple[int, int]],
    rules: Sequence[RewriteRule],
    signature: Signature,
) -> set[tuple[int, int]]:
    normal_forms = [normalize(term, rules, signature) for term in terms]
    return {(i, j) for i, j in pairs if normal_forms[i] != normal_forms[j]}


def diagonal_idempotence_rule(operation_name: str = "m") -> RewriteRule:
    u = pvar("u")
    return RewriteRule(pop(operation_name, u, u, u), u, "diagonal-idempotence")


def right_cancellation_rule(operation_name: str = "m") -> RewriteRule:
    u, v = pvar("u"), pvar("v")
    return RewriteRule(pop(operation_name, u, v, v), u, "right-cancellation")
