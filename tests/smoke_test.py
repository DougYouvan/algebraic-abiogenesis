from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core import OperationSymbol, Signature, Term, enumerate_terms
from explanation import normalize, right_cancellation_rule
from ternary_calibration import SIGNATURE, run_audit


def exhaustive_order_two_count() -> int:
    count = 0
    for entries in itertools.product(range(2), repeat=8):
        table = np.asarray(entries, dtype=np.int64).reshape((2, 2, 2))
        if all(table[x, y, y] == x for x in range(2) for y in range(2)):
            count += 1
    return count


def main() -> None:
    result = run_audit(ROOT / "results" / "ternary_tables.json")

    assert result["term_universe_size"] == 300
    assert result["naive_cohort"]["common_identity_pairs"] == 41
    assert result["naive_cohort"]["unexplained_after_diagonal_idempotence"] == 0
    assert result["residual_fertility_cohort"]["models"] == 11
    assert result["residual_fertility_cohort"]["unexplained_after_diagonal_idempotence"] == 0

    coherent = result["coherent_ternary_calibration"]
    assert coherent["common_identity_pairs"] == 543
    assert coherent["unexplained_after_diagonal_idempotence"] == 502
    assert coherent["right_cancellation_law_holds"] is True
    assert coherent["unexplained_after_right_cancellation"] == 0

    assert exhaustive_order_two_count() == 16
    assert result["calibration_variety"]["initial_counts"]["2"] == 16
    assert result["calibration_variety"]["initial_counts"]["3"] == 3 ** 18

    # Rank-one bounded audit: every term reduces to the sole generator.
    x = Term.variable("x")
    rank_one_terms = enumerate_terms(SIGNATURE, ("x",), max_operation_nodes=3)
    rule = [right_cancellation_rule()]
    assert all(normalize(term, rule, SIGNATURE) == x for term in rank_one_terms)

    # A rank-two irreducible tower witnesses unbounded growth.
    y = Term.variable("y")
    op = SIGNATURE.operations[0]
    sequence = [x, y]
    for _ in range(8):
        sequence.append(Term.operation(op, (x, sequence[-2], sequence[-1])))
    normal_forms = [normalize(term, rule, SIGNATURE) for term in sequence]
    assert len(set(normal_forms)) == len(normal_forms)

    print("Algebraic Abiogenesis methodology v1.0-v1.5 smoke test: PASS")


if __name__ == "__main__":
    main()
