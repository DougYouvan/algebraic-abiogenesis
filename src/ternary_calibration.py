from __future__ import annotations

import argparse
import csv
import json
import random
from itertools import product
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from core import (
    FiniteAlgebra,
    OperationSymbol,
    Signature,
    Term,
    exact_identity_intersection,
    identity_pairs,
)
from explanation import (
    diagonal_idempotence_rule,
    normalize,
    right_cancellation_rule,
    subtract_explained_pairs,
)
from theory_ecology import cross_order, identity_overlap_matrix, maximal_overlap_cliques


SIGNATURE = Signature((OperationSymbol("m", 3),))
VARIABLES = ("x", "y", "z")


def ternary_term_universe(sample_seed: int = 123, sampled_one_inner: int = 270) -> list[Term]:
    variables = [Term.variable(name) for name in VARIABLES]
    op = SIGNATURE.operations[0]
    depth_one = [Term.operation(op, children) for children in product(variables, repeat=3)]
    one_inner: list[Term] = []
    for position in range(3):
        for inner in depth_one:
            for first in variables:
                for second in variables:
                    children: list[Term | None] = [None, None, None]
                    children[position] = inner
                    remaining = [index for index in range(3) if index != position]
                    children[remaining[0]] = first
                    children[remaining[1]] = second
                    one_inner.append(Term.operation(op, children))  # type: ignore[arg-type]
    rng = random.Random(sample_seed)
    selected = rng.sample(one_inner, sampled_one_inner)
    return variables + depth_one + selected


def load_payload(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def algebra_from_record(record: dict) -> FiniteAlgebra:
    return FiniteAlgebra(
        signature=SIGNATURE,
        order=int(record["order"]),
        tables={"m": np.asarray(record["table"], dtype=np.int64)},
    )


def cohort_algebras(payload: dict, key: str) -> tuple[list[str], list[int], list[FiniteAlgebra]]:
    records = payload[key]
    return (
        [record["label"] for record in records],
        [int(record["order"]) for record in records],
        [algebra_from_record(record) for record in records],
    )


def pair_to_text(pair: tuple[int, int], terms: Sequence[Term]) -> tuple[str, str]:
    return str(terms[pair[0]]), str(terms[pair[1]])


def run_audit(payload_path: Path, output_dir: Path | None = None) -> dict:
    payload = load_payload(payload_path)
    terms = ternary_term_universe(
        sample_seed=payload["term_universe"]["sampling_seed"],
        sampled_one_inner=payload["term_universe"]["sampled_one_inner_terms"],
    )
    diagonal_rule = [diagonal_idempotence_rule()]
    right_rule = [right_cancellation_rule()]

    naive_labels, naive_orders, naive = cohort_algebras(payload, "naive_collision_cohort")
    naive_common = exact_identity_intersection(naive, terms, VARIABLES)
    naive_residual = subtract_explained_pairs(terms, naive_common, diagonal_rule, SIGNATURE)

    residual_labels, residual_orders, residual = cohort_algebras(payload, "residual_fertility_cohort")
    residual_common = exact_identity_intersection(residual, terms, VARIABLES)
    residual_common_after_diagonal = subtract_explained_pairs(
        terms, residual_common, diagonal_rule, SIGNATURE
    )

    individual_residual_sets: list[set[tuple[int, int]]] = []
    for algebra in residual:
        values = algebra.evaluate_terms(terms, VARIABLES)
        raw = identity_pairs(values)
        individual_residual_sets.append(
            subtract_explained_pairs(terms, raw, diagonal_rule, SIGNATURE)
        )

    overlap = identity_overlap_matrix(individual_residual_sets)
    cliques = maximal_overlap_cliques(individual_residual_sets, threshold=500)
    cross_order_cliques = [
        clique for clique in cliques if cross_order(clique, residual_orders)
    ]
    expected_labels = set(payload["coherent_cross_order_clique"])
    coherent_index = next(
        clique
        for clique in cross_order_cliques
        if {residual_labels[index] for index in clique} == expected_labels
    )
    coherent_algebras = [residual[index] for index in coherent_index]
    coherent_common = exact_identity_intersection(coherent_algebras, terms, VARIABLES)
    coherent_after_diagonal = subtract_explained_pairs(
        terms, coherent_common, diagonal_rule, SIGNATURE
    )
    coherent_after_right = subtract_explained_pairs(
        terms, coherent_common, right_rule, SIGNATURE
    )

    x, y, _ = [Term.variable(name) for name in VARIABLES]
    right_law_left = Term.operation(SIGNATURE.operations[0], (x, y, y))
    right_law_holds = all(
        np.array_equal(
            algebra.evaluate_term(right_law_left, VARIABLES),
            algebra.evaluate_term(x, VARIABLES),
        )
        for algebra in coherent_algebras
    )

    simplest_residual = sorted(
        coherent_after_diagonal,
        key=lambda pair: (
            terms[pair[0]].tree_size + terms[pair[1]].tree_size,
            max(terms[pair[0]].tree_size, terms[pair[1]].tree_size),
            pair_to_text(pair, terms),
        ),
    )

    result = {
        "methodology_version": "1.5",
        "term_universe_size": len(terms),
        "naive_cohort": {
            "models": len(naive),
            "orders": sorted(set(naive_orders)),
            "common_identity_pairs": len(naive_common),
            "unexplained_after_diagonal_idempotence": len(naive_residual),
        },
        "residual_fertility_cohort": {
            "models": len(residual),
            "orders": sorted(set(residual_orders)),
            "common_identity_pairs": len(residual_common),
            "unexplained_after_diagonal_idempotence": len(residual_common_after_diagonal),
            "conclusion": "Local fertility without theory recurrence is rejected.",
        },
        "theory_ecology": {
            "overlap_threshold": 500,
            "maximal_cliques": [
                [residual_labels[index] for index in clique] for clique in cliques
            ],
            "cross_order_cliques": [
                [residual_labels[index] for index in clique]
                for clique in cross_order_cliques
            ],
            "selected_clique": [residual_labels[index] for index in coherent_index],
        },
        "coherent_ternary_calibration": {
            "models": len(coherent_algebras),
            "orders": sorted({algebra.order for algebra in coherent_algebras}),
            "common_identity_pairs": len(coherent_common),
            "unexplained_after_diagonal_idempotence": len(coherent_after_diagonal),
            "right_cancellation_law": "m(x,y,y)=x",
            "right_cancellation_law_holds": right_law_holds,
            "unexplained_after_right_cancellation": len(coherent_after_right),
            "simplest_unexplained_identities": [
                pair_to_text(pair, terms) for pair in simplest_residual[:10]
            ],
        },
        "calibration_variety": {
            "basis": ["m(x,y,y)=x"],
            "rewrite_rule": "m(u,v,v) -> u",
            "labeled_model_count_formula": "n^(n^3-n^2)",
            "initial_counts": {
                str(n): n ** (n ** 3 - n ** 2) for n in range(1, 5)
            },
            "free_rank_one_order": 1,
            "free_rank_two": "countably infinite",
            "word_problem": "decidable by unique recursive normal form",
        },
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "methodology_audit.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        with (output_dir / "identity_overlap_matrix.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["model"] + residual_labels)
            for label, row in zip(residual_labels, overlap):
                writer.writerow([label] + row)
        with (output_dir / "coherent_cluster_identities.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.writer(handle)
            writer.writerow(["left", "right", "explained_by_diagonal", "explained_by_right_cancellation"])
            diagonal_nfs = [normalize(term, diagonal_rule, SIGNATURE) for term in terms]
            right_nfs = [normalize(term, right_rule, SIGNATURE) for term in terms]
            for i, j in sorted(coherent_common):
                writer.writerow(
                    [
                        str(terms[i]),
                        str(terms[j]),
                        diagonal_nfs[i] == diagonal_nfs[j],
                        right_nfs[i] == right_nfs[j],
                    ]
                )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce the v1 ternary methodology audit")
    parser.add_argument(
        "--payload",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "ternary_tables.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results" / "reproduced",
    )
    args = parser.parse_args()
    result = run_audit(args.payload, args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
