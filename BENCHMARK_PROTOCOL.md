# Algebraic Abiogenesis Benchmark Protocol

## Objective

Evaluate whether an operation-first pipeline discovers transferable algebraic theories more reliably than simpler baselines.

## Benchmark signatures

- B1: one anonymous binary operation;
- T1: one anonymous ternary operation;
- B2: two anonymous binary operations;
- UB: one unary and one binary operation;
- BC: one binary operation and one constant;
- optional later benchmark: one quaternary operation.

## Baselines

1. Uniform random operation tables.
2. Evolution using output entropy only.
3. Raw term-collision maximization.
4. QuickSpec-style equation discovery on fixed random operations.
5. Direct enumeration of short identities followed by finite model search.
6. Full Algebraic Abiogenesis pipeline.

## Ablations

- remove coordinate-essentiality gate;
- remove definitional-collapse detection;
- remove cross-order recurrence;
- remove explanation subtraction;
- remove counterexample-guided refinement;
- remove consequence-reserve selection;
- remove structural maturation scoring.

## Metrics

### Substrate quality

- primitive output support;
- normalized entropy;
- essential coordinates;
- subalgebra and congruence diversity.

### Theory quality

- exact recurrent identity count;
- number of cross-order model clusters;
- basis description length;
- bounded closure volume;
- explanation-subtracted residual volume;
- adversarial survival rate;
- independent-seed recurrence.

### Maturation quality

- existence of a representation theorem;
- terminating/confluent normalization;
- word-problem decision procedure;
- free-algebra construction;
- finite model enumeration;
- finite countermodel generation.

### Novelty quality

- known-theory recovery rate on controls;
- false novelty rate before literature audit;
- exact equivalence matches found automatically;
- candidate-original outputs surviving specialist audit.

## Success criterion

The full method must outperform every ablation on a preregistered composite score and must reach maturity Level 5 or higher in at least three unrelated signatures.

A new theory is not required in every run. Correct rejection of degenerate, accidental, sterile, or known structures is counted as methodological success.
