# Contributing

Replication reports, mathematical corrections, countermodels, equivalence identifications, and benchmark proposals are welcome through GitHub Issues.

Before proposing a code change, please open an issue describing:

1. the mathematical or computational problem;
2. the smallest reproducible example;
3. the expected result;
4. the observed result; and
5. whether the change alters archived calibration outputs.

Pull requests should preserve exact reproducibility. Run:

```bash
python run_all.py
```

before submission. Changes that alter a result file must also update the changelog, certificate metadata, and SHA-256 manifest.

The current repository is published under an all-rights-reserved notice. Discuss substantive code contributions with the maintainer before submission.
