# Chapter 16 — Benchmarks, Contamination and Capability Measurement Lab

Runnable Track A (CPU) companion lab for Chapter 16:

- `benchmark_irt_lab.py`: 2PL Item Response Theory (IRT) parameter estimation, Fisher information benchmark-saturation quantification, `tinyBenchmarks`-style 10% anchor compression ($K=40$ of $400$ items), Oren et al. (ICLR 2024) black-box order-exchangeability contamination testing across $S=24$ shards, and isomorphic perturbation-invariance auditing.
- `test_benchmark_irt_lab.py`: 4 deterministic unit tests covering Fisher information optimality, IRT anchor compression accuracy, exchangeability Type-I/power control, and symmetry.

## Run
```bash
python3 -m ch16.benchmark_irt_lab
pytest -v ch16/test_benchmark_irt_lab.py
```
