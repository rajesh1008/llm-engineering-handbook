# Chapter 12, Sections 12.2–12.4 — Test-Time Compute Scaling & Budget Forcing

- **Script:** `ch12/test_time_compute_lab.py`
- **Tests:** `ch12/test_test_time_compute_lab.py` (2 automated tests)
- **Outputs:** `ch12/outputs/test_time_compute_results.json`, `ch12/outputs/test_time_compute_tests.txt`

Run from `ch12/`:
```bash
python -m unittest -v test_test_time_compute_lab
python test_time_compute_lab.py
```

**Evidence boundary:** Track A executed CPU simulation across 3 seeds (17, 29, 43) comparing Greedy N=1, Uniform Best-of-8, Uniform PRM Beam Search (B=2, M=4), and Difficulty-Adaptive Compute-Optimal allocation at an exact matched 32-step budget, plus analytical s1-style sequential budget forcing.
