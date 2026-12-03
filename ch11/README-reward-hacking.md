# Chapter 11, Section 11.8 — Reward Hacking, Overoptimisation and Post-Training Safety

- **Script:** `ch11/reward_hacking_lab.py`
- **Tests:** `ch11/test_reward_hacking_lab.py` (5 automated tests)
- **Outputs:** `ch11/outputs/reward_hacking_results.json`, `ch11/outputs/reward_hacking_tests.txt`

Run from `ch11/`:
```bash
python -m unittest -v test_reward_hacking_lab
python reward_hacking_lab.py
```

**Evidence boundary:** Track A executed CPU numerical simulation verifying the Skalse unhackability counterexample, Gao-style KL overoptimisation turnover vs pessimistic lower-confidence-bound (LCB) reward ensembling across 3 seeds, and a 4-outcome decision-theoretic model of the Baker et al. (2025) monitorability-tax mechanism. Not an empirical frontier-LLM measurement.
