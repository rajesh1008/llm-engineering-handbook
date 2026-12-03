# Chapter 21 — Online Evaluation, Sequential Testing & Counterfactual OPE Lab

Runnable Track A (CPU) companion lab for Chapter 21:

- `online_causal_lab.py`: Sample Ratio Mismatch ($\chi^2$ SRM) guardrail; exact CUPED pre-experiment variance reduction; Johari et al. (2017) mixture Sequential Probability Ratio Test (mSPRT) anytime-valid peeking control vs naive daily peeking; Direct Method (DM), IPS, SNIPS and Doubly Robust (DR) counterfactual off-policy evaluation under logged bandit routing.
- `test_online_causal_lab.py`: 3 deterministic unit tests.

## Run
```bash
python3 -m ch21.online_causal_lab
pytest -v ch21/test_online_causal_lab.py
```
