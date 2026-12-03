# Chapter 12, Section 12.1 — Outcome vs Process Reward Models (ORMs & PRMs)

- **Script:** `ch12/prm_orm_lab.py`
- **Tests:** `ch12/test_prm_orm_lab.py` (4 automated tests)
- **Outputs:** `ch12/outputs/prm_orm_results.json`, `ch12/outputs/prm_orm_tests.txt`

Run from `ch12/`:
```bash
python -m unittest -v test_prm_orm_lab
python prm_orm_lab.py
```

**Evidence boundary:** Track A executed CPU simulation of 4-step Kestrel claims reasoning chains across 3 seeds (17, 29, 43) comparing Self-Consistency majority voting, ORM Best-of-N, Gold PRM (product and min aggregation), Math-Shepherd Monte Carlo step supervision, and PRM-weighted self-consistency. Not a pretrained neural PRM benchmark.
