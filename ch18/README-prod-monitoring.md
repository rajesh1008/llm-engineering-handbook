# Chapter 18 — Judges in Production, Drift Monitoring & Selective Risk Lab

Runnable Track A (CPU) companion lab for Chapter 18:

- `prod_monitoring_lab.py`: Population Stability Index (PSI), two-sample KS and 1D Wasserstein drift detection across stable/mild/severe shifts; L1 Expected Calibration Error (ECE) and temperature scaling; selective abstention Risk–Coverage curves (AURC); rolling human-audited sentinel judge-specificity drift alerts.
- `test_prod_monitoring_lab.py`: 3 deterministic unit tests.

## Run
```bash
python3 -m ch18.prod_monitoring_lab
pytest -v ch18/test_prod_monitoring_lab.py
```
