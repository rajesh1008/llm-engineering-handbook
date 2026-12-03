# Chapter 17 — LLM-as-a-Judge Design, Agreement, Bias & Calibration Lab

Runnable companion labs for Chapter 17:

- **Track A (`judge_calibration_lab.py`, CPU):** Exact Cohen's $\kappa$, Fleiss's $\kappa$, and nominal Krippendorff's $\alpha$ (with missingness); Rogan–Gladen bias-corrected accuracy estimation with joint test+calibration bootstrap intervals; pairwise position-bias swap debiasing and verbosity-bias audit.
- **Track B (`judge_position_mps.py`, Apple M5 MPS):** Live pairwise position-swap audit on `Qwen/Qwen2.5-0.5B-Instruct` measuring exact `(A, B)` vs `(B, A)` flip rates on Kestrel claim summaries.
- **Tests (`test_judge_calibration_lab.py`):** 4 deterministic unit tests.

## Run
```bash
python3 -m ch17.judge_calibration_lab
pytest -v ch17/test_judge_calibration_lab.py
```
