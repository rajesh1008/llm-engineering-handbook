# Section 11.4: direct preference optimisation
CPU, Python 3, PyTorch 2.10.0+cpu, NumPy and pytest. Run from ch11:

```
OMP_NUM_THREADS=1 python dpo_lab.py > outputs/dpo_lab.json
OMP_NUM_THREADS=1 python -m pytest -q test_dpo_lab.py
```

Three seeds, three beta values, two support conditions. Synthetic Bernoulli preferences over three actions and two contexts; no language model or human annotations. The incomplete comparison graph leaves one action unidentified; the optimiser's implicit choice is not a safety guarantee. Evaluation enumerates all actions and pairs. The response scoring routine is exercised on synthetic causal logits. Production TRL example in the chapter is a design/configuration reference, not an executed pretrained model integration. GPU unavailable in this run.
