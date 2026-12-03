# Chapter 20 — Agent, Trajectory, Tool-Use & Multi-Agent Evaluation Lab

Runnable Track A (CPU) companion lab for Chapter 20:

- `agent_eval_lab.py`: Unbiased $\text{pass}@k$ vs τ-bench $\text{pass}^k$ reliability estimators across $k \in \{1, 2, 4, 8\}$; long-horizon step-error compounding $(1-\epsilon)^H$ with and without step verification; transactional database end-state verifier catching unverified writes, duplicate payouts and delegated-authority breaches while accepting valid read reorderings; multi-agent failure attribution across Planner, Retriever, Tool-Executor and Verifier.
- `test_agent_eval_lab.py`: 3 deterministic unit tests.

## Run
```bash
python3 -m ch20.agent_eval_lab
pytest -v ch20/test_agent_eval_lab.py
```
