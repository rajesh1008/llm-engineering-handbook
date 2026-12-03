# Chapter 23 — Enterprise AI Platform, LLMOps, SRE & AI FinOps Lab

Runnable Track A (CPU) companion lab and reference infrastructure manifests for Chapter 23:

- `ai_platform_finops_lab.py`: Multi-tenant Model Gateway & semantic cache threshold sweep, immutable SHA-256 lineage digests, OpenTelemetry GenAI span emitter, SRE multi-window burn-rate alerts, AI FinOps Cost-Per-Successful-Task (CPST) and managed-vs-self-hosted GPU breakeven model.
- `infra/k8s-vllm-gpu-deployment.yaml`: Production Kubernetes GPU Deployment + KEDA Prometheus queue-aware autoscaler (`vllm:num_requests_waiting`).
- `test_ai_platform_finops_lab.py`: 4 deterministic unit tests.

## Run
```bash
python3 -m ch23.ai_platform_finops_lab
pytest -v ch23/test_ai_platform_finops_lab.py
```
