# The LLM Engineering Handbook — Companion Code

Chapter-wise runnable Python laboratories, mathematical verifications, Kubernetes GPU manifests, and unit tests for **The LLM Engineering Handbook** by **Rajesh Ranjan Mahapatra**.

## Quickstart

```bash
git clone https://github.com/rajesh1008/llm-engineering-handbook.git
cd llm-engineering-handbook
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-lock.txt
pytest -q
```

## Chapter-Wise Directory Map

### Part I · Foundations

| Chapter | Title | Folder |
| ---: | --- | --- |
| 1 | The Working Engineer's Map of Large Language Models | [`ch01/`](ch01/) |
| 2 | From Text to Tensors: Tokenisation, Embeddings and Position | [`ch02/`](ch02/) |
| 3 | Attention From First Principles | [`ch03/`](ch03/) |
| 4 | Assembling a Modern Transformer | [`ch04/`](ch04/) |

### Part II · Building Models

| Chapter | Title | Folder |
| ---: | --- | --- |
| 5 | Pretraining: Data, Objectives and the Training Loop | [`ch05/`](ch05/) |
| 6 | Training at Scale: Parallelism, Precision and Mixture-of-Experts | [`ch06/`](ch06/) |
| 7 | Efficiency and Rearchitecture: Pruning, Distillation and Quantisation | [`ch07/`](ch07/) |

### Part III · Adaptation and Fine-Tuning

| Chapter | Title | Folder |
| ---: | --- | --- |
| 8 | Fine-Tuning, PEFT and Domain Adaptation | [`ch08/`](ch08/) |
| 9 | Prompting, Context Engineering and Structured Generation | [`ch09/`](ch09/) |
| 10 | Specialist, Multimodal and Alternative Model Architectures | [`ch10/`](ch10/) |

### Part IV · Alignment

| Chapter | Title | Folder |
| ---: | --- | --- |
| 11 | RLHF, RLAIF and Preference Optimisation | [`ch11/`](ch11/) |
| 12 | Reasoning Reinforcement Learning and Test-Time Compute | [`ch12/`](ch12/) |
| 13 | Alignment, Interpretability and Model Behaviour | [`ch13/`](ch13/) |

### Part V · Evaluation

| Chapter | Title | Folder |
| ---: | --- | --- |
| 14 | Foundations of LLM Evaluation and Experimental Design | [`ch14/`](ch14/) |
| 15 | Evaluation Metrics and Statistical Inference | [`ch15/`](ch15/) |
| 16 | Benchmarks, Contamination and Capability Measurement | [`ch16/`](ch16/) |
| 17 | LLM-as-a-Judge: Design and Validation | [`ch17/`](ch17/) |
| 18 | Judges in Production: Monitoring, Drift and Calibration | [`ch18/`](ch18/) |
| 19 | Hallucination, Grounding and RAG Evaluation | [`ch19/`](ch19/) |
| 20 | Evaluating Agents: Trajectories, Tools and Reliability | [`ch20/`](ch20/) |
| 21 | Online Evaluation: Experiments, Causal Inference and Continuous Evaluation | [`ch21/`](ch21/) |

### Part VI · Production and Serving

| Chapter | Title | Folder |
| ---: | --- | --- |
| 22 | Serving LLMs: Inference Engineering, Edge and Sovereign Deployment | [`ch22/`](ch22/) |
| 23 | Enterprise AI Platforms, LLMOps, SRE and AI FinOps | [`ch23/`](ch23/) |

### Part VII · Agents and RAG

| Chapter | Title | Folder |
| ---: | --- | --- |
| 24 | Retrieval-Augmented Generation and Enterprise Knowledge Systems | [`ch24/`](ch24/) |
| 25 | Agentic Systems: Tools, Protocols, Memory and Durable Orchestration | [`ch25/`](ch25/) |

### Part VIII · Governance and Risk

| Chapter | Title | Folder |
| ---: | --- | --- |
| 26 | Enterprise AI Governance and Operational Controls | [`ch26/`](ch26/) |
| 27 | Securing LLM Systems: Threat Modelling and Red Teaming | [`ch27/`](ch27/) |
| 28 | Privacy, Fairness and Trustworthy Model Behaviour | [`ch28/`](ch28/) |
| 29 | Regulatory Compliance and Enterprise AI Risk Management | [`ch29/`](ch29/) |

### Part IX · Career and Terms

| Chapter | Title | Folder |
| ---: | --- | --- |
| 30 | Integrated Enterprise Platform, Production Incidents and Professional Mastery | [`ch30/`](ch30/) |

## Shared Utilities & Tests

- [`common/`](common/): Shared helpers and synthetic fixture generators.
- [`tests/`](tests/): Cross-chapter integration and regression tests.
- [`figures-src/`](figures-src/): Source SVG diagrams for book figures.

## License

Companion source code is licensed under the MIT License. See [`LICENSE`](LICENSE).
