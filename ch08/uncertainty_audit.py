"""Finite-sample uncertainty for the existing Kestrel triage experiment.
No training, network access or model download required. Run from any directory.
The recorded prompt0/prompt3 files contain aggregates, not complete predictions.
Paired exact inference is identifiable here only because prompt0 scored zero.
"""
from pathlib import Path
from math import sqrt, comb
import json


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n <= 0 or not 0 <= k <= n or z <= 0:
        raise ValueError("Require 0 <= k <= n, n > 0 and z > 0")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def paired_exact_p(b: int, c: int):
    """Two-sided exact McNemar p-value, conditional on discordant count.
    b: candidate correct, baseline wrong; c: reverse.
    """
    if not isinstance(b, int) or not isinstance(c, int) or min(b, c) < 0:
        raise ValueError("Discordant counts must be non-negative integers")
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, j) for j in range(min(b, c) + 1)) / (2 ** n))


def audit(directory: Path, n: int = 100):
    baseline, candidate = [json.loads((directory / f"{name}.json").read_text())
                           for name in ("prompt0", "prompt3")]
    print("Observed archived prompting results; 100 synthetic notes per split")
    print("split  baseline   95% Wilson     candidate  95% Wilson    exact paired p")
    for split in ("in", "shift"):
        rates = [r[split]["exact"] for r in (baseline, candidate)]
        counts = [round(r * n) for r in rates]
        if any(abs(r - k/n) > 1e-9 for r, k in zip(rates, counts)):
            raise ValueError("Rates do not match integer counts at this sample size")
        if counts[0] != 0:
            raise ValueError("Nonzero baseline requires saved item-level paired outcomes")
        a, b = counts
        l0, u0 = wilson(a, n); l1, u1 = wilson(b, n)
        print(f"{split:5} {a:3}/{n:<3}  [{l0:6.2%},{u0:6.2%}]  {b:3}/{n:<3}  "
              f"[{l1:6.2%},{u1:6.2%}]  {paired_exact_p(b, 0):.6f}")
    q = directory / "qwen3shot.json"
    qt = json.loads(q.read_text())["prompt_tokens_in"] if q.exists() else 470
    print(f"Illustrative prefill weight-token proxy ratio: {500*qt/(135*54):.2f}x "
          f"(0.5B x {qt:.0f} vs 135M x 54 tokens; not measured cost)")
    print("Inference assumes independent/exchangeable notes within each split; template clusters may violate this.")


def all_rows(directory: Path, n: int = 100):
    """Wilson intervals for every completed run file (added in CP-0003). Marginal intervals only:
    the aggregate files do not identify paired outcomes when both scores are nonzero."""
    print("\nAll completed runs: exact match with 95% Wilson interval (marginal, not paired)")
    print("run        in: k/n   95% Wilson          shift: k/n  95% Wilson")
    for name in ("prompt0", "prompt3", "qwen3shot", "full", "lora_qv", "lora_all", "dora_all", "qlora_all"):
        f = directory / f"{name}.json"
        if not f.exists():
            print(f"{name:10} not run"); continue
        r = json.loads(f.read_text()); cells = []
        for split in ("in", "shift"):
            k = round(r[split]["exact"] * n); lo, hi = wilson(k, n)
            cells.append(f"{k:3}/{n:<3} [{lo:6.2%},{hi:6.2%}]")
        print(f"{name:10} {cells[0]}   {cells[1]}")


if __name__ == "__main__":
    audit(Path(__file__).parent / "outputs" / "runs")
    all_rows(Path(__file__).parent / "outputs" / "runs")
