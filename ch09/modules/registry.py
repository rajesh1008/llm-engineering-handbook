"""Immutable prompt artefacts and a deterministic, auditable candidate search.
No provider calls; production identity and approval enforcement belong outside this lab.
"""
from dataclasses import asdict, dataclass
import hashlib, json, math


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()


@dataclass(frozen=True)
class Release:
    prompt: str
    model_revision: str
    tokenizer_revision: str
    template_revision: str
    schema_revision: str
    decoding_revision: str
    policy_revision: str
    examples: tuple[str, ...]
    def key(self):
        return digest(asdict(self))


def paired_counts(baseline, candidate):
    if not baseline or set(baseline) != set(candidate):
        raise ValueError('paired evaluations require identical nonempty item IDs')
    if any(type(v) is not bool for v in (*baseline.values(), *candidate.values())):
        raise ValueError('expected boolean success flags')
    return (sum(candidate[i] and not baseline[i] for i in baseline),
            sum(baseline[i] and not candidate[i] for i in baseline))


def select(candidates, evaluate, budget):
    """Score on development data only. Deterministic tie-break; limit evaluation calls."""
    if not candidates or not 1 <= budget <= len(candidates):
        raise ValueError('invalid candidate budget')
    rows = []
    for c in candidates[:budget]:
        score = evaluate(c)
        if not math.isfinite(score):
            raise ValueError('nonfinite score')
        rows.append((c, score))
    return max(rows, key=lambda r: (r[1], -len(r[0]), r[0]))[0], rows
