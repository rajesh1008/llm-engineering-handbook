"""CPU-only synthetic feature retrieval; no pretrained encoders or production data."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Page:
    id: str
    tenant: str
    revision: int
    words: frozenset
    vectors: np.ndarray


def maxsim(q, d):
    """Rows must be finite, unit-norm embeddings, with no padded rows."""
    if q.ndim != 2 or d.ndim != 2 or not len(q) or not len(d) or q.shape[1] != d.shape[1]:
        raise ValueError('incompatible or empty embeddings')
    for x in (q, d):
        if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=1), 1):
            raise ValueError('invalid unit vectors')
    return float((q @ d.T).max(axis=1).sum())


def rank(pages, tenant, revision, words, q, mode, k=2):
    if k < 1 or mode not in {'text', 'visual', 'hybrid'}:
        raise ValueError('invalid retrieval policy')
    eligible = [p for p in pages if p.tenant == tenant and p.revision == revision]
    if len({p.id for p in eligible}) != len(eligible):
        raise ValueError('duplicate page identifier')
    text = sorted(eligible, key=lambda p: (-len(words & p.words), p.id))
    visual = sorted(eligible, key=lambda p: (-maxsim(q, p.vectors), p.id))
    if mode == 'text':
        return text[:k]
    if mode == 'visual':
        return visual[:k]
    # Fixed reciprocal-rank fusion constant for this fixture; tune on development data.
    scores = {p.id: 0.0 for p in eligible}
    for ranked in (text, visual):
        for i, p in enumerate(ranked, 1):
            scores[p.id] += 1 / (60 + i)
    return sorted(eligible, key=lambda p: (-scores[p.id], p.id))[:k]


def fixture(i):
    # Six orthogonal semantic dimensions; constructed, not learned representations.
    e = np.eye(6)
    q = e[[0, 1]]
    kind = i % 3
    words = frozenset({'revenue', '2025'})
    # Lexical evidence missing for a chart; visual evidence ambiguous for text.
    good_words = words if kind != 1 else frozenset({'figure'})
    good_vectors = e[[0, 1]] if kind != 0 else e[[0, 2]]
    p = Page('target', 'A', 2, good_words, good_vectors)
    distractors = [Page('d0', 'A', 2, words if kind == 1 else frozenset({'revenue'}), e[[0, 1]] if kind == 0 else e[[2, 3]]),
                   Page('d1', 'A', 2, words if kind == 1 else frozenset({'cost'}), e[[0, 1]] if kind == 0 else e[[3, 4]]),
                   Page('d2', 'A', 2, frozenset({'cost'}), e[[4, 5]])]
    # Extra evidence page has a separate qualifier. Retrieval success requires both.
    qualifier = Page('qualifier', 'A', 2, frozenset({'2025'}), e[[1, 5]])
    pages = [p, qualifier, *distractors,
             Page('foreign', 'B', 2, words, e[[0, 1]]),
             Page('obsolete', 'A', 1, words, e[[0, 1]])]
    return pages, words, q


def experiment(n=3, k=2):
    result = {}
    for mode in ('text', 'visual', 'hybrid'):
        hit = joint = leaks = 0
        for i in range(n):
            pages, words, q = fixture(i)
            selected = rank(pages, 'A', 2, words, q, mode, k)
            ids = {p.id for p in selected}
            hit += 'target' in ids
            joint += {'target', 'qualifier'} <= ids
            leaks += any(p.tenant != 'A' or p.revision != 2 for p in selected)
        result[mode] = {'target_hits': hit, 'joint_hits': joint, 'scope_violations': leaks, 'n': n}
    return result

if __name__ == '__main__':
    import json
    print(json.dumps({k: experiment(k=k) for k in range(1, 6)}, indent=2))
