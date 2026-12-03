"""A small pretraining data pipeline: quality rules, exact and near deduplication, a BPE tokenizer, packing."""
import re, hashlib
import numpy as np

RULES = {                                     # rule name -> test that a document must pass
    "at least 50 words":            lambda s: s["words"] >= 50,
    "mean word length 3 to 10":     lambda s: 3 <= s["mean_len"] <= 10,
    "80% of words alphabetic":      lambda s: s["alpha"] >= 0.8,
    "40% of lines end a sentence":  lambda s: s["ends"] >= 0.4,
    "under 30% duplicate lines":    lambda s: s["dup_lines"] < 0.3,
    "under 5% symbol characters":   lambda s: s["symbols"] < 0.05,
}


def stats(doc):
    words = doc.split()
    lines = [l.strip() for l in doc.split("\n") if l.strip()]
    body = [l for l in lines if not l.startswith("=")]        # WikiText headings are '= = Title = =' lines
    return {"words": len(words),
            "mean_len": sum(map(len, words)) / max(1, len(words)),
            "alpha": sum(any(c.isalpha() for c in w) for w in words) / max(1, len(words)),
            "ends": sum(l.endswith((".", "!", "?", '"')) for l in body) / max(1, len(body)),
            "dup_lines": 1 - len(set(lines)) / max(1, len(lines)),
            "symbols": sum(c in "#|{}<>*\\" for c in doc) / max(1, len(doc))}


def failed_rules(doc):
    s = stats(doc)
    return [name for name, ok in RULES.items() if not ok(s)]


def exact_key(doc):
    """Normalise whitespace and case, then hash: catches copies that differ only in layout."""
    return hashlib.sha1(" ".join(doc.lower().split()).encode()).hexdigest()


def train_tokenizer(docs, vocab=8192):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|endoftext|>"], show_progress=False,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(docs, tr)
    return tok


def pack(docs, tok):
    """Concatenate token IDs with an end-of-text token after every document, as one uint16 array."""
    eot = tok.token_to_id("<|endoftext|>")
    out = []
    for enc in tok.encode_batch(docs):
        out.extend(enc.ids); out.append(eot)
    return np.array(out, dtype=np.uint16)


def get_corpus(n_articles=6000, vocab=8192):
    """Clean WikiText-103 train articles (rules, exact and MinHash dedup), train a BPE tokenizer, pack train and
    validation splits to uint16 files. Built once and reused by later scripts; deterministic if rebuilt."""
    import os, json
    from tokenizers import Tokenizer
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "artifacts")
    os.makedirs(here, exist_ok=True)
    f_tok, f_tr, f_va = (os.path.join(here, n) for n in ("bpe8k.json", "train.u16", "val.u16"))
    if not all(os.path.exists(p) for p in (f_tok, f_tr, f_va)):
        from paths import wikitext, articles
        from minhash import MinHasher, clusters
        RULES["80% of words alphabetic"] = lambda s: s["alpha"] >= 0.6    # calibrated in Section 5.3
        docs = [a for a in articles(wikitext("train", 0)[:120_000_000]) if not failed_rules(a)]
        seen, uniq = set(), []
        for d in docs:
            k = exact_key(d)
            if k not in seen:
                seen.add(k); uniq.append(d)
        mh = MinHasher()
        roots = clusters(len(uniq), mh.candidate_pairs([mh.signature(d) for d in uniq]))
        firsts = {}
        for i, r in enumerate(roots):
            firsts.setdefault(r, i)
        docs = [uniq[i] for i in sorted(firsts.values())][:n_articles]
        tok = train_tokenizer(docs, vocab)
        tok.save(f_tok)
        pack(docs, tok).tofile(f_tr)
        pack(articles(wikitext("validation")), tok).tofile(f_va)
    tok = Tokenizer.from_file(f_tok)
    return tok, np.memmap(f_tr, dtype=np.uint16, mode="r"), np.memmap(f_va, dtype=np.uint16, mode="r")
