"""Section 9.2: structured generation from first principles.

1. A JSON Schema for the Kestrel triage reply, and its finite language under a canonical serialization.
2. A token-level constraint for any finite language: at each step, allow exactly the tokens whose text keeps the
   output a prefix of some valid string, and allow end-of-sequence only on a complete string.
3. Greedy constrained decoding, and exact search over the whole language (the true most-probable valid output).
"""
import itertools, json, math, time

TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "line": {"type": "string", "enum": ["motor", "home", "travel"]},
        "urgency": {"type": "string", "enum": ["urgent", "standard", "fast_track"]},
        "refer": {"type": "boolean"},
    },
    "required": ["line", "urgency", "refer"],
    "additionalProperties": False,
}

def finite_language(schema, sep=(", ", ": ")):
    """All serializations of an object schema whose properties are enums or booleans, keys in declared order."""
    keys = list(schema["properties"])
    choices = []
    for k in keys:
        p = schema["properties"][k]
        if "enum" in p: choices.append(p["enum"])
        elif p.get("type") == "boolean": choices.append([True, False])
        else: raise ValueError(f"property {k} is not finite")
    out = []
    for combo in itertools.product(*choices):
        out.append(json.dumps(dict(zip(keys, combo)), separators=sep))
    return out

def validate(obj, schema=TRIAGE_SCHEMA):
    """Minimal validator for the schema subset used here (the production check uses the jsonschema package)."""
    if not isinstance(obj, dict): return False
    props = schema["properties"]
    if schema.get("additionalProperties") is False and set(obj) - set(props): return False
    if any(k not in obj for k in schema.get("required", [])): return False
    for k, v in obj.items():
        p = props[k]
        if p.get("type") == "boolean" and not isinstance(v, bool): return False
        if p.get("type") == "string" and not isinstance(v, str): return False
        if "enum" in p and v not in p["enum"]: return False
    return True

class FiniteLanguageConstraint:
    """Token mask for a finite set of strings. vocab: {token_id: decoded text}. Cost per step is
    O(|live strings| x max string length) dictionary lookups, independent of vocabulary size."""
    def __init__(self, vocab, language, eos_id):
        self.lang, self.eos = list(language), eos_id
        self.by_text = {}
        for i, s in vocab.items():
            if s: self.by_text.setdefault(s, []).append(i)
        # Liveness: from which character positions can each string still be finished with real tokens?
        # Without this check a mask can admit a token that leads to a prefix no token sequence can complete.
        maxlen = max(len(t) for t in self.by_text)
        self.live = {}
        for s in self.lang:
            ok = [False] * (len(s) + 1); ok[len(s)] = True
            for p in range(len(s) - 1, -1, -1):
                ok[p] = any(ok[p + k] for k in range(1, min(maxlen, len(s) - p) + 1) if s[p:p + k] in self.by_text)
            self.live[s] = ok

    def allowed(self, prefix):
        live = [s for s in self.lang if s.startswith(prefix)]
        ids = set()
        for s in live:
            rest = s[len(prefix):]
            if rest == "": ids.add(self.eos); continue
            for k in range(1, len(rest) + 1):
                if self.live[s][len(prefix) + k]:
                    ids.update(self.by_text.get(rest[:k], ()))
        return sorted(ids)

    def complete(self, prefix):
        return prefix in self.lang

def decode_vocab(tok):
    """Text of every token in isolation. Byte-level BPE pieces of multibyte characters decode to U+FFFD and are
    excluded automatically, which is sound for an ASCII language."""
    return {i: tok.decode([i]) for i in range(len(tok))}

def prefill(model, prompt_ids):
    """One forward pass over the prompt; returns (cache, last-position logits) to share between decoders."""
    import torch
    with torch.no_grad():
        out = model(torch.tensor([prompt_ids]), use_cache=True)
    return out.cache, out.logits[0, -1]

def greedy_constrained(model, prompt_ids, constraint, vocab, max_new=40, start=None):
    """Greedy decoding under the constraint, with a KV cache. Returns (text, n_steps, seconds_in_mask).
    start: optional (cache, logits) from prefill(); the cache is extended in place."""
    import torch
    with torch.no_grad():
        cache, logits = start if start is not None else prefill(model, prompt_ids)
        text, mask_s = "", 0.0
        for step in range(max_new):
            t0 = time.perf_counter(); ok = constraint.allowed(text); mask_s += time.perf_counter() - t0
            if ok == [constraint.eos]: break                      # nothing but end-of-sequence is legal
            masked = torch.full_like(logits, float("-inf")); masked[ok] = logits[ok]
            nxt = int(masked.argmax())
            if nxt == constraint.eos: break
            text += vocab[nxt]
            out = model(torch.tensor([[nxt]]), cache=cache, use_cache=True)
            cache, logits = out.cache, out.logits[0, -1]
    return text, step + 1, mask_s

def sequence_logprob(model, prompt_ids, cand_ids_list, start=None):
    """Exact log p(candidate | prompt) for each candidate (teacher forcing, one batch, prompt KV shared by expansion).
    start: optional (cache, logits) from prefill(); the cache is consumed (expanded to the batch)."""
    import torch
    with torch.no_grad():
        cache, logits = start if start is not None else prefill(model, prompt_ids)
        last = torch.log_softmax(logits.float(), -1)
        L = max(len(c) for c in cand_ids_list); B = len(cand_ids_list)
        ids = torch.zeros(B, L, dtype=torch.long); att = torch.zeros(B, len(prompt_ids) + L, dtype=torch.long)
        att[:, :len(prompt_ids)] = 1
        for b, c in enumerate(cand_ids_list):
            ids[b, :len(c)] = torch.tensor(c); att[b, len(prompt_ids):len(prompt_ids) + len(c)] = 1
        cache.batch_repeat_interleave(B)
        o2 = model(ids, cache=cache, attention_mask=att, use_cache=True)
        lp = torch.log_softmax(o2.logits.float(), -1)
    scores = []
    for b, c in enumerate(cand_ids_list):
        s = last[c[0]].item() + sum(lp[b, j - 1, c[j]].item() for j in range(1, len(c)))
        scores.append(s)
    return scores
