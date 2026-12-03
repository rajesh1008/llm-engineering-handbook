"""Shared set-up for Chapter 5 scripts: import paths, the Kestrel text, and WikiText-103 documents."""
import os, sys, re
HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(CODE, "common"))
sys.path.insert(0, os.path.join(CODE, "ch04", "modules"))     # kgpt lives here; Chapter 5 builds on it
KESTREL = open(os.path.join(CODE, "ch03", "data", "eval_text.txt"), encoding="utf8").read()


def wikitext(split="test", shard=0):
    """Raw WikiText-103 text for one split (train has two shards)."""
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    name = f"wikitext-103-raw-v1/{split}-{shard:05d}-of-{2 if split == 'train' else 1:05d}.parquet"
    p = hf_hub_download("Salesforce/wikitext", name, repo_type="dataset")
    return "".join(pq.read_table(p).column("text").to_pylist())


def articles(text):
    """Split WikiText into articles at top-level headings (' = Title = ' lines)."""
    parts = re.split(r"\n (?== [^=])", text)
    return [p.strip() for p in parts if len(p.strip()) > 0]
