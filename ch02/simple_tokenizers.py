"""Two naive tokenizers (word-level and character-level) and how they fail on real text."""
import sys, os, re
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch02 simple_tokenizers.py")

train = ("Policy KST-4471 covers water damage up to 25,000 GBP. Claims must be filed within 30 days. "
         "The insured party must provide photographs, invoices and a written statement.")
class WordTokenizer:
    def __init__(self, text):
        words = sorted(set(re.findall(r"\w+|[^\w\s]", text)))
        self.vocab = {w: i for i, w in enumerate(["<unk>"] + words)}
        self.inv = {i: w for w, i in self.vocab.items()}
    def encode(self, text):
        return [self.vocab.get(w, 0) for w in re.findall(r"\w+|[^\w\s]", text)]
    def decode(self, ids):
        return " ".join(self.inv[i] for i in ids)
class CharTokenizer:
    def __init__(self, text):
        chars = sorted(set(text)); self.vocab = {c: i + 1 for i, c in enumerate(chars)}
        self.inv = {i: c for c, i in self.vocab.items()}; self.inv[0] = "?"
    def encode(self, text): return [self.vocab.get(c, 0) for c in text]
    def decode(self, ids): return "".join(self.inv[i] for i in ids)

w, c = WordTokenizer(train), CharTokenizer(train)
print(f"word vocab size: {len(w.vocab)}, char vocab size: {len(c.vocab) + 1}")
test = "Policy KST-5520 covers flood damage up to 40,000 EUR."
ids = w.encode(test)
print(f"\nword ids : {ids}")
print(f"word back: {w.decode(ids)!r}")
print(f"unknown share: {ids.count(0)}/{len(ids)} tokens")
ids = c.encode(test)
print(f"\nchar ids : {len(ids)} ids for {len(test)} characters")
print(f"char back: {c.decode(ids)!r}")
print(f"unknown chars: {ids.count(0)}")
