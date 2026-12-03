"""Associative recall: a fixed-size recurrent state versus attention over every position.
Each sequence holds n (key, value) pairs, e.g. policy code -> risk band, then a query key.
The model must output the value stored with the query key."""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch03 long_dependency.py")
import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(8)
NK, NV, D = 64, 16, 64          # 64 possible keys, 16 possible values, width 64

def batch(n, bs, g):
    keys = torch.stack([torch.randperm(NK, generator=g)[:n] for _ in range(bs)])
    vals = torch.randint(0, NV, (bs, n), generator=g)
    pick = torch.randint(0, n, (bs,), generator=g)
    q = keys[torch.arange(bs), pick]
    y = vals[torch.arange(bs), pick]
    return keys, vals, q, y

class RecurrentReader(nn.Module):
    """Reads pairs one at a time into a GRU state of width D, then answers from the final state."""
    def __init__(self):
        super().__init__()
        self.ek, self.ev = nn.Embedding(NK, D), nn.Embedding(NV, D)
        self.gru = nn.GRU(D, D, batch_first=True)
        self.out = nn.Linear(2 * D, NV)
    def forward(self, keys, vals, q):
        _, h = self.gru(self.ek(keys) + self.ev(vals))
        return self.out(torch.cat([h[-1], self.ek(q)], -1))

class AttentionReader(nn.Module):
    """Keeps every pair; the query key scores all stored keys and reads a weighted mix of values."""
    def __init__(self):
        super().__init__()
        self.ek, self.ev = nn.Embedding(NK, D), nn.Embedding(NV, D)
        self.wq, self.wk = nn.Linear(D, D), nn.Linear(D, D)
        self.out = nn.Linear(D, NV)
    def forward(self, keys, vals, q):
        qv = self.wq(self.ek(q)).unsqueeze(1)                 # (B, 1, D)
        kv = self.wk(self.ek(keys))                           # (B, n, D)
        w = torch.softmax(qv @ kv.transpose(1, 2) / D ** 0.5, -1)
        return self.out((w @ self.ev(vals)).squeeze(1))

def train_eval(cls, n, steps=1500, bs=128):
    torch.manual_seed(0); g = torch.Generator().manual_seed(1)
    m = cls(); opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    for _ in range(steps):
        k, v, q, y = batch(n, bs, g)
        loss = F.cross_entropy(m(k, v, q), y)
        opt.zero_grad(); loss.backward(); opt.step()
    ge = torch.Generator().manual_seed(999)
    with torch.no_grad():
        k, v, q, y = batch(n, 4000, ge)
        acc = (m(k, v, q).argmax(-1) == y).float().mean().item()
    return acc, sum(p.numel() for p in m.parameters())

print(f"chance accuracy = 1/{NV} = {1/NV:.3f}; 1,500 training steps of 128 sequences each\n")
print(f"{'pairs':>5} | {'GRU acc':>7} | {'attention acc':>13}")
for n in [2, 4, 8, 16, 32, 48]:
    t = time.time()
    a_r, p_r = train_eval(RecurrentReader, n)
    a_a, p_a = train_eval(AttentionReader, n)
    print(f"{n:>5} | {a_r:7.3f} | {a_a:13.3f}")
print(f"\nparameters: GRU reader {p_r:,}, attention reader {p_a:,}")
