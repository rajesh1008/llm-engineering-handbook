"""Turning a token stream into (input, target) training pairs with a sliding window."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch02 sliding_window.py")
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
text = ("Claims for water damage must be reported within thirty days of discovery. "
        "Where the property is unoccupied for more than sixty consecutive days, cover is suspended. ") * 4
ids = tok(text).input_ids
class WindowDataset(Dataset):
    def __init__(self, ids, context, stride):
        self.x, self.y = [], []
        for i in range(0, len(ids) - context, stride):
            self.x.append(torch.tensor(ids[i:i + context]))
            self.y.append(torch.tensor(ids[i + 1:i + context + 1]))
    def __len__(self): return len(self.x)
    def __getitem__(self, i): return self.x[i], self.y[i]
print(f"stream length: {len(ids)} tokens")
for context, stride in [(8, 8), (8, 4), (8, 1)]:
    ds = WindowDataset(ids, context, stride)
    print(f"context={context} stride={stride}: {len(ds)} windows")
ds = WindowDataset(ids, 8, 8)
x, y = ds[0]
print("\nfirst window, input vs target (target is input shifted by one):")
for a, b in zip(x.tolist(), y.tolist()):
    print(f"  {tok.decode([a])!r:>14} -> {tok.decode([b])!r}")
dl = DataLoader(ds, batch_size=4, shuffle=True, generator=torch.Generator().manual_seed(1))
xb, yb = next(iter(dl))
print(f"\none batch: inputs {tuple(xb.shape)}, targets {tuple(yb.shape)}, dtype {xb.dtype}")
emb = torch.nn.Embedding(len(tok), 16)
torch.manual_seed(0)
print(f"after embedding lookup: {tuple(emb(xb).shape)}  (batch, positions, embedding dim)")
