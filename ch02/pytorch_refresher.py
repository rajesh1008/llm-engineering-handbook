"""The PyTorch pieces the rest of the book relies on: tensors, autograd, a module, a training loop, save/load."""
import sys, os, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from env_header import header
header("ch02 pytorch_refresher.py")
import torch, torch.nn as nn
torch.manual_seed(42)
x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
print(f"tensor shape {tuple(x.shape)}, dtype {x.dtype}, x @ x.T =\n{x @ x.T}")
w = torch.tensor(3.0, requires_grad=True)
y = w ** 2 + 2 * w           # dy/dw = 2w + 2 = 8 at w=3
y.backward()
print(f"\nautograd: y={y.item()}, dy/dw={w.grad.item()} (expected 8.0)")
# toy task: classify whether a 'claim amount' and 'days since policy start' look risky
n = 512
X = torch.randn(n, 2)
y = ((X[:, 0] > 0.5) & (X[:, 1] < 0.0)).long()
class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 2))
    def forward(self, x): return self.net(x)
model = TinyClassifier()
opt = torch.optim.AdamW(model.parameters(), lr=0.05)
loss_fn = nn.CrossEntropyLoss()
print(f"\nparameters: {sum(p.numel() for p in model.parameters())}, positive rate: {y.float().mean():.3f}")
for epoch in range(1, 61):
    perm = torch.randperm(n)
    for i in range(0, n, 64):
        idx = perm[i:i + 64]
        loss = loss_fn(model(X[idx]), y[idx])
        opt.zero_grad(); loss.backward(); opt.step()
    if epoch in (1, 5, 20, 60):
        with torch.no_grad():
            acc = (model(X).argmax(-1) == y).float().mean().item()
        print(f"epoch {epoch:>2}: last-batch loss {loss.item():.4f}, train accuracy {acc:.3f}")
path = os.path.join(tempfile.mkdtemp(), "tiny.pt")
torch.save(model.state_dict(), path)
clone = TinyClassifier(); clone.load_state_dict(torch.load(path))
same = all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), clone.state_dict().values()))
print(f"\nsaved and reloaded state_dict ({os.path.getsize(path)} bytes); identical weights: {same}")
