"""Section 4.3: are the feed-forward differences in feed_forward.py bigger than seed noise? Three seeds each."""
import sys, os, statistics
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
from env_header import header
header("ch04 ffn_seeds.py")
import functools, torch
from kgpt import Config, train
print = functools.partial(print, flush=True)
torch.set_num_threads(8)
print("same setup as feed_forward.py (400 steps, 6 layers, d=192, parameter-matched), seeds 0, 1, 2")
print(f"{'feed-forward':>20} | {'seed 0':>7} | {'seed 1':>7} | {'seed 2':>7} | {'mean':>7} | {'spread':>7}")
for name, kind, dff in [("GELU, 2 matrices", "gelu", 768), ("ReLU, 2 matrices", "relu", 768), ("SwiGLU, 3 matrices", "swiglu", 512)]:
    vals = [train(Config(d=192, n_layers=6, n_heads=6, d_ff=dff, ffn=kind), steps=400, lr=1e-3, warmup=50, seed=s)["val"] for s in range(3)]
    print(f"{name:>20} | " + " | ".join(f"{v:7.4f}" for v in vals) + f" | {statistics.mean(vals):7.4f} | {max(vals) - min(vals):7.4f}")
