"""Figure 6.1: GPipe and 1F1B drawn from the unit-time simulation in pipeline_schedules.py."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), "modules"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pipeline_schedules import simulate

fig, axes = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
for ax, kind, title in zip(axes, ("gpipe", "1f1b"), ("GPipe: all forwards, then all backwards", "1F1B: alternate once the pipeline is full")):
    rows, span, idle = simulate(kind, 8)
    for r, row in enumerate(rows):
        for t, ch in enumerate(row):
            if ch == ".":
                continue
            fwd = ch.isdigit()
            ax.barh(3 - r, 1, left=t, color="#4c78a8" if fwd else "#f58518", edgecolor="white", height=0.8)
            ax.text(t + 0.5, 3 - r, ch if fwd else str("abcdefghij".index(ch)), ha="center", va="center", fontsize=6, color="white")
    ax.set_yticks(range(4)); ax.set_yticklabels([f"stage {3 - i}" for i in range(4)])
    ax.set_title(f"{title} ({span} units, {idle:.0%} idle)", fontsize=9, loc="left")
ax.set_xlabel("time (forward = 1 unit, backward = 2 units); blue = forward, orange = backward, number = micro-batch")
fig.tight_layout()
out = os.path.join(os.path.dirname(__file__), "..", "..", "figures", "ch06"); os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "pipeline.png"), dpi=170)
print("wrote figures/ch06/pipeline.png")
