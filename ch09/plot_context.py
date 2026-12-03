"""Figure 9.4: lookup accuracy against the position of the answer record, from outputs/context_all.json (measured).
Usage: python plot_context.py OUT_STEM (writes OUT_STEM.png and OUT_STEM.svg)."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "outputs", "context_all.json")))
fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
for k, c in ((8, "#1565c0"), (32, "#ef6c00")):
    xs = [0.0, 0.25, 0.5, 0.75, 1.0]; ys = [100 * R[f"position|k={k}|pos={p}"]["acc"] for p in xs]
    ax.plot([100 * x for x in xs], ys, marker="o", lw=2.4, ms=6, color=c, label=f"{k} records (~{R[f'position|k={k}|pos=0.0']['tokens']:.0f} prompt tokens)")
ax.axhline(100 * R["position|k=1|pos=0.0"]["acc"], color="#2e7d32", ls="--", lw=1.6, label="answer record alone")
ax.axhline(100 / 12, color="#9e9e9e", ls=":", lw=1.6, label="chance (1 in 12 names)")
ax.set_xlabel("position of the answer record in the list (% of the way from first to last)")
ax.set_ylabel("lookup accuracy (%)"); ax.set_ylim(0, 105); ax.set_xticks([0, 25, 50, 75, 100])
ax.set_title("Section 9.3: where the answer sits, SmolLM2-135M-Instruct (N=40 per point)", color="#0b4f8a", fontsize=10, fontweight="bold")
ax.grid(True, color="#cfd8dc", lw=0.6); ax.set_facecolor("#f7fafd")
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=True, facecolor="white", edgecolor="#cfd8dc", fontsize=8.5, loc="center right")
fig.tight_layout(); stem = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "outputs", "fig9_4_position")
fig.savefig(stem + ".png"); fig.savefig(stem + ".svg"); print("wrote", stem)
