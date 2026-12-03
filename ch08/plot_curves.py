"""Figure 8.3: training-loss curves of the fine-tuning runs of Section 8.10, read from outputs/runs/*.json.
Usage: python plot_curves.py OUT_STEM  (writes OUT_STEM.png and OUT_STEM.svg). Only runs that exist are drawn."""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); RUNS = os.path.join(HERE, "outputs", "runs")
STYLE = {"full": ("#c62828", "full fine-tuning"), "lora_qv": ("#1565c0", "LoRA r=8, q and v only"),
         "lora_all": ("#2e7d32", "LoRA r=8, all 7 projections"), "dora_all": ("#ef6c00", "DoRA r=8, all 7 projections"),
         "qlora_all": ("#6a1b9a", "LoRA on NF4 base (QLoRA numerics)")}
def main(stem):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    drawn = []
    for n, (c, lab) in STYLE.items():
        p = os.path.join(RUNS, f"{n}.json")
        if not os.path.exists(p): continue
        r = json.load(open(p)); xs, ys = zip(*r["loss_log"])
        ax.plot(xs, ys, marker="o", ms=4, lw=2.2, color=c, label=f"{lab} (shift exact {r['shift']['exact']:.0%})")
        drawn.append(n)
    ax.set_yscale("log"); ax.set_xlabel("optimizer step (batch of 8 examples)"); ax.set_ylabel("training loss on response tokens (log scale)")
    ax.set_title("Section 8.10: training loss, SmolLM2-135M on Kestrel triage", color="#0b4f8a", fontsize=11, fontweight="bold")
    ax.grid(True, which="both", color="#cfd8dc", lw=0.6); ax.set_facecolor("#f7fafd")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cfd8dc", fontsize=8.5)
    fig.tight_layout(); fig.savefig(stem + ".png"); fig.savefig(stem + ".svg"); print("drew", drawn)
if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "outputs", "fig8_3_curves"))
