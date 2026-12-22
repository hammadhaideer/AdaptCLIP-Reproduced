"""Results figure: paper vs this reproduction (image AUROC, pixel AUPR) from tables/summary.csv."""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rows = list(csv.DictReader(open(os.path.join(ROOT, "tables", "summary.csv"))))
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
cols = {"paper": "#9aa5b1", "mine": "#1f6fb2"}
for ax, metric, title in zip(axes, ("I-AUROC", "P-AP"), ("Image-level AUROC (%)", "Pixel-level AUPR (%)")):
    xs, labels = [], []
    pos = 0
    for ds in ("mvtec", "visa"):
        for shot in (0, 1, 2, 4):
            r = [x for x in rows if x["dataset"] == ds and int(x["shots"]) == shot and x["metric"] == metric]
            if not r:
                continue
            r = r[0]
            ax.bar(pos - 0.2, float(r["paper"]), 0.38, color=cols["paper"], label="paper" if pos == 0 else None)
            err = float(r["std"]) if r["std"] not in ("", "None") else 0
            ax.bar(pos + 0.2, float(r["mine"]), 0.38, yerr=err, capsize=2, color=cols["mine"], label="reproduction" if pos == 0 else None)
            labels.append(f"{'MVTec' if ds == 'mvtec' else 'VisA'}\n{shot}-shot")
            xs.append(pos)
            pos += 1
        pos += 0.6
    ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=7)
    ax.set_title(title, fontsize=10)
    lo = min(float(x["mine"]) for x in rows if x["metric"] == metric)
    ax.set_ylim(max(0, min(lo, min(float(x["paper"]) for x in rows if x["metric"] == metric)) - 10), None)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].legend(frameon=False, fontsize=8)
fig.tight_layout()
os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
fig.savefig(os.path.join(ROOT, "figures", "results.png"), dpi=200)
print("saved")
