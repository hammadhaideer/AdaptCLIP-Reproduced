"""Results figure (shared style, see figstyle.py): paper vs reproduced, from tables/summary.csv."""
import csv, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt
import figstyle as F

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
rows = list(csv.DictReader(open(os.path.join(ROOT, "tables", "summary.csv"), encoding="utf-8")))
F.apply()
fig, axes = plt.subplots(2, 1, figsize=(10, 6.6))
for ax, metric, title in zip(axes, ("I-AUROC", "P-AP"), ("Image-level AUROC (%)", "Pixel-level AUPR (%)")):
    items = []
    for ds, name in (("mvtec", "MVTec AD"), ("visa", "VisA")):
        for shot in (0, 1, 2, 4):
            r = next(x for x in rows if x["dataset"] == ds and int(x["shots"]) == shot and x["metric"] == metric)
            items.append((f"{name}\n{shot}-shot", float(r["paper"]), float(r["mine"]), float(r["std"]) if r["std"] else None))
    F.panel(ax, items, title, 20 if metric == "P-AP" else 75)
F.finish(fig, axes, "AdaptCLIP", "Protocol: released adapters, MVTec AD tested with VisA-trained and VisA with MVTec-trained adapters; few-shot = mean over seeds 10/20/30 (bars: std), zero-shot = seed 10. Paper: AAAI 2026 Tab. 1/2.",
         os.path.join(ROOT, "..", "figures", "results.png"))
print("saved")
