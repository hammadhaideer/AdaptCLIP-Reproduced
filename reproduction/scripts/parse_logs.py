"""Parse AdaptCLIP test logs -> results/metrics.json and tables/summary.csv.

Reads reproduction/results/logs/<dataset>_<shot>shot_seed<seed>.log, takes the final
per-class table printed by test.py (rows 'Name | I-AUROC | ... | P-AUPRO', last row 'Avg').
Nothing is rounded before aggregation; the paper reports P-AUPR, which test.py calls P-AP.
"""
import csv, glob, json, os, re, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
LOGS = os.path.join(ROOT, "results", "logs")
METRICS = ["I-AUROC", "I-AP", "I-F1max", "P-AUROC", "P-AP", "P-F1max", "P-AUPRO"]


def parse(path):
    rows = {}
    for line in open(path, errors="ignore"):
        line = line.strip()
        if not line.startswith("|") or "---" in line or "Name" in line:
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == len(METRICS) + 1:
            try:
                rows[cells[0]] = [float(c) for c in cells[1:]]
            except ValueError:
                pass
    return rows


def main():
    runs = {}
    for p in sorted(glob.glob(os.path.join(LOGS, "*.log"))):
        m = re.match(r"(\w+)_(\d+)shot_seed(\d+)\.log", os.path.basename(p))
        if not m:
            continue
        rows = parse(p)
        if "Avg" not in rows:
            continue
        ds, shot, seed = m.group(1), int(m.group(2)), int(m.group(3))
        runs[f"{ds}|{shot}|{seed}"] = {"per_class": {k: dict(zip(METRICS, v)) for k, v in rows.items() if k != "Avg"},
                                        "avg": dict(zip(METRICS, rows["Avg"]))}
    json.dump(runs, open(os.path.join(ROOT, "results", "metrics.json"), "w"), indent=1)

    paper = json.load(open(os.path.join(ROOT, "paper_values.json")))
    out = []
    for ds in ("mvtec", "visa"):
        for shot in (0, 1, 2, 4):
            vals = {m: [r["avg"][m] for k, r in runs.items() if k.startswith(f"{ds}|{shot}|")] for m in METRICS}
            n = len(vals["I-AUROC"])
            if not n:
                continue
            for m in ("I-AUROC", "P-AP"):
                mean = sum(vals[m]) / n
                sd = st.pstdev(vals[m]) if n > 1 else None  # population std over seeds (n=3)
                pv = paper[m][ds][str(shot)][0]
                out.append(dict(dataset=ds, shots=shot, metric=m, n_seeds=n, mine=round(mean, 2),
                                std=None if sd is None else round(sd, 2), paper=pv, diff=round(mean - pv, 2)))
    os.makedirs(os.path.join(ROOT, "tables"), exist_ok=True)
    with open(os.path.join(ROOT, "tables", "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys())) if out else None
        if w:
            w.writeheader(); w.writerows(out)
    for r in out:
        print(r)


if __name__ == "__main__":
    main()
