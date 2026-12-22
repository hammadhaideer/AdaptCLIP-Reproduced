"""Build the MVTec AD / VisA layout expected by AdaptCLIP without copying any image.

Usage:
    python reproduction/scripts/prepare_data.py --mvtec /path/to/MVTec-AD --visa /path/to/VisA --out data

Creates data/mvtec and data/visa (symlinks to the category folders), then writes
meta.json with the authors' own solvers (dataset/mvtec.py, dataset/visa.py).
VisA must contain split_csv/1cls.csv (official 1-class split, see README).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from dataset.mvtec import MVTecSolver  # noqa: E402
from dataset.visa import VisASolver  # noqa: E402


class VisASolverPandas3(VisASolver):
    """Same logic as dataset/visa.py, but with positional (.iloc) access.

    The authors' solver indexes a row with data[2] / data[3] / data[4], which raises KeyError on
    pandas>=3 (label-based lookup on string column names). Nothing else is changed.
    """

    def run(self):
        import json
        columns = self.csv_data.columns  # [object, split, label, image, mask]
        info = {phase: {} for phase in self.phases}
        n_anom = n_norm = 0
        for cls_name in self.CLSNAMES:
            cls_data = self.csv_data[self.csv_data[columns[0]] == cls_name]
            for phase in self.phases:
                part = cls_data[cls_data[columns[1]] == phase].reset_index(drop=True)
                cls_info = []
                for idx in range(part.shape[0]):
                    row = part.iloc[idx]
                    is_abnormal = row.iloc[2] == 'anomaly'
                    cls_info.append(dict(
                        img_path=row.iloc[3],
                        mask_path=row.iloc[4] if is_abnormal else '',
                        cls_name=cls_name, specie_name='', anomaly=1 if is_abnormal else 0))
                    if phase == 'test':
                        n_anom += int(is_abnormal)
                        n_norm += int(not is_abnormal)
                info[phase][cls_name] = cls_info
        with open(self.meta_path, 'w') as f:
            f.write(json.dumps(info, indent=4) + "\n")
        print('visa normal_test', n_norm, 'anomaly_test', n_anom)


def link_all(src_root, dst_root, names):
    os.makedirs(dst_root, exist_ok=True)
    for n in names:
        dst = os.path.join(dst_root, n)
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(os.path.join(src_root, n)), dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mvtec", required=True)
    ap.add_argument("--visa", required=True)
    ap.add_argument("--out", default="data")
    a = ap.parse_args()

    mv = os.path.join(a.out, "mvtec")
    link_all(a.mvtec, mv, MVTecSolver.CLSNAMES)
    MVTecSolver(root=mv).run()

    vs = os.path.join(a.out, "visa")
    link_all(a.visa, vs, VisASolver.CLSNAMES + ["split_csv"])
    VisASolverPandas3(root=vs).run()


if __name__ == "__main__":
    main()
