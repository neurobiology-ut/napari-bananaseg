"""Three-run ensemble (Fig. 2; Supplementary Figs 3 and 4): mitochondria = majority vote (>= 2 of 3 runs),
ER = union of the runs outside voted mitochondria. Run folders are read from and written to
~/dataset/159_nagao_llps/runs (edit L below).

    python ensemble.py final_r1 final_r2 final_r3 --out final_ens200   # all 200 images (Fig. 2)
"""
import argparse, os
import numpy as np, tifffile

L = os.path.expanduser("~/dataset/159_nagao_llps/runs")


def ensemble(labels):
    mito = sum((l == 1).astype(int) for l in labels) >= (len(labels) // 2 + 1)
    er = np.any([l == 2 for l in labels], axis=0)
    out = np.zeros_like(labels[0])
    out[er] = 2
    out[mito] = 1
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    stems = sorted(set.intersection(*(set(os.listdir(f"{L}/{r}")) for r in a.runs)))
    for s in stems:
        os.makedirs(f"{L}/{a.out}/{s}", exist_ok=True)
        tifffile.imwrite(f"{L}/{a.out}/{s}/labels.tif",
                         ensemble([tifffile.imread(f"{L}/{r}/{s}/labels.tif") for r in a.runs]))
    print(len(stems), "images ->", a.out)
