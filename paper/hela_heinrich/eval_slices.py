"""Compare Nano Banana runs with the COSEM 3D U-Net (seg / pred) on single slices of the Heinrich 2021 eval crops.

usage: eval_slices.py RUN_DIR [RUN_DIR ...]
Each RUN_DIR holds <crop>_z<z>/labels.tif from bananaseg (label 1 mito, 2 ER, 3 nucleus, 4 lysosome; higher = helper).
Dice is pooled over the slices of each crop. NB nucleus is scored as nucleus + adjacent ER (the GT nucleus
includes the nuclear envelope, which NB is told to paint as ER).
"""
import os, sys, glob, re
import numpy as np, pandas as pd, tifffile
from scipy import ndimage as nd

D = os.path.expanduser("~/dataset/157_hela/eval_crops_heinrich2021")
CROPS = {"hela-2_c113": "jrc_hela-2_crop113", "hela-3_c111": "jrc_hela-3_crop111"}
CLS = ["mito", "er", "nucleus", "lysosome"]


def nb_masks(lab):
    m = {k: lab == i + 1 for i, k in enumerate(CLS)}
    if m["nucleus"].any():
        near = nd.binary_dilation(m["nucleus"], iterations=8)
        m["nucleus"] = nd.binary_fill_holes(m["nucleus"] | (m["er"] & near))
    return m


def main(runs):
    cache, items = {}, []  # items: (source, crop, z, masks-fn)
    zs = {}
    for run in runs:
        name = os.path.basename(os.path.normpath(run))
        for d in sorted(glob.glob(os.path.join(run, "*_z*"))):
            crop, z = re.match(r"(.+)_z(\d+)$", os.path.basename(d)).groups()
            items.append((name, crop, int(z), nb_masks(tifffile.imread(f"{d}/labels.tif"))))
            zs.setdefault(crop, set()).add(int(z))
    for crop, full in CROPS.items():
        if crop not in zs:
            continue
        cache[crop] = {f"{s}_{k}": tifffile.imread(f"{D}/{full}/{'other_labels/' if s == 'pred' else ''}{s}_{k}.tif")
                       for s in ("gt", "seg", "pred") for k in CLS}
        for z in sorted(zs[crop]):
            items.append(("COSEM seg", crop, z, {k: cache[crop][f"seg_{k}"][z] > 0 for k in CLS}))
            items.append(("COSEM pred", crop, z, {k: cache[crop][f"pred_{k}"][z] >= 127 for k in CLS}))
    acc, per = {}, []
    for src, crop, z, m in items:
        for k in CLS:
            g = cache[crop][f"gt_{k}"][z] > 0; p = m[k]
            if g.shape != p.shape:
                raise SystemExit(f"{src} {crop} z{z}: shape {p.shape} vs GT {g.shape}")
            i2, s = 2 * int((g & p).sum()), int(g.sum() + p.sum())
            a = acc.setdefault((crop, src, k), [0, 0]); a[0] += i2; a[1] += s
            per.append(dict(source=src, crop=crop, z=z, cls=k, gt_px=int(g.sum()), dice=i2 / max(s, 1)))
    rows = [dict(crop=k[0], source=k[1], cls=k[2], dice=v[0] / max(v[1], 1)) for k, v in acc.items()]
    t = pd.DataFrame(rows).pivot_table(index=["crop", "source"], columns="cls", values="dice")[CLS]
    print("pooled Dice over the slices of each crop\n", t.round(3).to_string())
    out = os.path.join(os.path.dirname(os.path.normpath(runs[0])), "eval")
    os.makedirs(out, exist_ok=True)
    t.to_csv(f"{out}/dice_pooled.csv"); pd.DataFrame(per).to_csv(f"{out}/dice_per_slice.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:])
