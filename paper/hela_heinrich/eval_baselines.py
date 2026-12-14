"""Pooled 2D-slice Dice of any wide-field label run against the COSEM eval-crop GT.

usage: eval_baselines.py NAME=RUN_DIR[:MAP] ...  [--zs every4|DIR_NAMES]
RUN_DIR/<short>_z<Z>_wide/labels.tif in wide-field coordinates. MAP renumbers labels to
1 mito, 2 ER, 3 nucleus, 4 lysosome, e.g. "1>1,2>1,3>2,4>3" (default identity).
Slices: every 4th slice of hela-2 crop113 (0..248) and hela-3 crop111 (0..496); a slice missing
from a run counts as empty. Nucleus is scored with the same nuclear-envelope rule as Nano Banana.
"""
import json, os, sys
import numpy as np, tifffile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_slices import nb_masks

D = os.path.expanduser("~/dataset/157_hela/eval_crops_heinrich2021")
W = os.path.expanduser("~/dataset/157_hela/nb_heinrich/wide")
CLS = ["mito", "er", "nucleus", "lysosome"]
CROPS = [("jrc_hela-2_crop113", range(0, 250, 4)), ("jrc_hela-3_crop111", range(0, 500, 4))]


def run_masks(run, crop, zs, mp):
    offs = json.load(open(f"{W}/slices/offsets.json"))
    short = crop.replace("jrc_", "").replace("_crop", "_c")
    out = []
    for z in zs:
        o = offs[f"{short}_z{z:03d}_wide"]
        f = f"{run}/{short}_z{z:03d}_wide/labels.tif"
        if not os.path.exists(f):
            out.append(np.zeros((o["sy"], o["sx"]), np.uint8)); continue
        lab = tifffile.imread(f)[o["cy"]:o["cy"] + o["sy"], o["cx"]:o["cx"] + o["sx"]]
        if mp:
            l2 = np.zeros_like(lab)
            for a, b in mp.items():
                l2[lab == a] = b
            lab = l2
        out.append(lab)
    return np.stack(out)


def score(stack, crop, zs):
    gt = {k: tifffile.imread(f"{D}/{crop}/gt_{k}.tif")[list(zs)] > 0 for k in CLS}
    ms = [nb_masks(s) for s in stack]
    m = {k: np.stack([x[k] for x in ms]) for k in CLS}
    return {k: 2 * (gt[k] & m[k]).sum() / max(gt[k].sum() + m[k].sum(), 1) for k in CLS}


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        name, rest = arg.split("=", 1)
        run, mp = (rest.split(":", 1) + [""])[:2]
        mp = {int(a): int(b) for a, b in (p.split(">") for p in mp.split(","))} if mp else None
        for crop, zs in CROPS:
            r = score(run_masks(run, crop, zs, mp), crop, zs)
            print(f"{name:22s} {crop[4:10]} " + "  ".join(f"{k} {r[k]:.3f}" for k in CLS), flush=True)
