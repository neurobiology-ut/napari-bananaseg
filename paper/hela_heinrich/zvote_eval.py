"""z-majority voting over consecutive Nano Banana slices, scored against GT and COSEM.

usage: zvote_eval.py RUN_DIR CROP Z0 Z1 [WINDOWS]
RUN_DIR/<short>_z<Z>_wide/labels.tif are wide-field results; the eval crop is cut out with
wide/slices/offsets.json. Each slice's label becomes the most frequent class (0 bg, 1 mito, 2 ER,
3 nucleus, 4 lysosome) within +-w//2 slices (ties keep the slice's own label). Prints pooled 3D Dice
over Z0..Z1-1 and per-slice mito Dice for each window.
"""
import json, os, sys
import numpy as np, tifffile

D = os.path.expanduser("~/dataset/157_hela/eval_crops_heinrich2021")
W = os.path.expanduser("~/dataset/157_hela/nb_heinrich/wide")
CLS = ["mito", "er", "nucleus", "lysosome"]


def vote(stack, w):
    if w <= 1:
        return stack
    n, h = len(stack), w // 2
    out = stack.copy()
    for i in range(n):
        win = stack[max(0, i - h):i + h + 1]
        counts = np.stack([(win == k).sum(0) for k in range(5)])
        best = counts.argmax(0)
        top = counts.max(0)
        tie = (counts == top).sum(0) > 1
        out[i] = np.where(tie, stack[i], best)
    return out


def main(run, crop, z0, z1, windows):
    offs = json.load(open(f"{W}/slices/offsets.json"))
    short = crop.replace("jrc_", "").replace("_crop", "_c")
    zs = list(range(z0, z1))
    st = []
    for z in zs:
        o = offs[f"{short}_z{z:03d}_wide"]
        lab = tifffile.imread(f"{run}/{short}_z{z:03d}_wide/labels.tif")
        st.append(lab[o["cy"]:o["cy"] + o["sy"], o["cx"]:o["cx"] + o["sx"]])
    st = np.stack(st).astype(np.uint8)
    gt = {k: tifffile.imread(f"{D}/{crop}/gt_{k}.tif")[z0:z1] > 0 for k in CLS}
    seg = {k: tifffile.imread(f"{D}/{crop}/seg_{k}.tif")[z0:z1] > 0 for k in CLS}
    dice = lambda g, p: 2 * (g & p).sum() / max(g.sum() + p.sum(), 1)
    print(f"{crop} z{z0}-{z1 - 1}: GT voxels " + ", ".join(f"{k} {int(gt[k].sum())}" for k in CLS))
    print("  COSEM seg  " + "  ".join(f"{k} {dice(gt[k], seg[k]):.3f}" for k in CLS))
    for w in windows:
        v = vote(st, w)
        m = {k: v == i + 1 for i, k in enumerate(CLS)}
        per = [dice(gt["mito"][i], m["mito"][i]) for i in range(len(zs))]
        print(f"  NB vote{w}  " + "  ".join(f"{k} {dice(gt[k], m[k]):.3f}" for k in CLS)
              + f" | mito per slice min {min(per):.2f}, slices < 0.5: {sum(p < 0.5 for p in per)}/{len(zs)}")
        print("     mito per slice: " + " ".join(f"{p:.2f}" for p in per))


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]), int(a[4]), [int(x) for x in a[5].split(",")] if len(a) > 5 else [1, 3, 5, 7])


def object_vote(run, crop, z0, z1):
    """3D object-level vote: round organelles (mito, lysosome, any helper) are joined into 3D connected
    components and each component takes the class (mito / lysosome / helper) that covers most of its voxels."""
    from scipy import ndimage as nd
    offs = json.load(open(f"{W}/slices/offsets.json"))
    short = crop.replace("jrc_", "").replace("_crop", "_c")
    labs, hels = [], []
    for z in range(z0, z1):
        o = offs[f"{short}_z{z:03d}_wide"]
        sl = np.s_[o["cy"]:o["cy"] + o["sy"], o["cx"]:o["cx"] + o["sx"]]
        labs.append(tifffile.imread(f"{run}/{short}_z{z:03d}_wide/labels.tif")[sl])
        hels.append(tifffile.imread(f"{run}/{short}_z{z:03d}_wide/helpers.tif")[sl])
    lab, hel = np.stack(labs).astype(np.int16), np.stack(hels).astype(np.int16)
    kind = np.zeros_like(lab)            # 1 mito, 4 lysosome, 10+ any helper (treated as one "other" class)
    kind[lab == 1] = 1; kind[lab == 4] = 4; kind[hel > 0] = 10
    comp, n = nd.label(kind > 0, structure=np.ones((3, 3, 3)))
    out = lab.copy(); out[hel > 0] = 0
    for i in range(1, n + 1):
        m = comp == i
        votes = {k: int((kind[m] == k).sum()) for k in (1, 4, 10)}
        win = max(votes, key=votes.get)
        out[m] = {1: 1, 4: 4, 10: 0}[win]
    gt = {k: tifffile.imread(f"{D}/{crop}/gt_{k}.tif")[z0:z1] > 0 for k in CLS}
    dice = lambda g, p: 2 * (g & p).sum() / max(g.sum() + p.sum(), 1)
    per = [dice(gt["mito"][i], out[i] == 1) for i in range(z1 - z0)]
    print(f"  NB objvote " + "  ".join(f"{k} {dice(gt[k], out == i + 1):.3f}" for i, k in enumerate(CLS))
          + " | mito per slice: " + " ".join(f"{p:.2f}" for p in per))
    return out


def object_vote_zs(run, crop, zs):
    """object_vote on an arbitrary list of slices (e.g. every 4th), stacked as if adjacent.
    Returns pooled Dice over those slices for NB (single run), NB + 3D object vote and COSEM seg."""
    from scipy import ndimage as nd
    from eval_slices import nb_masks
    offs = json.load(open(f"{W}/slices/offsets.json"))
    short = crop.replace("jrc_", "").replace("_crop", "_c")
    labs, hels = [], []
    for z in zs:
        o = offs[f"{short}_z{z:03d}_wide"]
        sl = np.s_[o["cy"]:o["cy"] + o["sy"], o["cx"]:o["cx"] + o["sx"]]
        labs.append(tifffile.imread(f"{run}/{short}_z{z:03d}_wide/labels.tif")[sl])
        hels.append(tifffile.imread(f"{run}/{short}_z{z:03d}_wide/helpers.tif")[sl])
    lab, hel = np.stack(labs).astype(np.int16), np.stack(hels).astype(np.int16)
    kind = np.zeros_like(lab)
    kind[lab == 1] = 1; kind[lab == 4] = 4; kind[hel > 0] = 10
    comp, n = nd.label(kind > 0, structure=np.ones((3, 3, 3)))
    out = lab.copy(); out[hel > 0] = 0
    counts = {k: nd.sum(kind == k, comp, index=np.arange(1, n + 1)) for k in (1, 4, 10)}
    win = np.stack([counts[1], counts[4], counts[10]]).argmax(0)
    lut = np.zeros(n + 1, np.int16); lut[1:] = np.array([1, 4, 0])[win]
    m = comp > 0
    out[m] = lut[comp[m]]
    gt = {k: np.stack([tifffile.imread(f"{D}/{crop}/gt_{k}.tif")[z] for z in zs]) > 0 for k in CLS}
    seg = {k: np.stack([tifffile.imread(f"{D}/{crop}/seg_{k}.tif")[z] for z in zs]) > 0 for k in CLS}
    dice = lambda g, p: 2 * (g & p).sum() / max(g.sum() + p.sum(), 1)
    res = {}
    for name, st in [("NB single", lab), ("NB 3D vote", out)]:
        ms = [nb_masks(s) for s in st]
        res[name] = {k: dice(gt[k], np.stack([x[k] for x in ms])) for k in CLS}
        res[name]["mito_per_slice"] = [dice(gt["mito"][i], ms[i]["mito"]) for i in range(len(zs))]
    res["COSEM seg"] = {k: dice(gt[k], seg[k]) for k in CLS}
    res["COSEM seg"]["mito_per_slice"] = [dice(gt["mito"][i], seg["mito"][i]) for i in range(len(zs))]
    res["gt_vox"] = {k: int(gt[k].sum()) for k in CLS}
    return res, out
