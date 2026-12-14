"""Score Nano Banana runs on Hoffmann/Nagao et al. Mol Cell 2026 Fig. 6C against the blind manual GT.

usage: eval6c.py RUN_DIR [RUN_DIR ...]
RUN_DIR/<Exp>_<blind index>/labels.tif (1 mito, 2 ER). Metric = paper's: ER inside the ring
dilate(mito, diamond 5) - dilate(mito, diamond 4) (25 nm at 5.00 nm/px, the size of 183/200 images;
fixed in pixels as in the paper) / mito perimeter.
Variants: A = NB mito + NB ER; B = NB mito objects touching GT mito + NB ER; C = GT mito + NB ER.
Stats as in the paper: Kruskal-Wallis, then Dunn on Ctrl-KO, KO-KO+FL, KO-KO+dIDR (Bonferroni x3).
"""
import os, sys
import cv2, numpy as np, pandas as pd, tifffile
from scipy import ndimage as ndi, stats
from skimage import morphology as mo

L = os.path.expanduser("~/dataset/159_nagao_llps")
G = ["Control", "KO", "KO+FL", "KO+ΔIDR"]
PAIRS = [("Control", "KO"), ("KO", "KO+FL"), ("KO", "KO+ΔIDR")]


def mercs(mito, er):
    m = mito.astype(np.uint8)
    if not m.any():
        return np.nan
    r5 = mo.dilation(m, mo.diamond(5)) - mo.dilation(m, mo.diamond(4))
    per = mo.dilation(m, mo.diamond(1)) - m
    return float(((r5 > 0) & er).sum() / per.sum())


RAW = {"Exp353": "231120 Exp353", "Exp370": "231229 Exp370", "Exp353-2": "240107 Exp353-2"}


def pixel_size_nm(stem):
    """Pixel size of a blind image from the instrument metadata ($CM_PIXEL_SIZE in the raw .txt).
    blind index = code.shuffled[i]; i = original index = line i of <Exp>_index_to_raw.txt."""
    e, b = stem.rsplit("_", 1)
    code = pd.read_csv(f"{L}/Figure 6C/02 rename_blind/{e}_code.csv")
    i = int(code.index[code.shuffled == int(b)][0])
    name = open(f"{L}/{e}_index_to_raw.txt").read().splitlines()[i].split("\t", 1)[1]
    for line in open(f"{L}/Figure 6C/01 raw/{RAW[e]}/{name}.txt", errors="ignore"):
        if line.startswith("$CM_PIXEL_SIZE"):
            return float(line.split()[1].replace("nm/pixel", ""))
    raise ValueError(f"no pixel size for {stem}")


def gt_table():
    rows = []
    for e, n in [("Exp353", 25), ("Exp370", 15), ("Exp353-2", 10)]:
        code = pd.read_csv(f"{L}/Figure 6C/02 rename_blind/{e}_code.csv")
        for i in range(4 * n):
            rows.append(dict(stem=f"{e}_{int(code.shuffled[i]):04d}", exp=e, group=G[i // n]))
    return pd.DataFrame(rows).set_index("stem")


def score_run(run, t):
    out = []
    for s in t.index:
        f = f"{run}/{s}/labels.tif"
        if not os.path.exists(f):
            continue
        e, b = s.rsplit("_", 1)
        gt = cv2.imread(f"{L}/Figure 6C/03 segmentation_blind/{e}_segmentation_blind/{b}.png", 0)
        nb = tifffile.imread(f)
        gm, nm, ne = gt == 1, nb == 1, nb == 2
        cc, _ = ndi.label(nm)
        bm = np.isin(cc, np.setdiff1d(np.unique(cc[gm]), [0]))
        out.append(dict(stem=s, exp=t.exp[s], group=t.group[s], GT=mercs(gm, gt == 2), A=mercs(nm, ne), B=mercs(bm, ne & ~bm),
                        C=mercs(gm, ne & ~gm), mito_dice=2 * (gm & bm).sum() / max(gm.sum() + bm.sum(), 1)))
    return pd.DataFrame(out).set_index("stem")


def dunn(df, col):
    d = df[["group", col]].dropna()
    r = stats.rankdata(d[col]); d = d.assign(r=r); N = len(d)
    _, tie = np.unique(d[col], return_counts=True); C = 1 - (tie ** 3 - tie).sum() / (N ** 3 - N)
    res = {}
    for a, b in PAIRS:
        na, nb = (d.group == a).sum(), (d.group == b).sum()
        z = (d[d.group == a].r.mean() - d[d.group == b].r.mean()) / np.sqrt(C * N * (N + 1) / 12 * (1 / na + 1 / nb))
        res[f"{a} vs {b}"] = min(1.0, 2 * stats.norm.sf(abs(z)) * 3)
    res["KW"] = stats.kruskal(*[d[d.group == g][col] for g in G]).pvalue
    return res


if __name__ == "__main__":
    t = gt_table()
    for run in sys.argv[1:]:
        s = score_run(run, t)
        s.to_csv(f"{run}_scores.csv")
        print(f"== {run}: {len(s)} images")
        print(s.groupby("group")[["GT", "A", "B", "C", "mito_dice"]].mean().reindex(G).round(4).to_string())
        if len(s) >= 40:
            for col in ("GT", "A", "B", "C"):
                r = dunn(s, col)
                print(f"  {col}: " + "  ".join(f"{k} {v:.2g}" for k, v in r.items()))
