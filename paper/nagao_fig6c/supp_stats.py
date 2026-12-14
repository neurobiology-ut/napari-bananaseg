"""Statistics reported in the text and Supplementary Table 1, from runs/final_ens200_scores.csv
(columns GT = expert, A = BananaSeg fully automatic, 3-run ensemble; see eval6c.score_run).

- all 200 images; Kruskal-Wallis then Dunn (tie-corrected, Bonferroni x3)
- n = 183: without the 17 images used to choose the sample description (Exp353-2_0000-0016)
- Smirnov-Grubbs (alpha 0.01, per experiment and group, iterated) as in the original study
- fold change automatic/expert per group (means, as in the text; medians for reference) and Pearson r
- pixel sizes from the instrument metadata
"""
import collections, os
import numpy as np, pandas as pd
from scipy import stats
from eval6c import dunn, pixel_size_nm

L = os.path.expanduser("~/dataset/159_nagao_llps")
TUNING = [f"Exp353-2_{i:04d}" for i in range(17)]


def grubbs(x, alpha=0.01):
    x, out = x.copy(), []
    while len(x) > 2:
        n, m, s = len(x), x.mean(), x.std(ddof=1)
        i = (x - m).abs().idxmax()
        t = stats.t.ppf(1 - alpha / (2 * n), n - 2)
        if abs(x[i] - m) / s <= (n - 1) / np.sqrt(n) * np.sqrt(t * t / (n - 2 + t * t)):
            break
        out.append(i)
        x = x.drop(i)
    return out


def fmt(d):
    return {k: f"{v:.2g}" for k, v in d.items()}


if __name__ == "__main__":
    a = pd.read_csv(f"{L}/runs/final_ens200_scores.csv").set_index("stem")
    a["exp"] = a.exp.str.replace("-2", "", regex=False)   # Exp353-2 is a second image folder of experiment Exp353
    for col, name in (("GT", "expert"), ("A", "BananaSeg")):
        print(f"{name:9s} n=200 {fmt(dunn(a, col))}")
        print(f"{name:9s} n=183 {fmt(dunn(a.drop(TUNING), col))}")
        drop = [i for _, d in a.groupby(["exp", "group"]) for i in grubbs(d[col])]
        print(f"{name:9s} Grubbs removes {drop} -> {fmt(dunn(a.drop(drop), col))}")
    for how in ("mean", "median"):
        g = a.groupby("group")[["GT", "A"]].agg(how)
        print(f"fold ({how} A / {how} GT):", (g.A / g.GT).round(2).to_dict())   # text uses means
    print("Pearson r:", round(stats.pearsonr(a.GT, a.A)[0], 2))
    print("pixel sizes (nm):", dict(collections.Counter(pixel_size_nm(s) for s in a.index)))
