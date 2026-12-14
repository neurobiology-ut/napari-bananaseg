"""Supplementary Table 1: contact-site statistics for all 200 images, without the 17 tuning images
(n = 183) and with the original Smirnov-Grubbs rule. Columns: medians per group and Dunn P
(Bonferroni x3) after Kruskal-Wallis, for expert (GT) and BananaSeg (A). Writes supp_table1.csv."""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nagao_fig6c"))
from eval6c import dunn, G
from supp_stats import TUNING, grubbs

a = pd.read_csv(os.path.expanduser("~/dataset/159_nagao_llps/runs/final_ens200_scores.csv")).set_index("stem")
a["exp"] = a.exp.str.replace("-2", "", regex=False)   # Exp353-2 is a second image folder of experiment Exp353
sets = [("all 200 images", a)]
sets.append(("without 17 tuning images", a.drop(TUNING)))
rows = []
for col, who in (("GT", "Expert"), ("A", "BananaSeg")):
    drop = [i for _, d in a.groupby(["exp", "group"]) for i in grubbs(d[col])]
    for name, d in sets + [(f"Smirnov-Grubbs outliers removed ({len(drop)})", a.drop(drop))]:
        r = dict(annotation=who, subset=name, n=len(d))
        r.update({f"median {g}": d[d.group == g][col].median() for g in G})
        r.update({f"P {k}": v for k, v in dunn(d, col).items()})
        rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(os.path.join(HERE, "supp_table1.csv"), index=False, float_format="%.3g")
print(t.to_string(float_format=lambda v: f"{v:.2g}"))
