"""Supplementary Table 3: HeLa Dice with and without the 3D object vote and the nuclear-envelope rule.
The rule (eval_slices.nb_masks): ER within 8 px (32 nm) of the nucleus is also counted as nucleus, holes
filled, because the benchmark hierarchy puts the nuclear envelope (IDs 20-23) in both ER and nucleus.
COSEM is scored from its released segmentation and needs no rule. Writes supp_table3.csv."""
import os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "hela_heinrich"))
import eval_slices, eval_baselines
from eval_baselines import run_masks, score, CROPS, CLS
from zvote_eval import object_vote_zs

B = os.path.expanduser("~/dataset/157_hela/nb_heinrich")
NB = f"{B}/wide/A8csER"
BASE = [("µSAM2", f"{B}/baselines/musam2_s0.5", None), ("SAM 3", f"{B}/baselines/sam3/thr0.3", {2: 1}),
        ("DeepContact", f"{B}/baselines/deepcontact", None), ("QuantEM", f"{B}/baselines/quantem", None),
        ("MitoNet", f"{B}/baselines/mitonet_s0.25_st", None)]   # same runs as Fig. 1c (source_fig1c.py)
RULE = eval_slices.nb_masks


def plain(lab):
    return {k: lab == i + 1 for i, k in enumerate(CLS)}


rows = []
for rule_name, fn in (("envelope rule", RULE), ("no rule", plain)):
    eval_slices.nb_masks = eval_baselines.nb_masks = fn
    for crop, zs in CROPS:
        zs = list(zs); short = crop[4:10]
        res, _ = object_vote_zs(NB, crop, zs)
        for name, key in (("BananaSeg", "NB single"), ("BananaSeg 3D vote", "NB 3D vote"), ("COSEM", "COSEM seg")):
            rows += [dict(method=name, rule=rule_name, crop=short, cls=k, dice=res[key][k]) for k in CLS]
        for name, run, mp in BASE:
            r = score(run_masks(run, crop, zs, mp), crop, zs)
            rows += [dict(method=name, rule=rule_name, crop=short, cls=k, dice=r[k]) for k in CLS]
t = pd.DataFrame(rows)
t = t[~((t.method == "COSEM") & (t.rule == "no rule"))]
t.to_csv(os.path.join(HERE, "supp_table3.csv"), index=False)
print(t[t.cls != "lysosome"].pivot_table(index=["method", "rule"], columns=["cls", "crop"], values="dice").round(2).to_string())
