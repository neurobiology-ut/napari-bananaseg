"""Source data for Fig. 1c: pooled 2D Dice on the two HeLa FIB-SEM eval crops (every 4th slice).

Methods
  BananaSeg           final HeLa run (wide FOV + contrast stretch), labels as returned
  BananaSeg 3D vote   same run + 3D object vote over the stacked slices (mito/lysosome/helper)
  COSEM               COSEM segmentation released with the crops (trained on these cell lines)
  µSAM2               micro-sam 2 automatic, image scale 0.5
  SAM 3               text prompt "oval", threshold 0.3 (label 2 = mitochondria)
  DeepContact         pretrained mito + ER model
  QuantEM             quantem/mito, omniem/er, omniem/nucleus (training data include COSEM crops)
  MitoNet             MitoNet_v1, image scale 0.25 + contrast stretch (best of 5 settings; mitochondria only)
Writes source_fig1c.csv (method, crop, class, dice, n_slices).
"""
import os, sys
import numpy as np, pandas as pd
HH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "hela_heinrich")
sys.path.insert(0, HH)
from eval_baselines import run_masks, score, CROPS, CLS
from zvote_eval import object_vote_zs

B = os.path.expanduser("~/dataset/157_hela/nb_heinrich")
NB = f"{B}/wide/A8csER"
RUNS = [("µSAM2", f"{B}/baselines/musam2_s0.5", None),
        ("SAM 3", f"{B}/baselines/sam3/thr0.3", {2: 1}),
        ("DeepContact", f"{B}/baselines/deepcontact", None),
        ("QuantEM", f"{B}/baselines/quantem", None),          # trained partly on COSEM crops: reference, not zero-shot
        ("MitoNet", f"{B}/baselines/mitonet_s0.25_st", None)]   # best of 5 settings (scale 0.25/0.5/1, +/- stretch) by mean mito Dice

rows = []
for crop, zs in CROPS:
    zs = list(zs); short = crop[4:10]
    res, _ = object_vote_zs(NB, crop, zs)
    for name, key in [("BananaSeg", "NB single"), ("BananaSeg 3D vote", "NB 3D vote"), ("COSEM", "COSEM seg")]:
        rows += [dict(method=name, crop=short, cls=k, dice=res[key][k], n_slices=len(zs)) for k in CLS]
    for name, run, mp in RUNS:
        r = score(run_masks(run, crop, zs, mp), crop, zs)
        rows += [dict(method=name, crop=short, cls=k, dice=r[k], n_slices=len(zs)) for k in CLS]
t = pd.DataFrame(rows)
t.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "source_fig1c.csv"), index=False)
print(t[t.cls != "lysosome"].pivot_table(index="method", columns=["cls", "crop"], values="dice").round(3).to_string())
