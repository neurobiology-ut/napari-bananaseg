"""Supplementary Fig. 1: the napari plugin. a, napari with the BananaSeg dock widget (targets, sample
description, mode auto) and the BananaSeg labels of contact-site image Exp370_0058 (run 1; green,
mitochondria; magenta, ER). b, same image with the helper classes shown (orange, nucleus; yellow, lysosome;
brown, plasma membrane) and the instruction written by the chat model in the Custom prompt box.
Screenshots from supp_fig1_plugin_shots.py (saved result, no API call; API-key box and unused point / box
marker rows hidden). Writes supp_fig1.{pdf,png,svg}.
"""
import os, re
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, imageio.v2 as imageio
HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42})
A = imageio.imread(f"{HERE}/shots/supp_fig1_a.png")[..., :3]
B = imageio.imread(f"{HERE}/shots/supp_fig1_b.png")[..., :3][:, 320:]
FW = 7.205; ga = 0.25
ha = FW * A.shape[0] / A.shape[1]; hb = FW * B.shape[0] / B.shape[1]
k = min(1, (235 / 25.4 - 2 * ga - 0.15) / (ha + hb))          # fit the page height (<= 235 mm)
ha, hb = k * ha, k * hb; wa, wb = k * FW, k * FW * B.shape[1] / B.shape[1]
FH = ha + hb + 2 * ga + 0.15
fig = plt.figure(figsize=(FW, FH))
for img, y, h, s in ((A, hb + ga + 0.15, ha, "a"), (B, 0.15, hb, "b")):
    w = h * img.shape[1] / img.shape[0]; x = 0.12
    ax = fig.add_axes([x / FW, y / FH, w / FW, h / FH]); ax.imshow(img, interpolation="lanczos"); ax.axis("off")
    fig.text(0.0, (y + h) / FH, s, fontsize=8, weight="bold", va="top", ha="left")
KEY = [(None, "Targets:"), ("#1db954", "mitochondria"), ("#d0309a", "ER"), (None, "    Helper classes (discarded):"),
       ("#f28e2b", "nucleus"), ("#e6c229", "lysosome"), ("#8c510a", "plasma membrane")]
kx = 0.12
for c_, t_ in KEY:
    if c_: fig.patches.append(plt.Rectangle((kx / FW, 0.06 / FH), 0.07 / FW, 0.07 / FH, transform=fig.transFigure, fc=c_, ec="none")); kx += 0.1
    tt = fig.text(kx / FW, 0.095 / FH, t_, fontsize=6, va="center", ha="left")
    fig.canvas.draw(); kx += tt.get_window_extent().width / fig.dpi + 0.12
for ext in ("pdf", "png", "svg"):
    fig.savefig(f"{HERE}/supp_fig1.{ext}", dpi=300)
s = open(f"{HERE}/supp_fig1.svg").read(); open(f"{HERE}/supp_fig1.svg", "w").write(re.sub(r"<!DOCTYPE[^>]*>\s*", "", s, count=1))
print(round(FH * 25.4), "mm tall")
