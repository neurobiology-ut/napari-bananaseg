"""Supplementary Figs 2-4 (contact-site data unless stated; Supplementary Fig. 1 = plugin, supp_fig1_plugin.py). Writes supp_fig{2,3,4}.{svg,pdf,png},
source_supp_fig{1,2,3}.csv.

1  Output format (public HeLa slice of Fig. 1b, one trial per condition, 2026-12-15; ~/BananaSeg_supp_fig2_hela_raw):
   a, input, reference mitochondria and five raw outputs (A-E); b, fraction of the mitochondrial outline
   (+/-2 px of the reference border) painted as ER;
   c, total ER fraction. Reference mitochondria were a mask from the image model, not ground truth.
2  Sample description and helper exclusion, on the 17 tuning images (Exp353-2_0000-0016): per-image contact
   values (BananaSeg vs expert) for each setting, and the aggregate ratio sum(BananaSeg)/sum(expert) on the 11
   images run with every setting.
3  Run-to-run variation on all 200 images: three runs of the final setting and their ensemble
   (mitochondria majority vote, ER union; nagao_fig6c/ensemble.py); d, Dunn P per run (expert as dashed lines).
"""
import textwrap
import os, sys, re
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nagao_fig6c"))
import eval6c as e

INK, ACC, GREY = "#1f1f1f", "#6a4c9c", "#9a9a9a"
S6, S5 = 6, 5
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": S6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "axes.edgecolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.labelsize": S5, "ytick.labelsize": S5})
FW = 7.205


def letter(fig, ax, s):
    x0, y1 = ax.get_position().x0, ax.get_position().y1
    fig.text(x0 - 0.045, y1 + 0.05, s, fontsize=8, weight="bold", ha="left", va="bottom", color=INK)


def save(fig, name, axes, ids, **kw):
    fig.savefig(f"{HERE}/{name}.svg")
    fig.savefig(f"{HERE}/{name}.pdf")
    fig.savefig(f"{HERE}/{name}.png", dpi=600)
    s = open(f"{HERE}/{name}.svg").read()
    open(f"{HERE}/{name}.svg", "w").write(re.sub(r"<!DOCTYPE[^>]*>\s*", "", s, count=1))


# ------------------------------------------------------------------ Supplementary Fig. 2
# public HeLa slice of Fig. 1b (jrc_hela-2 crop 113, z = 136), one trial per condition, 15 December 2026:
# ~/BananaSeg_supp_fig2_hela_raw (manifest.csv), made by ../supp_fig2/run_hela.py with the prompts and thinking levels of
# the 11 December pilot (~/BananaSeg_supp_fig1_raw; that image is not shown). Values computed here with
# scripts/boundary_metric.py at the outputs' native size.
from PIL import Image
sys.path.insert(0, HERE)
from boundary_metric import load_mask, boundary_confusion, outline_fraction
RAW = os.path.expanduser("~/BananaSeg_supp_fig2_hela_raw")
COND = [   # (label in the figure, run in ~/BananaSeg_supp_fig2_hela_raw, format, instruction); runs C, E, G not shown
    ("A", "A", "single class, white on black", "short instruction (Japanese)"),
    ("B", "B", "single class, white on black", "detailed, look-alikes listed as exclusions"),
    ("C", "D", "no format given: colour over the image", "'segment the ER' (Japanese)"),
    ("D", "F", "3 colours on black", "ER, mitochondria, nucleus"),
    ("E", "H", "5 colours on black (auto)", "look-alike classes and instruction by the chat model"),
]
ref = load_mask(f"{RAW}/REF_mito_output.png", color="white")
rows = []
for c, k, fmt, ins in COND:
    er = load_mask(f"{RAW}/{k}_output.png", color={"A": "white", "B": "white", "D": "cyan"}.get(k, "green"), shape=ref.shape)
    m = boundary_confusion(er, ref)   # earlier band-ratio metric (source data only)
    rows.append((c, fmt, ins, round(m["target_fraction"], 3), round(outline_fraction(er, ref, band=2), 3), round(m["ratio"], 2), k))
s1 = pd.DataFrame(rows, columns=["condition", "output format", "instruction", "ER fraction", "outline painted as ER", "border ratio", "run"])
s1["raw_files"] = [f"{k}_input.png, {k}_prompt.txt, {k}_params.json, {k}_output.png" for k in s1.run]
s1.to_csv(f"{HERE}/source_supp_fig2.csv", index=False)

TIL = [("input", "Input EM image"), ("REF_mito", "Reference mitochondria")] + [(k, f"{c}  {f}") for c, k, f, _ in COND]
tg, tx0 = 0.08, 0.12; tw = (FW - tx0 - 0.03 - 6 * tg) / 7
IW_, IH_ = Image.open(f"{RAW}/A_output.png").size; th = tw * IH_ / IW_
HB = 0.75                                                   # bar-chart height (inches)
FH1 = 0.38 + th + 0.55 + HB + 0.4
fig = plt.figure(figsize=(FW, FH1))
IAX = []
for i, (k, cap) in enumerate(TIL):
    ax = fig.add_axes([(tx0 + i * (tw + tg)) / FW, (FH1 - 0.38 - th) / FH1, tw / FW, th / FH1]); IAX.append(ax)
    im = Image.open(f"{RAW}/A_input.png" if k == "input" else f"{RAW}/{k}_output.png").convert("RGB")
    ax.imshow(np.asarray(im.resize((800, round(800 * IH_ / IW_)), Image.LANCZOS)), interpolation="none"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_linewidth(0.4); sp.set_color(GREY)
    ax.set_title(textwrap.fill(cap, 24), fontsize=S5, color=INK, pad=2, loc="left", linespacing=1.3)
fig.text(0.005, (FH1 - 0.05) / FH1, "a", fontsize=8, weight="bold", va="top")
fig.text(0.97, (FH1 - 0.05) / FH1, "raw model outputs, unedited", ha="right", va="top", fontsize=S5, color=INK)
yb1 = 0.4 / FH1; hb = HB / FH1
a1 = fig.add_axes([0.42, yb1, 0.25, hb]); a2 = fig.add_axes([0.72, yb1, 0.25, hb])
y = np.arange(len(s1))[::-1]
lab = [f"{r.condition}  {r._2}: {r.instruction}" for r in s1.itertuples()]
col = [GREY if c in "ABC" else ACC for c in s1.condition]
a1.barh(y, s1["outline painted as ER"], color=col, height=0.6); a1.set_xlim(0, 0.8)
a1.set_yticks(y); a1.set_yticklabels(lab, fontsize=S5); a1.set_xlabel("Mitochondrial outline painted as ER")
a2.barh(y, s1["ER fraction"], color=col, height=0.6); a2.set_yticks(y); a2.set_yticklabels([])
a2.set_xlabel("Fraction of pixels painted as ER")
fig.text(0.005, (0.4 + HB + 0.22) / FH1, "b", fontsize=8, weight="bold", va="top")
fig.text(0.72 - 0.045, (0.4 + HB + 0.22) / FH1, "c", fontsize=8, weight="bold", va="top")
ids = [f"a{i}" for i in range(7)]
save(fig, "supp_fig2", IAX + [a1, a2], ids + ["b", "c"], row_groups=[ids, ["b", "c"]])
plt.close(fig)

# ------------------------------------------------------------------ Supplementary Figs 3 and 4: scores
R = os.path.expanduser("~/dataset/159_nagao_llps/runs")
t = e.gt_table()
TUN = [f"Exp353-2_{i:04d}" for i in range(17)]
RUNS = ["P1", "P2c", "P2r", "P2v3", "final_r1", "final_r2", "final_r3", "final_ens"]
SC = {r: e.score_run(f"{R}/{r}", t).reindex(TUN) for r in RUNS}
long = pd.concat([SC[r][["GT", "A"]].assign(run=r) for r in RUNS]).dropna()
long.rename(columns={"GT": "expert", "A": "BananaSeg"}).to_csv(f"{HERE}/source_supp_fig3_4.csv")

SET = [("P1", "1  short description,\nvesicle class allowed"),
       ("P2c", "2  + 'do not miss small ER',\nvesicle/ribosome excluded"),
       ("final_r1", "3  ER cross-sections described,\nexcluded (final)"),
       ("P2v3", "4  3 + mitochondria and\nspeck sentences (not used)")]
fig = plt.figure(figsize=(FW, 2.05))
W, gap, x0, yb, h = 0.145, 0.045, 0.06, 0.2, 0.56
ax = [fig.add_axes([x0 + i * (W + gap) + (0.03 if i == 4 else 0), yb, W, h]) for i in range(5)]
for a_, (r, name) in zip(ax, SET):
    d = SC[r].dropna()
    a_.plot([0, 0.2], [0, 0.2], color=GREY, lw=0.5, ls=(0, (2, 2)))
    a_.scatter(d.GT, d.A, s=5, color=ACC if r == "final_r1" else INK, lw=0)
    a_.set_xlim(0, 0.2); a_.set_ylim(0, 0.2); a_.set_xticks([0, 0.1, 0.2]); a_.set_yticks([0, 0.1, 0.2])
    a_.set_title(name, fontsize=S5, color=INK, pad=3)
    a_.text(0.01, 0.19, f"n = {len(d)}\nr = {stats.pearsonr(d.GT, d.A)[0]:.2f}", fontsize=S5, va="top")
    a_.set_xlabel("Expert")
ax[0].set_ylabel("BananaSeg")
common = sorted(set.intersection(*[set(SC[r].dropna().index) for r in ("P1", "P2c", "P2r", "P2v3")]))
agg = lambda r: SC[r].loc[common, "A"].sum() / SC[r].loc[common, "GT"].sum()
pts = [(0, "P1"), (1, "P2c"), (2, "P2r"), (2, "final_r1"), (2, "final_r2"), (2, "final_r3"), (3, "P2v3")]
for xk, r in pts:
    ax[4].scatter(xk, agg(r), s=8, color=ACC if xk == 2 else INK, lw=0, zorder=3)
ax[4].set_xticks(range(4)); ax[4].set_xticklabels(["1", "2", "3", "4"]); ax[4].set_xlim(-0.6, 3.6)
ax[4].set_ylim(0, 1); ax[4].set_xlabel("Setting"); ax[4].set_ylabel("Sum BananaSeg / sum expert")
ax[4].set_title(f"{len(common)} images run with all settings\n(setting 3: four runs)", fontsize=S5, pad=3)
letter(fig, ax[0], "a"); letter(fig, ax[4], "b")
save(fig, "supp_fig3", ax, ["a1", "a2", "a3", "a4", "b"], row_groups=[["a1", "a2", "a3", "a4", "b"]],
     exemptions=[{"checks": ["horizontal-gutter"], "panels": ["b"], "reason": "summary panel b set apart from the scatter row a"}])
plt.close(fig)

# ------------------------------------------------------------------ Supplementary Fig. 4: all 200 images
K3 = ["final_r1", "final_r2", "final_r3", "final_ens200"]; names = ["1", "2", "3", "Ens."]
S3 = {r: e.score_run(f"{R}/{r}", t) for r in K3}
pd.concat([S3[r][["group", "GT", "A"]].assign(run=r) for r in K3]).rename(
    columns={"GT": "expert", "A": "BananaSeg"}).to_csv(f"{HERE}/source_supp_fig4.csv")
fig = plt.figure(figsize=(FW, 1.9))
aa = fig.add_axes([0.065, 0.22, 0.36, 0.6]); ab = fig.add_axes([0.49, 0.22, 0.1, 0.6])
ac = fig.add_axes([0.66, 0.22, 0.1, 0.6]); ad = fig.add_axes([0.83, 0.22, 0.15, 0.6])
o = S3["final_r1"].sort_values("GT").index
xs = np.arange(len(o))
runs3 = np.stack([S3[r].loc[o, "A"] for r in K3[:3]])
aa.vlines(xs, runs3.min(0), runs3.max(0), color=ACC, lw=0.3, alpha=0.6, label="Range of 3 runs")
aa.scatter(xs, S3["final_ens200"].loc[o, "A"], s=2, color=ACC, lw=0, zorder=4, label="Ensemble of 3")
aa.scatter(xs, S3["final_r1"].loc[o, "GT"], s=2, color=INK, lw=0, zorder=5, label="Expert")
aa.set_xticks([0, 199]); aa.set_xticklabels(["1", "200"]); aa.set_xlabel("Image (sorted by expert value)")
aa.set_ylabel("Contact ER / mito circumference"); aa.set_ylim(0, None); aa.set_xlim(-3, 202)
aa.legend(frameon=False, fontsize=S5, loc="upper left", handletextpad=0.2, markerscale=2)
for a_, f, lab_ in ((ab, lambda r: S3[r].A.sum() / S3[r].GT.sum(), "Sum BananaSeg / sum expert"),
                    (ac, lambda r: stats.pearsonr(S3[r].GT, S3[r].A)[0], "Pearson r with expert")):
    v = [f(k) for k in K3]
    a_.scatter(range(3), v[:3], s=9, facecolor="white", edgecolor=ACC, lw=0.6)
    a_.scatter([3], v[3:], s=11, marker="D", color=ACC, lw=0)
    a_.set_xticks(range(4)); a_.set_xticklabels(names); a_.set_xlabel("Run")
    a_.set_ylim(0, 1); a_.set_ylabel(lab_); a_.set_xlim(-0.6, 3.6)
# d: Dunn P (Bonferroni x3) per comparison and run; expert as dashed lines
CMP = [("Control vs KO", "o"), ("KO vs KO+FL", "s"), ("KO vs KO+\u0394IDR", "^")]
pe = e.dunn(S3["final_r1"], "GT")
for ci, (c, mk) in enumerate(CMP):
    pv = [e.dunn(S3[k], "A")[c] for k in K3]
    ad.scatter(np.arange(4) + (ci - 1) * 0.18, -np.log10(pv), s=9, marker=mk, facecolor="white" if ci != 2 else ACC,
               edgecolor=ACC, lw=0.6, zorder=3, label=c.replace("KO+\u0394IDR", "\u0394IDR").replace("KO+FL", "FL"))
    ad.plot([-0.6, 3.6], [-np.log10(pe[c])] * 2, color=GREY, lw=0.5, ls=(0, (2, 2)))
ad.axhline(-np.log10(0.05), color=INK, lw=0.5)
ad.set_ylim(0, 8.5); ad.set_yticks([0, 2, 4, 6, 8]); ad.set_xlim(-0.6, 3.6)
ad.set_xticks(range(4)); ad.set_xticklabels(names); ad.set_xlabel("Run"); ad.set_ylabel("\u2212log10 Dunn P (BananaSeg)")
ad.legend(frameon=False, fontsize=S5, loc="upper left", handletextpad=0.1, borderaxespad=0.1, ncol=1)
letter(fig, aa, "a"); letter(fig, ab, "b"); letter(fig, ac, "c"); letter(fig, ad, "d")
save(fig, "supp_fig4", [aa, ab, ac, ad], ["a", "b", "c", "d"], row_groups=[["a", "b", "c", "d"]],
     exemptions=[{"checks": ["panel-width", "horizontal-gutter"], "panels": ["a", "d"],
                  "reason": "per-image panel a and P-value panel d differ in width from the summary panels"}])
plt.close(fig)
for k in K3: print(k, round(S3[k].A.sum() / S3[k].GT.sum(), 2), round(stats.pearsonr(S3[k].GT, S3[k].A)[0], 2),
                   {c: f"{v:.2g}" for c, v in e.dunn(S3[k], "A").items()})
print("common images for Supp Fig 2b:", len(common))
