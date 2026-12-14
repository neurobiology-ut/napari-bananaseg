"""Figure 2: reproducing the ER-mitochondria contact result of Fig. 6C (Mol Cell 2026) on its 200 blind SEM images.

a  one image per group (closest to the group's expert median), 2.0 x 1.5 um window where expert and BananaSeg
   both label much ER (max of min(expert ER, BananaSeg ER), centre-weighted):
   expert and BananaSeg labels, contact ER highlighted
b  ER within 100 nm of mitochondria, method / expert per image (each method's own mitochondria)
c  contact ER / mitochondrial perimeter per image, by group, for expert, BananaSeg (three-run ensemble, final_ens200),
   DeepContact and QuantEM; Kruskal-Wallis then Dunn (tie-corrected, Bonferroni x3) on the three planned pairs
d  effect size per comparison (ratio of group means, stratified bootstrap 95% CI) for each method
e  per-image automatic versus expert
f  Bland-Altman: BananaSeg - expert versus their mean
g  effect sizes per experiment (Exp353 incl. folder Exp353-2, Exp370), BananaSeg versus expert
h  one whole BananaSeg image (Control; dashed box = window in a) and total ER labelled (% of image), by group
i  contact ER as % of all BananaSeg ER, by group (possible because BananaSeg labels all ER); same tests as c
Writes source_fig2.csv, source_fig2bhi.csv and fig2.{svg,pdf,png}. The submitted figure is made with
    python fig2.py --sharey --cap=0.2      (-> fig2_sharey_cap0.2.*: one y range in c, cut at 0.2)
"""
import os, sys, re
import numpy as np, pandas as pd, cv2, tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from skimage import morphology as mo

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nagao_fig6c"))
from eval6c import dunn, G, PAIRS, pixel_size_nm

INK, ACC, GREY = "#1f1f1f", "#6a4c9c", "#9a9a9a"
S6, S5 = 6, 5
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": S6,
                     "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "axes.edgecolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})

L = os.path.expanduser("~/dataset/159_nagao_llps"); RUNS = f"{L}/runs"
NBRUN = "final_ens200"      # BananaSeg = 3-run ensemble (mitochondria majority vote, ER union), nagao_fig6c/ensemble.py
nb = pd.read_csv(f"{RUNS}/{NBRUN}_scores.csv").set_index("stem")
dc = pd.read_csv(f"{RUNS}/deepcontact_scores.csv").set_index("stem")
src = pd.DataFrame({"folder": nb["exp"], "experiment": nb["exp"].str.replace("-2", "", regex=False), "group": nb["group"], "expert": nb["GT"],
                    "BananaSeg": nb["A"], "DeepContact": dc.loc[nb.index, "A"],
                    "QuantEM": pd.read_csv(f"{RUNS}/quantem_scores.csv").set_index("stem").loc[nb.index, "A"]})
# Exp353-2 is a second imaging folder of experiment Exp353 (same experiment), so 2 experiments: Exp353 (n = 140), Exp370 (n = 60)
src["pixel_nm"] = [pixel_size_nm(s) for s in src.index]        # instrument metadata ($CM_PIXEL_SIZE)
src.to_csv(f"{HERE}/source_fig2.csv")
METH = [("expert", "Expert annotation", INK), ("BananaSeg", "BananaSeg", ACC), ("DeepContact", "DeepContact", GREY),
        ("QuantEM", "QuantEM", GREY)]
GL = {"Control": "Control", "KO": "KO", "KO+FL": "KO\n+FL", "KO+ΔIDR": "KO\n+ΔIDR"}

DH = 1.85                                                   # bottom row for h, i
FW = 7.205
SHAREY = "--sharey" in sys.argv                         # c: one y-axis range for all four methods
OUT = "fig2_sharey" if SHAREY else "fig2"
CCAP = next((float(x.split("=")[1]) for x in sys.argv if x.startswith("--cap=")), 0.35)   # shared c axis cut; QuantEM points above shown as ▲
if SHAREY and CCAP != 0.35: OUT = f"fig2_sharey_cap{CCAP:g}"
EXTRA = 0.29 if SHAREY else 0.0                            # taller c data area: 0.25 sits where 0.35 sat; bracket band unchanged
HF = 0.705                                                 # bracket band as a fraction of the cut value (sharey)
FH = 6.62 + DH + EXTRA
fig = plt.figure(figsize=(FW, FH))
bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off"); bg.set_xlim(0, FW); bg.set_ylim(0, FH)
def letter(x, y, s): bg.text(x, y, s, ha="left", va="top", fontsize=8, weight="bold", color=INK)

# ---------------------------------------------------------------- a: representative images
MC, EC, CC = np.array([0.16, 0.66, 0.38]), np.array([0.85, 0.25, 0.55]), np.array([0.98, 0.78, 0.10])
def contact(m, e):
    """ER pixels counted by the metric: the 1-px ring dil(diamond 5) - dil(diamond 4) around mitochondria."""
    m = m.astype(np.uint8)
    return ((mo.dilation(m, mo.diamond(5)) - mo.dilation(m, mo.diamond(4))) > 0) & e
def shown(m, e):
    """Counted pixels widened by 2 px within ER, for visibility at print size."""
    return mo.dilation(contact(m, e).astype(np.uint8), mo.disk(2)).astype(bool) & e
def over(raw, m, e):
    o = np.dstack([raw] * 3).astype(np.float32) / 255
    o[m] = 0.45 * o[m] + 0.55 * MC; o[e] = 0.25 * o[e] + 0.75 * EC; o[shown(m, e)] = CC
    return o
letter(0.0, FH - 0.01, "a")
from scipy import ndimage as ndi
TW, tg, ax0, ay = 1.24, 0.06, 0.32, 4.42 + DH + EXTRA                   # full-field tiles (4:3), two rows: expert over BananaSeg
TH = TW * 0.75
TILES, PX, WIN = [], [], {}
ZW, ZH = 400, 300
def shown_full(m, e):
    return mo.dilation(contact(m, e).astype(np.uint8), mo.disk(5)).astype(bool) & e
def over_full(raw, m, e):
    o = np.dstack([raw] * 3).astype(np.float32) / 255
    o[m] = 0.45 * o[m] + 0.55 * MC; o[e] = 0.15 * o[e] + 0.85 * EC; o[shown_full(m, e)] = CC
    return o
for gi, g in enumerate(G):
    d = src[src.group == g]; stem = (d.expert - d.expert.median()).abs().idxmin()
    e, b = stem.rsplit("_", 1); PX.append(src.pixel_nm[stem])
    raw = cv2.imread(f"{L}/Figure 6C/02 rename_blind/{e}_rename_blind/{b}.png", 0)
    gt = cv2.imread(f"{L}/Figure 6C/03 segmentation_blind/{e}_segmentation_blind/{b}.png", 0)
    lab = tifffile.imread(f"{RUNS}/{NBRUN}/{stem}/labels.tif")
    x = ax0 + gi * (TW + tg)
    # 400 x 300 px (2.0 x 1.5 um) window where expert and BananaSeg both label much ER: maximise min(expert ER, BananaSeg ER),
    # each weighted towards the window centre (Gaussian, s.d. = 1/4 of the window) so structures are not cut at the edge;
    # experts labelled ER only next to mitochondria
    gm, ge = gt == 1, gt == 2
    gw = lambda a_: cv2.GaussianBlur(a_.astype(np.float32), (0, 0), sigmaX=ZW / 4, sigmaY=ZH / 4)
    kx, kb = gw(ge), gw(lab == 2)
    hy, hx = ZH // 2, ZW // 2; ok = np.zeros_like(kx, bool); ok[hy:raw.shape[0] - hy, hx:raw.shape[1] - hx] = True
    k = np.where(ok, np.minimum(kx, kb), -np.inf)
    cy, cx = np.unravel_index(np.argmax(k), k.shape)
    y0 = int(np.clip(cy - ZH // 2, 0, raw.shape[0] - ZH)); x0 = int(np.clip(cx - ZW // 2, 0, raw.shape[1] - ZW))
    win = np.s_[y0:y0 + ZH, x0:x0 + ZW]; WIN[g] = (stem, raw, lab, x0, y0)
    for r, (m, er) in enumerate([(gm, ge), (lab == 1, lab == 2)]):
        y = ay + (1 - r) * (TH + 0.05)
        ax = fig.add_axes([x / FW, y / FH, TW / FW, TH / FH]); TILES.append(ax)
        ax.imshow(over(raw[win], m[win], er[win]), interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
    bg.text(x + TW / 2, ay + 2 * TH + 0.09, g, ha="center", va="bottom", fontsize=S6, color=INK, weight="bold")
for r, t in enumerate(["Expert", "BananaSeg"]):
    if not r:                                                                  # experts labelled only ER next to mitochondria
        bg.text(ax0 - 0.02, ay + TH + 0.05 + TH / 2, "(ER only near mito.)", rotation=90, ha="right", va="center",
                fontsize=S5, color=INK)
    bg.text(ax0 - (0.12 if not r else 0.06), ay + (1 - r) * (TH + 0.05) + TH / 2, t, rotation=90, ha="right", va="center", fontsize=S6,
            color=ACC if r else INK, weight="bold" if r else "normal")
assert len(set(PX)) == 1, PX
bar = 500 / PX[0] / ZW * TW                                                    # 0.5 µm
bg.plot([ax0, ax0 + bar], [ay - 0.08] * 2, color=INK, lw=1.2, solid_capstyle="butt")
bg.text(ax0 + bar + 0.05, ay - 0.08, "0.5 µm", va="center", fontsize=S5, color=INK)
for i, (c, t) in enumerate([(MC, "mitochondria"), (EC, "ER"), (CC, "ER counted as contact (25-nm ring, widened)")]):
    x = 1.25 + i * 0.85
    bg.add_patch(plt.Rectangle((x, ay - 0.115), 0.07, 0.07, fc=c, ec="none"))
    bg.text(x + 0.1, ay - 0.08, t, va="center", fontsize=S5, color=INK)

# ---------------------------------------------------------------- per-image ER areas for b, h, i (all 200 images)
AREA = []
for stem in src.index:
    e, b = stem.rsplit("_", 1); px = src.pixel_nm[stem]
    labs = {"expert": cv2.imread(f"{L}/Figure 6C/03 segmentation_blind/{e}_segmentation_blind/{b}.png", 0)}
    for k, dname in (("BananaSeg", NBRUN), ("DeepContact", "deepcontact"), ("QuantEM", "quantem")):
        labs[k] = tifffile.imread(f"{RUNS}/{dname}/{stem}/labels.tif")
    row = {"stem": stem, "group": src.group[stem], "experiment": src.experiment[stem]}
    for k, l in labs.items():
        m, er = l == 1, l == 2
        near = er & (ndi.distance_transform_edt(~m) <= 100 / px) if m.any() else np.zeros_like(er)
        row[f"er_px_{k}"] = int(er.sum()); row[f"er_within100nm_px_{k}"] = int(near.sum())
        row[f"contact_px_{k}"] = int(contact(m, er).sum())
    AREA.append(row)
AREA = pd.DataFrame(AREA).set_index("stem")
for k in ("BananaSeg", "DeepContact", "QuantEM"):
    AREA[f"near_ratio_{k}"] = AREA[f"er_within100nm_px_{k}"] / AREA["er_within100nm_px_expert"]
AREA["er_pct_image_BananaSeg"] = 100 * AREA["er_px_BananaSeg"] / (1280 * 960)
AREA["contact_pct_of_er_BananaSeg"] = 100 * AREA["contact_px_BananaSeg"] / AREA["er_px_BananaSeg"].replace(0, np.nan)
AREA.to_csv(f"{HERE}/source_fig2bhi.csv")

# ---------------------------------------------------------------- b: ER near mitochondria, method / expert per image
CW, CH, CX = 1.05, 2 * TH + 0.05, ax0 + 4 * TW + 3 * tg + 0.5
bax = fig.add_axes([CX / FW, ay / FH, CW / FW, CH / FH])
NR = [("BananaSeg", ACC), ("DeepContact", GREY), ("QuantEM", GREY)]
for i_, (k, c) in enumerate(NR):
    v = AREA[f"near_ratio_{k}"].clip(0.01, 100).to_numpy()
    bax.scatter(i_ + np.random.default_rng(2).uniform(-0.17, 0.17, len(v)), v, s=2.5, color=c, alpha=0.55, lw=0, zorder=2)
    q1, md, q3 = np.percentile(v, [25, 50, 75])
    bax.plot([i_ - 0.28, i_ + 0.28], [md, md], color=INK, lw=1.0, zorder=3); bax.plot([i_, i_], [q1, q3], color=INK, lw=0.6, zorder=3)
    bax.text(i_, 60, f"{md:.2f}", ha="center", va="bottom", fontsize=S5, color=ACC if k == "BananaSeg" else INK)
bax.axhline(1, color=INK, lw=0.5, ls=(0, (2, 2)), zorder=1)
bax.set_yscale("log"); bax.set_ylim(0.01, 150)
bax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.01, 0.1, 1, 10, 100]))
bax.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["≤0.01", "0.1", "1", "10", "100"]))
bax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
bax.set_xticks(range(3)); bax.set_xticklabels([k for k, _ in NR], rotation=90, fontsize=S5); bax.set_xlim(-0.5, 2.5)
bax.tick_params(labelsize=S5); bax.set_ylabel("ER within 100 nm of mitochondria\n(method / expert, per image)", fontsize=S5, labelpad=1)
letter(CX - 0.5, FH - 0.01, "b")

# ---------------------------------------------------------------- b: group comparison
BY, BH_, BW_, BX, BG_ = 2.5 + DH, 1.15 + EXTRA, 1.38, 0.42, 0.36
letter(0.0, BY + BH_ + 0.47, "c")
rng = np.random.default_rng(0)                    # fixed jitter so the figure is reproducible
STATS, BAX = {}, []
src_ok = src.dropna()                             # QuantEM: one image without mitochondria (perimeter 0) -> NaN
for mi, (col, title, c) in enumerate(METH):
    ax = fig.add_axes([(BX + mi * (BW_ + BG_)) / FW, BY / FH, BW_ / FW, BH_ / FH]); BAX.append(ax)
    d0 = src.dropna(subset=[col])
    st = dunn(d0.rename(columns={col: "v"}), "v"); STATS[col] = st
    for gi, g in enumerate(G):
        v = d0[d0.group == g][col].values
        xj = gi + rng.uniform(-0.18, 0.18, len(v)); hi_ = v > CCAP if SHAREY else np.zeros(len(v), bool)
        ax.scatter(xj[~hi_], v[~hi_], s=3, color=c, alpha=0.55, linewidths=0, zorder=2)
        ax.scatter(xj[hi_], np.full(hi_.sum(), CCAP), s=6, marker="^", color=c, linewidths=0, zorder=2, clip_on=False)
        nclip_ = (nclip_ if gi else 0) + int(hi_.sum())
        q1, md, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([gi - 0.28, gi + 0.28], [md, md], color=INK, lw=1.0, zorder=3)
        ax.plot([gi, gi], [q1, min(q3, CCAP) if SHAREY else q3], color=INK, lw=0.6, zorder=3)   # IQR line clipped at the cut
    top = CCAP if SHAREY else d0[col].max(); hf = HF if SHAREY else 1.0   # hf keeps the bracket band at its absolute height
    ax.set_ylim(0, top * (1 + 0.58 * hf))
    for k, (a, b) in enumerate(PAIRS):
        i, j = G.index(a), G.index(b); y = top * (1 + (0.05 + 0.17 * k) * hf)
        p = st[f"{a} vs {b}"]
        ax.plot([i, i, j, j], [y - top * 0.025 * hf, y, y, y - top * 0.025 * hf], color=INK, lw=0.5)
        txt = "n.s." if p >= 0.05 else "P = " + np.format_float_positional(p, precision=2, fractional=False)
        ax.text((i + j) / 2, y + top * 0.01 * hf, txt, ha="center", va="bottom", fontsize=S5, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([GL[g] for g in G], fontsize=S5)
    ax.set_xlim(-0.5, 3.5); ax.tick_params(axis="y", labelsize=S5)
    step = 0.1 if SHAREY else (0.2 if top > 0.3 else 0.05)
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(np.arange(0, CCAP + 1e-9, 0.05)) if SHAREY else matplotlib.ticker.MultipleLocator(step))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
    ax.set_title(title + (f" (▲ {nclip_} above {CCAP:g})" if nclip_ else ""), fontsize=S6, color=ACC if col == "BananaSeg" else INK, pad=2, weight="bold" if col == "BananaSeg" else "normal")
    if mi == 0: ax.set_ylabel("Contact ER / mitochondrial circumference", fontsize=S6)

# ---------------------------------------------------------------- c: effect sizes
RY, RH = 0.42 + DH, 1.3
CMP = [("Control", "KO", "KO / Control"), ("KO", "KO+FL", "KO+FL / KO"), ("KO", "KO+ΔIDR", "KO+ΔIDR / KO")]
def ratio(d, col, a, b):
    return d[d.group == b][col].mean() / d[d.group == a][col].mean()
def boot(d, col, a, b, n=2000, seed=1):
    r = np.random.default_rng(seed); va = d[d.group == a][col].dropna().values; vb = d[d.group == b][col].dropna().values
    return np.percentile([r.choice(vb, len(vb)).mean() / r.choice(va, len(va)).mean() for _ in range(n)], [2.5, 97.5])
EFF = []
cx_ = fig.add_axes([0.95 / FW, RY / FH, 1.3 / FW, RH / FH])
letter(0.0, RY + RH + 0.3, "d")
OFF = {"expert": -0.24, "BananaSeg": -0.08, "DeepContact": 0.08, "QuantEM": 0.24}
for k, (a, b, lab_) in enumerate(CMP):
    y = 2 - k
    for col, name, c in METH:
        d0 = src.dropna(subset=[col]); r_ = ratio(d0, col, a, b); lo, hi = boot(d0, col, a, b)
        EFF.append(dict(comparison=lab_, method=name, ratio=r_, ci_low=lo, ci_high=hi))
        mk = {"expert": "o", "BananaSeg": "o", "DeepContact": "s", "QuantEM": "^"}[col]
        cx_.plot([lo, hi], [y + OFF[col]] * 2, color=c, lw=0.7)
        cx_.scatter([r_], [y + OFF[col]], s=9, marker=mk, color=c, zorder=3, linewidths=0)
        if col == "expert":
            cx_.axhspan(y - 0.38, y + 0.38, xmin=0, xmax=1, color="#f2f2f2", zorder=0, lw=0)
cx_.axvline(1, color=INK, lw=0.5, ls=(0, (2, 2)))
cx_.set_xscale("log"); cx_.set_xlim(0.2, 5)
cx_.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([0.25, 0.5, 1, 2, 4]))
cx_.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.25", "0.5", "1", "2", "4"]))
cx_.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
cx_.set_yticks([2, 1, 0]); cx_.set_yticklabels([c_[2] for c_ in CMP], fontsize=S5); cx_.set_ylim(-0.5, 2.5)
cx_.set_xlabel("Ratio of group means (95% CI)", fontsize=S6)
for i_, (col, name, c) in enumerate(METH):
    mk = {"expert": "o", "BananaSeg": "o", "DeepContact": "s", "QuantEM": "^"}[col]
    x_ = 0.95 + (i_ % 2) * 0.62; y_ = RY + RH + 0.2 - (i_ // 2) * 0.13
    bg.scatter([x_], [y_], s=9, marker=mk, color=c, linewidths=0)
    bg.text(x_ + 0.05, y_, ["Expert", "BananaSeg", "DeepContact", "QuantEM"][i_], va="center", fontsize=S5, color=INK)
pd.DataFrame(EFF).to_csv(f"{HERE}/source_fig2c.csv", index=False)

# ---------------------------------------------------------------- d: per-image agreement
SW = 1.05
dax = fig.add_axes([2.85 / FW, RY / FH, SW / FW, RH / FH]); letter(2.45, RY + RH + 0.3, "e")
lim = src[["expert", "BananaSeg", "DeepContact"]].max().max() * 1.05
dax.plot([0, lim], [0, lim], color=GREY, lw=0.5, ls=(0, (3, 2)), zorder=1)
for col, c, yy in (("DeepContact", GREY, 0.83), ("BananaSeg", ACC, 0.93)):
    r = src[["expert", col]].corr().iloc[0, 1]
    dax.scatter(src.expert, src[col], s=2.5, color=c, alpha=0.6, linewidths=0, zorder=2)
    dax.text(0.03 * lim, lim * yy, f"{col}, r = {r:.2f}", fontsize=S5, color=c if col == "BananaSeg" else INK, va="center")
rq = src_ok[["expert", "QuantEM"]].corr().iloc[0, 1]
dax.text(0.03 * lim, lim * 0.73, f"QuantEM, r = {rq:.2f}", fontsize=S5, color=INK, va="center")
dax.set_xlim(0, lim); dax.set_ylim(0, lim)
for a_ in (dax.xaxis, dax.yaxis): a_.set_major_locator(matplotlib.ticker.MultipleLocator(0.1)); a_.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
dax.set_xlabel("Expert", fontsize=S6); dax.set_ylabel("Automatic", fontsize=S6)

# ---------------------------------------------------------------- e: Bland-Altman (BananaSeg)
eax = fig.add_axes([4.45 / FW, RY / FH, SW / FW, RH / FH]); letter(4.05, RY + RH + 0.3, "f")
mean_ = (src.BananaSeg + src.expert) / 2; diff = src.BananaSeg - src.expert
bias, sd = diff.mean(), diff.std(ddof=1)
eax.scatter(mean_, diff, s=2.5, color=ACC, alpha=0.6, linewidths=0)
for v, ls in ((bias, "-"), (bias - 1.96 * sd, (0, (2, 2))), (bias + 1.96 * sd, (0, (2, 2)))):
    eax.axhline(v, color=INK, lw=0.5, ls=ls)
eax.axhline(0, color=GREY, lw=0.4)
xr = mean_.max() * 1.02; dy = 0.002
eax.text(xr, bias + 1.96 * sd + dy, "+1.96 SD", ha="right", va="bottom", fontsize=S5)
eax.text(xr, bias - 1.96 * sd - dy, "−1.96 SD", ha="right", va="top", fontsize=S5)
eax.text(xr, bias - dy, "bias " + f"{bias:.3f}".replace("-", "−"), ha="right", va="top", fontsize=S5)
eax.set_ylim(-0.08, 0.055)
eax.set_xlabel("Mean of BananaSeg and expert", fontsize=S6); eax.set_ylabel("BananaSeg − expert", fontsize=S6)
eax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05)); eax.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))
eax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2f"))

# ---------------------------------------------------------------- f: effects per experiment
fax = fig.add_axes([6.05 / FW, RY / FH, SW / FW, RH / FH]); letter(5.65, RY + RH + 0.3, "g")
PE = []
for e_, d_ in src.groupby("experiment"):
    for a, b, lab_ in CMP:
        PE.append(dict(experiment=e_, comparison=lab_, expert=ratio(d_, "expert", a, b), BananaSeg=ratio(d_, "BananaSeg", a, b)))
pe = pd.DataFrame(PE); pe.to_csv(f"{HERE}/source_fig2f.csv", index=False)
MK = {"KO / Control": "o", "KO+FL / KO": "s", "KO+ΔIDR / KO": "^"}
fax.plot([0.1, 10], [0.1, 10], color=GREY, lw=0.5, ls=(0, (3, 2)))
for lab_, d_ in pe.groupby("comparison"):
    fax.scatter(d_.expert, d_.BananaSeg, s=9, marker=MK[lab_], color=ACC, linewidths=0, label=lab_.replace(" / ", "/"))
for a_ in (fax.set_xscale, fax.set_yscale): a_("log")
for a_ in (fax.xaxis, fax.yaxis):
    a_.set_major_locator(matplotlib.ticker.FixedLocator([0.25, 1, 4])); a_.set_major_formatter(matplotlib.ticker.FixedFormatter(["0.25", "1", "4"]))
    a_.set_minor_locator(matplotlib.ticker.NullLocator())
fax.set_xlim(0.15, 6); fax.set_ylim(0.15, 6)
fax.set_xlabel("Expert ratio", fontsize=S6); fax.set_ylabel("BananaSeg ratio", fontsize=S6)
fax.legend(frameon=False, fontsize=S5, loc="upper left", handletextpad=0.1, borderaxespad=0.1)
rr = np.corrcoef(np.log(pe.expert), np.log(pe.BananaSeg))[0, 1]
fax.text(5.5, 0.18, f"{pe.experiment.nunique()} experiments × 3\ncomparisons, r = {rr:.2f}", ha="right", va="bottom", fontsize=S5)

# ---------------------------------------------------------------- h, i: BananaSeg labels all ER, so contacts can be normalized to it
HY, HH, HW = 0.42, 1.15, 2 * BW_ + BG_
HAX, NCLIP = [], {}
for j, (col, yl, ttl, lt) in enumerate([("er_pct_image_BananaSeg", "ER (% of image)", "Total ER", "h"),
                                         ("contact_pct_of_er_BananaSeg", "Contact ER (% of all ER)", "Contact ER / total ER\n(BananaSeg)", "i")]):
    hx = BX + j * 2 * (BW_ + BG_); w_ = HW if j == 0 else BW_          # i: one column wide, aligned with c
    if j == 0:                                    # whole Control image, BananaSeg only; dashed box = window in a
        IW = HH * 4 / 3
        iax = fig.add_axes([(BX - 0.1) / FW, HY / FH, IW / FW, HH / FH])
        stem_, raw_, lab_, x0_, y0_ = WIN["Control"]
        iax.imshow(over_full(raw_, lab_ == 1, lab_ == 2), interpolation="lanczos"); iax.set_xticks([]); iax.set_yticks([])
        for sp in iax.spines.values(): sp.set_visible(False)
        iax.add_patch(plt.Rectangle((x0_, y0_), ZW, ZH, fill=False, ec="white", lw=0.7, ls=(0, (2, 1.5))))
        iax.set_title("BananaSeg, whole image (Control)", fontsize=S6, color=INK, pad=2)
        b1 = 1000 / PX[0] / raw_.shape[1] * IW
        bg.plot([BX - 0.1, BX - 0.1 + b1], [HY - 0.08] * 2, color=INK, lw=1.2, solid_capstyle="butt")
        bg.text(BX - 0.1 + b1 + 0.05, HY - 0.08, "1 µm", va="center", fontsize=S5, color=INK)
        hx = BX - 0.1 + IW + 0.5; w_ = BX + HW - hx
        ttl = "Total ER"
    ax = fig.add_axes([hx / FW, HY / FH, w_ / FW, HH / FH]); HAX.append(ax)
    d0 = AREA.dropna(subset=[col])
    cap = np.quantile(d0[col], 0.98) * 1.05 if j == 1 else d0[col].max()   # i: axis cut above the 98th percentile
    st = dunn(d0.rename(columns={col: "v"}), "v"); STATS[col] = st
    for gi, g in enumerate(G):
        v = d0[d0.group == g][col].values
        xj = gi + rng.uniform(-0.22, 0.22, len(v)); hi_ = v > cap
        ax.scatter(xj[~hi_], v[~hi_], s=3, color=ACC, alpha=0.55, linewidths=0, zorder=2)
        ax.scatter(xj[hi_], np.full(hi_.sum(), cap), s=6, marker="^", color=ACC, linewidths=0, zorder=2, clip_on=False)
        NCLIP[col] = NCLIP.get(col, 0) + int(hi_.sum())
        q1, md, q3 = np.percentile(v, [25, 50, 75])
        ax.plot([gi - 0.32, gi + 0.32], [md, md], color=INK, lw=1.0, zorder=3)
        ax.plot([gi, gi], [q1, q3], color=INK, lw=0.6, zorder=3)
    top = cap; ax.set_ylim(0, top * 1.58)
    for k, (a, b) in enumerate(PAIRS):
        i, jj = G.index(a), G.index(b); y = top * (1.05 + 0.17 * k); p = st[f"{a} vs {b}"]
        ax.plot([i, i, jj, jj], [y - top * 0.025, y, y, y - top * 0.025], color=INK, lw=0.5)
        txt = "n.s." if p >= 0.05 else "P = " + np.format_float_positional(p, precision=2, fractional=False)
        ax.text((i + jj) / 2, y + top * 0.01, txt, ha="center", va="bottom", fontsize=S5, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels([GL[g].replace("\n", "") for g in G], fontsize=S5); ax.set_xlim(-0.5, 3.5)
    ax.tick_params(axis="y", labelsize=S5); ax.set_ylabel(yl, fontsize=S6)
    ax.set_title(ttl, fontsize=S6, color=INK, pad=2)
    if NCLIP.get(col): ax.text(3.45, top * 1.0, f"▲ {NCLIP[col]} above axis", ha="right", va="bottom", fontsize=S5, color=GREY)
    letter(0.0, HY + HH + 0.3, lt) if j == 0 else letter(hx - 0.42, HY + HH + 0.3, lt)

# ---------------------------------------------------------------- export
fig.savefig(f"{HERE}/{OUT}.svg"); fig.savefig(f"{HERE}/{OUT}.pdf"); fig.savefig(f"{HERE}/{OUT}.png", dpi=600)
s = open(f"{HERE}/{OUT}.svg").read(); open(f"{HERE}/{OUT}.svg", "w").write(re.sub(r"<!DOCTYPE[^>]*>\s*", "", s, count=1))
print({k: {p: f"{v:.2g}" for p, v in d.items()} for k, d in STATS.items()})
print(pd.DataFrame(EFF).round(2).to_string()); print(pe.round(2).to_string()); print("bias", round(bias, 4), "sd", round(sd, 4))
