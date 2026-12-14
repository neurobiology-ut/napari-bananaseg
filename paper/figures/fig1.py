"""Figure 1: BananaSeg workflow (a), HeLa FIB-SEM example slices with COSEM and BananaSeg error maps (b),
3D rendering (c), Dice against expert labels with per-slice distributions (d) and BananaSeg on four annotated
public OpenOrganelle volumes without training (e).

Panel e: fields at ground-truth crops (paper/public/fetch_gt_fields.py -> ~/dataset/160_public/gt,
fields_gt.json), one automatic BananaSeg run each with at most 3 helper classes (run_gt_fields.sh -> runs/r2_max3). Shown: liver crop145, fly
crop120, heart crop452, zebrafish crop378 (per volume, among crops with the most classes, the largest total annotated area). Each pair is a
square window centred on the crop (1.6 x the crop side, at least 400 px, at most the field height); annotation
outside the crop is dimmed; BananaSeg shows targets and the helper classes the chat model chose. Raw shown with
the stretch used for sending. Writes source_fig1e_gt.csv (Dice inside the crop of each shown field only).

Panel d reads source_fig1c.csv (pooled Dice; run source_fig1c.py first) and writes/reads
source_fig1d_slices.csv (per-slice Dice; recomputed when missing or with --slices). Writes fig1.{svg,pdf,png}.
BananaSeg in b-d is the 3D-object-vote version; the nuclear-envelope scoring rule (eval_slices.nb_masks)
is applied to BananaSeg and the pretrained baselines as in source_fig1c.py.
"""
import os, sys, json, re
import numpy as np, pandas as pd, tifffile, cv2
def cv2_imread(p): return cv2.imread(p, cv2.IMREAD_GRAYSCALE)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy import ndimage as nd
from skimage import measure

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "hela_heinrich"))
import fig1a_workflow as A
from eval_slices import nb_masks
from eval_baselines import run_masks, CROPS
from zvote_eval import object_vote_zs

INK, ACC = A.INK, A.ACC
GREY = "#9a9a9a"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "xtick.major.size": 2, "ytick.major.size": 2, "axes.edgecolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK,
                     "axes.spines.top": False, "axes.spines.right": False})
S7, S6, S5 = 7, 6, 5

CR = os.path.expanduser("~/dataset/157_hela/eval_crops_heinrich2021")
B = os.path.expanduser("~/dataset/157_hela/nb_heinrich")
RUN = f"{B}/wide/A8csER"
CLS3 = ["mito", "er", "nucleus"]
COL = {"mito": np.array([0.16, 0.66, 0.38]), "er": np.array([0.85, 0.25, 0.55]), "nucleus": np.array([0.27, 0.47, 0.75])}
BASE = [("QuantEM", f"{B}/baselines/quantem", None), ("µSAM2", f"{B}/baselines/musam2_s0.5", None),
        ("SAM 3", f"{B}/baselines/sam3/thr0.3", {2: 1}), ("DeepContact", f"{B}/baselines/deepcontact", None),
        ("MitoNet", f"{B}/baselines/mitonet_s0.25_st", None)]

# ---------------------------------------------------------------- data: label stacks on every 4th slice
STACK = {}       # crop -> dict(zs, vote label stack, gt and COSEM seg masks)
for crop, zs in CROPS:
    zs = list(zs)
    _, vote = object_vote_zs(RUN, crop, zs)
    STACK[crop] = dict(zs=zs, vote=vote,
                       gt={k: tifffile.imread(f"{CR}/{crop}/gt_{k}.tif")[zs] > 0 for k in CLS3},
                       seg={k: tifffile.imread(f"{CR}/{crop}/seg_{k}.tif")[zs] > 0 for k in CLS3})

SRC_SL = f"{HERE}/source_fig1d_slices.csv"
if not os.path.exists(SRC_SL) or "--slices" in sys.argv:
    rows = []
    for crop, d in STACK.items():
        short = crop[4:10]
        preds = {"BananaSeg + 3D vote": [nb_masks(s) for s in d["vote"]],
                 "COSEM": [{k: d["seg"][k][i] for k in CLS3} for i in range(len(d["zs"]))]}
        for name, run, mp in BASE:
            preds[name] = [nb_masks(s) for s in run_masks(run, crop, d["zs"], mp)]
        for name, ms in preds.items():
            for i, z in enumerate(d["zs"]):
                for k in CLS3:
                    g, p = d["gt"][k][i], ms[i][k]
                    gs, ps = int(g.sum()), int(p.sum())
                    rows.append(dict(method=name, crop=short, z=z, cls=k, gt_px=gs, pred_px=ps,
                                     dice=np.nan if gs + ps == 0 else 2 * int((g & p).sum()) / (gs + ps)))
    pd.DataFrame(rows).to_csv(SRC_SL, index=False)
SL = pd.read_csv(SRC_SL)

# ---------------------------------------------------------------- layout (inches)
FW, FH = 7.205, 8.43
YE = 1.98                         # height of panel e block (bottom)
YB = 2.55 + YE                         # bottom of panel b block
YA = YB + 1.65                    # bottom of panel a
fig = plt.figure(figsize=(FW, FH))
bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off"); bg.set_xlim(0, FW); bg.set_ylim(0, FH)
A.draw_workflow(fig, bg, FW, FH, OY=YA + 0.02)

def letter(x, y, s):
    bg.text(x, y, s, ha="left", va="top", fontsize=8, weight="bold", color=INK)
letter(0.0, FH - 0.01, "a")

# ---------------------------------------------------------------- b: example slices + error map
def over(em, masks):
    o = np.dstack([em] * 3).astype(np.float32) / 255
    for k in ("nucleus", "mito", "er"):
        m = masks[k]; a = 0.45 if k == "nucleus" else 0.6
        o[m] = (1 - a) * o[m] + a * COL[k]
    return o

E_OK, E_MISS, E_EXTRA = np.array([0.80, 0.80, 0.80]), np.array([0.12, 0.12, 0.12]), np.array([0.90, 0.62, 0.0])
def errmap(gt, pr):
    ok = np.zeros(gt["mito"].shape, bool); miss = ok.copy(); extra = ok.copy()
    for k in CLS3:
        ok |= gt[k] & pr[k]; miss |= gt[k] & ~pr[k]; extra |= pr[k] & ~gt[k]
    miss &= ~ok; extra &= ~ok & ~miss
    o = np.ones(gt["mito"].shape + (3,), np.float32)
    o[ok] = E_OK; o[miss] = E_MISS; o[extra] = E_EXTRA
    return o

EXAMPLES = [("jrc_hela-2_crop113", 136, np.s_[125:375, 0:500], "HeLa-2"),
            ("jrc_hela-3_crop111", 88, np.s_[0:250, 0:500], "HeLa-3")]
cols = ["EM", "Expert", "COSEM", "BananaSeg", "COSEM errors", "BananaSeg errors"]
TILES = []
px, gap = 0.22, 0.045
tw = (FW - px - 0.02 - 5 * gap) / 6; th = tw / 2
yrow = [YB + 0.2 + th + 0.04, YB + 0.2]
letter(0.0, YA + 0.02, "b")
for r, (crop, z, win, name) in enumerate(EXAMPLES):
    d = STACK[crop]; i = d["zs"].index(z)
    em = tifffile.imread(f"{CR}/{crop}/em.tif")[z][win].astype(np.float32)
    lo, hi = np.percentile(em, (0.5, 99.5)); em = (np.clip((em - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)  # display stretch
    gt = {k: d["gt"][k][i][win] for k in CLS3}
    seg = {k: d["seg"][k][i][win] for k in CLS3}
    nb = {k: v[win] for k, v in nb_masks(d["vote"][i]).items()}
    tiles = [np.dstack([em] * 3) / 255, over(em, gt), over(em, seg), over(em, nb), errmap(gt, seg), errmap(gt, nb)]
    for c, im in enumerate(tiles):
        ax = fig.add_axes([(px + c * (tw + gap)) / FW, yrow[r] / FH, tw / FW, th / FH])
        TILES.append(ax); ax.imshow(im, interpolation="lanczos" if c < 4 else "nearest"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(c >= 4); sp.set_linewidth(0.4); sp.set_color(GREY)
        if r == 0:
            bg.text(px + c * (tw + gap) + tw / 2, yrow[0] + th + 0.04, cols[c], ha="center", va="bottom", fontsize=S6,
                    color=INK, weight="bold" if cols[c].startswith("BananaSeg") else "normal")
    bg.text(px - 0.05, yrow[r] + th / 2, name, ha="right", va="center", rotation=90, rotation_mode="anchor", fontsize=S6, color=INK)
vx = json.load(open(f"{CR}/{EXAMPLES[1][0]}/meta.json"))["em_voxel_size_nm_zyx"][2]   # nm per pixel (x)
bar = 500 / vx / 500 * tw                                                                # 0.5 µm on a 500-px-wide tile
yk = YB + 0.08
bg.plot([px, px + bar], [yk] * 2, color=INK, lw=1.2, solid_capstyle="butt")
bg.text(px + bar + 0.05, yk, "0.5 µm", ha="left", va="center", fontsize=S5, color=INK)
for j, (k, t_) in enumerate([("mito", "mitochondria"), ("er", "ER"), ("nucleus", "nucleus")]):
    x = px + 0.75 + j * 0.7
    bg.add_patch(plt.Rectangle((x, yk - 0.03), 0.07, 0.06, fc=COL[k], ec="none"))
    bg.text(x + 0.1, yk, t_, va="center", fontsize=S5, color=INK)
xe = px + 4 * (tw + gap)
for j, (cl, t_) in enumerate([(E_OK, "correct"), (E_MISS, "missed"), (E_EXTRA, "extra")]):
    x = xe + 0.3 + j * 0.55
    bg.add_patch(plt.Rectangle((x, yk - 0.03), 0.07, 0.06, fc=cl, ec="none"))
    bg.text(x + 0.1, yk, t_, va="center", fontsize=S5, color=INK)

# ---------------------------------------------------------------- c: 3D rendering, hela-2 crop113
letter(0.0, YB - 0.02, "c")
crop3 = "jrc_hela-2_crop113"; d3 = STACK[crop3]
vz = json.load(open(f"{CR}/{crop3}/meta.json"))["em_voxel_size_nm_zyx"]
DS = 2                                            # xy downsampling for meshing
SP = (4 * vz[0], DS * vz[1], DS * vz[2])          # every 4th slice
LIGHT = np.array([0.4, -0.5, 0.75]); LIGHT /= np.linalg.norm(LIGHT)

def mesh(ax, m, color, alpha, step=1):
    m = m[:, ::DS, ::DS].astype(np.float32)
    if m.sum() < 10:
        return
    m = np.pad(nd.gaussian_filter(m, (0.6, 1.0, 1.0)), 1)
    v, f, n, _ = measure.marching_cubes(m, 0.5, spacing=SP, step_size=step)
    v = v - np.array(SP)                          # undo padding offset
    tri = v[f][:, :, ::-1]                        # (x, y, z) order
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    sh = 0.45 + 0.55 * np.abs(nrm @ LIGHT)
    fc = np.clip(sh[:, None] * color[None], 0, 1)
    pc = Poly3DCollection(tri, facecolors=np.c_[fc, np.full(len(fc), alpha)], edgecolor="none", linewidth=0)
    pc.set_rasterized(True)
    ax.add_collection3d(pc)

nb3 = [nb_masks(s) for s in d3["vote"]]
nb3 = {k: np.stack([x[k] for x in nb3]) for k in CLS3}
ZX = (d3["gt"]["mito"].shape[2] * vz[2], d3["gt"]["mito"].shape[1] * vz[1], 250 * vz[0])   # nm extent (x, y, z)
C3 = []
c3w, c3h, c3x, c3y = 1.55, 1.85, 0.06, 0.3 + YE
for j, (title, ms) in enumerate([("Expert", d3["gt"]), ("BananaSeg", nb3)]):
    ax = fig.add_axes([(c3x + j * (c3w + 0.04)) / FW, c3y / FH, c3w / FW, c3h / FH], projection="3d")
    C3.append(ax)
    mesh(ax, ms["nucleus"], COL["nucleus"], 0.5, step=2)
    mesh(ax, ms["er"], COL["er"], 0.22)
    mesh(ax, ms["mito"], COL["mito"], 1.0)
    ax.set_xlim(0, ZX[0]); ax.set_ylim(0, ZX[1]); ax.set_zlim(0, ZX[2])
    ax.set_box_aspect(ZX, zoom=1.25); ax.view_init(elev=32, azim=-58)
    ax.set_axis_off(); ax.set_proj_type("ortho")
    ax.set_title(title, fontsize=S6, color=INK, pad=-2, weight="bold" if title == "BananaSeg" else "normal")
bg.text(c3x + c3w + 0.02, c3y + 0.02, "HeLa-2 crop, 2.0 × 2.0 × 1.3 µm (every 4th slice)", ha="center", va="top",
        fontsize=S5, color=INK)

# ---------------------------------------------------------------- d: Dice, pooled + per-slice
letter(3.3, YB - 0.02, "d")
t = pd.read_csv(f"{HERE}/source_fig1c.csv")
METHODS = ["BananaSeg", "SAM 3", "DeepContact", "COSEM", "QuantEM", "µSAM2", "MitoNet"]
NTOP = 3          # above the dashed line: no known training on these HeLa cells; below: training data include them
GAP = 1.9         # extra row space for the group divider and its header
LABEL = {"QuantEM": "QuantEM†"}
def ypos(j): return len(METHODS) - 1 - j + (GAP if j < NTOP else 0)
NA = {("µSAM2", "er"), ("SAM 3", "er"), ("SAM 3", "nucleus"), ("DeepContact", "nucleus"), ("MitoNet", "er"), ("MitoNet", "nucleus")}   # class not produced
MC = {"BananaSeg": ACC, "COSEM": INK, "QuantEM": "#5a5a5a", "µSAM2": GREY, "SAM 3": GREY, "DeepContact": GREY, "MitoNet": GREY}
CROPM = {"hela-2": "o", "hela-3": "s"}
CLSN = [("mito", "Mitochondria"), ("er", "ER"), ("nucleus", "Nucleus")]
DICE = []
dx0, dw, dg, dy, dh = 4.08, 0.97, 0.06, 0.62 + YE, 1.62
for i, (k, title) in enumerate(CLSN):
    ax = fig.add_axes([(dx0 + i * (dw + dg)) / FW, dy / FH, dw / FW, dh / FH]); DICE.append(ax)
    for j, m in enumerate(METHODS):
        y = ypos(j)
        if (m, k) in NA:
            ax.text(0.03, y, "n.a.", va="center", fontsize=S5, color=INK); continue
        sm = "BananaSeg + 3D vote" if m == "BananaSeg" else m
        for c, mk in CROPM.items():
            yy = y + (0.17 if c == "hela-2" else -0.17)
            v = SL[(SL.method == sm) & (SL.cls == k) & (SL.crop == c)].dice.dropna()
            q5, q25, q75, q95 = np.percentile(v, (5, 25, 75, 95))
            ax.plot([q5, q95], [yy, yy], color=MC[m], lw=0.4, alpha=0.5, solid_capstyle="butt", zorder=1)
            ax.plot([q25, q75], [yy, yy], color=MC[m], lw=2.2, alpha=0.3, solid_capstyle="butt", zorder=1)
            pooled = t[(t.method == ("BananaSeg 3D vote" if m == "BananaSeg" else m)) & (t.cls == k) & (t.crop == c)].dice.iloc[0]
            if m == "BananaSeg":
                p0 = t[(t.method == "BananaSeg") & (t.cls == k) & (t.crop == c)].dice.iloc[0]
                if pooled - p0 > 0.005:
                    ax.scatter(p0, yy, marker=mk, s=9, facecolor="white", edgecolor=ACC, linewidth=0.5, zorder=2)
            ax.scatter(pooled, yy, marker=mk, s=10, color=MC[m], edgecolor="white", linewidth=0.3, zorder=3)
    ax.set_xlim(0, 1.02); ax.set_ylim(-0.6, len(METHODS) - 0.4 + GAP)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "0.5", "1"], fontsize=S6)
    ydiv = ypos(NTOP) + 0.5 + GAP * 0.72         # dashed divider between the two groups
    ax.axhline(ydiv, color=GREY, lw=0.5, ls=(0, (3, 2)), zorder=0, clip_on=False)
    ax.set_yticks([ypos(j) for j in range(len(METHODS))])
    ax.set_yticklabels([LABEL.get(m, m) for m in METHODS] if i == 0 else [], fontsize=S6)
    ax.tick_params(axis="y", length=0)
    ax.set_title(title, fontsize=S6, color=INK, pad=3)
    ax.grid(axis="x", color="#dddddd", lw=0.4); ax.set_axisbelow(True)
    if i == 1: ax.set_xlabel("Dice vs expert annotation", fontsize=S6, labelpad=2)
    if i == 0:
        for lbl in ax.get_yticklabels():
            if lbl.get_text().startswith("BananaSeg"): lbl.set_color(ACC)
        ax.text(-0.04, ydiv - 0.06, "Trained on datasets\nincluding those from\nthese HeLa cells", transform=ax.get_yaxis_transform(),
                ha="right", va="top", fontsize=S5, color=GREY, style="italic", linespacing=1.2)
# keys
ky1, ky2 = 0.2 + YE, 0.07 + YE
kx = dx0 - 0.35
for n, (c, mk) in enumerate(CROPM.items()):
    bg.scatter(kx + n * 0.5, ky1, marker=mk, s=10, color=INK, edgecolor="white", linewidth=0.3)
    bg.text(kx + n * 0.5 + 0.06, ky1, "HeLa-" + c[-1], va="center", fontsize=S5, color=INK)
bg.text(kx - 0.06, ky1, "pooled:", ha="right", va="center", fontsize=S5, color=INK)
bg.plot([kx + 1.35, kx + 1.6], [ky1] * 2, color=GREY, lw=0.4)
bg.plot([kx + 1.42, kx + 1.53], [ky1] * 2, color=GREY, lw=2.2, alpha=0.5, solid_capstyle="butt")
bg.text(kx + 1.65, ky1, "per slice: 25–75% (bar), 5–95% (line)", va="center", fontsize=S5, color=INK)
bg.scatter(kx, ky2, marker="o", s=9, facecolor="white", edgecolor=ACC, linewidth=0.5)
bg.scatter(kx + 0.12, ky2, marker="o", s=10, color=ACC, edgecolor="white", linewidth=0.3)
bg.text(kx + 0.18, ky2, "BananaSeg without / with 3D vote", va="center", fontsize=S5, color=INK)
bg.text(kx + 1.65, ky2, "† nucleus model not trained on these cells", va="center", fontsize=S5, color=INK)

# ---------------------------------------------------------------- e: four annotated public volumes, no training
from napari_bananaseg._imageio import to_rgb_uint8
from PIL import Image
GTD = os.path.expanduser("~/dataset/160_public/gt")
ERUN = "runs/r2_max3"     # at most 3 helper classes (run_gt_fields.sh runs/r2_max3 3 ...; 14 Dec 2026); runs/r1 had up to 4
PUBN = [("jrc_mus-liver_crop145", "Mouse liver"), ("jrc_fly-mb-1a_crop120", "Drosophila brain"),
        ("jrc_mus-heart-1_crop452", "Mouse heart"), ("jrc_zf-cardiac-1_crop378", "Zebrafish heart")]
GTK = {"mito": "mito", "er": "er", "nuc": "nucleus"}
Y_, O_, B_, C_ = "#e6c229", "#f28e2b", "#8c510a", "#4fc3d9"   # helper colours: distinct within each tile, none near the targets
HCOL = {"plasma membrane": Y_, "membrane + microvilli": Y_, "lysosome": B_, "vesicle": C_, "endosome": O_,
        "peroxisome": O_, "glycogen granule": C_, "T-tubule": O_, "glial process": O_, "electron-lucent vacuole": C_,
        "presynaptic T-bar": B_, "glycogen granules": C_, "electron-dense glial process": O_,
        "electron-lucent vesicle": C_, "Golgi apparatus": O_, "endosome or lysosome": B_}
def hname(t): return {"plasma membrane and microvilli": "membrane + microvilli", "electron-dense glial process (including its membrane)": "glial process"}.get(t, t).replace(" (including its membrane)", "")
def hrgb(h): return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
fields = json.load(open(f"{GTD}/fields_gt.json"))
letter(0.0, YE - 0.02, "e")
ETILES, rows = [], []
gin, gout = 0.03, 0.12
etw = (FW - px - 0.02 - 4 * gin - 3 * gout) / 8; ey = 0.6
for c, (n, cap) in enumerate(PUBN):
    f = fields[n]; rep = json.load(open(f"{GTD}/{ERUN}/{n}/report.json"))
    lab = np.asarray(tifffile.imread(f"{GTD}/{ERUN}/{n}/labels.tif")); hel = np.asarray(tifffile.imread(f"{GTD}/{ERUN}/{n}/helpers.tif"))
    em = to_rgb_uint8(np.asarray(Image.open(f"{GTD}/{n}.png").convert("L")), stretch=(1, 99.8))[..., 0]
    gts = {k: cv2_imread(f"{GTD}/{n}_gt_{k}.png") for k in f["classes"]}
    known = next(iter(gts.values())) != 255
    ys, xs = np.where(known); cy0, cy1, cx0, cx1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    side = int(min(max(1.6 * max(cy1 - cy0, cx1 - cx0), 400), em.shape[0]))
    wy0 = int(np.clip((cy0 + cy1) / 2 - side / 2, 0, em.shape[0] - side)); wx0 = int(np.clip((cx0 + cx1) / 2 - side / 2, 0, em.shape[1] - side))
    W_ = np.s_[wy0:wy0 + side, wx0:wx0 + side]
    gm = {GTK[k]: (g == 1) for k, g in gts.items()}
    for k in CLS3: gm.setdefault(k, np.zeros(em.shape, bool))
    t_gt = over(em, gm); t_gt[~known] = 0.55 * t_gt[~known]          # outside the annotated crop: dimmed
    pm = {k: lab == i + 1 for i, k in enumerate(CLS3)}
    t_nb = over(em, pm)
    hl = {int(k): hname(v) for k, v in rep["helper_labels"].items()}
    for i, nm in hl.items():
        m = hel == i; t_nb[m] = 0.1 * t_nb[m] + 0.9 * hrgb(HCOL.get(nm, "#999999"))
    x0 = px + c * (2 * etw + gin + gout)
    for j, t_ in enumerate((t_gt, t_nb)):
        ax = fig.add_axes([(x0 + j * (etw + gin)) / FW, ey / FH, etw / FW, etw / FH]); ETILES.append(ax)
        ax.imshow(t_[W_], interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        if (cy1 - cy0) < side or (cx1 - cx0) < side:
            ax.add_patch(plt.Rectangle((cx0 - wx0 - 0.5, cy0 - wy0 - 0.5), cx1 - cx0, cy1 - cy0, fill=False, ec="white", lw=0.5, ls=(0, (2, 1.5))))
        bg.text(x0 + j * (etw + gin) + etw / 2, ey + etw + 0.03, ("Annotation", "BananaSeg")[j], ha="center", va="bottom", fontsize=S5,
                color=INK, weight="bold" if j else "normal")
        if j == 0:                                                     # 1 µm scale bar inside the tile (data coords)
            Lp = 1000 / f["em_voxel_nm"][2]
            ax.plot([0.06 * side, 0.06 * side + Lp], [0.93 * side] * 2, color="white", lw=1.2, solid_capstyle="butt")
            ax.set_xlim(-0.5, side - 0.5); ax.set_ylim(side - 0.5, -0.5)
    ann = ", ".join({"mito": "mitochondria", "er": "ER", "nuc": "nucleus"}[k] for k in ("mito", "er", "nuc") if k in f["classes"])
    bg.text(x0 + etw + gin / 2, ey + etw + 0.30, cap, ha="center", va="bottom", fontsize=S6, color=INK, style="italic" if cap.startswith("Drosophila") else "normal")
    bg.text(x0 + etw + gin / 2, ey + etw + 0.17, f"annotated: {ann}", ha="center", va="bottom", fontsize=S5, color=GREY)
    for r_, (k_, t_) in enumerate([("mito", "mitochondria"), ("er", "ER"), ("nucleus", "nucleus")]):   # targets, under each Annotation tile
        hy = ey - 0.08 - r_ * 0.085
        bg.add_patch(plt.Rectangle((x0, hy - 0.025), 0.05, 0.05, fc=COL[k_], ec="none"))
        bg.text(x0 + 0.07, hy, t_, va="center", fontsize=S5, color=INK)
    shown = [(i, nm) for i, nm in sorted(hl.items()) if (hel[W_] == i).mean() >= 0.001]   # helpers visible in the shown window
    print(n, {nm: round(float((hel[W_] == i).mean() * 100), 2) for i, nm in hl.items()})
    for r_, (i, nm) in enumerate(shown):                               # under its BananaSeg tile
        hx = x0 + etw + gin; hy = ey - 0.08 - r_ * 0.085
        bg.add_patch(plt.Rectangle((hx, hy - 0.025), 0.05, 0.05, fc=HCOL.get(nm, "#999999"), ec="none"))
        bg.text(hx + 0.07, hy, nm if len(nm) <= 27 else nm[:26] + "…", va="center", fontsize=S5, color=INK)
    d = {}
    for k, g in gts.items():
        K = g != 255; G = (g == 1) & K; P = (lab == {"mito": 1, "er": 2, "nuc": 3}[k]) & K
        d[f"dice_{GTK[k]}"] = round(float(2 * (G & P).sum() / max(G.sum() + P.sum(), 1)), 3)
    rows.append(dict(field=n, caption=cap, dataset=f["dataset"], crop=f["crop"], em_array=f["em_array"], em_voxel_nm=f["em_voxel_nm"][2],
                     gt_voxel_nm=f["gt_voxel_nm"][2], z=f["z"], y0=f["y0"], x0=f["x0"], window_rows=f"{wy0}:{wy0 + side}", window_cols=f"{wx0}:{wx0 + side}",
                     annotated=";".join(f["classes"]), helpers=";".join(hl[i] for i in sorted(hl)), **d,
                     note="Dice inside the annotated crop of this one field; illustrative, not a benchmark", source="OpenOrganelle, CC BY 4.0"))
pd.DataFrame(rows).to_csv(f"{HERE}/source_fig1e_gt.csv", index=False)
bg.text(px, 0.07, "Scale bars, 1 µm. Dashed box, annotated crop (outside: dimmed). Swatches: targets (left) and look-alike helper classes visible in each view (right).",
        ha="left", va="center", fontsize=S5, color=INK)
bg.text(FW - 0.02, 0.07, "OpenOrganelle (CC BY 4.0); one automatic run each", ha="right", va="center", fontsize=S5, color=INK)

# ---------------------------------------------------------------- render-time alignment gate + export
bids = [f"b{r}{c}" for r in range(2) for c in range(6)]
eids = [f"e{c}" for c in range(8)]
fig.savefig(f"{HERE}/fig1.svg", dpi=600); fig.savefig(f"{HERE}/fig1.pdf", dpi=600); fig.savefig(f"{HERE}/fig1.png", dpi=600)
s = open(f"{HERE}/fig1.svg").read(); open(f"{HERE}/fig1.svg", "w").write(re.sub(r"<!DOCTYPE[^>]*>\s*", "", s, count=1))
print("ok")
