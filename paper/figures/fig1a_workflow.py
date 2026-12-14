"""Fig. 1a: BananaSeg workflow (image plate + schematic), from a real Fig. 6C run (final setting, run 3).

Layout: 183 mm canvas, Arial 5-7 pt, one dark ink for all text,
white canvas, one accent (the BananaSeg container and step numbers), live text, no gradients.
Writes fig1a_workflow.{svg,pdf} and fig1a_workflow_preview.png next to this script.
"""
import os
import numpy as np, cv2, tifffile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Wedge, RegularPolygon

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 6})
HERE = os.path.dirname(os.path.abspath(__file__))
L = os.path.expanduser("~/dataset/159_nagao_llps"); ST = "Exp353-2_0009"; R = f"{L}/runs/final_r3/{ST}"
ex, b = ST.rsplit("_", 1)
raw = cv2.imread(f"{L}/Figure 6C/02 rename_blind/{ex}_rename_blind/{b}.png", 0)
H, W = raw.shape
out = cv2.cvtColor(cv2.imread(f"{R}/requests/0001_output.png"), cv2.COLOR_BGR2RGB)
out = cv2.resize(out, (W, H), interpolation=cv2.INTER_NEAREST) if out.shape[:2] != (H, W) else out
lab = tifffile.imread(f"{R}/labels.tif")

INK, ACC, ACC_PALE, LINE = "#1f1f1f", "#6a4c9c", "#efe9f6", "#8a8a8a"
MITO, ER = np.array([0.16, 0.66, 0.38]), np.array([0.85, 0.25, 0.55])
S_TITLE, S_TEXT, S_SMALL = 7, 6, 5  # the three type sizes (pt)

def overlay():
    o = np.dstack([raw] * 3).astype(np.float32) / 255
    g, e = lab == 1, lab == 2
    o[g] = 0.45 * o[g] + 0.55 * MITO
    o[e] = 0.25 * o[e] + 0.75 * ER
    return o

AH = 2.02  # height of panel a (inches)


def draw_workflow(fig, bg, FW, FH, OY=0.0):
    """Draw panel a on fig; bg is a full-figure axes in inch coordinates; OY = bottom of the panel."""

    IW = 1.15; IH = IW * H / W; YI = OY + 0.44  # image plate size and bottom (inches)
    X0, X1, BW = 0.04, 1.36, 1.66
    X2 = X1 + BW + 0.18; X3 = X2 + IW + 0.18; X4 = X3 + IW + 0.18
    TOP = YI + IH

    def image(x, im, cmap=None):
        a = fig.add_axes([x / FW, YI / FH, IW / FW, IH / FH]); a.set_label("img"); a.imshow(im, cmap=cmap, interpolation="lanczos")
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_color(INK); sp.set_linewidth(0.4)

    def heading(x, w, n, title, model=None):
        y = TOP + 0.26
        if n is None:
            bg.text(x + w / 2, y, title, ha="center", va="center", color=INK, fontsize=S_TITLE, weight="bold")
            return
        bg.add_patch(Circle((x + 0.07, y), 0.065, fc=ACC, ec="none"))
        bg.text(x + 0.07, y, str(n), ha="center", va="center", color="white", fontsize=S_SMALL, weight="bold")
        bg.text(x + 0.17, y, title, ha="left", va="center", color=INK, fontsize=S_TITLE, weight="bold")
        if model:
            bg.text(x + 0.17, y - 0.13, model, ha="left", va="center", color=INK, fontsize=S_SMALL)

    def caption(x, w, text):
        bg.text(x + w / 2, YI - 0.06, text, ha="center", va="top", color=INK, fontsize=S_TEXT, linespacing=1.2)

    def arrow(x0, x1, y):
        bg.add_artist(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=7, lw=0.8, color=INK,
                                      shrinkA=0, shrinkB=0))

    # BananaSeg container: outline only, accent colour; title in its headroom
    cx0, cx1 = X1 - 0.1, X4 + IW + 0.08
    bg.add_patch(FancyBboxPatch((cx0, OY + 0.03), cx1 - cx0, AH - 0.07, boxstyle="round,pad=0,rounding_size=0.06",
                                fc="none", ec=ACC, lw=0.8))
    t = bg.text(cx0 + 0.1, OY + AH - 0.16, "BananaSeg", ha="left", va="center", color=ACC, fontsize=S_TITLE, weight="bold")
    fig.canvas.draw(); bb = t.get_window_extent().transformed(bg.transData.inverted())
    bg.text(bb.x1 + 0.06, OY + AH - 0.16, "napari plugin and command-line tool", ha="left", va="center", color=INK,
            fontsize=S_SMALL)

    # input
    heading(X0, IW, None, "EM image")
    image(X0, raw, "gray")
    caption(X0, IW, "SEM, mouse\nembryonic fibroblast")
    arrow(X0 + IW + 0.03, X1 - 0.03, YI + IH / 2)

    # (1) Plan: user bubble -> chat-model bubble
    heading(X1, BW, 1, "Plan", "gemini-4-neon")
    def person(x, y, r=0.05):
        bg.add_patch(Circle((x, y + 0.03), r * 0.55, fc=INK, ec="none"))
        bg.add_patch(Wedge((x, y - 0.04), r, 0, 180, fc=INK, ec="none"))
    def sparkle(x, y, r=0.065):
        bg.add_patch(RegularPolygon((x, y), 4, radius=r, orientation=0, fc=ACC, ec="none"))
        bg.add_patch(RegularPolygon((x, y), 4, radius=r * 0.55, orientation=np.pi / 4, fc=ACC, ec="none"))
    def bubble(y, h, fc, ec):
        bg.add_patch(FancyBboxPatch((X1 + 0.15, y), BW - 0.15, h, boxstyle="round,pad=0,rounding_size=0.05",
                                    fc=fc, ec=ec, lw=0.5))
    tx = X1 + 0.21
    ub_h = 0.34; ub_y = TOP - ub_h
    bubble(ub_y, ub_h, "white", LINE); person(X1 + 0.06, ub_y + ub_h / 2)
    bg.text(tx, ub_y + ub_h - 0.05, "Targets: mitochondria, ER\nSample: SEM, mouse fibroblast; ER\nalso as small round profiles …",
            va="top", fontsize=S_SMALL, color=INK, linespacing=1.25)
    mb_y = OY + 0.3; mb_h = ub_y - 0.07 - mb_y
    bubble(mb_y, mb_h, ACC_PALE, "none"); sparkle(X1 + 0.06, mb_y + mb_h - 0.1)
    yy = mb_y + mb_h - 0.05
    bg.text(tx, yy, "Look-alike classes", va="top", fontsize=S_SMALL, color=INK, weight="bold")
    bg.text(tx, yy - 0.085, "endosome, lysosome, plasma membrane", va="top", fontsize=S_SMALL, color=INK)
    bg.text(tx, yy - 0.2, "Instruction", va="top", fontsize=S_SMALL, color=INK, weight="bold")
    bg.text(tx, yy - 0.285, "“Segment every mitochondrion in solid\ngreen; every ER profile in solid red;\n… the other pixels will be solid black.”",
            va="top", fontsize=S_SMALL, color=INK, style="italic", linespacing=1.25)
    arrow(X1 + BW + 0.03, X2 - 0.03, YI + IH / 2)

    # (2) Repaint
    heading(X2, IW, 2, "Repaint", "gemini-nano-banana-3")
    image(X2, out)
    caption(X2, IW, "image + instruction\n→ solid colours")
    arrow(X2 + IW + 0.03, X3 - 0.03, YI + IH / 2)

    # (3) Decode
    heading(X3, IW, 3, "Decode")
    image(X3, overlay())
    caption(X3, IW, "colours → labels;\nlook-alikes discarded")
    arrow(X3 + IW + 0.03, X4 - 0.03, YI + IH / 2)

    # (4) 3D object vote (volumes only): schematic, slice stacks before and after
    heading(X4, IW, 4, "3D vote", "volumes only")
    bg.add_patch(plt.Rectangle((X4, YI), IW, IH, fc="white", ec=INK, lw=0.4))
    HELP = "#4a78b5"
    def stack(x0, cols):
        for i, c in enumerate(cols):                      # bottom slice first; each slice offset up-right
            x, y = x0 + i * 0.03, YI + 0.08 + i * 0.13
            bg.add_patch(plt.Polygon([(x, y), (x + 0.26, y), (x + 0.31, y + 0.09), (x + 0.05, y + 0.09)],
                                     closed=True, fc="#f4f4f4", ec=INK, lw=0.4))
            bg.add_patch(matplotlib.patches.Ellipse((x + 0.155, y + 0.045), 0.13, 0.055, fc=c, ec="none"))
    G_ = tuple(MITO)
    stack(X4 + 0.07, [G_, G_, HELP, G_])
    stack(X4 + 0.67, [G_, G_, G_, G_])
    arrow(X4 + 0.47, X4 + 0.62, YI + 0.08 + 0.2)
    for j, (c, t) in enumerate([(G_, "mitochondrion"), (HELP, "look-alike class")]):
        yk = YI + IH - 0.09 - j * 0.1
        bg.add_patch(matplotlib.patches.Ellipse((X4 + 0.12, yk), 0.08, 0.04, fc=c, ec="none"))
        bg.text(X4 + 0.19, yk, t, va="center", fontsize=S_SMALL, color=INK)
    caption(X4, IW, "each 3D object takes\nits majority class")



if __name__ == "__main__":
    FW, FH = 7.205, AH  # 183 mm wide
    fig = plt.figure(figsize=(FW, FH))
    bg = fig.add_axes([0, 0, 1, 1]); bg.axis("off"); bg.set_xlim(0, FW); bg.set_ylim(0, FH)
    draw_workflow(fig, bg, FW, FH)
    fig.savefig(f"{HERE}/fig1a_workflow.svg"); fig.savefig(f"{HERE}/fig1a_workflow.pdf")
    fig.savefig(f"{HERE}/fig1a_workflow_preview.png", dpi=300)
    print("ok")

    # matplotlib writes a DOCTYPE with entity declarations; drop it so strict SVG parsers accept the file
    import re
    _p = f"{HERE}/fig1a_workflow.svg"
    _s = open(_p).read()
    open(_p, "w").write(re.sub(r"<!DOCTYPE[^>]*>\s*", "", _s, count=1))
