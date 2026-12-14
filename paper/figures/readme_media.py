"""README screenshot from the public OpenOrganelle jrc_hela-2 volume (CC BY 4.0; no API call).

Every fourth slice of the wide field around crop 113, as used in the paper.
Writes docs/napari_hela.png: napari before Segment is pressed, with the BananaSeg panel filled in with the paper's
HeLa settings (the image is already every fourth slice, so the panel sends every slice of it).
Run headless:  xvfb-run -a -s "-screen 0 1920x1200x24" .venv/bin/python paper/figures/readme_media.py OUTDIR
"""
import json, os, sys
import numpy as np, imageio
from PIL import Image

W = os.path.expanduser("~/dataset/157_hela/nb_heinrich/wide")
OUT = sys.argv[1] if len(sys.argv) > 1 else "docs"
os.makedirs(OUT, exist_ok=True)
CTX = ("FIB-SEM slice of a HeLa cell, 4 nm/pixel, membranes appear dark. The nuclear envelope counts as endoplasmic "
       "reticulum, not nucleus. Mitochondria include their outer membrane. Endoplasmic reticulum must be painted as solid "
       "filled shapes covering both membranes and the lumen between them, never as thin outlines.")
TARGETS = "mitochondria, endoplasmic reticulum, nucleus, lysosome"

zs = [z for z in range(0, 252, 4)
      if os.path.exists(f"{W}/A8csER/hela-2_c113_z{z:03d}_wide/labels.tif")
      and os.path.exists(f"{W}/slices_full4/hela-2_c113_z{z:03d}_wide.png")]
img = np.stack([np.array(Image.open(f"{W}/slices_full4/hela-2_c113_z{z:03d}_wide.png").convert("L")) for z in zs])
print(len(zs), "slices", img.shape)


def stretch(a):
    lo, hi = np.percentile(a[a > 0], (1, 99.8))
    return np.clip((a.astype(float) - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


# napari screenshot with the paper's HeLa settings in the panel
import napari
from qtpy.QtWidgets import QApplication, QGroupBox, QFormLayout

os.environ.pop("GEMINI_API_KEY", None)
v = napari.Viewer(show=True); v.window._qt_window.resize(1800, 1100)
v.add_image(np.stack([stretch(a) for a in img]), name="jrc_hela-2, every 4th slice")
dw, w = v.window.add_plugin_dock_widget("napari-bananaseg", "BananaSeg")
for g in w.findChildren(QGroupBox):
    if g.title() == "Gemini API key": g.setVisible(False)
for fl in w.findChildren(QFormLayout):
    for f_ in (w.points_combo, w.shapes_combo):
        if fl.labelForField(f_) is not None: fl.labelForField(f_).setVisible(False); f_.setVisible(False)
w.target_edit.setText(TARGETS); w.context_edit.setText(CTX); w.context_edit.setCursorPosition(0)
w.mode_combo.setCurrentIndex(w.mode_combo.findText("auto"))
w.scope_combo.setCurrentText("All slices"); w.stride_spin.setValue(1); w.link_check.setChecked(False); w.vote_edit.setText("mitochondria, lysosome")
w.stretch_check.setChecked(True); w.size_combo.setCurrentText("2K"); w.thinking_combo.setCurrentText("high")


def pump(n=30):
    for _ in range(n): QApplication.processEvents()


v.dims.set_point(0, zs.index(100) if 100 in zs else len(zs) // 2)
pump(); cw = v.window._qt_viewer.canvas.native
v.reset_view(); pump()
imageio.imwrite(f"{OUT}/napari_hela.png", v.screenshot(canvas_only=False, flash=False))
v.close()
print("ok")
