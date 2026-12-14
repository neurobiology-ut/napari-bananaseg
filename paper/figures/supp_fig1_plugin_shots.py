"""Supplementary Fig. 1 screenshots: the napari-bananaseg dock widget in napari, on contact-site image
Exp370_0058 with the saved run-1 result (no API call; labels, helpers and the Neon-written prompt from
~/dataset/159_nagao_llps/runs/final_r1/Exp370_0058; not a tuning image, no annotated mitochondrion missed).
The API-key box and the point / box marker rows (not used in this study) are hidden (no key in the screenshot).
Run headless:  xvfb-run -a -s "-screen 0 1920x1200x24" .venv/bin/python paper/figures/supp_fig1_plugin_shots.py
Writes paper/figures/shots/supp_fig1_{a,b}.png
"""
import json, os
import numpy as np, tifffile, cv2, imageio, napari
from napari.utils.colormaps import DirectLabelColormap
from qtpy.QtWidgets import QApplication, QGroupBox

os.environ.pop("GEMINI_API_KEY", None)
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = f"{HERE}/shots"; os.makedirs(OUT, exist_ok=True)
L = os.path.expanduser("~/dataset/159_nagao_llps"); ST = "Exp370_0058"; R = f"{L}/runs/final_r1/{ST}"
e, b = ST.rsplit("_", 1)
raw = cv2.imread(f"{L}/Figure 6C/02 rename_blind/{e}_rename_blind/{b}.png", 0)
lab = tifffile.imread(f"{R}/labels.tif").astype(np.uint8); hel = tifffile.imread(f"{R}/helpers.tif").astype(np.uint8)
rep = json.load(open(f"{R}/report.json")); prompt = open(f"{R}/prompt.txt").read().strip()
ctx = open(os.path.join(HERE, "..", "nagao_fig6c", "ctx_final.txt")).read().strip()
T = (0, 0, 0, 0)
v = napari.Viewer(show=True); v.window._qt_window.resize(1800, 1100)
v.add_image(raw, name=ST)
hl = v.add_labels(hel, name=f"{ST} helpers", opacity=0.6, colormap=DirectLabelColormap(
    color_dict={None: T, 0: T, 1: "#f28e2b", 2: "#e6c229", 3: "#8c510a"}))
ll = v.add_labels(lab, name=f"{ST} BananaSeg", opacity=0.55, colormap=DirectLabelColormap(
    color_dict={None: T, 0: T, 1: "#1db954", 2: "#d0309a"}))
dw, w = v.window.add_plugin_dock_widget("napari-bananaseg", "BananaSeg")
for g in w.findChildren(QGroupBox):
    if g.title() == "Gemini API key": g.setVisible(False)
from qtpy.QtWidgets import QFormLayout
for fl in w.findChildren(QFormLayout):                          # point / box markers: not used in this study
    for f_ in (w.points_combo, w.shapes_combo):
        if fl.labelForField(f_) is not None: fl.labelForField(f_).setVisible(False); f_.setVisible(False)
w.target_edit.setText("mitochondria, endoplasmic reticulum"); w.context_edit.setText(ctx); w.context_edit.setCursorPosition(0)
w.mode_combo.setCurrentIndex(w.mode_combo.findText("auto"))

def pump(n=30):
    for _ in range(n): QApplication.processEvents()

pump(); cw = v.window._qt_viewer.canvas.native; side = min(cw.width(), cw.height())
v.camera.center = (548, 575); v.camera.zoom = max(cw.width(), cw.height()) / 830; pump()   # example view: y ~133-963, x ~170-980 (top-right mitochondrion cut by the frame left out)
print("canvas", cw.width(), cw.height(), "zoom", v.camera.zoom)
hl.visible = False; pump()
imageio.imwrite(f"{OUT}/supp_fig1_a.png", v.screenshot(canvas_only=False, flash=False))
# b: helper classes shown, custom-prompt box opened with the prompt the chat model wrote for this image
hl.visible = True; w.custom_group.setChecked(True); w.custom_edit.setPlainText(prompt); w.custom_edit.setMinimumHeight(330)
w.rewrite_status.setText("helpers (by gemini-4-neon): " + ", ".join(h.split(" (")[0] for h in rep["helpers"])
                         + "; " + rep["helper_note"].split("; ")[-1].replace(" (including its membrane)", ""))
pump()
w.scroll.ensureWidgetVisible(w.custom_group); pump()
imageio.imwrite(f"{OUT}/supp_fig1_b.png", v.screenshot(canvas_only=False, flash=False))
v.close()
print("ok", rep["helpers"])
