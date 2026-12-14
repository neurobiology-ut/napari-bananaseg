"""QuantEM / OmniEM pretrained organelle models (Acree et al., bioRxiv 2026; quantem-core 0.1.0,
weights ArrojoeDrigoLab/quantem, CC BY 4.0), default model per organelle: quantem/mito,
omniem/er, omniem/nucleus; default thresholds; no fine-tuning.

usage (QuantEM env):
    ~/projects/quantem_eval/.venv/bin/python run_quantem.py nagao   # 200 SEM images -> runs/quantem
    ~/projects/quantem_eval/.venv/bin/python run_quantem.py hela    # HeLa wide slices -> baselines/quantem
Writes <out>/<stem>/labels.tif: 1 mito, 2 ER, 3 nucleus (mito > nucleus > ER where they overlap).
Note: QuantEM's mito/ER training data include OpenOrganelle (COSEM) crops, so on HeLa it is a
trained reference like COSEM, not a zero-shot baseline. The contact-site images were never public.
"""
import glob, json, os, sys
import numpy as np, tifffile
from PIL import Image
from quantem_em.api import load_model

which = sys.argv[1]
if which == "nagao":
    L = os.path.expanduser("~/dataset/159_nagao_llps")
    files = sorted(glob.glob(f"{L}/input_blind/*.png")); out = f"{L}/runs/quantem"
    px = json.load(open(f"{L}/pixel_size_nm.json"))
    organelles = ["mito", "er"]
else:
    W = os.path.expanduser("~/dataset/157_hela/nb_heinrich")
    files = sorted(glob.glob(f"{W}/wide/slices/*_wide.png")); out = f"{W}/baselines/quantem"
    px = None
    organelles = ["mito", "er", "nucleus"]
IDS = {"mito": 1, "er": 2, "nucleus": 3}
models = {o: load_model({"mito": "quantem/mito", "er": "omniem/er", "nucleus": "omniem/nucleus"}[o]) for o in organelles}
for i, f in enumerate(files):
    stem = os.path.splitext(os.path.basename(f))[0]
    dst = f"{out}/{stem}/labels.tif"
    if os.path.exists(dst):
        continue
    img = np.asarray(Image.open(f).convert("L"))
    p = px[stem] if px else 4.0
    masks = {o: models[o].segment(img, pixel_size_nm=p).mask.astype(bool) for o in organelles}
    lab = np.zeros(img.shape, np.uint8)
    for o in ("er", "nucleus", "mito"):          # later wins
        if o in masks:
            lab[masks[o]] = IDS[o]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tifffile.imwrite(dst, lab)
    print(i + 1, len(files), stem, {o: round(float(m.mean()), 3) for o, m in masks.items()}, flush=True)
