"""Segment 2D EM images with the pretrained micro-sam2 (µSAM2, micro_sam v2.0.2) EM models, no fine-tuning.

usage (µSAM2 env):
    ~/projects/musam2_eval/.venv/bin/python run_musam2.py RAW_DIR OUT_DIR [SCALE]
Runs automatic instance segmentation (AIS, the models' default 2D parameters) with hvit_s_em_mito and
hvit_s_em_nuclei and writes OUT_DIR/<stem>/labels.tif: 1 = mitochondrion, 3 = nucleus (mito wins overlaps),
plus OUT_DIR/<stem>/instances_mito.tif. µSAM2 has no ER model, so label 2 is never used.
SCALE (default 1.0) resizes the image before inference; the labels are resized back to the input size.
"""
import glob, os, sys

import numpy as np
import tifffile
from PIL import Image
from skimage.transform import resize

from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation, get_predictor_and_segmenter


def main(raw_dir, out_dir, scale=1.0):
    files = sorted(glob.glob(os.path.join(raw_dir, "*.png")) + glob.glob(os.path.join(raw_dir, "*.tif")))
    models = {}
    for name in ("hvit_s_em_mito", "hvit_s_em_nuclei"):
        models[name] = get_predictor_and_segmenter(model_type=name)
    for i, f in enumerate(files):
        stem = os.path.splitext(os.path.basename(f))[0]
        img = np.asarray(Image.open(f).convert("L"))
        H, W = img.shape
        x = img if scale == 1.0 else (resize(img, (round(H * scale), round(W * scale)), preserve_range=True,
                                             anti_aliasing=True).astype(np.uint8))
        seg = {}
        for name, (pred, segm) in models.items():
            s = automatic_instance_segmentation(pred, segm, input_path=x, ndim=2, verbose=False)
            if scale != 1.0:
                s = resize(s, (H, W), order=0, preserve_range=True, anti_aliasing=False).astype(s.dtype)
            seg[name] = s
        lab = np.zeros((H, W), np.uint8)
        lab[seg["hvit_s_em_nuclei"] > 0] = 3
        lab[seg["hvit_s_em_mito"] > 0] = 1
        d = os.path.join(out_dir, stem)
        os.makedirs(d, exist_ok=True)
        tifffile.imwrite(f"{d}/labels.tif", lab)
        tifffile.imwrite(f"{d}/instances_mito.tif", seg["hvit_s_em_mito"].astype(np.uint32), compression="zlib")
        print(f"{i + 1}/{len(files)} {stem}: mito {len(np.unique(seg['hvit_s_em_mito'])) - 1} obj "
              f"({(lab == 1).mean():.3f}), nucleus {(lab == 3).mean():.3f}", flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], float(a[3]) if len(a) > 3 else 1.0)
