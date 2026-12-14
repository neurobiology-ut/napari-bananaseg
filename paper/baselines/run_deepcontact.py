"""Segment raw EM with DeepContact's published SEM models (no retraining).

Run with the DeepContact env (Python 3.7, TF 1.15, torch CPU):
    ~/projects/deepcontact_eval/venv/bin/python run_deepcontact.py RAW_DIR OUT_DIR [NM_PER_PX] [sem|cell|cell+sem] [stretch]
Writes OUT_DIR/<stem>/labels.tif (1 = mito, 2 = ER, mito wins overlaps) at the input size, so
it can be scored like a BananaSeg run.

Follows main_predict_mito_er_10px.py: images resampled to the models' 10 nm/px, Mask R-CNN (resnet101,
MitochondrionInferenceConfig) for mitochondria, FPN-resnext101_32x8d for ER (ImageNet normalisation,
sigmoid > 0.3), mitochondria overlapping ER by > 50 % dropped. Differences: the whole image is used
(no random 1024 crops, no plasma-membrane mask, which needs their manual annotation).
"""
import glob, os, sys

DC = os.path.expanduser("~/projects/deepcontact_eval")
sys.path.insert(0, DC + "/src")

import cv2
import numpy as np
import tifffile
import torch
import segmentation_models_pytorch as smp

from config.mrcnn_config import MitochondrionInferenceConfig
from mrcnn import model as modellib

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def main(raw_dir, out_dir, nm=7.8, model="sem", stretch=False):
    # model "A" or "A+B": mitochondria from A, ER from B. sem models work at 10 nm/px, cell models at 5 nm/px.
    mm, em = (model.split("+") + [model])[:2]
    res = {"sem": 10.0, "cell": 5.0, "tem": 10.0}
    s_m, s_e = nm / res[mm], nm / res[em]
    cfg = MitochondrionInferenceConfig()
    mito = modellib.MaskRCNN(mode="inference", config=cfg, model_dir=out_dir)
    mito.load_weights(f"{DC}/checkpoint/{mm}_mito.h5", by_name=True)
    er = smp.FPN(encoder_name="resnext101_32x8d", encoder_weights=None, classes=1)
    er.load_state_dict(torch.load(f"{DC}/checkpoint/{em}_er.pth", map_location="cpu")["model_state_dict"])
    er.eval()
    torch.set_num_threads(16)
    files = sorted(glob.glob(os.path.join(raw_dir, "*.png")))
    for i, f in enumerate(files):
        stem = os.path.splitext(os.path.basename(f))[0]
        dst = os.path.join(out_dir, stem, "labels.tif")
        if os.path.exists(dst):
            continue
        g = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
        H, W = g.shape
        if stretch:  # 1-99.8 % contrast stretch (their training images use the full range)
            lo, hi = np.percentile(g, (1, 99.8))
            g = (np.clip((g.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255 + 0.5).astype(np.uint8)
        rs = lambda sc: np.repeat(cv2.resize(g, (round(W * sc), round(H * sc)), interpolation=cv2.INTER_AREA)[..., None], 3, -1)
        rgb = rs(s_m)
        r = mito.detect([rgb], verbose=0)[0]
        masks = r["masks"]
        rgb_e = rs(s_e)
        h, w = rgb_e.shape[:2]
        ph, pw = -h % 32, -w % 32
        x = np.pad(rgb_e, ((0, ph), (0, pw), (0, 0)), mode="reflect").astype(np.float32)
        x = torch.from_numpy(((x - MEAN) / STD).transpose(2, 0, 1)[None].copy())
        with torch.no_grad():
            erp = (torch.sigmoid(er(x))[0, 0].numpy()[:h, :w] > 0.3).astype(np.uint8)
        erp = cv2.resize(erp, (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
        mp = np.zeros((H, W), bool)
        for k in range(masks.shape[2]):
            m = cv2.resize(masks[:, :, k].astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int32)
            if m.sum() and (erp * m).sum() / m.sum() < 0.5:
                mp |= m.astype(bool)
        lab = np.zeros((H, W), np.uint8)
        lab[erp > 0] = 2
        lab[mp] = 1
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tifffile.imwrite(dst, lab)
        print(f"{i + 1}/{len(files)} {stem}: mito {masks.shape[2]} det, mito px {(lab == 1).mean():.3f}, er px {(lab == 2).mean():.3f}", flush=True)


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], float(a[3]) if len(a) > 3 else 7.8, a[4] if len(a) > 4 else "sem", len(a) > 5 and a[5] == "stretch")
