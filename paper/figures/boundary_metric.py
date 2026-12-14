"""Boundary-confusion metrics (Supplementary Fig. 2).

How much of a reference structure's boundary band is painted as the target, compared with
the target's base rate elsewhere. A ratio >> 1 means the model traces that structure's
outline as target (e.g. mitochondrial outer membranes painted as ER).

    python boundary_metric.py --target er_labels.tif --target-label 1 \
        --reference mito_labels.tif --reference-label 1 [--band 8]

Masks can also be the raw model outputs (PNG): use --target-color / --reference-color
(green, red, blue, yellow, cyan, white) to read a colour class instead of a label.
"""

from __future__ import annotations

import argparse

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

COLORS = {"green": (0, 255, 0), "red": (255, 0, 0), "blue": (0, 0, 255), "yellow": (255, 255, 0),
          "cyan": (0, 255, 255)}


def load_mask(path, label=None, color=None, shape=None):
    if path.lower().endswith((".tif", ".tiff")):
        import tifffile

        arr = tifffile.imread(path)
        m = arr == int(label) if label is not None else arr > 0
        img = Image.fromarray(m.astype(np.uint8) * 255)
    else:
        img = Image.open(path).convert("RGB")
        if shape is not None:
            img = img.resize((shape[1], shape[0]), Image.NEAREST)
        o = np.asarray(img).astype(int)
        if color == "white" or color is None:
            return o.mean(-1) > 127
        c = np.array(COLORS[color])
        chroma = o.max(-1) - o.min(-1)
        return (chroma >= 60) & (np.abs(o - c).max(-1) <= 110)
    if shape is not None and img.size != (shape[1], shape[0]):
        img = img.resize((shape[1], shape[0]), Image.NEAREST)
    return np.asarray(img) > 127


def boundary_confusion(target: np.ndarray, reference: np.ndarray, band: int = 8, open_iter: int = 3) -> dict:
    ref = ndi.binary_opening(reference, iterations=open_iter) if open_iter else reference
    ring = ndi.binary_dilation(ref, iterations=band) & ~ndi.binary_erosion(ref, iterations=band)
    rest = ~ring & ~ref
    on_ring = float((target & ring).sum() / max(ring.sum(), 1))
    elsewhere = float((target & rest).sum() / max(rest.sum(), 1))
    return {"target_fraction": float(target.mean()), "painted_on_reference_boundary": on_ring,
            "painted_elsewhere": elsewhere, "ratio": on_ring / elsewhere if elsewhere else float("inf")}


def outline_fraction(target: np.ndarray, reference: np.ndarray, band: int = 2, open_iter: int = 3) -> float:
    """Fraction of the reference outline (pixels within +/- band px of its border) painted as target,
    e.g. the share of the mitochondrial outline painted as ER (Supplementary Fig. 2b)."""
    ref = ndi.binary_opening(reference, iterations=open_iter) if open_iter else reference
    ring = ndi.binary_dilation(ref, iterations=band) & ~ndi.binary_erosion(ref, iterations=band)
    return float((target & ring).sum() / max(ring.sum(), 1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--target", required=True)
    p.add_argument("--target-label", type=int)
    p.add_argument("--target-color")
    p.add_argument("--reference", required=True)
    p.add_argument("--reference-label", type=int)
    p.add_argument("--reference-color")
    p.add_argument("--band", type=int, default=8)
    a = p.parse_args(argv)
    ref = load_mask(a.reference, a.reference_label, a.reference_color)
    tgt = load_mask(a.target, a.target_label, a.target_color, shape=ref.shape)
    for k, v in boundary_confusion(tgt, ref, a.band).items():
        print(f"{k:32s} {v:.3f}")


if __name__ == "__main__":
    main()
