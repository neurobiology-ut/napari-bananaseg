"""Image preparation for the model and conversion of its output back to masks."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

# Aspect ratios accepted by gemini-nano-banana-3 (width / height).
SUPPORTED_RATIOS: dict[str, float] = {
    "1:1": 1.0,
    "2:3": 2 / 3,
    "3:2": 3 / 2,
    "3:4": 3 / 4,
    "4:3": 4 / 3,
    "4:5": 4 / 5,
    "5:4": 5 / 4,
    "9:16": 9 / 16,
    "16:9": 16 / 9,
    "21:9": 21 / 9,
    "1:4": 1 / 4,
    "4:1": 4 / 1,
    "1:8": 1 / 8,
    "8:1": 8 / 1,
}

# Class colours for multi-class output, in assignment order. Magenta is left out: it is the
# visual-prompt marker colour.
CLASS_PALETTE: list[tuple[str, str, tuple[int, int, int]]] = [
    ("green", "#00FF00", (0, 255, 0)),
    ("red", "#FF0000", (255, 0, 0)),
    ("blue", "#0000FF", (0, 0, 255)),
    ("yellow", "#FFFF00", (255, 255, 0)),
    ("cyan", "#00FFFF", (0, 255, 255)),
    ("orange", "#FF8000", (255, 128, 0)),
    ("purple", "#8000FF", (128, 0, 255)),
]

MARKER_COLOR = (255, 0, 255)  # magenta: rare in microscopy and natural images
MARKER_NAME = "magenta"


def to_rgb_uint8(img: np.ndarray, contrast_limits=None, stretch=None) -> np.ndarray:
    """Convert a 2D grayscale or (H, W, 3|4) image to (H, W, 3) uint8.

    Non-uint8 data is rescaled with ``contrast_limits`` (e.g. the napari layer's)
    or, if not given, the 1-99.8 percentile range.
    ``stretch=(lo, hi)`` (percentiles) rescales any image, uint8 included, to the lo-hi
    percentile range of its non-zero pixels (zero padding around the field is ignored);
    ``contrast_limits`` takes precedence. Use it for low-contrast 8-bit EM.
    """
    img = np.asarray(img)
    rgb_input = img.ndim == 3 and img.shape[-1] in (3, 4)
    if rgb_input:
        img = img[..., :3]
    elif img.ndim != 2:
        raise ValueError(f"expected a 2D or RGB image, got shape {img.shape}")

    if img.dtype != np.uint8 or contrast_limits is not None or stretch is not None:
        f = img.astype(np.float32)
        if contrast_limits is not None:
            lo, hi = (float(v) for v in contrast_limits)
        elif stretch is not None:
            vals = f[np.isfinite(f) & (f != 0)]
            lo, hi = np.percentile(vals, tuple(float(v) for v in stretch)) if vals.size else (0.0, 1.0)
        else:
            finite = f[np.isfinite(f)]
            if finite.size == 0:
                lo, hi = 0.0, 1.0
            else:
                lo, hi = np.percentile(finite, (1.0, 99.8))
        if hi <= lo:
            hi = lo + 1.0
        f = np.clip((np.nan_to_num(f, nan=lo) - lo) / (hi - lo), 0, 1)
        img = (f * 255 + 0.5).astype(np.uint8)

    if not rgb_input:
        img = np.repeat(img[..., None], 3, axis=-1)
    return np.ascontiguousarray(img)


def draw_markers(
    rgb: np.ndarray,
    points: np.ndarray | None = None,
    boxes: list[tuple[float, float, float, float]] | None = None,
) -> np.ndarray:
    """Draw visual prompts. ``points`` is (N, 2) as (row, col); boxes are (r0, c0, r1, c1)."""
    if (points is None or len(points) == 0) and not boxes:
        return rgb
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    size = max(rgb.shape[:2])
    rad = max(3, round(size * 0.008))
    width = max(2, round(size * 0.004))
    for r, c in points if points is not None else []:
        draw.ellipse(
            [c - rad - 1, r - rad - 1, c + rad + 1, r + rad + 1], fill=(255, 255, 255)
        )
        draw.ellipse([c - rad, r - rad, c + rad, r + rad], fill=MARKER_COLOR)
    for r0, c0, r1, c1 in boxes or []:
        draw.rectangle(
            [min(c0, c1), min(r0, r1), max(c0, c1), max(r0, r1)],
            outline=MARKER_COLOR,
            width=width,
        )
    return np.asarray(pil)


@dataclass
class Prepared:
    """An image ready to send, plus what is needed to map the answer back."""

    png: bytes
    aspect_ratio: str
    orig_shape: tuple[int, int]  # (H, W) of the original slice
    padded_shape: tuple[int, int]  # (H, W) after downscale + pad
    box: tuple[int, int, int, int]  # (top, left, h, w) of content inside padded


def closest_ratio(h: int, w: int) -> str:
    r = w / h
    return min(SUPPORTED_RATIOS, key=lambda k: abs(math.log(SUPPORTED_RATIOS[k] / r)))


def prepare(rgb: np.ndarray, max_side: int = 2048) -> Prepared:
    """Downscale to ``max_side`` and pad (black) to the nearest supported aspect ratio.

    Padding instead of stretching keeps the model's output geometrically aligned
    with the input after we crop the padding off again.
    """
    h0, w0 = rgb.shape[:2]
    scale = min(1.0, max_side / max(h0, w0))
    if scale < 1.0:
        h, w = max(1, round(h0 * scale)), max(1, round(w0 * scale))
        rgb = np.asarray(Image.fromarray(rgb).resize((w, h), Image.BILINEAR))
    else:
        h, w = h0, w0

    name = closest_ratio(h, w)
    target = SUPPORTED_RATIOS[name]
    if w / h < target:
        ph, pw = h, max(w, round(h * target))
    else:
        ph, pw = max(h, round(w / target)), w
    top, left = (ph - h) // 2, (pw - w) // 2
    canvas = np.zeros((ph, pw, 3), np.uint8)
    canvas[top : top + h, left : left + w] = rgb

    return Prepared(
        png=encode_png(canvas),
        aspect_ratio=name,
        orig_shape=(h0, w0),
        padded_shape=(ph, pw),
        box=(top, left, h, w),
    )


def encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def decode_image(data: bytes) -> np.ndarray:
    """Decode model output into an (H, W, 4) uint8 RGBA array."""
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGBA"))


def restore_geometry(out: np.ndarray, prep: Prepared, nearest: bool) -> np.ndarray:
    """Map an (H', W', C) model output back onto the original slice grid."""
    method = Image.NEAREST if nearest else Image.BILINEAR
    ph, pw = prep.padded_shape
    top, left, h, w = prep.box
    channels = []
    for c in range(out.shape[-1]):
        ch = Image.fromarray(np.ascontiguousarray(out[..., c]))
        if ch.size != (pw, ph):
            ch = ch.resize((pw, ph), method)
        ch = ch.crop((left, top, left + w, top + h))
        if (h, w) != prep.orig_shape:
            ch = ch.resize((prep.orig_shape[1], prep.orig_shape[0]), method)
        channels.append(np.asarray(ch))
    return np.stack(channels, axis=-1)


# --------------------------------------------------------------------------- masks


def binary_from_output(rgba: np.ndarray, threshold: int = 128) -> np.ndarray:
    """White-on-black mask image -> bool mask."""
    gray = rgba[..., :3].astype(np.float32).mean(-1)
    alpha = rgba[..., 3]
    if (alpha < 128).mean() > 0.05:  # model answered with transparency instead
        gray = np.where(alpha < 128, 0, gray)
    return gray >= threshold


def green_from_output(rgba: np.ndarray, min_excess: int = 25, speckle: int = 64) -> np.ndarray:
    """Green paint on an (otherwise unchanged) grayscale image -> bool mask.

    A pixel is painted when green clearly exceeds both red and blue. Tiny unpainted
    specks inside painted regions (texture showing through) are filled.
    """
    from scipy import ndimage as ndi

    rgb = rgba[..., :3].astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mask = (g - np.maximum(r, b)) >= min_excess
    if speckle > 0 and mask.any():
        holes = ndi.binary_fill_holes(mask) & ~mask
        comp, n = ndi.label(holes)
        if n:
            sizes = np.bincount(comp.ravel())
            small = sizes <= speckle
            small[0] = False
            mask = mask | small[comp]
    return mask


def classes_from_output(
    rgba: np.ndarray, n_classes: int, min_chroma: int = 60, max_dist: float = 140.0
) -> np.ndarray:
    """Flat class colours on black -> int32 class labels (1..n_classes, 0 = background).

    Every clearly coloured pixel is assigned to the nearest palette colour among the first
    ``n_classes``; grey / black / far-off colours are background.
    """
    rgb = rgba[..., :3].astype(np.float32)
    chroma = rgb.max(-1) - rgb.min(-1)
    pal = np.array([c[2] for c in CLASS_PALETTE[:n_classes]], np.float32)
    d = np.sqrt(((rgb[..., None, :] - pal[None, None, :, :]) ** 2).sum(-1))
    nearest = d.argmin(-1)
    ok = (chroma >= min_chroma) & (np.take_along_axis(d, nearest[..., None], -1)[..., 0] <= max_dist)
    return np.where(ok, nearest + 1, 0).astype(np.int32)


def clean_classes(labels: np.ndarray, min_size: int = 20, fill_holes: bool = False, speckle: int = 64) -> np.ndarray:
    """Per class: fill tiny specks, optionally fill holes, drop small pieces."""
    from scipy import ndimage as ndi

    out = np.zeros_like(labels)
    for k in np.unique(labels):
        if k == 0:
            continue
        m = labels == k
        holes = ndi.binary_fill_holes(m) & ~m
        if fill_holes:
            m = m | holes
        elif speckle > 0 and holes.any():
            comp, n = ndi.label(holes)
            small = np.bincount(comp.ravel()) <= speckle
            small[0] = False
            m = m | small[comp]
        m = clean_mask(m, min_size, fill_holes=False)
        out[m & (out == 0)] = k
    return out


def alpha_from_output(rgba: np.ndarray, threshold: int = 128) -> np.ndarray:
    """Transparent cut-out -> bool mask of opaque pixels."""
    return rgba[..., 3] >= threshold


def instances_from_output(
    rgba: np.ndarray, min_size: int = 20, fg_threshold: int = 60, max_dist: float = 90.0
) -> np.ndarray:
    """Colour-coded instance map on black -> int32 labels.

    Dominant flat colours form a palette; anti-aliased edge pixels are snapped to
    the nearest palette colour; each colour is split into connected components.
    """
    from scipy import ndimage as ndi

    rgb = rgba[..., :3].astype(np.int16)
    fg = rgb.max(-1) >= fg_threshold
    if rgba[..., 3].min() < 128:
        fg &= rgba[..., 3] >= 128
    labels = np.zeros(rgb.shape[:2], np.int32)
    if not fg.any():
        return labels

    px = rgb[fg]
    q = (px // 32).astype(np.int32)
    keys = q[:, 0] * 64 + q[:, 1] * 8 + q[:, 2]
    uniq, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    # mean colour of every quantisation bin
    means = np.stack(
        [np.bincount(inverse, weights=px[:, c], minlength=len(uniq)) for c in range(3)],
        axis=-1,
    ) / counts[:, None]
    is_palette = counts >= max(min_size, 1)
    if not is_palette.any():
        return labels
    palette = means[is_palette]

    # snap every bin (not every pixel) to its nearest palette colour
    d = np.sqrt(((means[:, None, :] - palette[None, :, :]) ** 2).sum(-1))
    nearest = d.argmin(1)
    bin_to_color = np.where(d[np.arange(len(uniq)), nearest] <= max_dist, nearest, -1)
    color_idx = np.full(rgb.shape[:2], -1, np.int32)
    color_idx[fg] = bin_to_color[inverse.ravel()]

    nxt = 1
    for i in range(len(palette)):
        comp, n = ndi.label(color_idx == i)
        for j in range(1, n + 1):
            m = comp == j
            if m.sum() >= min_size:
                labels[m] = nxt
                nxt += 1
    return labels


def clean_mask(mask: np.ndarray, min_size: int = 20, fill_holes: bool = True) -> np.ndarray:
    from scipy import ndimage as ndi

    if fill_holes:
        mask = ndi.binary_fill_holes(mask)
    if min_size > 0 and mask.any():
        comp, n = ndi.label(mask)
        sizes = np.bincount(comp.ravel())
        keep = sizes >= min_size
        keep[0] = False
        mask = keep[comp]
    return mask


def clean_labels(labels: np.ndarray, min_size: int = 20, fill_holes: bool = True) -> np.ndarray:
    from scipy import ndimage as ndi

    out = np.zeros_like(labels)
    nxt = 1
    for lab in np.unique(labels):
        if lab == 0:
            continue
        m = labels == lab
        if fill_holes:
            m = ndi.binary_fill_holes(m) & ((out == 0))
        if m.sum() >= min_size:
            out[m & (out == 0)] = nxt
            nxt += 1
    return out
