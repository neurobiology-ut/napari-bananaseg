"""2D segmentation with the model, and 3D built from it slice by slice."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field

import numpy as np

from . import _imageio as io
from ._client import ImageBackend

MODES = ("auto", "classes", "overlay", "binary", "instances", "cutout")
FALLBACK_HELPER = "other distinct structure"


@dataclass
class SegmentationSettings:
    target: str = ""
    """What to segment, in plain words ("nuclei", "the mitochondria", "every cell")."""
    mode: str = "binary"
    """auto: like classes, but look-alike "helper" classes are added automatically (see
    ``helper_classes``) and only the target classes are returned;
    classes: several classes, each painted its own flat colour on black (target = comma-separated
    class list; giving look-alike structures their own class keeps them out of the target);
    overlay: target painted green on the unchanged image;
    binary: white-on-black mask; instances: colour-coded map; cutout: transparent extraction."""
    context: str = ""
    """Optional description of the image ("confocal fluorescence, DAPI")."""
    split_components: bool = False
    """binary/cutout: give each connected component its own label."""
    min_size: int = 20
    fill_holes: bool = True
    image_size: str = "1K"
    custom_prompt: str = ""
    helper_classes: list = field(default_factory=list)
    """auto mode: extra classes that soak up look-alike structures; dropped from the result."""
    """If set, sent to the model instead of the built-in prompt (not in auto mode, which writes its own).
    ``{target}``, ``{context}`` and ``{classes}`` are replaced by the target, the context and the colour
    of each class. The output is still read according to ``mode`` (binary: white = target; classes:
    the class colours in the order of ``target``). See ``custom_prompt_problem``."""
    max_side: int = 2048
    stretch: tuple | None = None
    """(lo, hi) percentiles: stretch each slice to this range of its non-zero pixels before
    sending (e.g. (1, 99.8) for low-contrast 8-bit EM). None = send as is."""

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")


@dataclass
class SlicePrompts:
    """Visual prompts on one slice, in slice pixel coordinates (row, col)."""

    points: np.ndarray | None = None
    boxes: list[tuple[float, float, float, float]] | None = None

    def __bool__(self):
        return bool((self.points is not None and len(self.points)) or self.boxes)


def parse_classes(target: str) -> list[str]:
    return [c.strip() for c in target.split(",") if c.strip()][: len(io.CLASS_PALETTE)]


def class_assignments(classes: list[str]) -> list[tuple[str, str, str]]:
    """[(class, colour name, hex)] in palette order."""
    return [(c, io.CLASS_PALETTE[i][0], io.CLASS_PALETTE[i][1]) for i, c in enumerate(classes)]


def all_classes(s: SegmentationSettings) -> list[str]:
    """Classes painted by the model: the targets, then (auto mode) the helpers."""
    targets = parse_classes(s.target)
    if s.mode == "auto":
        helpers = [h for h in s.helper_classes if h.lower() not in {t.lower() for t in targets}]
        return (targets + helpers)[: len(io.CLASS_PALETTE)]
    return targets


def classes_phrase(s: SegmentationSettings) -> str:
    """The colour of each class, as in the built-in classes prompt (what ``{classes}`` becomes)."""
    classes = all_classes(s) or ["foreground object"]
    parts = "; ".join(
        f"{'' if c.startswith(('every ', 'all ', 'the ')) else 'every '}{c} in solid {name} ({hx})"
        for c, name, hx in class_assignments(classes)
    )
    return f"{parts}; the other pixels will be solid black"


def missing_colours(s: SegmentationSettings) -> list[str]:
    """Class colours (targets, then helpers in auto mode) that the custom prompt does not name."""
    if "{classes}" in s.custom_prompt:
        return []
    text = s.custom_prompt.lower()
    return [f"{c} {hx}" for c, _, hx in class_assignments(all_classes(s)) if hx.lower() not in text]


def custom_prompt_problem(s: SegmentationSettings) -> str | None:
    """Why the custom prompt cannot be used with these settings, or None if it can."""
    if not s.custom_prompt.strip():
        return None
    if s.mode in ("classes", "auto") and not parse_classes(s.target):
        return f"{s.mode} mode: list the classes in Segment; their order sets the colour the result is read by."
    if s.mode == "auto" and not s.helper_classes:
        return ("auto mode writes its own prompt. To edit Neon's prompt, fix its helper classes first: "
                "in napari tick \"Edit Neon's prompt before painting\" and press Ask Gemini (Neon); on the "
                "command line run with --plan-only, then pass --helpers with the edited --prompt-file.")
    if s.mode in ("classes", "auto"):
        missing = missing_colours(s)
        if missing:
            return (f"{s.mode} mode: the result is read by the colour of each class, so put {{classes}} in the "
                    "prompt or keep every class colour. Missing: " + ", ".join(missing))
    return None


def build_prompt(s: SegmentationSettings, has_markers: bool, template: bool = False) -> str:
    """The prompt sent to the image model.

    ``template``: the built-in prompt with ``{target}``, ``{context}`` and ``{classes}`` left in, as a
    starting point for a custom prompt."""
    if s.custom_prompt.strip() and not template:
        return (s.custom_prompt.strip().replace("{target}", s.target.strip())
                .replace("{context}", s.context.strip()).replace("{classes}", classes_phrase(s)))
    target = "{target}" if template and s.target.strip() else s.target.strip()
    if has_markers:
        marker = (
            f"The {io.MARKER_NAME} markers drawn on the image show which object(s) to segment: "
            "a dot lies inside a target object, a rectangle encloses one. "
            "The markers are annotations, not image content: never draw them in the output."
        )
        target = (
            f"{target} (only the one(s) indicated by the {io.MARKER_NAME} markers)"
            if target
            else f"the object(s) indicated by the {io.MARKER_NAME} markers"
        )
    else:
        marker = ""
    if not target:
        target = "every distinct foreground object"
    # Follows Google's documented dense-perception prompts for gemini-nano-banana-3
    # ("Segment each corn kernel in a distinct solid color, the other pixels will be solid
    # black. No gradients, no borders, just solid colors.") and the binary template used in
    # published evaluations ("Segment {label}. Make the target object pure white and everything
    # else pure black."). Output-format wording matters most; long descriptions barely help.
    ctx = (" The image is: {context}." if template else f" The image is: {s.context.strip()}.") if s.context.strip() else ""
    marker = f" {marker}" if marker else ""
    keep = (
        " Do not reproduce any texture or detail from the input. Keep the exact framing and scale of "
        "the input so the result is pixel-aligned with it; black bars at the edges, if any, are padding."
    )
    if s.mode == "binary":
        return (
            f"Segment {target}. Make every {target} pixel pure white (#FFFFFF) and everything else pure "
            f"black (#000000), including the outlines of other structures.{ctx}{marker} "
            f"No gradients, no borders, no outlines, just solid white and black.{keep}"
        )
    if s.mode == "instances":
        return (
            f"Segment each {target} in a distinct solid color, the other pixels will be solid black. "
            f"Touching instances must have different colors.{ctx}{marker} "
            f"No gradients, no borders, just solid colors.{keep}"
        )
    if s.mode in ("classes", "auto"):
        parts = "{classes}" if template else classes_phrase(s)
        return (
            f"Segment {parts}.{ctx}{marker} "
            "Every pixel belongs to at most one class; a membrane belongs to the structure it encloses. "
            "No gradients, no borders, just solid colors. Do not reproduce any texture or detail from "
            "the input. Keep the exact framing and scale of the input so the result is pixel-aligned with it."
        )
    if s.mode == "overlay":
        hl = target if target.startswith(("every ", "all ", "the ")) else f"every {target}"
        # Painting on top of the unchanged image keeps the model anchored to it; in tests on EM it
        # avoided the outline artefacts that white-on-black masks showed.
        return (
            f"Highlight {hl} in this image by painting it solid bright green (#00FF00).{ctx}{marker} "
            "Do not paint any other structure, and do not paint the outlines, edges or membranes of other "
            "structures. Leave every other pixel of the image exactly as it is. No text, no labels, no legend."
            " Keep the exact framing and scale of the input."
        )
    # cutout (avoid "checkerboard" / "white background" wording, per Google's guidance)
    return (
        f"Segment and extract only the {target} onto a transparent background.{ctx}{marker} "
        "Keep every kept pixel exactly where it is; do not move, resize, redraw or add anything."
    )


def segment_slice(
    backend: ImageBackend,
    image2d: np.ndarray,
    settings: SegmentationSettings,
    prompts: SlicePrompts | None = None,
    contrast_limits=None,
    raw: dict | None = None,
) -> np.ndarray:
    """Segment one 2D (or RGB) slice. Returns int32 labels of shape image2d.shape[:2].

    If ``raw`` is a dict, it receives the exact ``prompt`` sent and the model's output
    (``rgba``, mapped back onto the slice grid) for inspection.
    """
    rgb = io.to_rgb_uint8(image2d, contrast_limits, stretch=settings.stretch)
    has_markers = bool(prompts)
    if has_markers:
        rgb = io.draw_markers(rgb, prompts.points, prompts.boxes)
    prep = io.prepare(rgb, settings.max_side)
    prompt = build_prompt(settings, has_markers)

    out_png = backend.generate(
        prep.png,
        prompt,
        aspect_ratio=prep.aspect_ratio,
        image_size=settings.image_size,
        background="transparent" if settings.mode == "cutout" else "opaque",
    )
    out = io.decode_image(out_png)
    out = io.restore_geometry(out, prep, nearest=settings.mode in ("instances", "classes", "auto"))
    if raw is not None:
        raw.update(prompt=prompt, rgba=out)

    if settings.mode in ("classes", "auto"):
        # auto mode returns all classes (targets first); callers keep 1..len(targets)
        n = max(1, len(all_classes(settings)))
        labels = io.classes_from_output(out, n)
        return io.clean_classes(labels, settings.min_size, settings.fill_holes)
    if settings.mode == "instances":
        labels = io.instances_from_output(out, min_size=settings.min_size)
        return io.clean_labels(labels, settings.min_size, settings.fill_holes)

    if settings.mode == "binary":
        mask = io.binary_from_output(out)
    elif settings.mode == "overlay":
        mask = io.green_from_output(out)
    else:
        mask = io.alpha_from_output(out)
    mask = io.clean_mask(mask, settings.min_size, settings.fill_holes)
    if settings.split_components:
        from scipy import ndimage as ndi

        return ndi.label(mask)[0].astype(np.int32)
    return mask.astype(np.int32)


# ----------------------------------------------------------------------------- 3D


def segment_volume(
    backend: ImageBackend,
    volume: np.ndarray,
    settings: SegmentationSettings,
    *,
    indices: Sequence[int] | None = None,
    stride: int = 1,
    workers: int = 4,
    contrast_limits=None,
    prompts: dict[int, SlicePrompts] | None = None,
    link: bool = True,
    interpolate: bool = True,
    vote_classes: Sequence[int] | None = None,
    progress: Callable[[int, int], None] | None = None,
    should_abort: Callable[[], bool] | None = None,
    errors: list[str] | None = None,
) -> np.ndarray:
    """Segment a (Z, Y, X[, C]) volume slice by slice along axis 0.

    * Only every ``stride``-th slice of ``indices`` (plus the last one, and every
      slice carrying visual ``prompts``) is sent to the model; the slices in
      between are filled by shape interpolation when ``interpolate``.
    * ``link`` matches labels between consecutive slices by overlap, so one
      object keeps one label id through z.
    * ``vote_classes`` (classes / auto mode): 1-based target class ids that get a 3D
      object vote (:func:`object_vote_3d`) over the slices sent, before interpolation.

    Failed slices are skipped (and interpolated over) and reported in ``errors``.
    Returns int32 labels of shape volume.shape[:3]; slices outside ``indices`` stay 0.
    """
    nz = volume.shape[0]
    indices = sorted(set(range(nz) if indices is None else (int(i) for i in indices)))
    if not indices:
        raise ValueError("no slices to segment")
    stride = max(1, int(stride))
    prompts = prompts or {}
    keys = set(indices[::stride]) | {indices[-1]} | {z for z in prompts if z in indices}
    keys = sorted(keys)

    results: dict[int, np.ndarray] = {}
    done = 0
    errors = [] if errors is None else errors
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {
            pool.submit(
                segment_slice,
                backend,
                np.asarray(volume[z]),
                settings,
                prompts.get(z),
                contrast_limits,
            ): z
            for z in keys
        }
        try:
            for fut in as_completed(futs):
                z = futs[fut]
                try:
                    results[z] = fut.result()
                except Exception as e:  # keep going; report at the end
                    errors.append(f"slice {z}: {e}")
                done += 1
                if progress:
                    progress(done, len(keys))
                if should_abort and should_abort():
                    for f in futs:
                        f.cancel()
                    break
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

    if not results:
        raise RuntimeError("all slices failed:\n" + "\n".join(errors[:10]))

    out = np.zeros(volume.shape[:3], np.int32)
    keys_ok = sorted(results)
    if vote_classes and settings.mode in ("classes", "auto") and len(keys_ok) > 1:
        n_t = len(parse_classes(settings.target)) if settings.mode == "auto" else None
        voted = object_vote_3d(np.stack([results[z] for z in keys_ok]), vote_classes, n_t)
        results = {z: voted[i] for i, z in enumerate(keys_ok)}
    if link:
        _link_in_place(results, keys_ok)
    for z in keys_ok:
        out[z] = results[z]

    if interpolate:
        for a, b in zip(keys_ok[:-1], keys_ok[1:]):
            gap = [z for z in indices if a < z < b]
            if gap:
                for z, sl in zip(gap, _interpolate(results[a], results[b], a, b, gap)):
                    out[z] = sl
    return out


def object_vote_3d(stack: np.ndarray, vote_ids: Sequence[int], n_targets: int | None = None) -> np.ndarray:
    """3D object vote over a stack of class-label slices (classes / auto mode).

    Pixels of the compact classes ``vote_ids`` (e.g. mitochondria, lysosomes) and, in auto mode,
    of every helper class (labels > ``n_targets``, treated as one "other" class) are joined into
    3D connected components (26-connectivity). Each component takes the class covering most of
    its voxels: a compact class relabels the whole component to it; "other" removes the compact
    pixels (they become background) and leaves the helper pixels as they are. Ties go to the
    lower class id, then to "other". Other classes (e.g. ER, nucleus) are not touched.
    Slices are treated as adjacent, so with a stride the vote runs on the slices sent.
    """
    from scipy import ndimage as ndi

    lab = np.asarray(stack)
    ids = sorted({int(i) for i in vote_ids})
    if not ids:
        return lab.copy()
    other = -1
    kind = np.zeros(lab.shape, np.int32)
    for i in ids:
        kind[lab == i] = i
    if n_targets is not None:
        kind[lab > n_targets] = other
    comp, n = ndi.label(kind != 0, structure=np.ones((3,) * lab.ndim))
    if n == 0:
        return lab.copy()
    cand = ids + ([other] if n_targets is not None else [])
    idx = np.arange(1, n + 1)
    counts = np.stack([ndi.sum(kind == k, comp, index=idx) for k in cand])
    winner = np.array(cand)[counts.argmax(0)]
    lut = np.zeros(n + 1, np.int64)
    lut[1:] = winner
    out = lab.copy()
    m = comp > 0
    w = lut[comp[m]]
    vals = out[m]
    vals = np.where(w > 0, w, np.where(np.isin(vals, ids), 0, vals))
    out[m] = vals.astype(out.dtype)
    return out


def _link_in_place(results: dict[int, np.ndarray], keys: list[int], min_iou: float = 0.2):
    """Relabel each slice so overlapping objects share the previous slice's ids."""
    next_id = 1
    prev = None
    for z in keys:
        cur = results[z]
        new = np.zeros_like(cur)
        mapping: dict[int, int] = {}
        if prev is not None and cur.any() and prev.any():
            both = (cur > 0) & (prev > 0)
            pairs, inter = np.unique(
                np.stack([cur[both], prev[both]]), axis=1, return_counts=True
            )
            a_area = dict(zip(*np.unique(cur[cur > 0], return_counts=True)))
            b_area = dict(zip(*np.unique(prev[prev > 0], return_counts=True)))
            cand = sorted(
                (
                    (n / (a_area[a] + b_area[b] - n), int(a), int(b))
                    for (a, b), n in zip(pairs.T, inter)
                ),
                reverse=True,
            )
            used_prev = set()
            for iou, a, b in cand:
                if iou < min_iou:
                    break
                if a in mapping or b in used_prev:
                    continue
                mapping[a] = b
                used_prev.add(b)
        for lab in np.unique(cur):
            if lab == 0:
                continue
            if lab not in mapping:
                mapping[lab] = next_id
                next_id += 1
            next_id = max(next_id, mapping[lab] + 1)
            new[cur == lab] = mapping[lab]
        results[z] = new
        prev = new


def _signed_distance(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage as ndi

    if not mask.any():
        return np.full(mask.shape, float(sum(mask.shape)), np.float32)
    inside = ndi.distance_transform_edt(mask)
    outside = ndi.distance_transform_edt(~mask)
    return (outside - inside).astype(np.float32)


def _interpolate(la: np.ndarray, lb: np.ndarray, za: int, zb: int, zs: list[int]) -> list[np.ndarray]:
    """Shape-based (signed distance) interpolation of each label between two slices."""
    outs = [np.zeros_like(la) for _ in zs]
    labs = np.union1d(np.unique(la), np.unique(lb))
    for lab in labs[labs > 0]:
        da, db = _signed_distance(la == lab), _signed_distance(lb == lab)
        for out, z in zip(outs, zs):
            t = (z - za) / (zb - za)
            m = (1 - t) * da + t * db < 0
            out[m & (out == 0)] = lab
    return outs
