"""Command line: run BananaSeg on image files without napari (e.g. on a server).

Examples
--------
  # auto mode (Neon picks look-alike helper classes and writes the prompt), 2D EM image
  bananaseg em.bmp --target "endoplasmic reticulum" --thinking high --out results/

  # 3D TIFF stack, every 4th slice sent to the model, the rest interpolated
  bananaseg stack.tif --target "mitochondria" --slices all --stride 4 --workers 4

  # 3D, auto mode, every 4th slice, 3D object vote on the compact classes
  bananaseg stack.tif --target "mitochondria, endoplasmic reticulum, lysosome" --slices all --stride 4 \
      --vote3d "mitochondria, lysosome"

  # several classes at once, no helpers
  bananaseg em.png --mode classes --target "endoplasmic reticulum, mitochondria, nucleus"

Credentials: $GEMINI_API_KEY (or the key saved from the napari widget in the OS keychain),
or --project for Gemini for business / Vertex.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from . import _imageio as io
from ._segment import (MODES, SegmentationSettings, all_classes, build_prompt, class_assignments, custom_prompt_problem,
                       parse_classes,
                       segment_slice, segment_volume)


def parse_stretch(text: str | None):
    """'1,99.8' -> (1.0, 99.8); None/'' -> None."""
    if not text:
        return None
    try:
        lo, hi = (float(v) for v in text.split(","))
    except ValueError:
        raise SystemExit("--stretch needs two percentiles, e.g. 1,99.8")
    if not 0 <= lo < hi <= 100:
        raise SystemExit("--stretch: need 0 <= lo < hi <= 100")
    return (lo, hi)


def vote_class_ids(names: str | None, settings: SegmentationSettings, mode: str) -> list[int]:
    """1-based target ids for --vote3d; every name must be one of the target classes."""
    if not names:
        return []
    if mode not in ("classes", "auto"):
        raise SystemExit("--vote3d needs --mode classes or auto")
    targets = [t.lower() for t in parse_classes(settings.target)]
    ids = []
    for n in parse_classes(names):
        if n.lower() not in targets:
            raise SystemExit(f"--vote3d: '{n}' is not one of the target classes {targets}")
        ids.append(targets.index(n.lower()) + 1)
    return ids


def read_image(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile

        return tifffile.imread(path)
    from PIL import Image

    img = Image.open(path)
    return np.asarray(img.convert("RGB") if img.mode not in ("L", "I;16", "I", "F", "RGB") else img)


def write_labels(path: Path, labels: np.ndarray) -> None:
    import tifffile

    dtype = np.uint8 if labels.max() < 256 else np.uint16
    tifffile.imwrite(path, labels.astype(dtype), compression="zlib")


def make_backend(args):
    from ._client import CachedBackend, GeminiBackend, MockBackend
    from ._keystore import load_api_key

    if os.environ.get("NAPARI_BANANA_MOCK"):
        inner = MockBackend()
    else:
        key = None if args.project else (os.environ.get("GEMINI_API_KEY") or load_api_key()[0])
        inner = GeminiBackend(
            model=args.model,
            api_key=key,
            project=args.project,
            thinking_level=None if args.thinking == "default" else args.thinking,
        )
    return CachedBackend(inner)


def auto_size(long_side: int, max_side: int = 2048) -> str:
    """Smallest output size whose long side is not below the (downscaled) image's long side."""
    n = min(long_side, max_side)
    return "1K" if n <= 1024 else "2K"


def parse_slices(spec: str, n: int, current: int) -> list[int]:
    if spec == "all":
        return list(range(n))
    if spec == "middle":
        return [current]
    if ":" in spec:
        a, b = spec.split(":")
        return list(range(max(0, int(a or 0)), min(n, int(b or n))))
    return [int(v) for v in spec.split(",")]


def run_one(path: Path, args, backend) -> dict:
    img = read_image(path)
    rgb = img.ndim >= 3 and img.shape[-1] in (3, 4) and not args.no_rgb
    nd = img.ndim - int(rgb)
    out_dir = Path(args.out) / path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    backend.log_dir = out_dir / "requests"
    # per-image accounting: the backend is shared by all images of a run
    backend.calls = backend.hits = backend._seq = 0
    backend.image_usage = []
    if hasattr(backend.inner, "chat_usage"):
        backend.inner.chat_usage = []

    spatial = img.shape[-3:-1] if rgb else img.shape[-2:]
    size = auto_size(max(spatial)) if args.size == "auto" else args.size

    settings = SegmentationSettings(
        target=args.target,
        mode=args.mode,
        context=args.context,
        min_size=args.min_size,
        fill_holes=args.fill_holes,
        image_size=size,
        custom_prompt=Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else "",
        stretch=parse_stretch(getattr(args, "stretch", None)),
    )

    if nd == 2:
        volume = img[None]
        indices = [0]
    elif nd == 3:
        volume = np.moveaxis(img, args.axis, 0) if args.axis else img
        indices = parse_slices(args.slices, volume.shape[0], volume.shape[0] // 2)
    else:
        raise SystemExit(f"{path}: only 2D or 3D images are supported (got shape {img.shape})")

    report: dict = {"image": str(path), "shape": list(img.shape), "slices": indices, "mode": args.mode,
                    "target": args.target, "context": args.context, "thinking": args.thinking,
                    "size": size, "model": args.model, "started": time.strftime("%Y-%m-%d %H:%M:%S")}

    if args.mode == "auto":
        from ._auto import plan_auto

        ref = indices[len(indices) // 2]
        png = io.prepare(io.to_rgb_uint8(np.asarray(volume[ref]), stretch=settings.stretch), max_side=1536).png
        plan = plan_auto(backend.inner, png, settings, args.chat_model,
                         helpers=parse_classes(getattr(args, "helpers", None) or ""),
                         exclude=parse_classes(getattr(args, "exclude_helpers", None) or ""),
                         strict=getattr(args, "strict", False),
                         max_helpers=getattr(args, "max_helpers", 4))
        report.update(helpers=plan.helpers, helper_note=plan.helper_note, prompt_note=plan.prompt_note,
                      reference_slice=ref)
        print(f"  helpers ({plan.helper_note}): {', '.join(plan.helpers)}")
        print(f"  prompt: {plan.prompt_note}")
        if getattr(args, "plan_only", False):
            # stop before painting: edit prompt.txt, then run with --helpers "$(cat helpers.txt)" --prompt-file
            (out_dir / "prompt.txt").write_text(build_prompt(settings, has_markers=False), encoding="utf-8")
            (out_dir / "helpers.txt").write_text(", ".join(plan.helpers), encoding="utf-8")
            report["colours"] = {c: hx for c, _, hx in class_assignments(all_classes(settings))}
            report.update(plan_only=True, seconds=0.0, errors=[], api_calls=0)
            (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            for c, hx in report["colours"].items():
                print(f"    {hx}  {c}")
            return report

    prompt = build_prompt(settings, has_markers=False)
    (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    report["prompt"] = prompt

    vote_ids = vote_class_ids(getattr(args, "vote3d", None), settings, args.mode)
    if vote_ids:
        report["vote3d"] = [parse_classes(settings.target)[i - 1] for i in vote_ids]
    if settings.stretch:
        report["stretch"] = list(settings.stretch)

    t0 = time.perf_counter()
    errors: list[str] = []
    if len(indices) == 1:
        raw: dict = {}
        lab = segment_slice(backend, np.asarray(volume[indices[0]]), settings, raw=raw)
        full = np.zeros(volume.shape[:3], np.int32)
        full[indices[0]] = lab
    else:
        full = segment_volume(
            backend, volume, settings, indices=indices, stride=args.stride, workers=args.workers,
            link=args.mode not in ("classes", "auto"), vote_classes=vote_ids,
            progress=lambda d, n: print(f"\r  {d}/{n} model calls", end="", flush=True), errors=errors,
        )
        print()
    report["seconds"] = round(time.perf_counter() - t0, 1)
    report["errors"] = errors
    report["api_calls"], report["cache_hits"] = backend.calls, backend.hits
    from ._client import sum_usage

    chat = getattr(backend.inner, "chat_usage", [])
    report["usage"] = {  # token counts reported by the API (prices change; convert with the current price list)
        "image_model": sum_usage(backend.image_usage),
        "chat_model": sum_usage(c["usage"] for c in chat),
        "chat_calls": [{k: c[k] for k in ("purpose", "model")} | (c["usage"] or {}) for c in chat],
    }
    if chat:  # exact chat-model inputs and raw replies (helper list before exclusion, prompt as written)
        import json as _json

        (out_dir / "chat_calls.json").write_text(_json.dumps(chat, ensure_ascii=False, indent=1), encoding="utf-8")

    if nd == 2:
        full = full[0]
    elif args.axis:
        full = np.moveaxis(full, 0, args.axis)

    if args.mode == "auto":
        n_t = len(parse_classes(settings.target))
        write_labels(out_dir / "labels.tif", np.where(full <= n_t, full, 0))
        write_labels(out_dir / "helpers.tif", np.where(full > n_t, full - n_t, 0))
        classes = all_classes(settings)
        report["labels"] = {str(i + 1): c for i, c in enumerate(classes[:n_t])}
        report["helper_labels"] = {str(i + 1): c for i, c in enumerate(classes[n_t:])}
    else:
        write_labels(out_dir / "labels.tif", full)
        if args.mode == "classes":
            report["labels"] = {str(i + 1): c for i, c in enumerate(parse_classes(settings.target))}
    report["fractions"] = {str(int(k)): round(float((full == k).mean()), 4) for k in np.unique(full) if k}
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bananaseg", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+", type=Path)
    p.add_argument("--target", required=True, help="what to segment; comma-separated for several classes")
    p.add_argument("--mode", default="auto", choices=MODES)
    p.add_argument("--context", default="", help="optional description of the image")
    p.add_argument("--thinking", default="high", choices=["default", "minimal", "medium", "high"])
    p.add_argument("--size", default="auto", choices=["auto", "1K", "2K", "4K"],
                   help="output size; auto = the smallest one not below the image's long side (<=1024: 1K, <=2048: 2K)")
    p.add_argument("--model", default="gemini-nano-banana-3")
    p.add_argument("--chat-model", default="gemini-4-neon", help="model that picks helpers / writes the prompt (auto)")
    p.add_argument("--helpers", default=None,
                   help="auto: comma-separated helper classes to use instead of letting the chat model pick them")
    p.add_argument("--max-helpers", type=int, default=4,
                   help="auto: most helper classes the chat model may propose (default 4)")
    p.add_argument("--exclude-helpers", default=None,
                   help="auto: comma-separated words; proposed helpers containing any of them are dropped "
                        "(e.g. 'vesicle' so small target cross-sections are not painted as vesicles)")
    p.add_argument("--strict", action="store_true",
                   help="auto: fail the image if the chat model fails, instead of falling back to a generic "
                        "helper / the built-in prompt")
    p.add_argument("--project", default=None, help="GCP project (Gemini for business) instead of an API key")
    p.add_argument("--prompt-file", default=None, help="send this prompt instead of the built-in one. {target}, {context} and {classes} (the colour "
                        "of each class) are filled in. auto mode: only with --helpers, e.g. after --plan-only")
    p.add_argument("--plan-only", action="store_true",
                   help="auto: write Neon's helper classes (helpers.txt) and prompt (prompt.txt), then stop "
                        "before painting")
    p.add_argument("--axis", type=int, default=0, help="3D: slicing axis")
    p.add_argument("--slices", default="middle", help="3D: all | middle | a:b | i,j,k")
    p.add_argument("--stride", type=int, default=1, help="3D: send every N-th slice, interpolate the rest")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stretch", default=None,
                   help="LO,HI percentiles: stretch each slice to this range of its non-zero pixels before "
                        "sending, e.g. 1,99.8 for low-contrast 8-bit EM (default: send as is)")
    p.add_argument("--vote3d", default=None,
                   help="3D, classes/auto: comma-separated target classes (compact objects such as "
                        "'mitochondria, lysosome') that get a 3D object vote over the slices sent")
    p.add_argument("--min-size", type=int, default=20)
    p.add_argument("--fill-holes", action="store_true")
    p.add_argument("--no-rgb", action="store_true", help="treat a last axis of size 3/4 as spatial, not colour")
    p.add_argument("--out", default="bananaseg_results")
    args = p.parse_args(argv)
    if args.prompt_file:
        problem = custom_prompt_problem(SegmentationSettings(
            target=args.target, mode=args.mode, context=args.context,
            custom_prompt=Path(args.prompt_file).read_text(encoding="utf-8"),
            helper_classes=parse_classes(args.helpers or "") if args.mode == "auto" else []))
        if problem:
            p.error(f"--prompt-file: {problem}")

    backend = make_backend(args)
    failed: list[str] = []
    for path in args.images:
        print(f"{path}")
        try:
            r = run_one(path, args, backend)
        except Exception as e:  # noqa: BLE001 - one bad image must not stop the batch
            print(f"  FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            failed.append(str(path))
            continue
        print(f"  done in {r['seconds']} s, {r['api_calls']} API call(s) -> {Path(args.out) / path.stem}")
        if r["errors"]:
            print(f"  {len(r['errors'])} slice(s) failed: {r['errors'][:3]}", file=sys.stderr)
            failed.append(str(path))
    if failed:
        print(f"{len(failed)} of {len(args.images)} image(s) failed or had failed slices: {failed[:5]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
