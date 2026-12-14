"""auto mode without the GUI: Neon picks helper classes, then writes the multi-class prompt.

Shared by the command line (``bananaseg``) and usable from scripts/notebooks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ._rewrite import build_request
from ._segment import FALLBACK_HELPER, SegmentationSettings, all_classes, parse_classes


@dataclass
class AutoPlan:
    helpers: list[str]
    helper_note: str
    prompt: str  # "" = built-in template
    prompt_note: str
    classes: list[str] = field(default_factory=list)  # targets + helpers, in colour order


def exclude_helpers(helpers: list[str], exclude: list[str]) -> tuple[list[str], list[str]]:
    """Drop every helper whose name contains one of ``exclude`` (case-insensitive).
    Returns (kept, dropped)."""
    words = [w.strip().lower() for w in exclude if w.strip()]
    kept = [h for h in helpers if not any(w in h.lower() for w in words)]
    return kept, [h for h in helpers if h not in kept]


def plan_auto(
    backend,
    png: bytes,
    settings: SegmentationSettings,
    chat_model: str = "gemini-4-neon",
    helpers: list[str] | None = None,
    exclude: list[str] | None = None,
    strict: bool = False,
    max_helpers: int = 4,
) -> AutoPlan:
    """Resolve helper classes and the prompt for ``settings`` (mode "auto") on one reference slice.

    ``backend`` is the image backend (GeminiBackend or MockBackend, not the cache wrapper).
    ``helpers``: use these helper classes instead of asking the chat model.
    ``max_helpers``: most helper classes the chat model may propose.
    ``exclude``: drop proposed helpers whose name contains any of these words (e.g. "vesicle"
    when small cross-sections of the target would otherwise be painted as that helper).
    Falls back to a generic helper class / the built-in template when the chat model fails,
    unless ``strict``: then the failure is raised (so a run never mixes in fallback prompts), and the
    backend does not switch to another chat model when the requested one is unavailable.
    Mutates ``settings``: sets ``helper_classes`` and ``custom_prompt``.
    """
    if strict and hasattr(backend, "allow_chat_fallback"):
        backend.allow_chat_fallback = False  # strict: no silent switch to another chat model either
    targets = parse_classes(settings.target)
    if not targets:
        raise ValueError("auto mode needs the target(s) in settings.target")

    if helpers:
        helpers, helper_note = list(helpers), "given by user"
    else:
        try:
            helpers, used = backend.propose_helpers(png, targets, settings.context, chat_model, max_n=max_helpers)
            helper_note = f"by {used}" if helpers else f"{used} found none: generic helper"
        except Exception as e:  # noqa: BLE001 - any failure means: fall back
            if strict:
                raise
            helpers, helper_note = [], f"generic helper ({type(e).__name__}: {e})"
    if exclude:
        helpers, dropped = exclude_helpers(helpers, exclude)
        if dropped:
            helper_note += f"; excluded: {', '.join(dropped)}"
    helpers = helpers or [FALLBACK_HELPER]
    settings.helper_classes = helpers
    classes = all_classes(settings)

    prompt, prompt_note = "", "built-in template"
    if not settings.custom_prompt.strip():
        try:
            prompt, used = backend.write_prompt(
                png, build_request(settings.target, settings.context, ""), "classes", chat_model, classes=classes
            )
            prompt_note = f"written by {used}"
        except Exception as e:  # noqa: BLE001
            if strict:
                raise
            prompt_note = f"built-in template ({type(e).__name__}: {e})"
        settings.custom_prompt = prompt
    else:
        prompt, prompt_note = settings.custom_prompt, "given by user"
    return AutoPlan(helpers, helper_note, prompt, prompt_note, classes)
