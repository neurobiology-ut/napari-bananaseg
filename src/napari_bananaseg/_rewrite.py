"""Let a Gemini chat model look at the image and write the Nano Banana 3 prompt.

This mimics what the Gemini app does: a chat model turns a short request ("この画像の
ミトコンドリアだけを塗って") into a detailed image-model prompt. We do it once per run and
show the result to the user, so every slice uses the same, recorded prompt.
"""

from __future__ import annotations

import re

# Gemini 4 Neon is the chat model behind the Gemini app (Pro/Ultra), which is where the
# "write a label-image prompt, then call Nano Banana 3" behaviour was seen to work.
DEFAULT_MODEL = "gemini-4-neon"
FALLBACK_MODEL = "gemini-3.5-flash"

# Canonical openings, from Google's dense-perception docs for gemini-nano-banana-3 and the
# binary template of published zero-shot segmentation evaluations.
_OPENINGS = {
    "overlay": "Highlight every <target> in this image by painting it solid bright green (#00FF00).",
    "binary": "Segment <target>. Make every <target> pixel pure white (#FFFFFF) and everything else pure black (#000000).",
    "instances": "Segment each <target> in a distinct solid color, the other pixels will be solid black.",
    "cutout": "Segment and extract only the <target> onto a transparent background.",
}
_CLOSINGS = {
    "classes": "Every pixel belongs to at most one class; a membrane belongs to the structure it encloses. No gradients, no borders, just solid colors. Do not reproduce any texture or detail from the input.",
    "overlay": "Leave every other pixel of the image exactly as it is. No text, no labels, no legend.",
    "binary": "No gradients, no borders, no outlines, just solid white and black. Do not reproduce any texture or detail from the input.",
    "instances": "Touching instances must have different colors. No gradients, no borders, just solid colors. Do not reproduce any texture or detail from the input.",
    "cutout": "Keep every kept pixel exactly where it is; do not move, resize, redraw or add anything.",
}

SYSTEM = """You write prompts for Nano Banana 3 (gemini-nano-banana-3), an image model, so that it \
turns the user's image into a segmentation result. You see the same image the model will get.

Follow these best practices (from Google's documentation and published evaluations):
- Output-format wording matters most; long descriptions barely help. Keep the whole prompt short: \
at most about 90 words.
- Start with exactly this canonical sentence, with <target> replaced by a short noun phrase:
  {opening}
- Then add at most two or three short sentences that use what you actually see in THIS image:
  * the visual cues that tell the target apart (shape, size, brightness, texture, typical location);
  * the confusable structures that must NOT be painted, saying explicitly that their outlines, \
edges and membranes must not be painted either.
- End with exactly: {closing} Keep the exact framing and scale of the input so the result is \
pixel-aligned with it.
- Never ask for text, labels, legends, borders or a colour key. Never mention "checkerboard" or \
"white background".
- Write in English, whatever language the user used.

Reply with the prompt text only: no preamble, no quotes, no markdown."""


def build_request(target: str, context: str, free_text: str) -> str:
    parts = []
    if free_text.strip():
        parts.append(f"User request: {free_text.strip()}")
    if target.strip():
        parts.append(f"Target to segment: {target.strip()}")
    if context.strip():
        parts.append(f"About the image: {context.strip()}")
    if not parts:
        raise ValueError("Type what to segment (Segment / Context / Custom prompt) first.")
    return "\n".join(parts)


def system_instruction(mode: str, classes: list[str] | None = None) -> str:
    if mode == "classes":
        from ._segment import class_assignments

        parts = "; ".join(
            f"every <{c}> in solid {name} ({hx})" for c, name, hx in class_assignments(classes or ["target"])
        )
        opening = (
            f"Segment {parts}; the other pixels will be solid black.\n"
            "  (Keep these colour assignments exactly; you may only rephrase each <class> as a precise noun "
            "phrase. For each class you may add its distinguishing cues in the next sentences.)"
        )
        return SYSTEM.format(opening=opening, closing=_CLOSINGS[mode])
    return SYSTEM.format(opening=_OPENINGS[mode], closing=_CLOSINGS[mode])


def clean_reply(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", text).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'":
        text = text[1:-1].strip()
    return text


def pick_chat_model(client) -> str:
    """Gemini 4 Neon if the key can use it; else the newest stable general Flash chat model
    (preview only if no stable one); FALLBACK_MODEL if listing fails."""
    try:
        names = [m.name.split("/")[-1] for m in client.models.list()]
    except Exception:
        return FALLBACK_MODEL
    if DEFAULT_MODEL in names:
        return DEFAULT_MODEL
    bad = ("image", "lite", "tts", "live", "audio", "embedding", "banana", "robotics", "exp", "computer")

    def version(n):
        m = re.match(r"gemini-(\d+(?:\.\d+)?)-flash(-preview)?$", n)
        # stable releases first (reproducible), then newest version
        return (m.group(2) is None, float(m.group(1))) if m else None

    cands = [(version(n), n) for n in names if "flash" in n and not any(b in n for b in bad)]
    cands = [(v, n) for v, n in cands if v is not None]
    return max(cands)[1] if cands else FALLBACK_MODEL


# --------------------------------------------------------------------------- helper classes

HELPER_SYSTEM = """You help an image segmentation model avoid confusions. You get an image and the \
target class(es) the user wants segmented.

List up to {max_n} OTHER structures that are actually VISIBLE in this image and could be confused \
with the targets: structures that look similar (e.g. similar membranes, outlines, texture or \
brightness), touch or wrap around the targets, or are commonly mislabelled as them.

Rules:
- Short, precise noun phrases (e.g. "mitochondrion (including its outer membrane)").
- For membrane-bound structures, add "(including its membrane)" so outlines go to them.
- Never list the targets themselves, synonyms or parts of them, or the background.
- Most confusable first. Fewer is fine; an empty list is fine.

Reply with a JSON array of strings only."""


def helper_request(targets: list[str], context: str) -> str:
    r = "Targets: " + ", ".join(targets)
    if context.strip():
        r += f"\nAbout the image: {context.strip()}"
    return r


def parse_helpers(text: str, targets: list[str], max_n: int) -> list[str]:
    import json

    text = clean_reply(text)
    try:
        items = json.loads(text)
    except Exception:
        m = re.search(r"\[.*\]", text, re.S)
        items = json.loads(m.group(0)) if m else []
    tl = {t.lower() for t in targets}
    out = []
    for it in items if isinstance(items, list) else []:
        it = str(it).strip().strip(",")
        if it and it.lower() not in tl and it.lower() not in {o.lower() for o in out}:
            out.append(it)
    return out[:max_n]
