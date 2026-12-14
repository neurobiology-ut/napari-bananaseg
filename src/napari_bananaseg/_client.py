"""Backends that turn (image, prompt) into an output image."""

from __future__ import annotations

import base64
import hashlib
import os
import random
import threading
import time
from collections import OrderedDict
from typing import Protocol

import numpy as np

DEFAULT_MODEL = "gemini-nano-banana-3"
# PNG output (lossless masks) is only accepted on v1beta; v1 allows image/jpeg only.
API_VERSION = "v1beta"


class ImageBackend(Protocol):
    def generate(
        self,
        png: bytes,
        prompt: str,
        *,
        aspect_ratio: str,
        image_size: str = "1K",
        background: str = "opaque",
    ) -> bytes:
        """Return the encoded output image (PNG)."""


class BackendError(RuntimeError):
    pass


class NoImageError(BackendError):
    """The model answered without an image (text only, or a non-completed interaction); retried."""


class GeminiBackend:
    """Nano Banana 3 through the google-genai SDK.

    Auth (first match wins):
      * ``project`` (or $GOOGLE_CLOUD_PROJECT with ``enterprise=True``): Gemini for business / Vertex
      * ``api_key`` or $GEMINI_API_KEY / $GOOGLE_API_KEY: Gemini Developer API

    Uses the Interactions API; falls back to ``models.generate_content`` if the
    installed SDK or endpoint does not offer it.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        project: str | None = None,
        location: str = "global",
        thinking_level: str | None = None,  # model default; "low" is rejected by nano-banana-3
        max_retries: int = 4,
        timeout: float = 180.0,
    ):
        from google import genai

        self.model = model
        self.thinking_level = thinking_level
        self.max_retries = max_retries
        self.timeout = timeout
        if project:
            self.client = genai.Client(enterprise=True, project=project, location=location)
        else:
            key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            if not key:
                raise BackendError(
                    "No credentials: set GEMINI_API_KEY, enter an API key, "
                    "or give a Google Cloud project."
                )
            self.client = genai.Client(api_key=key)
        self._use_interactions = hasattr(self.client, "interactions")
        self.output_mime = "image/png"
        self._tl = threading.local()   # token usage of this thread's last image request
        self._ulock = threading.Lock()
        self.chat_usage: list[dict] = []  # token usage of every chat-model call (helpers, prompts)
        # if the requested chat model is not available to the key, use the newest one it has
        # (set to False for strict runs, so a run never silently switches model)
        self.allow_chat_fallback = True

    @property
    def last_usage(self) -> dict | None:
        """Token usage the API reported for the last image request made in this thread."""
        return getattr(self._tl, "usage", None)

    def _note_chat(self, purpose: str, model: str, resp, system: str = "", request: str = "") -> None:
        """Record a chat-model call: token usage plus the exact system instruction, request text and raw reply
        (the image sent with it is the request's input image)."""
        u = _usage_dict(getattr(resp, "usage_metadata", None))
        try:
            reply = resp.text or ""
        except Exception:  # noqa: BLE001 - e.g. no text part
            reply = ""
        with self._ulock:
            self.chat_usage.append({"purpose": purpose, "model": model, "usage": u,
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                    "system_instruction": system, "request": request, "reply": reply})

    # -- public -----------------------------------------------------------------

    def check(self) -> str:
        """Validate credentials and model access without generating an image (no image cost)."""
        try:
            m = self.client.models.get(model=self.model)
        except Exception as e:
            code = getattr(e, "code", None)
            if code in (401, 403) or "API_KEY" in str(e).upper():
                raise BackendError(f"API key rejected: {e}") from e
            if code == 404:
                raise BackendError(f"Key OK, but model '{self.model}' is not available: {e}") from e
            raise BackendError(f"{type(e).__name__}: {e}") from e
        return getattr(m, "display_name", None) or getattr(m, "name", None) or self.model

    def generate(self, png, prompt, *, aspect_ratio, image_size="1K", background="opaque"):
        last: Exception | None = None
        overflows = 0
        call_thinking = "same"  # = self.thinking_level, unless lowered after a token overflow
        for attempt in range(self.max_retries + 1):
            try:
                if self._use_interactions:
                    try:
                        return self._via_interactions(png, prompt, aspect_ratio, image_size, background,
                                                      thinking_level=call_thinking)
                    except (AttributeError, NotImplementedError):
                        self._use_interactions = False
                return self._via_generate_content(png, prompt, aspect_ratio, image_size, background)
            except NoImageError as e:  # a text-only reply is random: try again
                last = e
                if attempt == self.max_retries:
                    break
                continue
            except BackendError:
                raise
            except Exception as e:  # network, 429, 5xx ...
                last = e
                if self.output_mime == "image/png" and _png_rejected(e):
                    self.output_mime = "image/jpeg"  # degrade once, then retry at once
                    continue
                if self.thinking_level and _is_bad_request(e) and "thinking" in str(e).lower():
                    self.thinking_level = None  # model does not take it: drop and retry
                    call_thinking = "same"
                    continue
                if _token_overflow(e):
                    # the model's own reasoning sometimes runs past the input-token limit
                    # (a 1-image request reported 150k-600k tokens); it is random, so retry, and
                    # from the second overflow on send this request without a thinking level (the
                    # model's default; not every model takes "low"). The backend setting is kept.
                    overflows += 1
                    if attempt == self.max_retries:
                        break
                    if overflows >= 2 and self.thinking_level:
                        call_thinking = None
                    continue
                if not _is_retryable(e) or attempt == self.max_retries:
                    break
                time.sleep(min(30.0, 2.0**attempt) + random.random())
        raise BackendError(f"{type(last).__name__}: {last}") from last

    def write_prompt(
        self, png: bytes, request: str, mode: str, chat_model: str = "gemini-4-neon", classes=None
    ) -> tuple[str, str]:
        """Have a Gemini chat model look at the image and write the image-model prompt.

        Returns (prompt, chat_model_used).
        """
        from google.genai import types

        from . import _rewrite

        if chat_model in ("", "auto"):
            chat_model = _rewrite.pick_chat_model(self.client)

        system = _rewrite.system_instruction(mode, classes)

        def ask(model):
            return self.client.models.generate_content(
                model=model,
                contents=[types.Part.from_bytes(data=png, mime_type="image/png"), request],
                config=types.GenerateContentConfig(system_instruction=system),
            )

        try:
            resp = ask(chat_model)
        except Exception as e:
            # model not available to this key (e.g. tier): fall back to the best one it has
            not_found = 404 in (getattr(e, "code", None), getattr(e, "status_code", None)) or "not found" in str(e).lower()
            fallback = _rewrite.pick_chat_model(self.client) if not_found and self.allow_chat_fallback else None
            if not fallback or fallback == chat_model:
                raise BackendError(f"{chat_model}: {type(e).__name__}: {e}") from e
            try:
                resp = ask(fallback)
            except Exception as e2:
                raise BackendError(f"{fallback}: {type(e2).__name__}: {e2}") from e2
            chat_model = f"{fallback} ({chat_model} unavailable)"
        self._note_chat("prompt", chat_model, resp, system, request)
        text = _rewrite.clean_reply(resp.text or "")
        if not text:
            raise BackendError(f"{chat_model} returned no prompt")
        return text, chat_model

    def propose_helpers(
        self, png: bytes, targets: list[str], context: str = "", chat_model: str = "gemini-4-neon", max_n: int = 4
    ) -> tuple[list[str], str]:
        """Ask a Gemini chat model which visible structures could be confused with the targets."""
        from google.genai import types

        from . import _rewrite

        if chat_model in ("", "auto"):
            chat_model = _rewrite.pick_chat_model(self.client)
        system, request = _rewrite.HELPER_SYSTEM.format(max_n=max_n), _rewrite.helper_request(targets, context)
        cfg = types.GenerateContentConfig(system_instruction=system, response_mime_type="application/json")
        contents = [types.Part.from_bytes(data=png, mime_type="image/png"), request]
        try:
            resp = self.client.models.generate_content(model=chat_model, contents=contents, config=cfg)
        except Exception as e:
            not_found = 404 in (getattr(e, "code", None), getattr(e, "status_code", None)) or "not found" in str(e).lower()
            fallback = _rewrite.pick_chat_model(self.client) if not_found and self.allow_chat_fallback else None
            if not fallback or fallback == chat_model:
                raise BackendError(f"{chat_model}: {type(e).__name__}: {e}") from e
            resp = self.client.models.generate_content(model=fallback, contents=contents, config=cfg)
            chat_model = f"{fallback} ({chat_model} unavailable)"
        self._note_chat("helpers", chat_model, resp, system, request)
        return _rewrite.parse_helpers(resp.text or "[]", targets, max_n), chat_model

    # -- transports -------------------------------------------------------------

    def _via_interactions(self, png, prompt, aspect_ratio, image_size, background, thinking_level="same"):
        from google.genai import interactions as I

        level = self.thinking_level if thinking_level == "same" else thinking_level
        self.last_thinking_level = level  # what this request actually sent (for the request log)
        gen_cfg = I.GenerationConfig(thinking_level=level) if level else None
        kwargs = dict(
            model=self.model,
            input=[
                I.ImageContent(data=base64.b64encode(png).decode(), mime_type="image/png"),
                I.TextContent(text=prompt),
            ],
            response_format=[
                I.ImageResponseFormat(
                    mime_type=self.output_mime,  # PNG: masks must not get JPEG artefacts
                    aspect_ratio=aspect_ratio,
                    image_size=image_size,
                    background=background,
                )
            ],
            timeout=self.timeout,
            api_version=API_VERSION,
        )
        if gen_cfg is not None:
            kwargs["generation_config"] = gen_cfg
        self._tl.usage = None
        it = self.client.interactions.create(**kwargs)
        self._tl.usage = _usage_dict(getattr(it, "usage", None))

        status = getattr(it, "status", "completed")
        if status not in (None, "completed"):
            raise NoImageError(f"interaction {status}: {getattr(it, 'errors', '')}")
        img = getattr(it, "output_image", None)
        if img is not None and getattr(img, "data", None):
            return _b64(img.data)
        for step in getattr(it, "steps", None) or []:
            for block in getattr(step, "content", None) or []:
                if getattr(block, "type", None) == "image" and getattr(block, "data", None):
                    return _b64(block.data)
        raise NoImageError(
            "model returned no image" + (f": {it.output_text}" if getattr(it, "output_text", None) else "")
        )

    def _via_generate_content(self, png, prompt, aspect_ratio, image_size, background):
        from google.genai import types

        cfg = types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(
                aspect_ratio=aspect_ratio,
                image_size=image_size,
                output_mime_type=self.output_mime,
                background=background,
            ),
        )
        self._tl.usage = None
        resp = self.client.models.generate_content(
            model=self.model,
            contents=[types.Part.from_bytes(data=png, mime_type="image/png"), prompt],
            config=cfg,
        )
        self._tl.usage = _usage_dict(getattr(resp, "usage_metadata", None))
        texts = []
        for cand in resp.candidates or []:
            for part in (cand.content.parts if cand.content else None) or []:
                if part.inline_data and part.inline_data.data:
                    return _b64(part.inline_data.data)
                if part.text:
                    texts.append(part.text)
        raise NoImageError("model returned no image" + (f": {' '.join(texts)}" if texts else ""))


def _usage_dict(u) -> dict | None:
    """Token counts from an SDK usage object (Interactions ``usage`` or ``usage_metadata``), as plain JSON."""
    if u is None:
        return None
    if hasattr(u, "model_dump"):
        d = u.model_dump(mode="json", exclude_none=True)
    elif isinstance(u, dict):
        d = {k: v for k, v in u.items() if v is not None}
    else:
        d = {k: v for k, v in vars(u).items() if not k.startswith("_") and v is not None}
    return d or None


def sum_usage(items) -> dict:
    """Add up the integer token fields of several usage dicts (nested lists are skipped)."""
    tot: dict = {}
    for u in items:
        for k, v in (u or {}).items():
            if isinstance(v, int) and not isinstance(v, bool):
                tot[k] = tot.get(k, 0) + v
    return tot


def _b64(data) -> bytes:
    return base64.b64decode(data) if isinstance(data, str) else bytes(data)


def _is_bad_request(e: Exception) -> bool:
    return 400 in (getattr(e, "code", None), getattr(e, "status_code", None)) or "Error code: 400" in str(e)


def _token_overflow(e: Exception) -> bool:
    return _is_bad_request(e) and "input token count exceeds" in str(e).lower()


def _png_rejected(e: Exception) -> bool:
    msg = str(e)
    return _is_bad_request(e) and "image/png" in msg and "mime" in msg.lower()


def _is_retryable(e: Exception) -> bool:
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    if isinstance(code, int):
        return code in (408, 429) or code >= 500
    name = type(e).__name__.lower()
    return any(s in name for s in ("timeout", "connect", "network", "unavailable"))


class CachedBackend:
    """In-memory LRU cache so re-running the same slice+prompt is free.

    With ``log_dir`` set, every request is recorded there exactly as sent and received:
    NNNN_input.png, NNNN_prompt.txt, NNNN_params.json, NNNN_output.<png|jpg>.
    """

    def __init__(self, inner: ImageBackend, max_items: int = 2048, log_dir=None):
        self.inner = inner
        self.max_items = max_items
        self.log_dir = log_dir
        self._cache: OrderedDict[str, bytes] = OrderedDict()
        self._lock = threading.Lock()
        self._seq = 0
        self.hits = 0
        self.calls = 0
        self.image_usage: list[dict] = []  # API-reported token usage of each uncached image request

    def generate(self, png, prompt, **kw):
        h = hashlib.sha1(png)
        h.update(prompt.encode())
        h.update(repr(sorted(kw.items())).encode())
        h.update(getattr(self.inner, "model", "").encode())
        h.update(repr(getattr(self.inner, "thinking_level", None)).encode())
        key = h.hexdigest()
        with self._lock:
            out = self._cache.get(key)
            if out is not None:
                self._cache.move_to_end(key)
                self.hits += 1
        if out is not None:  # record outside the lock (_record_* take it too)
            rec = self._record_start(png, prompt, kw, cached=True)
            self._record_end(rec, out, seconds=0.0)
            return out
        # written before sending, so a long request can be inspected while it runs
        rec = self._record_start(png, prompt, kw, cached=False)
        t0 = time.perf_counter()
        try:
            out = self.inner.generate(png, prompt, **kw)
        except Exception as e:
            self._record_end(rec, None, seconds=time.perf_counter() - t0, error=str(e))
            raise
        with self._lock:
            self.calls += 1
            self._cache[key] = out
            while len(self._cache) > self.max_items:
                self._cache.popitem(last=False)
        u = getattr(self.inner, "last_usage", None)
        if u:
            with self._lock:
                self.image_usage.append(u)
        self._record_end(rec, out, seconds=time.perf_counter() - t0)
        return out

    def _record_start(self, png, prompt, kw, cached):
        if not self.log_dir:
            return None
        import json
        from pathlib import Path

        d = Path(self.log_dir)
        d.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._seq += 1
            n = f"{self._seq:04d}"
        (d / f"{n}_input.png").write_bytes(png)
        (d / f"{n}_prompt.txt").write_text(prompt, encoding="utf-8")
        params = {
            "status": "cached" if cached else "running",
            "model": getattr(self.inner, "model", None),
            "thinking_level": getattr(self.inner, "thinking_level", None),
            "output_mime_requested": getattr(self.inner, "output_mime", None),
            **kw,
            "cached": cached,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        path = d / f"{n}_params.json"
        path.write_text(json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"dir": d, "n": n, "params": params, "path": path}

    def _record_end(self, rec, out, seconds, error=None):
        if rec is None:
            return
        import json

        p = rec["params"]
        if not p["cached"]:
            p["status"] = "failed" if error else "done"
        # what was actually used, after any automatic fallback during the request
        used_thinking = getattr(self.inner, "last_thinking_level", getattr(self.inner, "thinking_level", None))
        if used_thinking != p["thinking_level"]:
            p["thinking_level_used"] = used_thinking
        used_mime = getattr(self.inner, "output_mime", None)
        if used_mime != p["output_mime_requested"]:
            p["output_mime_used"] = used_mime
        p["seconds"] = round(seconds, 2)
        p["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        usage = getattr(self.inner, "last_usage", None) if not p["cached"] and not error else None
        if usage:
            p["usage"] = usage  # token counts as reported by the API, for cost accounting
        if error:
            p["error"] = error
        rec["path"].write_text(json.dumps(p, ensure_ascii=False, indent=2), encoding="utf-8")
        if out is not None:
            ext = "jpg" if out[:3] == b"\xff\xd8\xff" else "png"
            (rec["dir"] / f"{rec['n']}_output.{ext}").write_bytes(out)


class MockBackend:
    """Offline stand-in: thresholds the image. For tests and UI development.

    Enable in the widget with the environment variable NAPARI_BANANA_MOCK=1.
    Answers at a different resolution than the input to exercise resampling.
    """

    model = "mock"

    def propose_helpers(self, png, targets, context="", chat_model="auto", max_n=4):
        return ["decoy"], "mock"

    def write_prompt(self, png, request, mode, chat_model="auto", classes=None):
        from . import _rewrite

        _rewrite.system_instruction(mode, classes)  # validates mode
        if mode == "classes":
            from ._segment import SegmentationSettings, build_prompt

            return build_prompt(SegmentationSettings(target=", ".join(classes or []), mode="classes"), False), "mock"
        return f"[mock rewrite] {request.splitlines()[0]}. Paint it pure white, everything else black.", "mock"

    def __init__(self, delay: float = 0.0, out_scale: float = 0.75):
        self.delay = delay
        self.out_scale = out_scale
        self.n_calls = 0

    def generate(self, png, prompt, *, aspect_ratio, image_size="1K", background="opaque"):
        from scipy import ndimage as ndi

        from ._imageio import decode_image, encode_png

        self.n_calls += 1
        if self.delay:
            time.sleep(self.delay)
        rgba = decode_image(png)
        gray = rgba[..., :3].astype(np.float32).mean(-1)
        mask = gray > max(gray.mean() + gray.std() * 0.5, 1)

        if "distinct solid color" in prompt:  # instance prompt
            comp, n = ndi.label(mask)
            rng = np.random.default_rng(0)
            colors = rng.integers(80, 256, size=(n + 1, 3)).astype(np.uint8)
            colors[0] = 0
            out = np.dstack([colors[comp], np.full(mask.shape, 255, np.uint8)])
        elif "Every pixel belongs to at most one class" in prompt:  # classes prompt
            from ._imageio import CLASS_PALETTE

            used = [c[2] for c in CLASS_PALETTE if f"({c[1]})" in prompt] or [CLASS_PALETTE[0][2]]
            comp, n = ndi.label(mask)
            colors = np.zeros((n + 1, 3), np.uint8)
            for i in range(1, n + 1):
                colors[i] = used[(i - 1) % len(used)]  # cycle through the requested classes
            out = np.dstack([colors[comp], np.full(mask.shape, 255, np.uint8)])
        elif "solid bright green (#00FF00)" in prompt:  # overlay prompt
            out = rgba.copy()
            out[mask, 0] = 0
            out[mask, 1] = 255
            out[mask, 2] = 0
        elif background == "transparent":
            out = rgba.copy()
            out[..., 3] = np.where(mask, 255, 0)
        else:
            v = np.where(mask, 255, 0).astype(np.uint8)
            out = np.dstack([v, v, v, np.full_like(v, 255)])

        from PIL import Image

        h, w = out.shape[:2]
        img = Image.fromarray(out).resize(
            (max(1, int(w * self.out_scale)), max(1, int(h * self.out_scale))), Image.NEAREST
        )
        return encode_png(np.asarray(img))
