import base64

import numpy as np
from google.genai import interactions as I

from napari_bananaseg import _imageio as io
from napari_bananaseg._client import GeminiBackend
from napari_bananaseg._segment import SegmentationSettings, segment_slice


def test_gemini_backend_request_and_parse(monkeypatch):
    b = GeminiBackend(api_key="test-key")
    seen = {}

    def fake_create(**kw):
        seen.update(kw)
        img = io.decode_image(base64.b64decode(kw["input"][0].data))
        mask = np.where(img[..., :3].mean(-1) > 0, 255, 0).astype(np.uint8)
        png = io.encode_png(np.dstack([mask] * 3))
        step = I.ModelOutputStep(type="model_output", content=[I.ImageContent(data=base64.b64encode(png).decode(), mime_type="image/png")])
        return I.Interaction.model_construct(status="completed", output_image=None, steps=[step])

    monkeypatch.setattr(b.client.interactions, "create", fake_create)
    img = np.zeros((100, 300), np.uint8)
    img[40:60, 100:200] = 200
    lab = segment_slice(b, img, SegmentationSettings(target="bar"))

    assert seen["model"] == "gemini-nano-banana-3"
    assert seen["api_version"] == "v1beta"
    rf = seen["response_format"][0]
    assert rf.mime_type == "image/png" and rf.aspect_ratio == "21:9" and rf.background == "opaque"
    assert lab[50, 150] == 1 and lab[10, 10] == 0


def test_png_rejected_falls_back_to_jpeg(monkeypatch):
    b = GeminiBackend(api_key="test-key", max_retries=2)
    mimes = []

    class BadRequest(Exception):
        code = 400

    def fake_create(**kw):
        mime = kw["response_format"][0].mime_type
        mimes.append(mime)
        if mime == "image/png":
            raise BadRequest("Error code: 400 - The value 'image/png' is not supported for "
                             "'response_format[0].mime_type' in v1. Supported values: 'image/jpeg'.")
        from PIL import Image
        import io as _io
        buf = _io.BytesIO()
        Image.new("RGB", (64, 64), "white").save(buf, format="JPEG")
        return I.Interaction.model_construct(
            status="completed",
            output_image=I.ImageContent(data=base64.b64encode(buf.getvalue()).decode(), mime_type="image/jpeg"),
        )

    monkeypatch.setattr(b.client.interactions, "create", fake_create)
    lab = segment_slice(b, np.full((64, 64), 100, np.uint8), SegmentationSettings(target="all"))
    assert mimes == ["image/png", "image/jpeg"]
    assert lab.all()


def test_thinking_level_rejected_is_dropped(monkeypatch):
    b = GeminiBackend(api_key="test-key", thinking_level="low")
    sent = []

    class BadRequest(Exception):
        code = 400

    def fake_create(**kw):
        sent.append("generation_config" in kw)
        if "generation_config" in kw:
            raise BadRequest("Error code: 400 - Thinking level THINKING_LEVEL_LOW is not supported for this model")
        png = io.encode_png(np.full((64, 64, 3), 255, np.uint8))
        return I.Interaction.model_construct(
            status="completed", output_image=I.ImageContent(data=base64.b64encode(png).decode(), mime_type="image/png")
        )

    monkeypatch.setattr(b.client.interactions, "create", fake_create)
    segment_slice(b, np.full((64, 64), 100, np.uint8), SegmentationSettings(target="all"))
    assert sent == [True, False] and b.thinking_level is None


def test_default_sends_no_thinking_level(monkeypatch):
    b = GeminiBackend(api_key="test-key")
    seen = {}

    def fake_create(**kw):
        seen.update(kw)
        png = io.encode_png(np.zeros((64, 64, 3), np.uint8))
        return I.Interaction.model_construct(
            status="completed", output_image=I.ImageContent(data=base64.b64encode(png).decode(), mime_type="image/png")
        )

    monkeypatch.setattr(b.client.interactions, "create", fake_create)
    segment_slice(b, np.full((64, 64), 100, np.uint8), SegmentationSettings(target="all"))
    assert "generation_config" not in seen


def test_log_written_before_request_finishes(tmp_path):
    import json
    import threading

    from napari_bananaseg._client import CachedBackend, MockBackend

    gate = threading.Event()

    class Slow(MockBackend):
        thinking_level = "high"

        def generate(self, png, prompt, **kw):
            gate.wait(5)
            self.thinking_level = None  # simulate fallback during the call
            return super().generate(png, prompt, **kw)

    b = CachedBackend(Slow(), log_dir=tmp_path)
    t = threading.Thread(
        target=lambda: segment_slice(b, np.full((32, 32), 100, np.uint8), SegmentationSettings(target="x"))
    )
    t.start()
    import time

    for _ in range(100):
        if (tmp_path / "0001_params.json").exists():
            break
        time.sleep(0.02)
    running = json.loads((tmp_path / "0001_params.json").read_text())
    assert running["status"] == "running" and running["thinking_level"] == "high"
    assert (tmp_path / "0001_prompt.txt").exists() and not (tmp_path / "0001_output.png").exists()
    gate.set()
    t.join(5)
    done = json.loads((tmp_path / "0001_params.json").read_text())
    assert done["status"] == "done" and done["thinking_level_used"] is None
    assert (tmp_path / "0001_output.png").exists()


def test_token_overflow_is_retried_with_lower_thinking(monkeypatch):
    b = GeminiBackend(api_key="test-key", thinking_level="high")
    sent = []

    class BadRequest(Exception):
        code = 400

    def fake_create(**kw):
        gc = kw.get("generation_config")
        sent.append(getattr(gc, "thinking_level", None))
        if len(sent) <= 2:
            raise BadRequest("Error code: 400 - {'error': {'message': 'The input token count exceeds the "
                             "maximum number of tokens allowed (131072); input token count: 610677.'}}")
        png = io.encode_png(np.full((64, 64, 3), 255, np.uint8))
        return I.Interaction.model_construct(
            status="completed", output_image=I.ImageContent(data=base64.b64encode(png).decode(), mime_type="image/png")
        )

    monkeypatch.setattr(b.client.interactions, "create", fake_create)
    segment_slice(b, np.full((64, 64), 100, np.uint8), SegmentationSettings(target="all"))
    # 1st overflow: same level again; 2nd: no thinking level for this request; backend setting unchanged
    assert sent == ["high", "high", None] and b.thinking_level == "high"


def test_no_image_reply_is_retried(monkeypatch):
    """A text-only reply is random: generate() tries again instead of failing the slice."""
    from napari_bananaseg import _client

    b = _client.GeminiBackend.__new__(_client.GeminiBackend)
    b.max_retries, b.output_mime, b.thinking_level, b._use_interactions = 3, "image/png", None, False
    calls = []

    def fake(*a, **k):
        calls.append(1)
        if len(calls) < 3:
            raise _client.NoImageError("model returned no image: sorry")
        return b"img"

    monkeypatch.setattr(b, "_via_generate_content", fake, raising=False)
    assert b.generate(b"png", "p", aspect_ratio="1:1") == b"img"
    assert len(calls) == 3


def test_strict_plan_disables_chat_fallback():
    from napari_bananaseg._auto import plan_auto
    from napari_bananaseg._client import MockBackend
    from napari_bananaseg._segment import SegmentationSettings

    b = MockBackend()
    b.allow_chat_fallback = True
    plan_auto(b, b"png", SegmentationSettings(target="mitochondria", mode="auto"), strict=True)
    assert b.allow_chat_fallback is False
