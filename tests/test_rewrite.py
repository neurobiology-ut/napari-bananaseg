from types import SimpleNamespace

from napari_bananaseg import _rewrite


def test_pick_chat_model_prefers_newest_stable_flash():
    names = ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.8-flash-lite", "gemini-nano-banana-3",
             "gemini-3.9-flash-preview", "gemini-3.1-flash-image", "text-embedding-005"]
    client = SimpleNamespace(models=SimpleNamespace(list=lambda: [SimpleNamespace(name=f"models/{n}") for n in names]))
    # stable beats a newer preview (reproducibility); lite / image / banana are excluded
    assert _rewrite.pick_chat_model(client) == "gemini-3.8-flash"
    only_preview = ["gemini-3.9-flash-preview"]
    client2 = SimpleNamespace(models=SimpleNamespace(list=lambda: [SimpleNamespace(name=f"models/{n}") for n in only_preview]))
    assert _rewrite.pick_chat_model(client2) == "gemini-3.9-flash-preview"


def test_pick_chat_model_fallback_on_error():
    def boom():
        raise RuntimeError("no list")
    assert _rewrite.pick_chat_model(SimpleNamespace(models=SimpleNamespace(list=boom))) == _rewrite.FALLBACK_MODEL


def test_clean_reply_and_request():
    assert _rewrite.clean_reply("```\nPaint ER white.\n```") == "Paint ER white."
    assert _rewrite.clean_reply('"Paint ER white."') == "Paint ER white."
    r = _rewrite.build_request("endoplasmic reticulum", "EM", "")
    assert "endoplasmic reticulum" in r and "EM" in r
    si = _rewrite.system_instruction("binary")
    assert "Segment <target>. Make every <target> pixel pure white (#FFFFFF)" in si
    assert "outlines, edges and membranes" in si
    assert "distinct solid color" in _rewrite.system_instruction("instances")


def test_neon_preferred_when_available():
    names = ["gemini-3.8-flash", "gemini-4-neon", "gemini-4-carbon"]
    client = SimpleNamespace(models=SimpleNamespace(list=lambda: [SimpleNamespace(name=f"models/{n}") for n in names]))
    assert _rewrite.pick_chat_model(client) == "gemini-4-neon"


def test_write_prompt_falls_back_when_neon_unavailable(monkeypatch):
    from napari_bananaseg._client import GeminiBackend

    b = GeminiBackend(api_key="test-key")
    asked = []

    class NotFound(Exception):
        code = 404

    def fake_generate(model, contents, config):
        asked.append(model)
        if model == "gemini-4-neon":
            raise NotFound("models/gemini-4-neon is not found")
        assert config.system_instruction and contents[1].startswith("Target")
        return SimpleNamespace(text="```\nPaint the ER pure white; everything else black.\n```")

    monkeypatch.setattr(b.client.models, "generate_content", fake_generate)
    monkeypatch.setattr(b.client.models, "list", lambda: [SimpleNamespace(name="models/gemini-3.8-flash")])
    text, used = b.write_prompt(b"png", "Target to segment: ER", "binary")
    assert asked == ["gemini-4-neon", "gemini-3.8-flash"]
    assert text == "Paint the ER pure white; everything else black."
    assert used.startswith("gemini-3.8-flash")


def test_classes_system_instruction_fixes_colours():
    si = _rewrite.system_instruction("classes", ["endoplasmic reticulum", "mitochondria"])
    assert "every <endoplasmic reticulum> in solid green (#00FF00)" in si
    assert "every <mitochondria> in solid red (#FF0000)" in si
    assert "a membrane belongs to the structure it encloses" in si
