import numpy as np

from napari_bananaseg._widget import BananaSegmentWidget

from .test_segment import sphere_volume


def _wait(qtbot, w):
    qtbot.waitUntil(lambda: not w._running, timeout=20000)


def test_widget_2d_and_3d(make_napari_viewer, qtbot, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    viewer = make_napari_viewer()
    vol = sphere_volume()
    viewer.add_image(vol, name="vol", scale=(2, 1, 1))
    w = BananaSegmentWidget(viewer)
    w.mode_combo.setCurrentText("binary")
    w.target_edit.setText("spheres")
    viewer.dims.set_point(0, 20)  # world z=20 -> data z=10

    w.run()
    _wait(qtbot, w)
    out = viewer.layers["spheres [vol]"]
    assert out.data[10].any() and not out.data[0].any(), w.status_label.text()

    w.scope_combo.setCurrentText("All slices")
    w.stride_spin.setValue(3)
    w.run()
    _wait(qtbot, w)
    assert (out.data > 0).sum() > 0.8 * (vol > 0).sum(), w.status_label.text()


def test_widget_points_only(make_napari_viewer, qtbot, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    viewer = make_napari_viewer()
    viewer.add_image(np.random.default_rng(0).random((64, 80)), name="img")
    viewer.add_points([[30, 40]], name="clicks")
    w = BananaSegmentWidget(viewer)
    w.mode_combo.setCurrentText("binary")
    w.points_combo.setCurrentText("clicks")
    w.run()
    _wait(qtbot, w)
    assert "marked [img]" in viewer.layers, w.status_label.text()


def test_key_panel(make_napari_viewer, qtbot, monkeypatch):
    from napari_bananaseg import _keystore, _widget
    from napari_bananaseg._client import GeminiBackend

    store = {}
    monkeypatch.setattr(_keystore, "_keyring", lambda: None)  # never touch the real keychain
    monkeypatch.setattr(_keystore, "keychain_available", lambda: True)
    monkeypatch.setattr(_keystore, "save_api_key", lambda k: store.__setitem__("k", k))
    monkeypatch.setattr(_keystore, "delete_api_key", lambda: store.clear())
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("NAPARI_BANANA_MOCK", raising=False)
    monkeypatch.setattr(GeminiBackend, "check", lambda self: "Nano Banana 3")

    w = _widget.BananaSegmentWidget(make_napari_viewer())
    assert "No key yet" in w.key_status.text()
    w.key_edit.setText("AIza-test-1234")
    w.key_save_btn.click()
    assert store["k"] == "AIza-test-1234" and w.key_edit.text() == ""
    qtbot.waitUntil(lambda: "Connected" in w.key_status.text(), timeout=5000)
    assert "1234" in w.key_status.text() and "Keychain" in w.key_status.text()
    w.key_forget_btn.click()
    assert not store and "No key yet" in w.key_status.text()


def test_keychain_migrates_legacy_entry(monkeypatch):
    from napari_bananaseg import _keystore

    store = {("napari-anything-segment-banana3", _keystore.ACCOUNT): "old-key"}

    class FakeKR:
        def get_password(self, s, a):
            return store.get((s, a))

        def set_password(self, s, a, k):
            store[(s, a)] = k

        def delete_password(self, s, a):
            store.pop((s, a))

    monkeypatch.setattr(_keystore, "_keyring", lambda: FakeKR())
    assert _keystore.load_api_key() == ("old-key", "keychain")
    assert store == {("napari-bananaseg", _keystore.ACCOUNT): "old-key"}


def test_thinking_choice_reaches_backend(make_napari_viewer, monkeypatch):
    from napari_bananaseg import _keystore, _widget

    monkeypatch.delenv("NAPARI_BANANA_MOCK", raising=False)
    monkeypatch.setattr(_keystore, "load_api_key", lambda: ("AIza-test", "keychain"))
    w = _widget.BananaSegmentWidget(make_napari_viewer())
    w.mode_combo.setCurrentText("binary")
    assert w._get_backend().inner.thinking_level == "high"  # default, as in the CLI and the paper
    w.thinking_combo.setCurrentText("Default")
    assert w._get_backend().inner.thinking_level is None
    assert not w.fill_check.isChecked()


def test_widget_custom_prompt_without_target(make_napari_viewer, qtbot, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    viewer = make_napari_viewer()
    viewer.add_image(np.random.default_rng(0).random((64, 80)), name="em")
    w = BananaSegmentWidget(viewer)
    w.mode_combo.setCurrentText("binary")
    w.custom_group.setChecked(True)
    w.custom_edit.setPlainText("この電子顕微鏡画像中のミトコンドリアだけを塗ったラベル画像を作成してください。")
    w.run()
    _wait(qtbot, w)
    assert "custom [em]" in viewer.layers, w.status_label.text()
    w._load_builtin_prompt()
    w.mode_combo.setCurrentText("overlay")
    w._load_builtin_prompt()
    assert w.custom_edit.toPlainText().startswith("Highlight every distinct foreground object in this image")
    w.mode_combo.setCurrentText("binary")
    w._load_builtin_prompt()
    assert w.custom_edit.toPlainText().startswith("Segment every distinct foreground object.")


def test_ask_gemini_to_write_prompt(make_napari_viewer, qtbot, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    viewer = make_napari_viewer()
    viewer.add_image(np.random.default_rng(0).random((5, 64, 80)), name="em")
    w = BananaSegmentWidget(viewer)
    w._ask_rewrite()  # auto mode needs a target in Segment
    assert "write the target(s) in 'Segment'" in w.rewrite_status.text()
    w.mode_combo.setCurrentText("binary")
    w.custom_group.setChecked(True)
    w.custom_edit.setPlainText("この電子顕微鏡画像中のミトコンドリアだけを塗ったラベル画像を作成してください。")
    w._ask_rewrite()
    qtbot.waitUntil(lambda: "Written by" in w.rewrite_status.text(), timeout=5000)
    assert w.custom_edit.toPlainText().startswith("[mock rewrite] User request: この電子顕微鏡画像")
    logs = list(w._log_dir().glob("rewrite_*"))
    kinds = sorted(p.name.split("_", 2)[2] for p in logs)
    assert kinds == ["image.png", "params.json", "reply.txt", "request.txt", "system.txt"]


def test_requests_logged_and_raw_layer(make_napari_viewer, qtbot, monkeypatch, tmp_path):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    viewer = make_napari_viewer()
    viewer.add_image(np.random.default_rng(0).random((64, 80)), name="em")
    w = BananaSegmentWidget(viewer)
    w._session_log_dir = tmp_path / "log"
    w.mode_combo.setCurrentText("binary")
    w.custom_group.setChecked(True)
    w.custom_edit.setPlainText("MY EXACT PROMPT")
    w.run()
    _wait(qtbot, w)
    assert (tmp_path / "log" / "0001_prompt.txt").read_text() == "MY EXACT PROMPT"
    assert (tmp_path / "log" / "0001_output.png").exists()
    assert "raw output [em]" in viewer.layers
    assert "Custom prompt" in w.status_label.text()


def test_widget_classes_mode_colors_and_3d(make_napari_viewer, qtbot, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    viewer = make_napari_viewer()
    viewer.add_image(sphere_volume(), name="vol")
    w = BananaSegmentWidget(viewer)
    w.mode_combo.setCurrentText("classes")
    w.target_edit.setText("big, small")
    w.scope_combo.setCurrentText("All slices")
    w.stride_spin.setValue(4)
    w.run()
    _wait(qtbot, w)
    out = viewer.layers["classes [vol]"]
    assert set(np.unique(out.data)) <= {0, 1, 2} and (out.data > 0).any(), w.status_label.text()
    assert out.metadata["bananaseg_classes"] == {1: "big", 2: "small"}
    assert "1 = big (green)" in w.status_label.text()


def test_classes_mode_needs_a_class_list(make_napari_viewer, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    viewer = make_napari_viewer()
    viewer.add_image(np.zeros((32, 32)), name="img")
    viewer.add_points([[10, 10]], name="clicks")
    w = BananaSegmentWidget(viewer)
    w.mode_combo.setCurrentText("classes")
    w.points_combo.setCurrentText("clicks")
    w.run()
    assert not w._running and "comma-separated" in w.status_label.text()


def test_auto_mode_neon_helpers_prompt_and_target_only(make_napari_viewer, qtbot, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    viewer = make_napari_viewer()
    viewer.add_image(sphere_volume(), name="vol")
    w = BananaSegmentWidget(viewer)
    assert w.mode_combo.currentText() == "auto"  # default
    w.target_edit.setText("spheres")
    w.helper_check.setChecked(True)
    viewer.dims.set_point(0, 10)
    w.run()
    _wait(qtbot, w)
    status = w.status_label.text()
    out = viewer.layers["spheres [vol]"]
    assert set(np.unique(out.data)) == {0, 1}, status  # target only
    helpers = viewer.layers["helpers [vol]"]
    assert set(np.unique(helpers.data)) == {0, 1} and helpers.metadata["bananaseg_classes"] == {1: "decoy"}
    assert "decoy" in status and "written by mock" in status
    # the Neon-written prompt is shown and was what got sent
    assert "every decoy in solid red (#FF0000)" in w.custom_edit.toPlainText()
    sent = sorted(w._log_dir().glob("*_prompt.txt"))[-1].read_text()
    assert sent == w.custom_edit.toPlainText()
    logs = {p.name.split("_")[0] for p in w._log_dir().iterdir()}
    assert {"helpers", "rewrite"} <= logs
    # second run: helpers and prompt are reused (no new Neon calls), and API result is cached
    n_logs = len(list(w._log_dir().glob("helpers_*.json")))
    w.run()
    _wait(qtbot, w)
    assert len(list(w._log_dir().glob("helpers_*.json"))) == n_logs


def test_auto_mode_falls_back_when_chat_model_fails(make_napari_viewer, qtbot, monkeypatch):
    from napari_bananaseg._client import MockBackend

    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")

    def boom(*a, **k):
        raise RuntimeError("neon down")

    monkeypatch.setattr(MockBackend, "propose_helpers", boom)
    monkeypatch.setattr(MockBackend, "write_prompt", boom)
    viewer = make_napari_viewer()
    viewer.add_image(sphere_volume()[10], name="img")
    w = BananaSegmentWidget(viewer)
    w.target_edit.setText("spheres")
    w.run()
    _wait(qtbot, w)
    status = w.status_label.text()
    assert "spheres [img]" in viewer.layers, status
    assert "other distinct structure" in status and "built-in template" in status
    assert (viewer.layers["spheres [img]"].data > 0).any()


def test_running_job_shows_stage_and_elapsed_time(make_napari_viewer, qtbot, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    viewer = make_napari_viewer()
    viewer.add_image(sphere_volume(), name="vol")
    w = BananaSegmentWidget(viewer)
    w.target_edit.setText("spheres")
    stages = []
    w._sig.stage.connect(stages.append)
    w.run()
    assert w.stage_label.isVisible() or not w.isVisible()  # shown while running
    assert "Elapsed 0:0" in w.stage_label.text()
    assert w.progress_bar.maximum() == 0  # one slice: busy bar
    _wait(qtbot, w)
    assert [s.split(":")[0] for s in stages] == ["Step 1/3", "Step 2/3", "Step 3/3"]
    assert "Look-alike classes: decoy" in stages[1] and "repainting the image" in stages[2]
    assert not w.stage_label.isVisible() and not w._tick_timer.isActive()


def test_auto_mode_ignores_and_shows_prompt(make_napari_viewer, qtbot, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    viewer = make_napari_viewer()
    viewer.add_image(np.random.default_rng(0).random((64, 80)), name="em")
    w = BananaSegmentWidget(viewer)
    w.mode_combo.setCurrentText("binary")
    w.custom_group.setChecked(True)
    w.custom_edit.setPlainText("MY PROMPT")
    w.mode_combo.setCurrentText("auto")
    assert w.custom_edit.isReadOnly() and w.custom_edit.toPlainText() == ""
    w.custom_group.setChecked(True)
    w.custom_edit.setPlainText("typed anyway")
    assert w.settings().custom_prompt == ""
    w.target_edit.setText("blobs")
    w._ask_rewrite()
    qtbot.waitUntil(lambda: "Segment will use this prompt" in w.rewrite_status.text(), timeout=5000)
    preview = w.custom_edit.toPlainText()
    assert "#00FF00" in preview
    w.run()
    _wait(qtbot, w)
    assert w.custom_edit.toPlainText() == preview  # Segment reused the previewed prompt
    w.mode_combo.setCurrentText("binary")
    assert not w.custom_edit.isReadOnly() and w.custom_edit.toPlainText() == "MY PROMPT"


def test_classes_custom_prompt_needs_colours(make_napari_viewer, qtbot, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    viewer = make_napari_viewer()
    viewer.add_image(np.random.default_rng(0).random((64, 80)), name="em")
    w = BananaSegmentWidget(viewer)
    w.mode_combo.setCurrentText("classes")
    w.target_edit.setText("blobs, decoy")
    w.custom_group.setChecked(True)
    w.custom_edit.setPlainText("Paint the blobs.")
    w.run()
    assert "{classes}" in w.status_label.text()
    w._load_builtin_prompt()
    assert w.custom_edit.toPlainText().startswith("Segment {classes}.")


def test_auto_edit_neons_prompt_gate(make_napari_viewer, qtbot, monkeypatch, tmp_path):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    viewer = make_napari_viewer()
    viewer.add_image(np.random.default_rng(0).random((64, 80)), name="em")
    w = BananaSegmentWidget(viewer)
    w._session_log_dir = tmp_path / "log"
    w.target_edit.setText("blobs")
    w.custom_group.setChecked(True)
    w.edit_neon_check.setChecked(True)
    assert not w.custom_edit.isReadOnly()
    w.custom_edit.setPlainText("edited before asking")
    w.run()  # no helpers fixed yet
    assert "fix its helper classes first" in w.status_label.text()
    w._ask_rewrite()
    qtbot.waitUntil(lambda: "Edit it" in w.rewrite_status.text(), timeout=5000)
    assert "#FF0000 decoy (helper)" in w.colour_label.text()
    w.custom_edit.setPlainText(w.custom_edit.toPlainText() + " MY EDIT")
    w.run()
    _wait(qtbot, w)
    sent = sorted((tmp_path / "log").glob("*_prompt.txt"))[-1].read_text()
    assert sent.endswith("MY EDIT")
    w.edit_neon_check.setChecked(False)
    assert w.custom_edit.isReadOnly() and w.settings().custom_prompt == ""
