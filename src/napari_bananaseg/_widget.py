"""napari dock widget."""

from __future__ import annotations

import html
import os
import threading
import time
from typing import TYPE_CHECKING

import numpy as np
from qtpy.QtCore import QObject, Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import _keystore as keystore
from ._client import DEFAULT_MODEL, CachedBackend, GeminiBackend, MockBackend
from ._segment import MODES, SegmentationSettings, SlicePrompts, parse_classes, segment_slice, segment_volume

if TYPE_CHECKING:
    import napari

SCOPES = ("Current slice", "All slices", "Slice range")
CONFIRM_ABOVE = 20  # ask before sending more API calls than this


CUSTOM_TIP = (
    "When checked, this text is sent to the image model instead of the built-in prompt.\n"
    "{target} and {context} become the Segment and Context fields. {classes} becomes the colour\n"
    "of each class (e.g. 'every mitochondria in solid green (#00FF00); ...'). Add your own\n"
    "description of each class around it.\n"
    "The result is still read according to Mode: binary = white, overlay = green,\n"
    "classes = the class colours in the order of Segment (so use {classes} or those colours).\n"
    "auto mode writes its own prompt and shows it here read-only."
)

class _Signals(QObject):
    progress = Signal(int, int)
    finished = Signal(object)
    failed = Signal(str)
    key_checked = Signal(bool, str)
    prompt_written = Signal(bool, str, str)
    auto_prompt = Signal(str)
    auto_colours = Signal(str)
    stage = Signal(str)


class BananaSegmentWidget(QWidget):
    def __init__(self, napari_viewer: napari.viewer.Viewer):
        super().__init__()
        self.viewer = napari_viewer
        self._backend = None
        self._backend_key = None
        self._abort = threading.Event()
        self._running = False
        self._sig = _Signals()
        self._sig.progress.connect(self._on_progress)
        self._sig.finished.connect(self._on_finished)
        self._sig.failed.connect(self._on_failed)
        self._sig.key_checked.connect(self._on_key_checked)
        self._sig.prompt_written.connect(self._on_prompt_written)
        self._sig.auto_prompt.connect(lambda t: self.custom_edit.setPlainText(t))
        self._sig.auto_colours.connect(lambda t: (self.colour_label.setText(t), self._refresh_prompt_box()))
        self._sig.stage.connect(self._on_stage)
        self._t0 = 0.0
        self._stage_text = ""
        self._tick_timer = QTimer(self)  # updates the elapsed time while a job runs
        self._tick_timer.setInterval(1000)
        self._tick_timer.timeout.connect(self._show_stage)
        self._api_key, self._key_source = keystore.load_api_key()
        self._build_ui()
        for ev in (self.viewer.layers.events.inserted, self.viewer.layers.events.removed):
            ev.connect(self._refresh_layers)
        self.viewer.layers.selection.events.active.connect(self._select_active_image)
        self.viewer.dims.events.current_step.connect(self._update_estimate)
        self._refresh_layers()
        self._refresh_key_ui()
        self._on_mode_changed(self.mode_combo.currentText())

    # ------------------------------------------------------------------ UI

    def _build_ui(self):
        # everything lives in a scroll area so the status / errors at the bottom stay reachable
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        outer.addWidget(self.scroll)
        inner = QWidget()
        self.scroll.setWidget(inner)
        lay = QVBoxLayout(inner)

        gk = QGroupBox("Gemini API key")
        fk = QVBoxLayout(gk)
        row = QHBoxLayout()
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.Password)
        self.key_edit.setPlaceholderText("paste your Gemini API key")
        self.key_edit.returnPressed.connect(self._apply_key)
        row.addWidget(self.key_edit)
        self.key_show = QPushButton("Show")
        self.key_show.setCheckable(True)
        self.key_show.toggled.connect(
            lambda on: (
                self.key_edit.setEchoMode(QLineEdit.Normal if on else QLineEdit.Password),
                self.key_show.setText("Hide" if on else "Show"),
            )
        )
        row.addWidget(self.key_show)
        fk.addLayout(row)
        row2 = QHBoxLayout()
        self.key_remember = QCheckBox("Remember in Keychain")
        self.key_remember.setChecked(keystore.keychain_available())
        self.key_remember.setEnabled(keystore.keychain_available())
        self.key_remember.setToolTip("Stored in the OS keychain, never in a plain file")
        row2.addWidget(self.key_remember)
        self.key_save_btn = QPushButton("Save && test")
        self.key_save_btn.clicked.connect(self._apply_key)
        row2.addWidget(self.key_save_btn)
        self.key_test_btn = QPushButton("Test")
        self.key_test_btn.setToolTip("Checks the key and model access (no image is generated)")
        self.key_test_btn.clicked.connect(self._test_key)
        row2.addWidget(self.key_test_btn)
        self.key_forget_btn = QPushButton("Forget")
        self.key_forget_btn.clicked.connect(self._forget_key)
        row2.addWidget(self.key_forget_btn)
        fk.addLayout(row2)
        self.key_status = QLabel()
        self.key_status.setWordWrap(True)
        self.key_status.setTextInteractionFlags(Qt.TextBrowserInteraction)  # selectable + links
        fk.addWidget(self.key_status)
        lay.addWidget(gk)

        form = QFormLayout()
        self.image_combo = QComboBox()
        self.image_combo.currentIndexChanged.connect(self._on_image_changed)
        form.addRow("Image", self.image_combo)
        self.target_edit = QLineEdit()
        self.target_edit.setPlaceholderText("e.g. nuclei / mitochondria / every cell")
        self.target_edit.returnPressed.connect(self.run)
        form.addRow("Segment", self.target_edit)
        self.context_edit = QLineEdit()
        self.context_edit.setPlaceholderText("optional: e.g. confocal fluorescence, DAPI")
        form.addRow("Context", self.context_edit)
        self.mode_combo = QComboBox()
        self.mode_combo.addItems(MODES)
        self.mode_combo.setToolTip(
            "binary: white-on-black mask\n"
            "instances: colour-coded map, one label per object\n"
            "cutout: transparent extraction, mask from alpha\n"
            "overlay: target painted green on the unchanged image\n"
            "auto (recommended): segment what you name; look-alike structures are found\n"
            "   automatically and painted as helper classes so they stay out of your target.\n"
            "classes: several classes at once, each its own colour on black.\n"
            "   Write them comma-separated in 'Segment'. Giving look-alike structures their own\n"
            "   class keeps them out of the one you care about."
        )
        self.mode_combo.currentTextChanged.connect(self._on_mode_changed)
        form.addRow("Mode", self.mode_combo)
        self.points_combo = QComboBox()
        self.shapes_combo = QComboBox()
        form.addRow("Points prompt", self.points_combo)
        form.addRow("Box prompt", self.shapes_combo)
        lay.addLayout(form)

        g3 = QGroupBox("Slices (3D / nD)")
        f3 = QFormLayout(g3)
        self.scope_combo = QComboBox()
        self.scope_combo.addItems(SCOPES)
        self.scope_combo.currentTextChanged.connect(self._update_estimate)
        f3.addRow("Scope", self.scope_combo)
        self.axis_spin = QSpinBox()
        self.axis_spin.setToolTip("Data axis to step through (the others are the 2D plane / fixed)")
        self.axis_spin.valueChanged.connect(self._update_estimate)
        f3.addRow("Slice axis", self.axis_spin)
        rng = QHBoxLayout()
        self.from_spin, self.to_spin = QSpinBox(), QSpinBox()
        for s in (self.from_spin, self.to_spin):
            s.setMaximum(1_000_000)
            s.valueChanged.connect(self._update_estimate)
            rng.addWidget(s)
        f3.addRow("Range (from, to)", rng)
        self.stride_spin = QSpinBox()
        self.stride_spin.setRange(1, 1000)
        self.stride_spin.setToolTip("Send every N-th slice; interpolate the rest")
        self.stride_spin.valueChanged.connect(self._update_estimate)
        f3.addRow("Every N-th slice", self.stride_spin)
        self.link_check = QCheckBox("Link object ids through slices")
        self.link_check.setChecked(True)
        f3.addRow(self.link_check)
        self.vote_edit = QLineEdit()
        self.vote_edit.setPlaceholderText("e.g. mitochondria, lysosome")
        self.vote_edit.setToolTip(
            "Classes / auto mode: target classes that are compact objects get a 3D object vote "
            "over the slices sent (each 3D object takes its majority class)"
        )
        f3.addRow("3D object vote", self.vote_edit)
        self.workers_spin = QSpinBox()
        self.workers_spin.setRange(1, 32)
        self.workers_spin.setValue(4)
        f3.addRow("Parallel requests", self.workers_spin)
        lay.addWidget(g3)
        self.slice_group = g3

        gp = QGroupBox("Post-processing")
        fp = QFormLayout(gp)
        self.minsize_spin = QSpinBox()
        self.minsize_spin.setRange(0, 1_000_000)
        self.minsize_spin.setValue(20)
        fp.addRow("Min object size (px)", self.minsize_spin)
        self.stretch_check = QCheckBox("Stretch contrast (1–99.8 % of non-zero pixels)")
        self.stretch_check.setToolTip(
            "Instead of the layer's contrast limits, stretch each slice to the 1-99.8 percentile "
            "range of its non-zero pixels before sending (helps low-contrast 8-bit EM)"
        )
        fp.addRow(self.stretch_check)
        self.fill_check = QCheckBox("Fill holes")
        self.fill_check.setChecked(False)  # off, as in the command-line tool and the paper
        fp.addRow(self.fill_check)
        self.split_check = QCheckBox("Split connected components into labels")
        fp.addRow(self.split_check)
        self.helper_check = QCheckBox("Also show auto helper classes as a layer")
        self.helper_check.setToolTip("auto mode: the look-alike classes the model painted to keep them out of the target")
        fp.addRow(self.helper_check)
        lay.addWidget(gp)

        gc = QGroupBox("Custom prompt")
        gc.setCheckable(True)
        gc.setChecked(False)
        gc.setToolTip(CUSTOM_TIP)
        fc = QVBoxLayout(gc)
        self.edit_neon_check = QCheckBox("Edit Neon's prompt before painting")
        self.edit_neon_check.setToolTip(
            "auto mode: press 'Ask Gemini (Neon) to write it', edit the prompt here, then press Segment.\n"
            "The helper classes and colours shown above the box are kept; keep every colour in the prompt."
        )
        self.edit_neon_check.toggled.connect(self._on_edit_neon_toggled)
        fc.addWidget(self.edit_neon_check)
        self.colour_label = QLabel()
        self.colour_label.setWordWrap(True)
        self.colour_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        fc.addWidget(self.colour_label)
        self.custom_edit = QPlainTextEdit()
        self.custom_edit.setPlaceholderText(
            "Press 'Load built-in prompt' for a starting point. {target}, {context} and {classes} are filled in."
        )
        self.custom_edit.setMinimumHeight(90)
        fc.addWidget(self.custom_edit)
        crow = QHBoxLayout()
        self.rewrite_btn = QPushButton("Ask Gemini (Neon) to write it")
        self.rewrite_btn.setToolTip(
            "Like the Gemini app: a Gemini chat model looks at the current slice and your request\n"
            "(Segment / Context / text in this box, any language) and writes the prompt.\n"
            "Done once; the same prompt is then used for every slice. Review it before running."
        )
        self.rewrite_btn.clicked.connect(self._ask_rewrite)
        crow.addWidget(self.rewrite_btn)
        self.custom_fill_btn = QPushButton("Load built-in prompt")
        self.custom_fill_btn.clicked.connect(self._load_builtin_prompt)
        crow.addWidget(self.custom_fill_btn)
        fc.addLayout(crow)
        self.rewrite_status = QLabel()
        self.rewrite_status.setWordWrap(True)
        self.rewrite_status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        fc.addWidget(self.rewrite_status)
        gc.toggled.connect(self._refresh_prompt_box)
        for w in gc.findChildren(QWidget):
            w.setVisible(False)
        self.custom_group = gc
        lay.addWidget(gc)

        ga = QGroupBox("Model / API")
        ga.setCheckable(True)
        ga.setChecked(False)
        fa = QFormLayout(ga)
        self.model_edit = QLineEdit(DEFAULT_MODEL)
        fa.addRow("Model", self.model_edit)
        self.project_edit = QLineEdit(os.environ.get("BANANA_GCP_PROJECT", ""))
        self.project_edit.setPlaceholderText("optional: GCP project (Gemini for business)")
        self.project_edit.textChanged.connect(lambda *_: (setattr(self, "_backend", None), self._refresh_key_ui()))
        fa.addRow("Project", self.project_edit)
        self.size_combo = QComboBox()
        self.size_combo.addItems(["1K", "2K", "4K"])
        self.size_combo.setToolTip("Output mask resolution. Larger = finer edges, slower, costlier.")
        fa.addRow("Output size", self.size_combo)
        self.thinking_combo = QComboBox()
        self.thinking_combo.addItems(["Default", "high"])
        self.thinking_combo.setCurrentText("high")  # as in the command-line tool and the paper
        self.thinking_combo.setToolTip(
            "How much the model reasons before drawing.\n"
            "Default: model's own setting (not sent).\n"
            "high: may help fine structures; slower and costlier.\n"
            "If the model rejects it, BananaSeg falls back to Default automatically."
        )
        fa.addRow("Thinking", self.thinking_combo)
        self.chat_model_edit = QLineEdit("gemini-4-neon")
        self.chat_model_edit.setToolTip(
            "Gemini chat model used by 'Ask Gemini to write it' (Gemini 4 Neon = the Gemini app's model).\n"
            "If your key cannot use it, the newest available Flash model is used instead.\n"
            "auto = pick automatically."
        )
        fa.addRow("Prompt writer", self.chat_model_edit)
        self.log_check = QCheckBox("Save every request (input, prompt, raw output)")
        self.log_check.setChecked(True)
        self.log_check.setToolTip("Saved under ~/BananaSeg_logs/<session>/ — useful for checking and for papers")
        fa.addRow(self.log_check)
        self.raw_check = QCheckBox("Show raw model output as a layer (single slice)")
        self.raw_check.setChecked(True)
        fa.addRow(self.raw_check)
        ga.toggled.connect(lambda on: [w.setVisible(on) for w in ga.findChildren(QWidget)])
        for w in ga.findChildren(QWidget):
            w.setVisible(False)
        lay.addWidget(ga)

        self.estimate_label = QLabel()
        lay.addWidget(self.estimate_label)
        btns = QHBoxLayout()
        self.run_btn = QPushButton("Segment")
        self.run_btn.clicked.connect(self.run)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._abort.set)
        btns.addWidget(self.run_btn)
        btns.addWidget(self.cancel_btn)
        lay.addLayout(btns)
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        lay.addWidget(self.progress_bar)
        # what the running job is doing now, with the elapsed time (shown only while running)
        self.stage_label = QLabel()
        self.stage_label.setWordWrap(True)
        self.stage_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.stage_label.setVisible(False)
        lay.addWidget(self.stage_label)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)  # copy errors
        lay.addWidget(self.status_label)
        lay.addStretch()

    # ------------------------------------------------------------------ layer helpers

    def _layers_of(self, kind: str):
        return [ly for ly in self.viewer.layers if type(ly).__name__ == kind]

    def _refresh_layers(self, *_):
        def fill(combo, names, none=False):
            cur = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            if none:
                combo.addItem("(none)")
            combo.addItems(names)
            if cur in names:
                combo.setCurrentText(cur)
            combo.blockSignals(False)

        fill(self.image_combo, [ly.name for ly in self._layers_of("Image") if not ly.metadata.get("bananaseg_raw")])
        fill(self.points_combo, [ly.name for ly in self._layers_of("Points")], none=True)
        fill(self.shapes_combo, [ly.name for ly in self._layers_of("Shapes")], none=True)
        self._on_image_changed()

    def _select_active_image(self, event=None):
        ly = self.viewer.layers.selection.active
        if ly is not None and type(ly).__name__ == "Image" and not ly.metadata.get("bananaseg_raw"):
            self.image_combo.setCurrentText(ly.name)

    def _layer(self, combo):
        name = combo.currentText()
        return self.viewer.layers[name] if name and name in self.viewer.layers else None

    @property
    def image_layer(self):
        return self._layer(self.image_combo)

    def _spatial_ndim(self, layer) -> int:
        return layer.data[0].ndim - int(layer.rgb) if layer.multiscale else layer.ndim

    def _data(self, layer):
        return layer.data[0] if layer.multiscale else layer.data

    def _on_image_changed(self, *_):
        layer = self.image_layer
        nd = self._spatial_ndim(layer) if layer is not None else 2
        is_nd = nd >= 3
        self.slice_group.setEnabled(is_nd)
        if is_nd:
            self.axis_spin.setRange(0, nd - 3)
            self.axis_spin.setValue(nd - 3)
        self._update_estimate()

    def _plan_key(self, settings=None):
        from ._segment import parse_classes

        layer = self.image_layer
        return (layer.name if layer is not None else None,
                tuple(t.lower() for t in parse_classes(self.target_edit.text())), self.context_edit.text().strip())

    def _planned_helpers(self) -> list:
        """Helper classes Neon listed for the current image, targets and context (auto mode), or []."""
        plan = getattr(self, "_plan", None)
        return list(plan[1]) if plan and plan[0] == self._plan_key() else []

    def _remember_plan(self, key, settings):
        """Keep the helpers of an auto run and show the colour of each class (worker thread)."""
        from . import _imageio as io
        from ._segment import all_classes, class_assignments, parse_classes

        self._plan = (key, list(settings.helper_classes))
        n_t = len(parse_classes(settings.target))
        self._sig.auto_colours.emit("Colours: " + " · ".join(
            f"<span style='color:{hx}'>■</span> {hx} {html.escape(c)} ({'target' if i < n_t else 'helper'})"
            for i, (c, _, hx) in enumerate(class_assignments(all_classes(settings)))))

    def _refresh_prompt_box(self, *_):
        on = self.custom_group.isChecked()
        auto = self.mode_combo.currentText() == "auto"
        for w in self.custom_group.findChildren(QWidget):
            w.setVisible(on)
        self.edit_neon_check.setVisible(on and auto)
        self.colour_label.setVisible(on and auto and bool(self.colour_label.text()))

    def _on_edit_neon_toggled(self, on: bool):
        auto = self.mode_combo.currentText() == "auto"
        self.custom_edit.setReadOnly(auto and not on)
        self.custom_group.setTitle(
            ("Prompt (auto: Neon's, editable)" if on else "Prompt (auto: written by Neon, read-only)")
            if auto else "Custom prompt")

    def _on_mode_changed(self, mode):
        auto = mode == "auto"
        if auto != (getattr(self, "_prev_mode", "auto") == "auto"):
            # the box shows Neon's prompt in auto mode: keep the user's own text aside meanwhile
            if auto:
                self._user_prompt = self.custom_edit.toPlainText()
                self.custom_edit.setPlainText("")
            else:
                self.custom_edit.setPlainText(getattr(self, "_user_prompt", ""))
            self.custom_group.setChecked(False)
        self._prev_mode = mode
        if not auto:
            self.edit_neon_check.setChecked(False)
            self._sig.auto_colours.emit("")
        self.custom_fill_btn.setEnabled(not auto)
        self._refresh_prompt_box()
        self._on_edit_neon_toggled(self.edit_neon_check.isChecked())
        self.split_check.setEnabled(mode not in ("instances", "classes", "auto"))
        self.link_check.setEnabled(mode not in ("classes", "auto"))
        self.helper_check.setEnabled(mode == "auto")
        self.target_edit.setPlaceholderText(
            "e.g. endoplasmic reticulum, mitochondria (including outer membrane), nucleus"
            if mode == "classes"
            else "e.g. endoplasmic reticulum  (several: comma-separated)"
            if mode == "auto"
            else "e.g. nuclei / mitochondria / every cell"
        )
        self._update_estimate()

    def _current_index(self, layer) -> tuple[int, ...]:
        """Current viewer position in the layer's data coordinates (rounded)."""
        nd = self._spatial_ndim(layer)
        pos = layer.world_to_data(self.viewer.dims.point[-nd:])
        shape = self._data(layer).shape[:nd]
        return tuple(int(np.clip(round(p), 0, s - 1)) for p, s in zip(pos, shape))

    def _slice_indices(self, layer) -> list[int]:
        nd = self._spatial_ndim(layer)
        if nd < 3 or self.scope_combo.currentText() == SCOPES[0]:
            return [self._current_index(layer)[self.axis_spin.value()] if nd >= 3 else 0]
        n = self._data(layer).shape[self.axis_spin.value()]
        if self.scope_combo.currentText() == SCOPES[1]:
            return list(range(n))
        a, b = sorted((self.from_spin.value(), self.to_spin.value()))
        return list(range(max(0, a), min(n - 1, b) + 1))

    def _update_estimate(self, *_):
        layer = self.image_layer
        if layer is None:
            self.estimate_label.setText("Add an image layer.")
            return
        idx = self._slice_indices(layer)
        n = len(idx[:: self.stride_spin.value()]) + (
            1 if len(idx) > 1 and (len(idx) - 1) % self.stride_spin.value() else 0
        )
        self.estimate_label.setText(f"{n} model call(s) for {len(idx)} slice(s)")

    def _visual_prompts(self, layer, axis: int, fixed: tuple[int, ...]) -> dict[int, SlicePrompts]:
        """Collect points / rectangles, mapped into image data coordinates, per slice."""
        nd = self._spatial_ndim(layer)
        lead = [d for d in range(nd - 2) if d != axis]

        def to_img(src, coords):
            coords = np.atleast_2d(coords)
            w = np.array([src.data_to_world(c) for c in coords])
            if w.shape[1] < nd:  # 2D annotations on an nD image: assume current position
                cur = self.viewer.dims.point[-nd:]
                w = np.hstack([np.tile(cur[: nd - w.shape[1]], (len(w), 1)), w])
            return np.array([layer.world_to_data(c[-nd:]) for c in w])

        def place(c):
            if any(round(c[d]) != fixed[d] for d in lead):
                return None
            return int(round(c[axis])) if nd >= 3 else 0

        out: dict[int, SlicePrompts] = {}
        pts = self._layer(self.points_combo)
        if pts is not None and len(pts.data):
            for c in to_img(pts, pts.data):
                z = place(c)
                if z is not None:
                    sp = out.setdefault(z, SlicePrompts(points=np.empty((0, 2))))
                    sp.points = np.vstack([sp.points, c[-2:]])
        shp = self._layer(self.shapes_combo)
        if shp is not None:
            for verts, kind in zip(shp.data, shp.shape_type):
                if kind not in ("rectangle", "polygon"):
                    continue
                c = to_img(shp, verts)
                z = place(c[0])
                if z is not None:
                    sp = out.setdefault(z, SlicePrompts())
                    (r0, c0), (r1, c1) = c[:, -2:].min(0), c[:, -2:].max(0)
                    sp.boxes = (sp.boxes or []) + [(r0, c0, r1, c1)]
        return out

    # ------------------------------------------------------------------ backend

    def _get_backend(self):
        if os.environ.get("NAPARI_BANANA_MOCK"):
            key = ("mock",)
            make = lambda: MockBackend(delay=0.2)  # noqa: E731
        else:
            model = self.model_edit.text().strip() or DEFAULT_MODEL
            api_key = self._api_key
            project = self.project_edit.text().strip() or None
            thinking = None if self.thinking_combo.currentText() == "Default" else self.thinking_combo.currentText()
            key = (model, api_key, project, thinking)
            make = lambda: GeminiBackend(  # noqa: E731
                model=model, api_key=api_key, project=project, thinking_level=thinking
            )
        if self._backend is None or self._backend_key != key:
            self._backend = CachedBackend(make())
            self._backend_key = key
        self._backend.log_dir = self._log_dir() if self.log_check.isChecked() else None
        return self._backend

    # ------------------------------------------------------------------ API key

    def _refresh_key_ui(self):
        if os.environ.get("NAPARI_BANANA_MOCK"):
            self.key_status.setText("Mock backend (NAPARI_BANANA_MOCK=1): no key needed.")
        elif self._api_key:
            where = "Keychain" if self._key_source == "keychain" else (self._key_source or "this session")
            self.key_status.setText(f"Key set (from {where}): …{self._api_key[-4:]}")
        elif self.project_edit.text().strip():
            self.key_status.setText("Using Google Cloud project credentials (no key needed).")
        else:
            self.key_status.setText(
                "<span style='color:#e8a33d'>No key yet.</span> Get one at "
                "<a href='https://aistudio.google.com/apikey'>aistudio.google.com/apikey</a>, "
                "paste it above, then <b>Save & test</b>."
            )
            self.key_status.setOpenExternalLinks(True)
        self.key_forget_btn.setEnabled(self._key_source == "keychain" or bool(self._api_key))
        self.key_test_btn.setEnabled(bool(self._api_key) or bool(self.project_edit.text().strip()))

    def _apply_key(self):
        key = self.key_edit.text().strip()
        if not key:
            self.key_status.setText("Paste a key first.")
            return
        self._api_key, self._key_source = key, "this session"
        if self.key_remember.isChecked():
            try:
                keystore.save_api_key(key)
                self._key_source = "keychain"
            except Exception as e:
                self.key_status.setText(f"Could not save to Keychain ({e}); using it for this session.")
        self.key_edit.clear()
        self._backend = None
        self._refresh_key_ui()
        self._test_key()

    def _forget_key(self):
        keystore.delete_api_key()
        self._api_key, self._key_source = keystore.load_api_key()  # may fall back to env
        self._backend = None
        self._refresh_key_ui()

    def _test_key(self):
        try:
            backend = self._get_backend()
        except Exception as e:
            self._on_key_checked(False, str(e))
            return
        inner = backend.inner
        if not hasattr(inner, "check"):
            self._on_key_checked(True, "mock")
            return
        self.key_status.setText("Testing…")
        self.key_test_btn.setEnabled(False)

        def work():
            try:
                self._sig.key_checked.emit(True, inner.check())
            except Exception as e:
                self._sig.key_checked.emit(False, str(e))

        threading.Thread(target=work, daemon=True).start()

    def _on_key_checked(self, ok: bool, msg: str):
        self._refresh_key_ui()
        prefix = self.key_status.text() + "<br>" if ok else ""
        self.key_status.setText(
            prefix + (f"<span style='color:#4caf50'>✓ Connected: {msg}</span>" if ok
                      else f"<span style='color:#e57373'>✗ {html.escape(msg)}</span>")
        )

    # ------------------------------------------------------------------ run

    def settings(self) -> SegmentationSettings:
        return SegmentationSettings(
            target=self.target_edit.text(),
            mode=self.mode_combo.currentText(),
            context=self.context_edit.text(),
            split_components=self.split_check.isChecked(),
            min_size=self.minsize_spin.value(),
            fill_holes=self.fill_check.isChecked(),
            image_size=self.size_combo.currentText(),
            # auto mode writes its own prompt: the box only shows it, unless "Edit Neon's prompt" is ticked
            custom_prompt=(self.custom_edit.toPlainText()
                           if self.custom_group.isChecked()
                           and (self.mode_combo.currentText() != "auto" or self.edit_neon_check.isChecked()) else ""),
            helper_classes=self._planned_helpers() if self.mode_combo.currentText() == "auto" else [],
            stretch=(1.0, 99.8) if self.stretch_check.isChecked() else None,
        )

    def _contrast(self, layer):
        """Contrast limits sent with a slice: the layer's, unless the stretch option is on."""
        return None if (layer.rgb or self.stretch_check.isChecked()) else layer.contrast_limits

    def run(self):
        if self._running:
            return
        layer = self.image_layer
        if layer is None:
            self._status("No image layer selected.")
            return
        nd = self._spatial_ndim(layer)
        axis = self.axis_spin.value() if nd >= 3 else 0
        fixed = self._current_index(layer) if nd >= 3 else ()
        prompts = self._visual_prompts(layer, axis, fixed)
        settings = self.settings()
        from ._segment import custom_prompt_problem

        problem = custom_prompt_problem(settings)
        if problem:
            self._status(f"Custom prompt: {problem}")
            return
        if settings.mode in ("classes", "auto") and not settings.target.strip() and not settings.custom_prompt.strip():
            self._status("Classes mode: list the classes in 'Segment', comma-separated "
                         "(e.g. endoplasmic reticulum, mitochondria, nucleus).")
            return
        if not settings.target.strip() and not prompts and not settings.custom_prompt.strip():
            self._status("Type what to segment, or add point / box prompts.")
            return
        indices = self._slice_indices(layer)
        if not settings.target.strip() and not settings.custom_prompt.strip():  # marker-only: just the slices that have markers
            indices = [z for z in indices if z in prompts]
            if not indices:
                self._status("No point / box prompts on the selected slice(s).")
                return
        try:
            backend = self._get_backend()
        except Exception as e:
            self._status(f"<b>Backend error:</b> {html.escape(str(e))}")
            return

        stride = self.stride_spin.value() if len(indices) > 1 else 1
        n_calls = len(set(indices[::stride]) | {indices[-1]} | (set(prompts) & set(indices)))
        if n_calls > CONFIRM_ABOVE:
            ans = QMessageBox.question(
                self,
                "Many API calls",
                f"This will send {n_calls} requests to {backend.inner.model}. Continue?",
            )
            if ans != QMessageBox.Yes:
                return

        data = self._data(layer)
        if nd >= 3:
            sl = [fixed[d] if d < nd - 2 else slice(None) for d in range(nd)]
            sl[axis] = slice(None)
            volume = data[tuple(sl)]  # (Z, Y, X[, C]); lazy for dask/zarr
        else:
            volume = data[None]
        contrast = self._contrast(layer)

        job = dict(layer=layer, nd=nd, axis=axis, fixed=fixed, indices=indices, settings=settings)
        self._abort.clear()
        self._set_running(True, n_calls)
        self._status(f"Segmenting {len(indices)} slice(s) with {n_calls} call(s)…")

        helper_png = self._slice_png(layer) if settings.mode == "auto" else None
        plan_key = self._plan_key()
        chat_model = self.chat_model_edit.text().strip() or "gemini-4-neon"
        log_dir = self._log_dir() if self.log_check.isChecked() else None

        n_slices = len(indices)
        painting = (f"the image model ({backend.inner.model}) is repainting "
                    + ("the image" if n_slices == 1 else f"{n_slices} slices")
                    + "; this usually takes 1–3 min per slice")

        def work():
            errors: list[str] = []
            stage = self._sig.stage.emit
            try:
                if settings.mode == "auto":
                    stage(f"Step 1/3: the chat model ({chat_model}) is listing look-alike structures…")
                    settings.helper_classes, job["helper_note"] = self._resolve_helpers(
                        backend, layer, settings, helper_png, chat_model, log_dir
                    )
                    self._remember_plan(plan_key, settings)
                    found = "Look-alike classes: " + html.escape(", ".join(settings.helper_classes))
                    if not settings.custom_prompt.strip():  # user's own prompt wins
                        stage(f"Step 2/3: the chat model is writing the instruction…<br>{found}")
                        text, note = self._resolve_auto_prompt(
                            backend, layer, settings, helper_png, chat_model, log_dir
                        )
                        job["prompt_note"] = note
                        if text:
                            settings.custom_prompt = text
                            self._sig.auto_prompt.emit(text)
                    else:
                        job["prompt_note"] = "your Custom prompt"
                    stage(f"Step 3/3: {painting}…<br>{found}<br>Instruction: in the Custom prompt box.")
                else:
                    stage(painting[0].upper() + painting[1:] + "…")
                if len(indices) == 1:
                    z = indices[0]
                    raw: dict = {}
                    lab = segment_slice(
                        backend, np.asarray(volume[z]), settings, prompts.get(z), contrast, raw=raw
                    )
                    self._sig.progress.emit(1, 1)
                    result = {z: lab}
                    job["raw"] = raw
                else:
                    vol = segment_volume(
                        backend,
                        volume,
                        settings,
                        indices=indices,
                        stride=stride,
                        workers=self.workers_spin.value(),
                        contrast_limits=contrast,
                        prompts=prompts,
                        link=self.link_check.isChecked() and settings.mode not in ("classes", "auto"),
                        vote_classes=self._vote_ids(settings),
                        progress=self._sig.progress.emit,
                        should_abort=self._abort.is_set,
                        errors=errors,
                    )
                    result = {z: vol[z] for z in indices}
                self._sig.finished.emit((job, result, errors))
            except Exception as e:
                self._sig.failed.emit(f"{type(e).__name__}: {e}")

        threading.Thread(target=work, daemon=True).start()

    def _vote_ids(self, settings) -> list[int]:
        """1-based target ids named in the 3D object vote field (unknown names are ignored)."""
        if settings.mode not in ("classes", "auto"):
            return []
        targets = [t.lower() for t in parse_classes(settings.target)]
        return [targets.index(n.lower()) + 1 for n in parse_classes(self.vote_edit.text()) if n.lower() in targets]

    def _set_running(self, on: bool, total: int = 0):
        self._running = on
        self.run_btn.setEnabled(not on)
        self.cancel_btn.setEnabled(on)
        self.progress_bar.setVisible(on)
        self.stage_label.setVisible(on)
        if on:
            # one request: no count to show, so a busy bar; several: slices done / total
            self.progress_bar.setRange(0, 0 if total <= 1 else total)
            self.progress_bar.setValue(0)
            self._t0 = time.monotonic()
            self._stage_text = "Starting…"
            self._show_stage()
            self._tick_timer.start()
        else:
            self._tick_timer.stop()

    def _on_stage(self, text: str):
        self._stage_text = text
        self._show_stage()

    def _show_stage(self):
        s = int(time.monotonic() - self._t0)
        self.stage_label.setText(f"{self._stage_text}<br><i>Elapsed {s // 60}:{s % 60:02d}</i>")

    def _on_progress(self, done, total):
        if total > 1:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(done)

    def _on_failed(self, msg):
        self._set_running(False)
        self._status(f"<b>Failed:</b> {html.escape(msg)}")

    def _on_finished(self, payload):
        job, result, errors = payload
        self._set_running(False)
        out = self._write_labels(job, result)
        raw = job.get("raw")
        if raw and self.raw_check.isChecked():
            layer, nd = job["layer"], job["nd"]
            name = f"raw output [{layer.name}]"
            if name in self.viewer.layers:
                self.viewer.layers.remove(name)
            self.viewer.add_image(
                raw["rgba"][..., :3],
                name=name,
                rgb=True,
                scale=layer.scale[nd - 2 : nd],
                translate=layer.translate[nd - 2 : nd],
                opacity=0.6,
                visible=True,
                metadata={"bananaseg_raw": True},
            )
            self.viewer.layers.selection.active = out
        b = self._backend
        msg = f"Done → <b>{out.name}</b>. API calls: {b.calls}, cache hits: {b.hits} (session)."
        if b.log_dir:
            msg += f"<br>Requests saved in: {html.escape(str(b.log_dir))}"
        if job["settings"].mode == "auto":
            from ._segment import all_classes, parse_classes

            n_t = len(parse_classes(job["settings"].target))
            helpers = all_classes(job["settings"])[n_t:]
            msg += (
                f"<br>Auto helper classes ({html.escape(job.get('helper_note', ''))}): "
                f"{html.escape(', '.join(helpers))}"
                f"<br>Prompt: {html.escape(job.get('prompt_note', ''))} (shown in Custom prompt box)"
            )
        elif job["settings"].custom_prompt.strip():
            msg += "<br>Used <b>Custom prompt</b>."
        if job["settings"].mode == "classes":
            from ._segment import class_assignments, parse_classes

            msg += "<br>Labels: " + ", ".join(
                f"{i + 1} = {html.escape(c)} ({name})"
                for i, (c, name, _) in enumerate(class_assignments(parse_classes(job["settings"].target)))
            )
        requested = self.thinking_combo.currentText()
        if requested != "Default" and getattr(b.inner, "thinking_level", requested) is None:
            msg += f"<br>Thinking '{requested}' is not supported by this model: used Default."
        if self._abort.is_set():
            msg += " Cancelled: remaining slices were skipped/interpolated."
        if errors:
            msg += f"<br><b>{len(errors)} slice(s) failed</b>: " + html.escape("; ".join(errors[:3]))
        self._status(msg)

    def _write_labels(self, job, result: dict[int, np.ndarray]):
        from ._segment import all_classes, parse_classes

        s = job["settings"]
        if s.mode == "auto":
            n_t = max(1, len(parse_classes(s.target)))
            targets = {z: np.where(lab <= n_t, lab, 0) for z, lab in result.items()}
            out = self._write_layer(job, targets, f"{s.target.strip()} [{job['layer'].name}]",
                                    classes=parse_classes(s.target), semantic=True)
            helpers = all_classes(s)[n_t:]
            if self.helper_check.isChecked() and helpers:
                hl = {z: np.where(lab > n_t, lab - n_t, 0) for z, lab in result.items()}
                self._write_layer(job, hl, f"helpers [{job['layer'].name}]", classes=helpers,
                                  semantic=True, first_palette_index=n_t)
            return out
        if s.mode == "classes":
            return self._write_layer(job, result, f"classes [{job['layer'].name}]",
                                     classes=parse_classes(s.target), semantic=True)
        base = s.target.strip() or ("custom" if s.custom_prompt.strip() else "marked")
        semantic = s.mode != "instances" and not s.split_components
        return self._write_layer(job, result, f"{base} [{job['layer'].name}]", semantic=semantic)

    def _write_layer(self, job, result, name, classes=None, semantic=True, first_palette_index=0):
        layer, nd, axis, fixed = job["layer"], job["nd"], job["axis"], job["fixed"]
        shape = self._data(layer).shape[:nd]
        if name in self.viewer.layers and getattr(self.viewer.layers[name], "data", None) is not None and \
                self.viewer.layers[name].data.shape == shape:
            out = self.viewer.layers[name]
        else:
            out = self.viewer.add_labels(
                np.zeros(shape, np.int32),
                name=name,
                scale=layer.scale[:nd],
                translate=layer.translate[:nd],
                affine=layer.affine,
            )

        if classes and (len(classes) > 1 or first_palette_index):
            self._apply_class_colors(out, classes, first_palette_index)
        elif classes:
            out.metadata["bananaseg_classes"] = {1: classes[0]}
        data = out.data
        offset = 0 if semantic else int(data.max())
        for z, lab in result.items():
            lab = lab.astype(data.dtype, copy=False)
            if offset:
                lab = np.where(lab > 0, lab + offset, 0).astype(data.dtype)
            if nd >= 3:
                idx = [fixed[d] if d < nd - 2 else slice(None) for d in range(nd)]
                idx[axis] = z
                data[tuple(idx)] = lab
            else:
                data[...] = lab
        out.refresh()
        return out

    def _slice_png(self, layer) -> bytes:
        from . import _imageio as io

        nd = self._spatial_ndim(layer)
        data = self._data(layer)
        if nd >= 3:
            idx = list(self._current_index(layer)[: nd - 2]) + [slice(None), slice(None)]
            plane = np.asarray(data[tuple(idx)])
        else:
            plane = np.asarray(data)
        contrast = self._contrast(layer)
        return io.prepare(io.to_rgb_uint8(plane, contrast, stretch=(1.0, 99.8) if self.stretch_check.isChecked() else None), max_side=1536).png

    def _resolve_helpers(self, backend, layer, settings, png, chat_model, log_dir):
        """Helper classes for auto mode: cached per (image, targets, context); runs in a worker thread."""
        from ._segment import FALLBACK_HELPER, parse_classes

        targets = parse_classes(settings.target)
        key = (layer.name, tuple(t.lower() for t in targets), settings.context.strip())
        cache = self.__dict__.setdefault("_helper_cache", {})
        if key in cache:
            return cache[key]
        if not hasattr(backend.inner, "propose_helpers"):
            result = ([FALLBACK_HELPER], "generic helper (no chat model)")
        else:
            try:
                helpers, used = backend.inner.propose_helpers(png, targets, settings.context, chat_model)
                result = (helpers or [FALLBACK_HELPER], f"by {used}" if helpers else f"{used} found none: generic helper")
            except Exception as e:
                result = ([FALLBACK_HELPER], f"generic helper ({type(e).__name__}: {e})")
        if log_dir is not None:
            import json

            log_dir.mkdir(parents=True, exist_ok=True)
            stamp = time.strftime("%H%M%S") + f"-{time.time_ns() % 10**9:09d}"
            (log_dir / f"helpers_{stamp}_image.png").write_bytes(png)
            (log_dir / f"helpers_{stamp}.json").write_text(
                json.dumps({"targets": targets, "context": settings.context, "helpers": result[0],
                            "note": result[1], "time": time.strftime("%Y-%m-%d %H:%M:%S")},
                           ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        cache[key] = result
        return result

    def _resolve_auto_prompt(self, backend, layer, settings, png, chat_model, log_dir):
        """auto mode: Neon writes the multi-class prompt (targets + helpers); cached. Worker thread.

        Returns (prompt or "", note). "" means: use the built-in template.
        """
        from ._rewrite import build_request
        from ._segment import all_classes

        classes = all_classes(settings)
        key = (layer.name, tuple(c.lower() for c in classes), settings.context.strip())
        cache = self.__dict__.setdefault("_auto_prompt_cache", {})
        if key in cache:
            return cache[key]
        if not hasattr(backend.inner, "write_prompt"):
            return "", "built-in template"
        request = build_request(settings.target, settings.context, "")
        try:
            text, used = backend.inner.write_prompt(png, request, "classes", chat_model, classes=classes)
            result = (text, f"written by {used}")
            ok = True
        except Exception as e:
            result = ("", f"built-in template ({type(e).__name__}: {e})")
            text, used, ok = str(e), "", False
        if log_dir is not None:
            self._save_rewrite_log(log_dir, png, request, "classes", chat_model, used, ok, text, classes)
        cache[key] = result
        return result

    def _ask_rewrite(self):
        from . import _imageio as io
        from ._rewrite import build_request
        from ._segment import parse_classes

        layer = self.image_layer
        if layer is None:
            self.rewrite_status.setText("No image layer selected.")
            return
        s = self.settings()
        if s.mode in ("auto", "classes") and not parse_classes(s.target):
            self.rewrite_status.setText(
                f"{s.mode} mode: write the target(s) in 'Segment' first (e.g. endoplasmic reticulum)."
            )
            return
        try:
            # auto: the box holds Neon's own prompt, not a request
            request = build_request(s.target, s.context, "" if s.mode == "auto" else self.custom_edit.toPlainText())
            backend = self._get_backend()
        except Exception as e:
            self.rewrite_status.setText(f"<span style='color:#e57373'>✗ {html.escape(str(e))}</span>")
            return

        nd = self._spatial_ndim(layer)
        data = self._data(layer)
        if nd >= 3:
            idx = list(self._current_index(layer)[: nd - 2]) + [slice(None), slice(None)]
            plane = np.asarray(data[tuple(idx)])
        else:
            plane = np.asarray(data)
        contrast = self._contrast(layer)
        png = io.prepare(io.to_rgb_uint8(plane, contrast, stretch=(1.0, 99.8) if self.stretch_check.isChecked() else None), max_side=1536).png
        chat_model = self.chat_model_edit.text().strip() or "gemini-4-neon"

        plan_key = self._plan_key()
        self.rewrite_btn.setEnabled(False)
        self.rewrite_status.setText("Gemini is looking at the current slice and writing the prompt…")

        log_dir = self._log_dir() if self.log_check.isChecked() else None

        def work():
            try:
                mode, classes = s.mode, parse_classes(s.target)
                if s.mode == "auto":
                    # same helpers and prompt (cached) as Segment will use, so this is a preview of the run
                    s.helper_classes, _ = self._resolve_helpers(backend, layer, s, png, chat_model, log_dir)
                    self._remember_plan(plan_key, s)
                    s.custom_prompt = ""
                    text, note = self._resolve_auto_prompt(backend, layer, s, png, chat_model, log_dir)
                    if not text:
                        raise RuntimeError(f"Neon wrote no prompt; Segment will use the {note}")
                    self._sig.prompt_written.emit(True, text, note.replace("written by ", ""))
                    return
                text, used = backend.inner.write_prompt(png, request, mode, chat_model, classes=classes)
                ok, msg = True, text
            except Exception as e:
                ok, msg, used = False, str(e), ""
                mode, classes = ("classes", None) if s.mode == "auto" else (s.mode, None)
            if log_dir is not None:
                self._save_rewrite_log(log_dir, png, request, mode, chat_model, used, ok, msg, classes)
            self._sig.prompt_written.emit(ok, msg, used)

        threading.Thread(target=work, daemon=True).start()

    @staticmethod
    def _save_rewrite_log(log_dir, png, request, mode, requested, used, ok, reply, classes=None):
        import json

        from ._rewrite import system_instruction

        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%H%M%S") + f"-{time.time_ns() % 10**9:09d}"
        (log_dir / f"rewrite_{stamp}_image.png").write_bytes(png)
        (log_dir / f"rewrite_{stamp}_request.txt").write_text(request, encoding="utf-8")
        (log_dir / f"rewrite_{stamp}_system.txt").write_text(system_instruction(mode, classes), encoding="utf-8")
        (log_dir / f"rewrite_{stamp}_reply.txt").write_text(reply, encoding="utf-8")
        (log_dir / f"rewrite_{stamp}_params.json").write_text(
            json.dumps(
                {"requested_model": requested, "used_model": used, "mode": mode, "classes": classes, "ok": ok,
                 "time": time.strftime("%Y-%m-%d %H:%M:%S")},
                ensure_ascii=False, indent=2,
            ),
            encoding="utf-8",
        )

    def _on_prompt_written(self, ok: bool, text: str, model: str):
        self.rewrite_btn.setEnabled(True)
        if not ok:
            self.rewrite_status.setText(f"<span style='color:#e57373'>✗ {html.escape(text)}</span>")
            return
        self.custom_edit.setPlainText(text)
        self.custom_group.setChecked(True)
        if self.mode_combo.currentText() == "auto":
            self.rewrite_status.setText(
                f"Written by <b>{html.escape(model)}</b>. "
                + ("Edit it (keep every colour above), then press Segment."
                   if self.edit_neon_check.isChecked() else
                   "Segment will use this prompt and the same helper classes. "
                   "To change it, tick \"Edit Neon's prompt before painting\".")
            )
            return
        where = (
            f"<br>Saved in: {html.escape(str(self._log_dir()))}" if self.log_check.isChecked() else ""
        )
        self.rewrite_status.setText(
            f"Written by <b>{html.escape(model)}</b> for mode <b>{self.mode_combo.currentText()}</b>. "
            f"Review / edit it, then press Segment.{where}"
        )

    def _log_dir(self):
        from pathlib import Path

        if not hasattr(self, "_session_log_dir"):
            root = Path(os.environ.get("BANANASEG_LOG_DIR", Path.home() / "BananaSeg_logs"))
            self._session_log_dir = root / time.strftime("%Y%m%d-%H%M%S")
        return self._session_log_dir

    def _load_builtin_prompt(self):
        from ._segment import build_prompt

        s = self.settings()
        s.custom_prompt = ""
        self.custom_edit.setPlainText(build_prompt(s, has_markers=False, template=True))

    @staticmethod
    def _apply_class_colors(layer, classes: list[str], first_palette_index: int = 0):
        from napari.utils.colormaps import DirectLabelColormap

        from . import _imageio as io

        colors = {None: (0, 0, 0, 0), 0: (0, 0, 0, 0)}
        for i, _ in enumerate(classes):
            r, g, b = io.CLASS_PALETTE[first_palette_index + i][2]
            colors[i + 1] = (r / 255, g / 255, b / 255, 1.0)
        layer.colormap = DirectLabelColormap(color_dict=colors)
        layer.metadata["bananaseg_classes"] = {i + 1: c for i, c in enumerate(classes)}

    def _status(self, html: str):
        self.status_label.setText(html)
        # bring the message into view
        self.scroll.ensureWidgetVisible(self.status_label)
