import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile
from PIL import Image

from napari_bananaseg import cli

from .test_segment import blobs2d, sphere_volume

ROOT = Path(__file__).resolve().parents[1]


def test_cli_auto_2d(tmp_path, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    img = tmp_path / "em.png"
    Image.fromarray((blobs2d() > 0).astype(np.uint8) * 200).save(img)
    assert cli.main([str(img), "--target", "blobs", "--out", str(tmp_path / "out")]) == 0
    d = tmp_path / "out" / "em"
    rep = json.loads((d / "report.json").read_text())
    assert rep["helpers"] == ["decoy"] and rep["prompt_note"] == "written by mock"
    assert "every decoy in solid red (#FF0000)" in (d / "prompt.txt").read_text()
    lab = tifffile.imread(d / "labels.tif")
    assert lab.shape == blobs2d().shape and set(np.unique(lab)) <= {0, 1} and lab.any()
    assert tifffile.imread(d / "helpers.tif").any()
    assert list((d / "requests").glob("*_prompt.txt"))


def test_cli_auto_user_helpers_and_exclude(tmp_path, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    img = tmp_path / "em.png"
    Image.fromarray((blobs2d() > 0).astype(np.uint8) * 200).save(img)
    # user-given helpers replace the chat model's choice, and --exclude-helpers still applies
    assert cli.main([str(img), "--target", "blobs", "--helpers", "nucleus, small vesicle",
                     "--exclude-helpers", "Vesicle", "--out", str(tmp_path / "a")]) == 0
    rep = json.loads((tmp_path / "a" / "em" / "report.json").read_text())
    assert rep["helpers"] == ["nucleus"]
    assert rep["helper_note"] == "given by user; excluded: small vesicle"
    # excluding everything the chat model proposed falls back to the generic helper
    assert cli.main([str(img), "--target", "blobs", "--exclude-helpers", "decoy", "--out", str(tmp_path / "b")]) == 0
    rep = json.loads((tmp_path / "b" / "em" / "report.json").read_text())
    assert rep["helpers"] == ["other distinct structure"] and "excluded: decoy" in rep["helper_note"]


def test_cli_3d_stride(tmp_path, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    vol = sphere_volume()
    tifffile.imwrite(tmp_path / "vol.tif", vol)
    assert cli.main([str(tmp_path / "vol.tif"), "--mode", "binary", "--target", "spheres", "--slices", "all",
                     "--stride", "4", "--out", str(tmp_path / "out")]) == 0
    lab = tifffile.imread(tmp_path / "out" / "vol" / "labels.tif")
    assert lab.shape == vol.shape
    iou = ((lab > 0) & (vol > 0)).sum() / ((lab > 0) | (vol > 0)).sum()
    assert iou > 0.8


def test_boundary_metric():
    sys.path.insert(0, str(ROOT / "paper" / "figures"))
    from boundary_metric import boundary_confusion

    ref = np.zeros((200, 200), bool)
    ref[60:140, 60:140] = True
    ring_painter = np.zeros_like(ref)
    ring_painter[56:144, 56:144] = True
    ring_painter[64:136, 64:136] = False  # paints the reference outline
    clean = np.zeros_like(ref)
    clean[5:20, 5:20] = True
    assert boundary_confusion(ring_painter, ref, band=8, open_iter=0)["ratio"] > 10
    assert boundary_confusion(clean, ref, band=8, open_iter=0)["painted_on_reference_boundary"] == 0


def test_auto_size():
    assert cli.auto_size(512) == "1K" and cli.auto_size(1024) == "1K"
    assert cli.auto_size(1280) == "2K" and cli.auto_size(5000) == "2K"  # downscaled to 2048 first


def test_plan_auto_strict_raises_instead_of_fallback():
    import pytest

    from napari_bananaseg._auto import plan_auto
    from napari_bananaseg._segment import SegmentationSettings

    class Broken:
        def propose_helpers(self, *a, **k):
            raise RuntimeError("402 credits depleted")

        def write_prompt(self, *a, **k):
            raise RuntimeError("402 credits depleted")

    s = SegmentationSettings(target="blobs", mode="auto")
    plan = plan_auto(Broken(), b"", s)  # default: falls back
    assert plan.helpers == ["other distinct structure"] and plan.prompt_note.startswith("built-in template")
    with pytest.raises(RuntimeError):
        plan_auto(Broken(), b"", SegmentationSettings(target="blobs", mode="auto"), strict=True)


def test_object_vote_3d_majority_and_helpers():
    from napari_bananaseg._segment import object_vote_3d

    # one object through 4 slices: class 1 in 3 slices, class 2 (also compact) in 1 -> all class 1
    st = np.zeros((4, 10, 10), np.int32)
    st[:, 2:6, 2:6] = 1
    st[3, 2:6, 2:6] = 2
    # a second object mostly painted as a helper (label 4 > 3 targets) -> its class-1 pixels removed
    st[:, 7:9, 7:9] = 4
    st[0, 7:9, 7:9] = 1
    # ER (class 3) is never touched
    st[:, 0, :] = 3
    out = object_vote_3d(st, [1, 2], n_targets=3)
    assert (out[:, 2:6, 2:6] == 1).all()
    assert (out[0, 7:9, 7:9] == 0).all() and (out[1:, 7:9, 7:9] == 4).all()
    assert (out[:, 0, :] == 3).all()


def test_cli_vote3d_rejects_unknown_class(tmp_path, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    tifffile.imwrite(tmp_path / "vol.tif", sphere_volume())
    with pytest.raises(SystemExit):
        cli.main([str(tmp_path / "vol.tif"), "--mode", "classes", "--target", "a, b", "--slices", "all",
                  "--vote3d", "c", "--out", str(tmp_path / "out")])


def test_stretch_ignores_zero_padding():
    from napari_bananaseg import _imageio as io

    img = np.zeros((40, 40), np.uint8)
    img[:, 10:] = np.linspace(117, 184, 30, dtype=np.uint8)[None, :]  # low-contrast field + 0 padding
    out = io.to_rgb_uint8(img, stretch=(1, 99.8))[..., 0]
    assert out[:, 10:].min() == 0 and out[:, 10:].max() == 255
    assert (io.to_rgb_uint8(img)[..., 0] == img).all()  # default: uint8 sent as is


def test_cli_stretch_option(tmp_path, monkeypatch):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    Image.fromarray(blobs2d()).save(tmp_path / "em.png")
    assert cli.main([str(tmp_path / "em.png"), "--mode", "binary", "--target", "blobs", "--stretch", "1,99.8",
                     "--out", str(tmp_path / "out")]) == 0
    rep = json.loads((tmp_path / "out" / "em" / "report.json").read_text())
    assert rep["stretch"] == [1.0, 99.8]
    with pytest.raises(SystemExit):
        cli.main([str(tmp_path / "em.png"), "--stretch", "99,1", "--out", str(tmp_path / "out2")])


def test_usage_helpers():
    from napari_bananaseg._client import _usage_dict, sum_usage

    class U:  # stand-in for an SDK usage object without model_dump
        def __init__(self):
            self.total_input_tokens, self.total_output_tokens, self.total_thought_tokens, self._x = 10, 20, None, 1

    assert _usage_dict(None) is None
    assert _usage_dict(U()) == {"total_input_tokens": 10, "total_output_tokens": 20}
    assert sum_usage([{"a": 1, "b": [1]}, {"a": 2, "c": 3}, None]) == {"a": 3, "c": 3}


def test_batch_continues_after_a_failed_image(tmp_path, monkeypatch, capsys):
    """One image that cannot be read must not stop the others; the exit code reports the failure."""
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    good = tmp_path / "good.tif"
    tifffile.imwrite(good, (np.random.rand(64, 64) * 255).astype(np.uint8))
    bad = tmp_path / "bad.tif"
    bad.write_bytes(b"not an image")
    rc = cli.main([str(bad), str(good), "--target", "mitochondria", "--out", str(tmp_path / "out")])
    assert rc == 1
    assert (tmp_path / "out" / "good" / "labels.tif").exists()
    assert "FAILED" in capsys.readouterr().err


def test_cli_prompt_file_checked_before_any_call(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    img = tmp_path / "em.png"
    Image.fromarray((blobs2d() > 0).astype(np.uint8) * 200).save(img)
    pf = tmp_path / "p.txt"
    pf.write_text("Paint the blobs.")
    with pytest.raises(SystemExit):
        cli.main([str(img), "--target", "blobs", "--prompt-file", str(pf), "--out", str(tmp_path / "o1")])
    assert "auto mode writes its own prompt" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main([str(img), "--mode", "classes", "--target", "blobs, decoy", "--prompt-file", str(pf),
                  "--out", str(tmp_path / "o2")])
    assert "{classes}" in capsys.readouterr().err
    assert not (tmp_path / "o1").exists() and not (tmp_path / "o2").exists()
    pf.write_text("Segment {classes}.")
    assert cli.main([str(img), "--mode", "classes", "--target", "blobs, decoy", "--prompt-file", str(pf),
                     "--out", str(tmp_path / "o3")]) == 0
    assert "every blobs in solid green (#00FF00)" in (tmp_path / "o3" / "em" / "prompt.txt").read_text()


def test_cli_plan_only_then_edited_prompt(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NAPARI_BANANA_MOCK", "1")
    img = tmp_path / "em.png"
    Image.fromarray((blobs2d() > 0).astype(np.uint8) * 200).save(img)
    assert cli.main([str(img), "--target", "blobs", "--plan-only", "--out", str(tmp_path / "plan")]) == 0
    d = tmp_path / "plan" / "em"
    assert (d / "helpers.txt").read_text() == "decoy" and not (d / "labels.tif").exists()
    prompt = (d / "prompt.txt").read_text()
    assert "#00FF00" in prompt and "#FF0000" in prompt
    pf = tmp_path / "edited.txt"
    pf.write_text(prompt + " Blobs are round.")
    with pytest.raises(SystemExit):  # auto + prompt needs the helpers fixed
        cli.main([str(img), "--target", "blobs", "--prompt-file", str(pf), "--out", str(tmp_path / "x")])
    pf2 = tmp_path / "lost_colour.txt"
    pf2.write_text("Paint every blobs in solid green (#00FF00).")
    with pytest.raises(SystemExit):
        cli.main([str(img), "--target", "blobs", "--helpers", "decoy", "--prompt-file", str(pf2),
                  "--out", str(tmp_path / "y")])
    assert "decoy #FF0000" in capsys.readouterr().err
    assert cli.main([str(img), "--target", "blobs", "--helpers", "decoy", "--prompt-file", str(pf),
                     "--out", str(tmp_path / "run")]) == 0
    r = tmp_path / "run" / "em"
    assert (r / "prompt.txt").read_text().endswith("Blobs are round.")
    rep = json.loads((r / "report.json").read_text())
    assert rep["prompt_note"] == "given by user" and rep["helpers"] == ["decoy"]
