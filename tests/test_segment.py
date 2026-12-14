import numpy as np
import pytest

from napari_bananaseg import _imageio as io
from napari_bananaseg._client import CachedBackend, MockBackend
from napari_bananaseg._segment import (
    SegmentationSettings,
    SlicePrompts,
    build_prompt,
    segment_slice,
    segment_volume,
)


def blobs2d(shape=(150, 230), centers=((40, 50), (100, 160)), r=18):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    img = np.zeros(shape, np.uint16)
    for cy, cx in centers:
        img[(yy - cy) ** 2 + (xx - cx) ** 2 < r**2] = 1000
    return img


def sphere_volume(nz=21, shape=(96, 128)):
    zz, yy, xx = np.mgrid[:nz, : shape[0], : shape[1]]
    vol = np.zeros((nz,) + shape, np.uint16)
    vol[((zz - 10) / 9) ** 2 + ((yy - 48) / 30) ** 2 + ((xx - 40) / 30) ** 2 < 1] = 800
    vol[((zz - 10) / 9) ** 2 + ((yy - 48) / 20) ** 2 + ((xx - 100) / 20) ** 2 < 1] = 800
    return vol


@pytest.mark.parametrize("shape", [(150, 230), (64, 900), (512, 300), (37, 37)])
def test_prepare_roundtrip_alignment(shape):
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, shape + (3,), dtype=np.uint8)
    prep = io.prepare(img, max_side=256)
    ph, pw = prep.padded_shape
    assert abs(pw / ph - io.SUPPORTED_RATIOS[prep.aspect_ratio]) < 0.02
    canvas = io.decode_image(prep.png)
    back = io.restore_geometry(canvas, prep, nearest=True)
    assert back.shape[:2] == shape


@pytest.mark.parametrize("mode", ["binary", "cutout"])
def test_segment_slice_binary_matches_truth(mode):
    img = blobs2d()
    lab = segment_slice(MockBackend(), img, SegmentationSettings(target="blobs", mode=mode))
    truth = img > 0
    iou = (truth & (lab > 0)).sum() / (truth | (lab > 0)).sum()
    assert lab.shape == img.shape and iou > 0.9
    assert set(np.unique(lab)) == {0, 1}


def test_segment_slice_instances_and_split():
    img = blobs2d()
    lab = segment_slice(MockBackend(), img, SegmentationSettings(target="blobs", mode="instances"))
    assert len(np.unique(lab)) - 1 == 2
    lab2 = segment_slice(
        MockBackend(), img, SegmentationSettings(target="blobs", split_components=True)
    )
    assert len(np.unique(lab2)) - 1 == 2


def test_markers_in_prompt_and_image():
    s = SegmentationSettings(target="")
    p = build_prompt(s, has_markers=True)
    assert "magenta" in p
    rgb = io.to_rgb_uint8(blobs2d())
    drawn = io.draw_markers(rgb, np.array([[40, 50]]), [(80, 140, 120, 180)])
    assert (drawn != rgb).any()


def test_volume_stride_interpolation_and_linking():
    vol = sphere_volume()
    full = segment_volume(MockBackend(), vol, SegmentationSettings(target="x"), stride=1)
    mock = MockBackend()
    sparse = segment_volume(
        mock, vol, SegmentationSettings(target="x", split_components=True), stride=4, workers=3
    )
    assert mock.n_calls == len(set(range(21)[::4]) | {20})
    truth = vol > 0
    iou = (truth & (sparse > 0)).sum() / (truth | (sparse > 0)).sum()
    assert iou > 0.8
    # linking: the two spheres keep exactly two ids through z
    assert set(np.unique(sparse)) == {0, 1, 2}
    assert (full > 0).sum() > 0


def test_volume_partial_failure_is_interpolated():
    class Flaky(MockBackend):
        def generate(self, png, prompt, **kw):
            self.n_calls += 0
            if getattr(self, "_fail_once", True):
                self._fail_once = False
                raise RuntimeError("boom")
            return super().generate(png, prompt, **kw)

    errors = []
    out = segment_volume(Flaky(), sphere_volume(), SegmentationSettings(target="x"), workers=1, errors=errors)
    assert len(errors) == 1
    assert out.any()


def test_cache():
    b = CachedBackend(MockBackend())
    img = blobs2d()
    s = SegmentationSettings(target="x")
    segment_slice(b, img, s)
    segment_slice(b, img, s)
    assert b.calls == 1 and b.hits == 1


def test_custom_prompt_sent_verbatim():
    seen = []

    class Spy(MockBackend):
        def generate(self, png, prompt, **kw):
            seen.append(prompt)
            return super().generate(png, prompt, **kw)

    s = SegmentationSettings(
        target="mitochondria",
        custom_prompt="この電子顕微鏡画像中の{target}だけを塗ったラベル画像を作成してください。",
    )
    lab = segment_slice(Spy(), blobs2d(), s)
    assert seen == ["この電子顕微鏡画像中のmitochondriaだけを塗ったラベル画像を作成してください。"]
    assert lab.any()


def test_overlay_mode_extracts_green_paint():
    img = blobs2d()
    lab = segment_slice(MockBackend(), img, SegmentationSettings(target="blobs", mode="overlay"))
    truth = img > 0
    iou = (truth & (lab > 0)).sum() / (truth | (lab > 0)).sum()
    assert iou > 0.9


def test_green_from_output_ignores_gray_and_fills_specks():
    rng = np.random.default_rng(0)
    gray = rng.integers(60, 200, (100, 100), dtype=np.uint8)
    rgba = np.dstack([gray, gray, gray, np.full_like(gray, 255)]).astype(np.uint8)
    # green-tinted region with a few untinted specks (texture showing through)
    region = np.zeros((100, 100), bool)
    region[20:60, 30:80] = True
    tint = region.copy()
    tint[40, 50] = tint[41, 50] = False
    rgba[tint, 1] = np.clip(rgba[tint, 1].astype(int) + 90, 0, 255)
    rgba[tint, 0] //= 2
    rgba[tint, 2] //= 2
    m = io.green_from_output(rgba)
    assert m[region].all() and not m[~region].any()


def test_classes_mode_prompt_and_extraction():
    s = SegmentationSettings(target="endoplasmic reticulum, mitochondria, nucleus", mode="classes")
    p = build_prompt(s, False)
    assert "every endoplasmic reticulum in solid green (#00FF00)" in p
    assert "every mitochondria in solid red (#FF0000)" in p and "nucleus in solid blue (#0000FF)" in p
    img = blobs2d()
    lab = segment_slice(MockBackend(), img, SegmentationSettings(target="a, b", mode="classes"))
    assert set(np.unique(lab)) == {0, 1, 2}  # the two blobs got the two classes


def test_classes_from_output_snaps_antialiased_edges():
    rgba = np.zeros((40, 40, 4), np.uint8)
    rgba[..., 3] = 255
    rgba[5:15, 5:15, :3] = (0, 255, 0)
    rgba[20:30, 20:30, :3] = (255, 0, 0)
    rgba[15, 5:15, :3] = (20, 140, 25)  # anti-aliased green edge
    rgba[30:35, 0:5, :3] = (128, 128, 128)  # grey: background
    lab = io.classes_from_output(rgba, 2)
    assert (lab[5:16, 5:15] == 1).all() and (lab[20:30, 20:30] == 2).all()
    assert (lab[30:35, 0:5] == 0).all()


def test_classes_placeholder_and_custom_prompt_checks():
    from napari_bananaseg._segment import SegmentationSettings, build_prompt, custom_prompt_problem

    s = SegmentationSettings(target="mitochondria, endoplasmic reticulum", mode="classes", context="EM",
                             custom_prompt="Segment {classes}. {context}. Mitochondria are oval.")
    p = build_prompt(s, has_markers=False)
    assert p.startswith("Segment every mitochondria in solid green (#00FF00); every endoplasmic reticulum in "
                        "solid red (#FF0000); the other pixels will be solid black. EM.")
    assert custom_prompt_problem(s) is None
    s.custom_prompt = "Paint mitochondria green (#00ff00) and ER blue (#0000FF)."
    assert "#FF0000" in custom_prompt_problem(s)
    s.custom_prompt = "Paint mitochondria #00FF00 and ER #FF0000."
    assert custom_prompt_problem(s) is None
    s.target = ""
    assert "list the classes" in custom_prompt_problem(s)
    assert "auto mode writes its own prompt" in custom_prompt_problem(
        SegmentationSettings(target="mitochondria", mode="auto", custom_prompt="anything"))
    assert custom_prompt_problem(SegmentationSettings(target="x", mode="binary", custom_prompt="anything")) is None
    t = build_prompt(SegmentationSettings(target="a, b", mode="classes", context="EM"), False, template=True)
    assert t.startswith("Segment {classes}. The image is: {context}.")
    t = build_prompt(SegmentationSettings(target="nuclei", mode="binary"), False, template=True)
    assert t.startswith("Segment {target}. Make every {target} pixel pure white")
