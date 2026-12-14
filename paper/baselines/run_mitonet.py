"""MitoNet_v1 (Conrad & Narayan, Cell Syst 2023; empanada, TorchScript weights from Zenodo record 6861565,
sha256 487d63dd...bf04), pretrained, no fine-tuning. Semantic output only: sigmoid(sem_logits) > 0.5, the
confidence threshold of the released config (empanada-napari 1.2.5 configs/MitoNet_v1.yaml); input scaled to
[0, 1], normalized with mean 0.57571 and s.d. 0.12765 from that config, padded to a multiple of 16.

usage (QuantEM env, which has torch):
    run_mitonet.py hela [SCALE] [stretch]    # HeLa wide slices -> ~/dataset/157_hela/nb_heinrich/baselines/mitonet_s<SCALE>[_st]
    run_mitonet.py nagao [SCALE] [stretch]   # 200 SEM images  -> ~/dataset/159_nagao_llps/runs/mitonet_s<SCALE>[_st]
SCALE (default 1.0) resizes the image before inference; the mask is resized back (nearest). "stretch" applies
the same linear stretch BananaSeg used (1st-99.8th percentile of non-zero pixels) before normalization.
Writes <out>/<stem>/labels.tif with 1 = mitochondria.
"""
import glob, os, sys
import numpy as np, tifffile, torch, cv2
from PIL import Image

WEIGHTS = os.path.expanduser("~/MitoNet_v1.pth")
MEAN, STD, PAD, THR = 0.57571, 0.12765, 16, 0.5

which = sys.argv[1]; scale = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
stretch = "stretch" in sys.argv[3:]; tag = f"s{scale:g}" + ("_st" if stretch else "")
if which == "nagao":
    L = os.path.expanduser("~/dataset/159_nagao_llps")
    files = sorted(glob.glob(f"{L}/input_blind/*.png")); out = f"{L}/runs/mitonet_{tag}"
else:
    W = os.path.expanduser("~/dataset/157_hela/nb_heinrich")
    files = sorted(glob.glob(f"{W}/wide/slices/*_wide.png")); out = f"{W}/baselines/mitonet_{tag}"

dev = "cuda" if torch.cuda.is_available() else "cpu"
model = torch.jit.load(WEIGHTS, map_location=dev).eval()


@torch.no_grad()
def segment(img):
    h0, w0 = img.shape
    if stretch:
        nz = img[img > 0]; lo, hi = np.percentile(nz, (1, 99.8))
        img = (np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    x = cv2.resize(img, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA) if scale != 1 else img
    h, w = x.shape
    ph, pw = (-h) % PAD, (-w) % PAD
    t = (x.astype(np.float32) / 255 - MEAN) / STD
    t = np.pad(t, ((0, ph), (0, pw)), mode="reflect")
    o = model(torch.from_numpy(t)[None, None].to(dev))
    m = (torch.sigmoid(o["sem_logits"])[0, 0, :h, :w] > THR).cpu().numpy().astype(np.uint8)
    return cv2.resize(m, (w0, h0), interpolation=cv2.INTER_NEAREST) if scale != 1 else m


for i, f in enumerate(files):
    stem = os.path.splitext(os.path.basename(f))[0]
    dst = f"{out}/{stem}/labels.tif"
    if os.path.exists(dst):
        continue
    m = segment(np.asarray(Image.open(f).convert("L")))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tifffile.imwrite(dst, m)
    if i % 20 == 0:
        print(i + 1, len(files), stem, round(float(m.mean()), 3), flush=True)
print("done", out)
