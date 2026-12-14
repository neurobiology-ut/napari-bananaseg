"""Segment 2D EM images with SAM 3 text prompts (pretrained sam3.pt, no fine-tuning).

usage (SAM 3 env):
    ~/vscode/BioAnnotate_Compiler/.venv-sam3/bin/python run_sam3.py RAW_DIR OUT_DIR [PROMPTS] [THRESHOLDS]
PROMPTS: comma-separated, label i+1 for the i-th prompt; earlier prompts win overlaps
         (default "mitochondria,endoplasmic reticulum").
Writes OUT_DIR/thr<t>/<stem>/labels.tif for each score threshold t (default 0.5 = SAM 3's stock cut-off, and 0.3),
plus OUT_DIR/raw/<stem>.npz with every proposal (masks, scores) so other cut-offs can be applied later.
"""
import glob, os, sys

import numpy as np
import tifffile
import torch
from PIL import Image

CKPT = os.path.expanduser("~/vscode/BioAnnotate_Compiler/models/sam3.pt")


def main(raw_dir, out_dir, prompts, thrs):
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model(load_from_HF=False, checkpoint_path=CKPT, device="cuda")
    proc = Sam3Processor(model, device="cuda", confidence_threshold=min(thrs))
    files = sorted(glob.glob(os.path.join(raw_dir, "*.png")) + glob.glob(os.path.join(raw_dir, "*.tif")))
    os.makedirs(f"{out_dir}/raw", exist_ok=True)
    for i, f in enumerate(files):
        stem = os.path.splitext(os.path.basename(f))[0]
        img = np.asarray(Image.open(f).convert("RGB"))
        H, W = img.shape[:2]
        state = proc.set_image(Image.fromarray(img))
        found = {}
        for k, p in enumerate(prompts):
            proc.reset_all_prompts(state)
            out = proc.set_text_prompt(state=state, prompt=p)
            m = out.get("masks"); s = out.get("scores")
            if m is None or len(m) == 0:
                found[k] = (np.zeros((0, H, W), bool), np.zeros(0, np.float32)); continue
            m = m.detach().float().cpu().numpy()
            m = (m[:, 0] if m.ndim == 4 else m) > 0.5
            found[k] = (m, s.detach().float().cpu().numpy().reshape(-1))
        proc.reset_all_prompts(state)
        np.savez_compressed(f"{out_dir}/raw/{stem}.npz", **{f"m{k}": v[0] for k, v in found.items()},
                            **{f"s{k}": v[1] for k, v in found.items()})
        msg = []
        for t in thrs:
            lab = np.zeros((H, W), np.uint8)
            for k in reversed(range(len(prompts))):  # earlier prompts painted last = win overlaps
                m, s = found[k]
                if len(s):
                    lab[m[s >= t].any(0)] = k + 1
            d = f"{out_dir}/thr{t}/{stem}"; os.makedirs(d, exist_ok=True)
            tifffile.imwrite(f"{d}/labels.tif", lab)
            msg.append(f"thr{t}: " + " ".join(f"{p[:5]} {int((found[k][1] >= t).sum())}" for k, p in enumerate(prompts)))
        print(f"{i + 1}/{len(files)} {stem} | " + " | ".join(msg), flush=True)


if __name__ == "__main__":
    a = sys.argv
    prompts = a[3].split(",") if len(a) > 3 and a[3] else ["mitochondria", "endoplasmic reticulum"]
    thrs = [float(x) for x in a[4].split(",")] if len(a) > 4 else [0.5, 0.3]
    with torch.inference_mode():
        main(a[1], a[2], [p.strip() for p in prompts], thrs)
