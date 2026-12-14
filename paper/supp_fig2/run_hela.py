"""Supplementary Fig. 2 rerun on a public image: the same conditions as the 11 December pilot
(~/BananaSeg_supp_fig1_raw: REF_mito and A-G with the pilot's exact prompts and thinking levels; H = auto mode)
on the OpenOrganelle HeLa slice of Fig. 1b (jrc_hela-2 crop 113, z = 136, wide field, contrast-stretched).
One trial per condition. Writes ~/BananaSeg_supp_fig2_hela_raw/{X}_input.png, _prompt.txt, _params.json,
_output.png and manifest.csv; H also keeps the full CLI run folder (H_auto/).

Costs one image-model call per condition (9 calls) plus two chat-model calls for H.
Run:  GEMINI_API_KEY=... .venv/bin/python paper/supp_fig2/run_hela.py
"""
import hashlib, json, os, shutil, subprocess, sys, time
import numpy as np, cv2
from napari_bananaseg import _imageio as io
from napari_bananaseg._client import GeminiBackend

PILOT = os.path.expanduser("~/BananaSeg_supp_fig1_raw")
OUT = os.path.expanduser("~/BananaSeg_supp_fig2_hela_raw"); os.makedirs(OUT, exist_ok=True)
SRC = os.path.expanduser("~/dataset/157_hela/nb_heinrich/wide/slices_full4/hela-2_c113_z136_wide.png")
MODEL = "gemini-nano-banana-3"
# condition -> thinking level used in the pilot (manifest.csv)
COND = [("REF_mito", None), ("A", None), ("B", None), ("C", "high"), ("D", "high"), ("E", "high"), ("F", "high"),
        ("G", "high")]

sha = lambda b: hashlib.sha256(b).hexdigest()
img = cv2.imread(SRC, 0)
rgb = io.to_rgb_uint8(img)                       # already stretched (1-99.8 % of non-zero pixels)
prep = io.prepare(rgb, 2048)
open(f"{OUT}/source_slice.png", "wb").write(open(SRC, "rb").read())
rows = []
backends = {}
for c, think in COND:
    if os.path.exists(f"{OUT}/{c}_output.png"):
        print("skip", c); continue
    prompt = open(f"{PILOT}/{c}_prompt.txt").read().strip()
    be = backends.setdefault(think, GeminiBackend(model=MODEL, thinking_level=think))
    t0 = time.time(); started = time.strftime("%Y-%m-%d %H:%M:%S")
    out = be.generate(prep.png, prompt, aspect_ratio=prep.aspect_ratio, image_size="2K", background="opaque")
    sec = round(time.time() - t0, 2)
    open(f"{OUT}/{c}_input.png", "wb").write(prep.png)
    open(f"{OUT}/{c}_prompt.txt", "w").write(prompt + "\n")
    open(f"{OUT}/{c}_output.png", "wb").write(out)
    json.dump({"model": MODEL, "thinking_level": think, "aspect_ratio": prep.aspect_ratio, "image_size": "2K",
               "background": "opaque", "time": started, "seconds": sec, "usage": be.last_usage},
              open(f"{OUT}/{c}_params.json", "w"), indent=2)
    print(c, sec, "s")

# H: auto mode through the command-line tool (chat model picks helpers and writes the prompt), target ER only
if not os.path.exists(f"{OUT}/H_output.png"):
    hin = f"{OUT}/H_source.png"; shutil.copy(SRC, hin)
    subprocess.run([os.path.join(os.path.dirname(sys.executable), "bananaseg"), hin, "--mode", "auto",
                    "--target", "endoplasmic reticulum", "--thinking", "high", "--size", "2K", "--strict",
                    "--out", f"{OUT}/H_auto"], check=True)
    run = f"{OUT}/H_auto/H_source"
    req = sorted(f for f in os.listdir(f"{run}/requests") if f.endswith("_output.png"))[-1]
    shutil.copy(f"{run}/requests/{req}", f"{OUT}/H_output.png")
    shutil.copy(f"{run}/requests/{req.replace('_output.png', '_input.png')}", f"{OUT}/H_input.png")
    shutil.copy(f"{run}/prompt.txt", f"{OUT}/H_prompt.txt")
    rep = json.load(open(f"{run}/report.json"))
    json.dump({"model": MODEL, "thinking_level": "high", "mode": "auto", "helpers": rep.get("helpers"),
               "time": rep.get("started"), "seconds": rep.get("seconds")}, open(f"{OUT}/H_params.json", "w"), indent=2)

for c in [x for x, _ in COND] + ["H"]:
    p = json.load(open(f"{OUT}/{c}_params.json"))
    rows.append(",".join(str(v) for v in [c, p.get("thinking_level") or "default", p.get("time"), p.get("seconds"),
                                          sha(open(f"{OUT}/{c}_input.png", "rb").read()),
                                          sha(open(f"{OUT}/{c}_prompt.txt", "rb").read()),
                                          sha(open(f"{OUT}/{c}_output.png", "rb").read())]))
open(f"{OUT}/manifest.csv", "w").write("condition,thinking_level,started,seconds,sha256_input,sha256_prompt,sha256_output\n"
                                       + "\n".join(rows) + "\n")
print("ok", OUT)
