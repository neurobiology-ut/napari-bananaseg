"""Fetch a wider xy field around an eval-crop slice from the public COSEM zarr (needs zstandard, requests).

usage: fetch_wide.py CROP Z[,Z2,... or A:B] [MARGIN]   (slices in one z-chunk are fetched once)    -> ~/dataset/157_hela/nb_heinrich/wide/slices/<short>_z<Z>_wide.png + offsets.json
MARGIN (px, default 500) is added on every side, clipped to the volume. The centre must equal em.tif[Z].
"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, tifffile, zstandard
from PIL import Image

D = os.path.expanduser("~/dataset/157_hela/eval_crops_heinrich2021")
O = os.path.expanduser("~/dataset/157_hela/nb_heinrich/wide/slices")


def main(crop, zs, margin=500):
    m = json.load(open(f"{D}/{crop}/meta.json"))
    url = m["em"]
    za = requests.get(url + "/.zarray", timeout=60).json()
    C = za["chunks"][0]; Z, Y, X = za["shape"]
    oz, oy, ox = m["em_offset_voxel_zyx"]; _, sy, sx = m["shape_zyx"]
    y0, y1 = max(oy - margin, 0), min(oy + sy + margin, Y)
    x0, x1 = max(ox - margin, 0), min(ox + sx + margin, X)

    cache = {}

    def get(j):
        gz_chunk, cy, cx = j
        for _ in range(3):
            try:
                r = requests.get(f"{url}/{gz_chunk}/{cy}/{cx}", timeout=60)
                if r.status_code != 200:
                    return j, None
                raw = zstandard.ZstdDecompressor().decompressobj().decompress(r.content)
                return j, np.frombuffer(raw, np.uint8).reshape(C, C, C)
            except Exception:
                pass
        return j, None

    jobs = sorted({((oz + z) // C, cy, cx) for z in zs for cy in range(y0 // C, (y1 - 1) // C + 1) for cx in range(x0 // C, (x1 - 1) // C + 1)})
    with ThreadPoolExecutor(8) as ex:
        for j, blk in ex.map(get, jobs):
            cache[j] = blk
    em = tifffile.imread(f"{D}/{crop}/em.tif")
    for z in zs:
        gz = oz + z
        out = np.zeros((y1 - y0, x1 - x0), np.uint8)
        for (zc, cy, cx), blk in cache.items():
            if zc != gz // C:
                continue
            if blk is None:
                print("missing chunk", zc, cy, cx); continue
            ys, xs = cy * C, cx * C
            a0, a1 = max(ys, y0), min(ys + C, y1); b0, b1 = max(xs, x0), min(xs + C, x1)
            out[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = blk[gz % C, a0 - ys:a1 - ys, b0 - xs:b1 - xs]
        save(crop, z, out, oy - y0, ox - x0, sy, sx, em[z])


def save(crop, z, out, cy, cx, sy, sx, ref):
    same = np.array_equal(out[cy:cy + sy, cx:cx + sx], ref)
    short = crop.replace("jrc_", "").replace("_crop", "_c")
    os.makedirs(O, exist_ok=True)
    name = f"{short}_z{z:03d}_wide"
    Image.fromarray(out).save(f"{O}/{name}.png")
    offs = json.load(open(f"{O}/offsets.json")) if os.path.exists(f"{O}/offsets.json") else {}
    offs[name] = dict(crop=crop, z=z, cy=int(cy), cx=int(cx), sy=int(sy), sx=int(sx), shape=list(out.shape), centre_matches=bool(same))
    json.dump(offs, open(f"{O}/offsets.json", "w"), indent=1)
    print(name, out.shape, (cy, cx), "centre matches em.tif:", same)


if __name__ == "__main__":
    spec = sys.argv[2]
    zs = list(range(*map(int, spec.split(":")))) if ":" in spec else [int(v) for v in spec.split(",")]
    main(sys.argv[1], zs, int(sys.argv[3]) if len(sys.argv) > 3 else 500)
