"""Fields at OpenOrganelle ground-truth crops (CC BY 4.0) for the qualitative comparison in Fig. 1e.

Volumes with manual annotation of at least one target class: jrc_mus-liver, jrc_fly-mb-1a (mitochondria, ER,
nucleus), jrc_mus-heart-1 (nucleus only, 32 nm) and jrc_zf-cardiac-1 (nucleus or mitochondria, 32 nm).
Crop rule: per volume, among crops whose middle z slice contains the most target classes, the one with the
largest total annotated target area in that slice (sum over classes of fraction x xy area; ties to the lowest
crop id). This picks the same crops as the first rule (largest in xy; 13 Dec 2026). The first rule (crops whose middle slice contains the most classes, largest in xy;
two for liver and fly) picked fly crops with almost no ER (crop120, 2% of the crop; crop178, 0.9%), too little
to evaluate ER. Old rule: --rule classes. The slice is the crop's middle z. A 1,500 x 1,125 px EM field at the volume's finest EM scale
(liver, heart, zebrafish 8 nm; fly 4 nm) is centred on the crop; ground truth is read at that scale (nearest
upsampling where it is coarser) and pasted into the field frame (outside the crop: unknown, 255).
usage: fetch_gt_fields.py [DATASET ...]  (default all; results merged into fields_gt.json) -> ~/dataset/160_public/gt/<name>.png, <name>_gt_<class>.png, fields_gt.json
"""
import json, os, re, struct
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, cv2, numcodecs

B = "https://janelia-cosem-datasets.s3.amazonaws.com"
OUT = os.path.expanduser("~/dataset/160_public/gt"); os.makedirs(OUT, exist_ok=True)
W, H = 1500, 1125
CLS = {"mito": "mitochondria", "er": "endoplasmic reticulum", "nuc": "nucleus"}
SETS = {"jrc_mus-liver": 2, "jrc_fly-mb-1a": 2, "jrc_mus-heart-1": 1, "jrc_zf-cardiac-1": 1}
S = requests.Session()


def get(url):
    for a in range(5):  # plain requests per call (a shared Session is not thread-safe), with retries
        try:
            r = requests.get(url, timeout=120)
            return r if r.status_code == 200 else None
        except requests.exceptions.ConnectionError:
            if a == 4: raise


def meta(path):
    """(kind, json) for a zarr v2 array (.zarray) or v3 array/group (zarr.json)."""
    r = get(f"{B}/{path}/.zarray")
    if r: return "v2", r.json()
    r = get(f"{B}/{path}/zarr.json")
    return ("v3", r.json()) if r else (None, None)


def group_scales(path):
    for f in (".zattrs", "zarr.json"):
        r = get(f"{B}/{path}/{f}")
        if r:
            j = r.json(); j = j.get("attributes", j); j = j.get("ome", j)
            out = {}
            for d in j["multiscales"][0]["datasets"]:
                t = {c["type"]: c[c["type"]] for c in d["coordinateTransformations"]}
                out[d["path"]] = (t["scale"], t.get("translation", [0, 0, 0]))
            return out
    return None


def read_box(path, z, y0, y1, x0, x1):
    """2D uint8 plane [y0:y1, x0:x1] at index z of a v2 or sharded v3 array (missing chunks = 0)."""
    kind, m = meta(path)
    shape = m["shape"]; out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    y0c, y1c, x0c, x1c = max(y0, 0), min(y1, shape[1]), max(x0, 0), min(x1, shape[2])
    if not (0 <= z < shape[0]) or y0c >= y1c or x0c >= x1c:
        return out
    if kind == "v2":
        cz, cy, cx = m["chunks"]; codec = numcodecs.get_codec(m["compressor"]); sep = m.get("dimension_separator", ".")
        def chunk(j, i):
            r = get(f"{B}/{path}/{z // cz}{sep}{j}{sep}{i}")
            if r is None: return None
            v = np.frombuffer(codec.decode(r.content), np.dtype(m["dtype"])).reshape(cz, cy, cx)[z % cz]
            return np.minimum(v, 255).astype(np.uint8)  # labels: only > 0 matters
        outer = (cy, cx)
    else:
        sh = m["codecs"][0]; assert sh["name"] == "sharding_indexed", m
        oz, oy, ox = m["chunk_grid"]["configuration"]["chunk_shape"]; iz, iy, ix = sh["configuration"]["chunk_shape"]
        n = (oz // iz, oy // iy, ox // ix); zstd = numcodecs.Zstd()
        def chunk(j, i):
            r = get(f"{B}/{path}/c/{z // oz}/{j}/{i}")
            blk = np.zeros((oy, ox), np.uint8)
            if r is None: return blk
            b = r.content; nn = n[0] * n[1] * n[2]; idx = b[-(16 * nn + 4):-4]
            zi = (z % oz) // iz
            for a in range(n[1]):
                for c in range(n[2]):
                    k = (zi * n[1] + a) * n[2] + c
                    off, nb = struct.unpack_from("<QQ", idx, 16 * k)
                    if off == 2 ** 64 - 1: continue
                    raw = b[off:off + nb - 4]  # strip crc32c
                    v = np.frombuffer(zstd.decode(raw), np.uint8).reshape(iz, iy, ix)
                    blk[a * iy:(a + 1) * iy, c * ix:(c + 1) * ix] = v[(z % oz) % iz]
            return blk
        outer = (oy, ox)
    cy, cx = outer
    jobs = [(j, i) for j in range(y0c // cy, (y1c - 1) // cy + 1) for i in range(x0c // cx, (x1c - 1) // cx + 1)]
    with ThreadPoolExecutor(16) as ex:
        for (j, i), blk in zip(jobs, ex.map(lambda a: chunk(*a), jobs)):
            if blk is None: continue
            ys, xs = j * cy, i * cx
            a0, a1 = max(ys, y0c), min(ys + cy, y1c); b0, b1 = max(xs, x0c), min(xs + cx, x1c)
            out[a0 - y0:a1 - y0, b0 - x0:b1 - x0] = blk[a0 - ys:a1 - ys, b0 - xs:b1 - xs]
    return out


def crops(ds):
    r = S.get(B, params={"list-type": "2", "prefix": f"{ds}/{ds}.zarr/recon-1/labels/groundtruth/", "delimiter": "/"}).text
    return sorted(re.findall(r"groundtruth/(crop\d+)/</Prefix>", r), key=lambda c: int(c[4:]))


def crop_info(ds, crop):
    g = f"{ds}/{ds}.zarr/recon-1/labels/groundtruth/{crop}"
    present = {}
    for c in CLS:
        sc = group_scales(f"{g}/{c}")
        if not sc: continue
        (s, t) = sc["s0"]; kind, m = meta(f"{g}/{c}/s0"); shp = m["shape"]
        zmid = shp[0] // 2
        sl = read_box(f"{g}/{c}/s0", zmid, 0, shp[1], 0, shp[2])
        if sl.any(): present[c] = dict(scale=s, translation=t, shape=shp, frac=float((sl > 0).mean()))
    if not present: return None
    any_ = next(iter(present.values()))
    return dict(crop=crop, classes=present, xy_um2=any_["shape"][1] * any_["shape"][2] * any_["scale"][1] * any_["scale"][2] / 1e6,
                scale=any_["scale"], translation=any_["translation"], shape=any_["shape"])


import sys
FJ = f"{OUT}/fields_gt.json"
fields = json.load(open(FJ)) if os.path.exists(FJ) else {}
for ds, k in SETS.items():
    if [a for a in sys.argv[1:] if a.startswith("jrc_")] and ds not in sys.argv[1:]: continue
    info = [i for i in (crop_info(ds, c) for c in crops(ds)) if i]
    if "--rule" in sys.argv and sys.argv[sys.argv.index("--rule") + 1] == "classes":
        best = max(len(i["classes"]) for i in info)
        pick = sorted([i for i in info if len(i["classes"]) == best], key=lambda i: (-i["xy_um2"], int(i["crop"][4:])))[:k]
    else:   # most classes, then largest total annotated target area in the middle slice
        tot = lambda i: sum(v["frac"] for v in i["classes"].values()) * i["xy_um2"]
        best = max(len(i["classes"]) for i in info)
        pick = [min([i for i in info if len(i["classes"]) == best], key=lambda i: (-tot(i), int(i["crop"][4:])))]
        print(ds, pick[0]["crop"], round(tot(pick[0]), 3), "um2")
    sc = group_scales(f"{ds}/{ds}.zarr/recon-1/em/fibsem-uint8")
    p0 = min(sc, key=lambda p: sc[p][0][-1]); (es, et) = sc[p0]
    for i in pick:
        s, t, shp = i["scale"], i["translation"], i["shape"]
        cz_nm = t[0] + (shp[0] // 2) * s[0]                                  # middle z of the crop, nm
        cy_nm, cx_nm = t[1] + shp[1] * s[1] / 2, t[2] + shp[2] * s[2] / 2    # crop centre, nm
        ez = int(round((cz_nm - et[0]) / es[0]))
        Y0, X0 = int(round((cy_nm - et[1]) / es[1] - H / 2)), int(round((cx_nm - et[2]) / es[2] - W / 2))
        em = read_box(f"{ds}/{ds}.zarr/recon-1/em/fibsem-uint8/{p0}", ez, Y0, Y0 + H, X0, X0 + W)
        name = f"{ds}_{i['crop']}"
        cv2.imwrite(f"{OUT}/{name}.png", em)
        # ground truth in the field frame: 0/1 inside the crop, 255 outside
        yy = (et[1] + (Y0 + np.arange(H)) * es[1] - t[1]) / s[1]; xx = (et[2] + (X0 + np.arange(W)) * es[2] - t[2]) / s[2]
        iy, ix = np.floor(yy).astype(int), np.floor(xx).astype(int)
        oky, okx = (iy >= 0) & (iy < shp[1]), (ix >= 0) & (ix < shp[2])
        g = f"{ds}/{ds}.zarr/recon-1/labels/groundtruth/{i['crop']}"
        for c in i["classes"]:
            sl = read_box(f"{g}/{c}/s0", shp[0] // 2, 0, shp[1], 0, shp[2])
            lab = np.full((H, W), 255, np.uint8)
            lab[np.ix_(oky, okx)] = (sl[np.ix_(iy[oky], ix[okx])] > 0).astype(np.uint8)
            cv2.imwrite(f"{OUT}/{name}_gt_{c}.png", lab)
        fields[name] = dict(dataset=ds, crop=i["crop"], classes=sorted(i["classes"]), gt_voxel_nm=s, em_array=f"{ds}.zarr/recon-1/em/fibsem-uint8/{p0}",
                            em_voxel_nm=es, z=ez, y0=Y0, x0=X0, width=W, height=H, crop_xy_um2=round(i["xy_um2"], 2),
                            candidates=len(info), mid_slice_class_fraction={c: round(v["frac"], 3) for c, v in i["classes"].items()})
        print(name, fields[name], flush=True)
    json.dump(fields, open(FJ, "w"), indent=1)
