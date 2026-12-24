#!/usr/bin/env python3
"""Studycase 3: normal maps, NP03 vs BC5 vs weft MLP (TSNC internal).

Scores every representation of the *normal map only* with one metric (angle in degrees between
the unit source normal and the decoded normal; BC5/NP03 rebuild Z from X,Y), over every texel of
mip 0, against the 8-bit source normal map that was fed to the encoders.

Inputs (all pre-existing from tools/bench-ktx2-vs-weft.py runs):
  WORK/eq_src/<asset>/{4096,2048}/normal.png   8-bit source normals (BOX-downsampled for 2048)
  WORK/eq/<asset>/src_bc1_bc5_bc4_4k/dds/normal.dds           bc7enc BC5 at 4096 (direct from source)
  WORK/eq/<asset>/equal_bytes_bc1_bc5_bc4_2k/dds/normal.dds   bc7enc BC5 at 2048 (direct from source)
  WORK/dds_bc1/<asset>/<asset>_normal.dds                     BC5 4096 from `weft dds-cache` (MLP decode -> BC5)
  WORK/decoded/<asset>/weft_rdo4/normal_x+normal_y+normal_z.png  weft LOW (rdo-drop 4) MLP decode, 4096
New measurements: `weft normal-plane --method np03 --png ... --upgrade-frac ... --dump-xy ...`.

Usage: tools/studycase3-normal.py [--work ~/.cache/weft-bench] [--weft target/release/weft]
         [--out /tmp/sc3] [--json out.json] [assets...]
"""
import argparse, json, os, re, subprocess, sys
import numpy as np
from PIL import Image

ASSETS = ["metal_plate_02", "green_metal_rust", "corrugated_iron", "cobblestone_floor_08", "bark_willow", "fabric_pattern_07"]
FRACS = "0,0.05,0.1,0.2"


def unit(rgb):
    v = rgb.astype(np.float32) / 255.0 * 2.0 - 1.0
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def rebuild_xy(xy):
    nx = xy[..., 0].astype(np.float32) / 255.0 * 2.0 - 1.0
    ny = xy[..., 1].astype(np.float32) / 255.0 * 2.0 - 1.0
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, None))
    n = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    return np.stack([nx / n, ny / n, nz / n], axis=-1)


def angular(src_rgb, dec, mode):
    """mode 'xy': dec is an RGB-ish array, Z rebuilt from X,Y. mode 'rgb': decoded 3-channel normal."""
    out = []
    for y in range(0, src_rgb.shape[0], 256):
        s = unit(src_rgb[y:y + 256])
        d = rebuild_xy(dec[y:y + 256]) if mode == "xy" else unit(dec[y:y + 256])
        out.append(np.degrees(np.arccos(np.clip(np.sum(s * d, axis=-1), -1, 1))).ravel())
    a = np.concatenate(out)
    return float(a.mean()), float(np.percentile(a, 99))


def load(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def bc5_dds(path):
    """Decode a BC5 (ATI2) DDS with Pillow; returns HxWx3 uint8 with R=x, G=y (mip 0)."""
    im = Image.open(path)
    im.load()
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def up(arr, side):
    if arr.shape[0] == side:
        return arr
    return np.asarray(Image.fromarray(arr).resize((side, side), Image.BILINEAR), dtype=np.uint8)


def np03(weft, png, outdir, tag):
    os.makedirs(outdir, exist_ok=True)
    dump = os.path.join(outdir, f"{tag}.xy.png")
    cmd = [weft, "normal-plane", "--method", "np03", "--png", png, "--upgrade-frac", FRACS, "--dump-xy", dump]
    txt = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    rows = []
    for line in txt.splitlines():
        m = re.search(r"frac=([\d.]+) levels=(\d+) chain_bytes=(\d+) bc5_chain_bytes=(\d+) .*mip0_mean_deg=([\d.]+) mip0_p99_deg=([\d.]+) encode_s=([\d.]+)", line)
        if m:
            f = float(m[1])
            rows.append(dict(frac=f, chain_bytes=int(m[3]), bc5_chain_bytes=int(m[4]), rust_mean=float(m[5]), rust_p99=float(m[6]),
                             encode_s=float(m[7]), xy=os.path.join(outdir, f"{tag}.xy.f{f:g}.png")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=os.path.expanduser("~/.cache/weft-bench"))
    ap.add_argument("--weft", default="target/release/weft")
    ap.add_argument("--out", default="/tmp/sc3")
    ap.add_argument("--json")
    ap.add_argument("assets", nargs="*", default=ASSETS)
    a = ap.parse_args()
    res = {}
    for asset in a.assets:
        r = {"bytes": {}, "q": {}}
        src4 = load(f"{a.work}/eq_src/{asset}/4096/normal.png")
        src2 = load(f"{a.work}/eq_src/{asset}/2048/normal.png")
        # ---- weft MLP (LOW rdo-4) decode: 4096, vs 4096 source
        mlp = load(f"{a.work}/decoded/{asset}/weft_rdo4/normal_x+normal_y+normal_z.png")
        r["q"]["mlp_low_rdo4_4k"] = angular(src4, mlp, "rgb")
        # ---- BC5 from weft dds-cache (MLP decode -> BC5), 4096
        p = f"{a.work}/dds_bc1/{asset}/{asset}_normal.dds"
        r["q"]["bc5_via_weft_4k"] = angular(src4, bc5_dds(p), "xy")
        # ---- bc7enc BC5 direct from source
        r["q"]["bc5_direct_4k"] = angular(src4, bc5_dds(f"{a.work}/eq/{asset}/src_bc1_bc5_bc4_4k/dds/normal.dds"), "xy")
        bc2 = bc5_dds(f"{a.work}/eq/{asset}/equal_bytes_bc1_bc5_bc4_2k/dds/normal.dds")
        r["q"]["bc5_direct_2k"] = angular(src2, bc2, "xy")
        r["q"]["bc5_direct_2k_up4k"] = angular(src4, up(bc2, 4096), "xy")
        # ---- NP03 at 4096 and 2048
        for side, src, ref in ((4096, f"{a.work}/eq_src/{asset}/4096/normal.png", src4), (2048, f"{a.work}/eq_src/{asset}/2048/normal.png", src2)):
            tag = f"{asset}.{side}"
            for row in np03(a.weft, src, f"{a.out}/{asset}", tag):
                xy = load(row["xy"])
                k = f"np03_f{row['frac']:g}_{side // 1024}k"
                r["q"][k] = angular(ref, xy, "xy")
                r["bytes"][k] = row["chain_bytes"]
                r["bytes"][f"bc5_chain_{side // 1024}k"] = row["bc5_chain_bytes"]
                r.setdefault("rust_check", {})[k] = (row["rust_mean"], row["rust_p99"])
                r.setdefault("encode_s", {})[k] = row["encode_s"]
                if side == 2048:
                    r["q"][k + "_up4k"] = angular(src4, up(xy, 4096), "xy")
        res[asset] = r
        print(asset, json.dumps({k: [round(v[0], 3), round(v[1], 3)] for k, v in r["q"].items()}), flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
