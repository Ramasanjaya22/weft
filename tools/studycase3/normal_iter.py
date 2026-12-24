#!/usr/bin/env python3
"""Studycase 3 iteration: NP03 encoder variants vs bc7enc BC5 at the same resolution.

Scores mip0 (mean / p99 angle vs the 8-bit source) for each variant from
`weft normal-plane --png`, and reports win/tie/loss against the pre-existing bc7enc BC5 DDS.

Usage: sc3-iter.py --weft target/release/weft --out /tmp/sc3it \
         --variants hq:0,0.1 angular:0,0.1 [assets...]
"""
import argparse, json, os, re, subprocess
import numpy as np

WORK = os.path.expanduser("~/.cache/weft-bench")
ASSETS = ["metal_plate_02", "green_metal_rust", "corrugated_iron",
          "cobblestone_floor_08", "bark_willow", "fabric_pattern_07"]


def load(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def unit(rgb):
    v = rgb.astype(np.float32) / 255.0 * 2.0 - 1.0
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def rebuild_xy(xy):
    nx = xy[..., 0].astype(np.float32) / 255.0 * 2.0 - 1.0
    ny = xy[..., 1].astype(np.float32) / 255.0 * 2.0 - 1.0
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, None))
    n = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
    return np.stack([nx / n, ny / n, nz / n], axis=-1)


def angular_xy(src_rgb, dec):
    out = []
    for y in range(0, src_rgb.shape[0], 256):
        s = unit(src_rgb[y:y + 256])
        d = rebuild_xy(dec[y:y + 256])
        out.append(np.degrees(np.arccos(np.clip(np.sum(s * d, axis=-1), -1, 1))).ravel())
    a = np.concatenate(out)
    return float(a.mean()), float(np.percentile(a, 99))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weft", default="target/release/weft")
    ap.add_argument("--out", default="/tmp/sc3it")
    ap.add_argument("--json")
    ap.add_argument("--variants", default="hq:0,0.1;angular:0,0.1")
    ap.add_argument("--select", default="worst")
    ap.add_argument("--rad", default="5")
    ap.add_argument("--l4", default="2")
    ap.add_argument("assets", nargs="*", default=ASSETS)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    variants = [v.split(":") for v in a.variants.split(";")]
    variants = [(v[0], v[1], v[2] if len(v) > 2 else a.select, v[3] if len(v) > 3 else a.rad,
                 v[4] if len(v) > 4 else a.l4) for v in variants]
    res = {}
    for asset in a.assets:
        src = load(f"{WORK}/eq_src/{asset}/4096/normal.png")
        base = load(f"{WORK}/eq/{asset}/src_bc1_bc5_bc4_4k/dds/normal.dds")
        r = {"bc5_bc7enc_4k": angular_xy(src, base), "variants": {}}
        for enc, fracs, select, rad, l4 in variants:
            tag = f"{asset}.{enc}.{select}.r{rad}.l{l4}"
            dump = f"{a.out}/{tag}.png"
            cmd = [a.weft, "normal-plane", "--method", "np03", "--png",
                   f"{WORK}/eq_src/{asset}/4096/normal.png",
                   "--bc4-encoder", enc, "--upgrade-frac", fracs, "--dump-xy", dump,
                   "--upgrade-select", select, "--bc4-radius", rad, "--l4-search", l4]
            txt = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
            for line in txt.splitlines():
                m = re.search(r"frac=([\d.]+) .*chain_bytes=(\d+) bc5_chain_bytes=(\d+) .*mip0_mean_deg=([\d.]+) mip0_p99_deg=([\d.]+) encode_s=([\d.]+)", line)
                if not m:
                    continue
                frac = float(m[1])
                p = dump.replace(".png", f".f{frac:g}.png") if "," in fracs else dump
                mean, p99 = angular_xy(src, load(p))
                r["variants"][f"{enc}_{select}_r{rad}_l{l4}_f{frac:g}"] = dict(
                    mean=mean, p99=p99, rust_mean=float(m[4]), rust_p99=float(m[5]),
                    bytes=int(m[2]), bc5_bytes=int(m[3]), encode_s=float(m[6]))
        res[asset] = r
        print(asset, r["bc5_bc7enc_4k"], json.dumps({k: [round(v["mean"], 4), round(v["p99"], 4)] for k, v in r["variants"].items()}), flush=True)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    # win table
    keys = sorted({k for r in res.values() for k in r["variants"]})
    print("\nwins vs bc5_bc7enc_4k (tie = within 0.0005 deg):")
    for k in keys:
        wm = wp = 0
        for asset in a.assets:
            b = res[asset]["bc5_bc7enc_4k"]
            v = res[asset]["variants"].get(k)
            if not v:
                continue
            if v["mean"] < b[0] - 5e-4:
                wm += 1
            if v["p99"] < b[1] - 5e-4:
                wp += 1
        print(f"  {k:14s} mean {wm}/6  p99 {wp}/6")


if __name__ == "__main__":
    main()
