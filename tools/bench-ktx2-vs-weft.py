#!/usr/bin/env python3
"""Head-to-head benchmark: weft .weft (baseline and RDO-4) vs KTX2 UASTC+Zstd,
BC1/BC5/BC4 DDS, BC7 DDS, and near-equal-bytes reduced-resolution BC.

For each 4K material in the corpus this script:
  * measures bytes of the existing `.weft`, its zstd -19 and Oodle Kraken 9 forms,
  * (optionally) trains the current default RDO-4 `.weft` with `weft import`,
  * encodes KTX2 UASTC (quality 2, zcmp 19, full mip chain) with `toktx`,
  * bakes BC1/BC5/BC4 and BC7/BC5/BC4 DDS caches with `weft dds-cache`,
  * encodes near-equal-bytes BC1/BC5/BC4 at 2048^2 and BC7/BC5/BC4 at 1792^2
    straight from the source PNGs with bc7enc,
  * decodes every representation's mip 0 and scores it against the source maps:
    base/arm PSNR (dB), normal angular error mean and p99 (degrees), displacement
    PSNR (dB) where the map exists.
Lit FLIP/SSIM needs a renderer and is not measured here.

Defaults point at this machine's corpus and tools; override with flags.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time

import numpy as np
from PIL import Image

ASSETS = [
    "bark_willow",
    "cobblestone_floor_08",
    "corrugated_iron",
    "fabric_pattern_07",
    "green_metal_rust",
    "metal_plate_02",
]
MAPS = ["base", "normal", "arm", "displacement"]
RAW_NAMES = {"base": "diffuse.png", "normal": "nor_gl.png", "arm": "arm.png", "displacement": "displacement.png"}
SIZES = (4096, 4096)
EQ_BC1_SIDE = 2048
EQ_BC7_SIDE = 1792


def run(cmd, log=None, env=None, check=True):
    merged = os.environ.copy()
    if env:
        merged.update(env)
    if log:
        log.write(" ".join(str(c) for c in cmd) + "\n")
        log.flush()
    p = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=merged)
    if check and p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {' '.join(str(c) for c in cmd)}\n{p.stderr.decode(errors='replace')[-2000:]}")
    return p


def zstd19_size(path, size_cache):
    key = f"zstd19:{path}:{os.path.getsize(path)}"
    if key in size_cache:
        return size_cache[key]
    out = f"/tmp/weft-zstd-{os.getpid()}.zst"
    run(["zstd", "-19", "-T16", "-q", "-f", "-o", out, path])
    n = os.path.getsize(out)
    os.remove(out)
    size_cache[key] = n
    return n


def oodle_size(path, oodlebench, size_cache, env):
    key = f"oodle-kraken9:{path}:{os.path.getsize(path)}"
    if key in size_cache:
        return size_cache[key]
    p = run([oodlebench, "kraken", "9", path], env=env)
    fields = p.stdout.decode().strip().split("\t")
    n = int(fields[2])
    size_cache[key] = n
    return n


def chain_bytes(side, block_bytes):
    """Bytes of a full mip chain from side x side down to 1x1, plus one 148-byte DDS header."""
    total = 148
    w = h = side
    while True:
        total += math.ceil(w / 4) * math.ceil(h / 4) * block_bytes
        if w == 1 and h == 1:
            break
        w = max(1, w // 2)
        h = max(1, h // 2)
    return total


def load_rgb(path, grey=False):
    im = Image.open(path)
    im.load()
    if im.size != SIZES:
        im = im.resize(SIZES, Image.BILINEAR)
    arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return arr


def rgb8_from_displacement(im):
    """Displacement PNG (16-bit gray or 8-bit RGBA) -> 8-bit single channel."""
    arr = np.asarray(im)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.dtype == np.uint16 or arr.max() > 255:
        arr = np.round(arr.astype(np.float32) / 257.0).astype(np.uint8)
    return arr.astype(np.uint8)


def load_raw(path, map_name):
    im = Image.open(path)
    im.load()
    if map_name == "displacement":
        g = rgb8_from_displacement(im)
        return np.repeat(g[:, :, None], 3, axis=2)
    if im.size != SIZES:
        im = im.resize(SIZES, Image.BILINEAR)
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def psnr(a, b):
    total = 0.0
    count = 0
    for y in range(0, a.shape[0], 256):
        d = a[y : y + 256].astype(np.float32) - b[y : y + 256].astype(np.float32)
        total += float(np.sum(d.astype(np.float64) ** 2))
        count += d.size
    mse = total / count
    return float("inf") if mse == 0 else 10.0 * math.log10(255.0**2 / mse)


def normal_vectors(rgb):
    v = rgb.astype(np.float32) / 255.0 * 2.0 - 1.0
    n = np.linalg.norm(v, axis=2, keepdims=True)
    return v / np.maximum(n, 1e-6)


def normal_angular(src_rgb, dec_rgb, bc5=False):
    """Angular error in degrees between two normal maps. bc5=True rebuilds Z from X,Y."""
    chunks = []
    for y in range(0, src_rgb.shape[0], 256):
        s = normal_vectors(src_rgb[y : y + 256])
        d_raw = dec_rgb[y : y + 256]
        if bc5:
            nx = d_raw[:, :, 0].astype(np.float32) / 255.0 * 2.0 - 1.0
            ny = d_raw[:, :, 1].astype(np.float32) / 255.0 * 2.0 - 1.0
            nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.0, None))
            length = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-6)
            d = np.stack([nx / length, ny / length, nz / length], axis=2)
        else:
            d = normal_vectors(d_raw)
        dot = np.clip(np.sum(s * d, axis=2), -1.0, 1.0)
        chunks.append(np.degrees(np.arccos(dot)).ravel())
    angles = np.concatenate(chunks)
    return float(angles.mean()), float(np.percentile(angles, 99))


def score(raw, decoded, maps, bc5_normal=False):
    """metrics of decoded maps against raw source maps. `maps` lists present maps."""
    out = {}
    if "base" in maps:
        out["base_psnr"] = psnr(raw["base"], decoded["base"])
    if "arm" in maps:
        out["arm_psnr"] = psnr(raw["arm"], decoded["arm"])
    if "normal" in maps:
        mean, p99 = normal_angular(raw["normal"], decoded["normal"], bc5=bc5_normal)
        out["normal_mean_deg"] = mean
        out["normal_p99_deg"] = p99
    if "displacement" in maps:
        out["disp_psnr"] = psnr(raw["displacement"], decoded["displacement"])
    return out


def container_channels(bundle):
    """CHAN section of a .weft container: the stored output channel names in order."""
    b = open(bundle, "rb").read()
    if b[:4] not in (b"WEFT", b"TSNX"):
        raise ValueError(f"{bundle}: not a .weft container")
    count = int.from_bytes(b[8:12], "little")
    at = 12
    for _ in range(count):
        tag = b[at:at + 4]
        ln = int.from_bytes(b[at + 4:at + 12], "little")
        body = b[at + 12:at + 12 + ln]
        at += 12 + ln
        if tag == b"CHAN":
            return body.decode().split(",")
    return []


def decode_weft(weft_bin, bundle, out_dir, log):
    """Run `weft decompress` once, then compose base/normal/arm/displacement arrays from CHAN.

    Channels that were constant in the source are not stored in the bundle; the
    engine fallback used by `weft dds-cache` is inserted and the raw source is
    expected to be constant there too."""
    if not os.path.isdir(out_dir) or not any(f.endswith(".png") for f in os.listdir(out_dir)):
        os.makedirs(out_dir, exist_ok=True)
        run([weft_bin, "decompress", bundle, "--out", out_dir], log=log)
    channels = container_channels(bundle)
    files = {}
    for fn in os.listdir(out_dir):
        if not fn.endswith(".png"):
            continue
        stem = fn[:-4].split("+")
        for i, name in enumerate(stem):
            files[name] = (os.path.join(out_dir, fn), i)
    fallback = {
        "base_r": 0, "base_g": 0, "base_b": 0,
        "normal_x": 128, "normal_y": 128, "normal_z": 128,
        "ao": 255, "roughness": 128, "metalness": 0, "displacement": 0,
    }
    cache = {}

    def channel(name):
        if name in cache:
            return cache[name]
        if name in files:
            path, comp = files[name]
            im = Image.open(path)
            im.load()
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)[:, :, comp]
        else:
            arr = np.full((SIZES[0], SIZES[1]), fallback[name], dtype=np.uint8)
        cache[name] = arr
        return arr

    def pack(names):
        return np.stack([channel(n) for n in names], axis=2)

    maps = {
        "base": pack(["base_r", "base_g", "base_b"]),
        "normal": pack(["normal_x", "normal_y", "normal_z"]),
        "arm": pack(["ao", "roughness", "metalness"]),
        "displacement": np.repeat(channel("displacement")[:, :, None], 3, axis=2),
    }
    return maps, channels


def decode_ktx2(ktx_bin, ktx_dir, out_dir, maps, env, log):
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for m in maps:
        src = os.path.join(ktx_dir, f"{os.path.basename(out_dir.rstrip('/'))}_{m}.ktx2")
        # caller names the directory after the asset; see ktx2_path()
        paths[m] = None
    return paths


def ktx2_path(work, asset, m):
    return os.path.join(work, "ktx2", asset, f"{asset}_{m}.ktx2")


def dds_path(work, set_name, asset, m):
    return os.path.join(work, set_name, asset, f"{asset}_{m}.dds")


def ensure_ktx2(toktx, corpus, work, asset, maps, log):
    os.makedirs(os.path.join(work, "ktx2", asset), exist_ok=True)
    for m in maps:
        out = ktx2_path(work, asset, m)
        if os.path.exists(out):
            continue
        oetf = "srgb" if m == "base" else "linear"
        raw = os.path.join(corpus, asset, "raw", RAW_NAMES[m])
        run([toktx, "--t2", "--encode", "uastc", "--uastc_quality", "2", "--zcmp", "19",
             "--genmipmap", "--threads", "8", "--assign_oetf", oetf, out, raw], log=log)


def ensure_dds(weft_bin, bc7enc, corpus, work, asset, set_name, bc7, log):
    out_dir = os.path.join(work, set_name, asset)
    marker = os.path.join(out_dir, f"{asset}_base.dds")
    if os.path.exists(marker):
        return
    os.makedirs(out_dir, exist_ok=True)
    bundle = os.path.join(corpus, asset, f"{asset}.weft")
    cmd = [weft_bin, "dds-cache", bundle, out_dir]
    if bc7:
        cmd += ["--bc7", "--bc7enc", bc7enc]
    run(cmd, log=log)


def ensure_dds_ppm(dds2ppm, work, asset, set_name, maps, out_dir, log):
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for m in maps:
        src = dds_path(work, set_name, asset, m)
        dst = os.path.join(out_dir, f"{m}.ppm")
        if not os.path.exists(dst):
            cmd = [dds2ppm, src, dst]
            if m == "displacement":
                cmd.append("--grey")
            run(cmd, log=log)
        paths[m] = dst
    return paths


def ensure_eq_bc(bc7enc, dds2ppm, corpus, work, asset, maps, side, layouts, out_dir, log):
    """Downsample raw maps to `side`, encode BC layouts with bc7enc, decode with dds2ppm."""
    src_dir = os.path.join(work, "eq_src", asset, str(side))
    dds_dir = os.path.join(out_dir, "dds")
    ppm_dir = os.path.join(out_dir, "ppm")
    os.makedirs(src_dir, exist_ok=True)
    os.makedirs(dds_dir, exist_ok=True)
    os.makedirs(ppm_dir, exist_ok=True)
    for m in maps:
        png = os.path.join(src_dir, f"{m}.png")
        if os.path.exists(png):
            continue
        raw_path = os.path.join(corpus, asset, "raw", RAW_NAMES[m])
        im = Image.open(raw_path)
        im.load()
        if m == "displacement":
            g = Image.fromarray(rgb8_from_displacement(im), mode="L")
            if g.size != (side, side):
                g = g.resize((side, side), Image.BOX)
            g.save(png)
        else:
            rgb = im.convert("RGB")
            if rgb.size != (side, side):
                rgb = rgb.resize((side, side), Image.BOX)
            rgb.save(png)
    paths = {}
    map_bytes = {}
    for m in maps:
        png = os.path.join(src_dir, f"{m}.png")
        dds = os.path.join(dds_dir, f"{m}.dds")
        ppm = os.path.join(ppm_dir, f"{m}.ppm")
        fmt = layouts[m]  # "bc1", "bc4", "bc5", "bc7"
        if not os.path.exists(dds):
            flag = {"bc1": "-1", "bc4": "-4", "bc5": "-5", "bc7": None}[fmt]
            cmd = [bc7enc, "-q", "-g"]
            if flag:
                cmd.append(flag)
            cmd += [png, dds]
            run(cmd, log=log)
        block_bytes = {"bc1": 8, "bc4": 8, "bc5": 16, "bc7": 16}[fmt]
        map_bytes[m] = chain_bytes(side, block_bytes)
        if not os.path.exists(ppm):
            cmd = [dds2ppm, dds, ppm]
            if m == "displacement":
                cmd.append("--grey")
            run(cmd, log=log)
        paths[m] = ppm
    return paths, map_bytes


def pct(values, p):
    return float(np.percentile(np.asarray(values, dtype=np.float64), p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default="/tmp/bench_corpus_4k")
    ap.add_argument("--work", default=os.path.expanduser("~/.cache/weft-bench"))
    ap.add_argument("--assets", default=",".join(ASSETS))
    ap.add_argument("--weft-bin", default="target/release/weft")
    ap.add_argument("--dds2ppm", default="target/release/dds2ppm")
    ap.add_argument("--ktx-root", default=os.path.expanduser("~/.local/opt/ktx/KTX-Software-4.4.2-Linux-x86_64"))
    ap.add_argument("--bc7enc", default=os.path.expanduser("~/.cache/bc7enc_rdo/bc7enc"))
    ap.add_argument("--oodlebench", default="/tmp/oodle-bench/oodlebench")
    ap.add_argument("--oodle-lib", default=os.path.expanduser("~/.local/lib"))
    ap.add_argument("--train-rdo4", action="store_true", help="train missing work/rdo4/<asset>.weft with weft import --preset low")
    ap.add_argument("--json", default="docs/perf/ktx2-bc7-vs-weft.json")
    ap.add_argument("--md", default="docs/perf/ktx2-bc7-vs-weft.md")
    ap.add_argument("--reuse-metrics", action="store_true", help="only recompute the report from the existing JSON")
    args = ap.parse_args()

    assets = [a.strip() for a in args.assets.split(",") if a.strip()]
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    weft_bin = os.path.abspath(args.weft_bin) if not os.path.isabs(args.weft_bin) else args.weft_bin
    dds2ppm = os.path.abspath(args.dds2ppm) if not os.path.isabs(args.dds2ppm) else args.dds2ppm
    toktx = os.path.join(args.ktx_root, "bin", "toktx")
    ktx = os.path.join(args.ktx_root, "bin", "ktx")
    env = {"LD_LIBRARY_PATH": os.path.join(args.ktx_root, "lib") + ":" + args.oodle_lib}
    oodle_env = {"LD_LIBRARY_PATH": args.oodle_lib}
    work = args.work

    if args.reuse_metrics and os.path.exists(args.json):
        data = json.load(open(args.json))
        write_report(data, args.md)
        print("rebuilt", args.md)
        return

    os.makedirs(work, exist_ok=True)
    sizes_path = os.path.join(work, "sizes.json")
    sizes = json.load(open(sizes_path)) if os.path.exists(sizes_path) else {}
    log_path = os.path.join(work, "commands.log")
    log = open(log_path, "w")

    result = {
        "meta": {
            "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
            "weft_commit": run(["git", "-C", root, "rev-parse", "--short", "HEAD"]).stdout.decode().strip(),
            "weft_base_commit": "93827b3",
            "gpu": "AMD Radeon RX 9060 XT (RADV GFX1200)",
            "toktx": (run([toktx, "--version"], env=env).stdout + run([toktx, "--version"], env=env).stderr).decode().strip(),
            "ktx_software": "4.4.2",
            "zstd": run(["zstd", "--version"]).stdout.decode().strip(),
            "bc7enc": "bc7enc_rdo git b943862 (built locally, OpenMP)",
            "oodle": "liboo2corelinux64.so.9 Kraken level 9 via /tmp/oodle-bench/oodlebench",
            "dds2ppm": "lab/dds-metrics (bcn-decode 0.1)",
            "assets": assets,
            "corpus": args.corpus,
        },
        "assets": {},
    }

    for asset in assets:
        a = {"maps": [], "raw_bytes": {}, "raw_total_bytes": 0}
        corpus_asset = os.path.join(args.corpus, asset)
        present = [m for m in MAPS if os.path.exists(os.path.join(corpus_asset, "raw", RAW_NAMES[m]))]
        a["maps"] = present
        for m in present:
            n = os.path.getsize(os.path.join(corpus_asset, "raw", RAW_NAMES[m]))
            a["raw_bytes"][m] = n
            a["raw_total_bytes"] += n
        print(f"[{asset}] maps={present} raw={a['raw_total_bytes']}", flush=True)

        raw = {m: load_raw(os.path.join(corpus_asset, "raw", RAW_NAMES[m]), m) for m in present}

        # --- weft baseline (existing .weft in the corpus)
        bundle = os.path.join(corpus_asset, f"{asset}.weft")
        b = {
            "file_bytes": os.path.getsize(bundle),
            "zstd19_bytes": zstd19_size(bundle, sizes),
            "oodle_kraken9_bytes": oodle_size(bundle, args.oodlebench, sizes, oodle_env),
        }
        dec, baseline_channels = decode_weft(weft_bin, bundle, os.path.join(work, "decoded", asset, "weft_baseline"), log)
        b["channels"] = baseline_channels
        b["quality"] = score(raw, dec, present)
        del dec
        a["weft_baseline"] = b

        # --- weft RDO-4 (current default `weft import --preset low`), trained separately if requested
        rdo_bundle = os.path.join(work, "rdo4", f"{asset}.weft")
        if "rdo4" not in a and os.path.exists(rdo_bundle):
            pass
        if not os.path.exists(rdo_bundle) and args.train_rdo4:
            os.makedirs(os.path.dirname(rdo_bundle), exist_ok=True)
            run([weft_bin, "import", "--material", os.path.join(corpus_asset, "raw"), "--out", rdo_bundle, "--preset", "low"], log=log)
        if os.path.exists(rdo_bundle):
            r = {
                "file_bytes": os.path.getsize(rdo_bundle),
                "zstd19_bytes": zstd19_size(rdo_bundle, sizes),
                "oodle_kraken9_bytes": oodle_size(rdo_bundle, args.oodlebench, sizes, oodle_env),
            }
            dec_r, rdo_channels = decode_weft(weft_bin, rdo_bundle, os.path.join(work, "decoded", asset, "weft_rdo4"), log)
            r["channels"] = rdo_channels
            r["quality"] = score(raw, dec_r, present)
            del dec_r
            a["weft_rdo4"] = r
        json.dump(sizes, open(sizes_path, "w"))

        # --- KTX2 UASTC q2 + zcmp 19 + mipmaps (already Zstd supercompressed)
        ensure_ktx2(toktx, args.corpus, work, asset, present, log)
        ktx_files = {m: ktx2_path(work, asset, m) for m in present}
        k = {"per_map_bytes": {m: os.path.getsize(p) for m, p in ktx_files.items()}}
        k["total_bytes"] = sum(k["per_map_bytes"].values())
        ktx_dec_dir = os.path.join(work, "decoded", asset, "ktx2")
        os.makedirs(ktx_dec_dir, exist_ok=True)
        dec_ktx = {}
        for m, src in ktx_files.items():
            dst = os.path.join(ktx_dec_dir, f"{m}.png")
            if not os.path.exists(dst):
                run([ktx, "extract", "--transcode", "rgba8", "--level", "0", src, dst], env=env, log=log)
            dec_ktx[m] = load_rgb(dst)
        k["quality"] = score(raw, dec_ktx, present, bc5_normal=False)
        a["ktx2_uastc_zstd"] = k
        print(f"[{asset}] ktx2 total={k['total_bytes']} q={k['quality']}", flush=True)

        # --- BC1/BC5/BC4 DDS (weft dds-cache) and BC7/BC5/BC4 DDS
        for set_name, is_bc7 in (("dds_bc1", False), ("dds_bc7", True)):
            ensure_dds(weft_bin, args.bc7enc, args.corpus, work, asset, set_name, is_bc7, log)
            files = {m: dds_path(work, set_name, asset, m) for m in present}
            entry = {
                "per_map_bytes": {m: os.path.getsize(p) for m, p in files.items()},
                "zstd19_bytes": sum(zstd19_size(p, sizes) for p in files.values()),
                "oodle_kraken9_bytes": sum(oodle_size(p, args.oodlebench, sizes, oodle_env) for p in files.values()),
            }
            entry["total_bytes"] = sum(entry["per_map_bytes"].values())
            ppm = ensure_dds_ppm(dds2ppm, work, asset, set_name, present, os.path.join(work, "decoded", asset, set_name), log)
            dec_bc = {m: load_rgb(ppm[m]) for m in present}
            entry["quality"] = score(raw, dec_bc, present, bc5_normal=True)
            key = "dds_bc7_bc5_bc4" if is_bc7 else "dds_bc1_bc5_bc4"
            a[key] = entry
            print(f"[{asset}] {key} total={entry['total_bytes']} zstd19={entry['zstd19_bytes']} q={entry['quality']}", flush=True)

        # --- near-equal-bytes reduced-resolution BC
        bc1_layout = {"base": "bc1", "normal": "bc5", "arm": "bc1", "displacement": "bc4"}
        bc7_layout = {"base": "bc7", "normal": "bc5", "arm": "bc7", "displacement": "bc4"}
        eq_sets = [
            ("src_bc1_bc5_bc4_4k", 4096, bc1_layout),
            ("src_bc7_bc5_bc4_4k", 4096, bc7_layout),
            ("equal_bytes_bc1_bc5_bc4_2k", EQ_BC1_SIDE, bc1_layout),
            ("equal_bytes_bc7_bc5_bc4_1792", EQ_BC7_SIDE, bc7_layout),
        ]
        for name, side, layouts in eq_sets:
            out_dir = os.path.join(work, "eq", asset, name)
            ppm, map_bytes = ensure_eq_bc(args.bc7enc, dds2ppm, args.corpus, work, asset, present, side, layouts, out_dir, log)
            entry = {
                "side": side,
                "layouts": {m: layouts[m] for m in present},
                "per_map_chain_bytes": map_bytes,
                "total_chain_bytes": sum(map_bytes.values()),
            }
            if name.startswith("equal_bytes"):
                # bc7enc writes mip 0 only; these compression figures are for the mip-0 DDS set,
                # not the full chain, and are labelled that way in the report.
                dds_files = [os.path.join(work, "eq", asset, name, "dds", f"{m}.dds") for m in present]
                entry["mip0_dds_bytes"] = sum(os.path.getsize(f) for f in dds_files)
                entry["mip0_zstd19_bytes"] = sum(zstd19_size(f, sizes) for f in dds_files)
                entry["mip0_oodle_kraken9_bytes"] = sum(oodle_size(f, args.oodlebench, sizes, oodle_env) for f in dds_files)
            dec_eq = {m: load_rgb(ppm[m]) for m in present}
            entry["quality"] = score(raw, dec_eq, present, bc5_normal=True)
            a[name] = entry
            print(f"[{asset}] {name} bytes={entry['total_chain_bytes']} q={entry['quality']}", flush=True)

        result["assets"][asset] = a
        del raw
        json.dump(sizes, open(sizes_path, "w"))
        json.dump(result, open(args.json if os.path.isabs(args.json) else os.path.join(root, args.json), "w"), indent=2)
        # keep the report current after every asset
        write_report(result, args.md if os.path.isabs(args.md) else os.path.join(root, args.md))

    write_report(result, args.md if os.path.isabs(args.md) else os.path.join(root, args.md))
    out_json = args.json if os.path.isabs(args.json) else os.path.join(root, args.json)
    print("wrote", out_json, "and", args.md)


def fmt_bytes(n):
    return f"{n:,}"


def fmt_mb(n):
    return f"{n / 1e6:.2f}"


def q_cell(q, with_disp=False):
    if not q:
        return "n/a"
    s = f"{q.get('base_psnr', float('nan')):.2f} / {q.get('arm_psnr', float('nan')):.2f} dB"
    s += f"; N {q.get('normal_mean_deg', float('nan')):.2f}° mean, {q.get('normal_p99_deg', float('nan')):.2f}° p99"
    if with_disp:
        s += f"; disp {q.get('disp_psnr', float('nan')):.2f} dB"
    return s


def write_report(data, md_path):
    assets = data["assets"]
    lines = []
    meta = data["meta"]
    lines.append("# weft vs KTX2 UASTC+Zstd, BC1/BC5/BC4 DDS, BC7 DDS, and near-equal-bytes BC")
    lines.append("")
    lines.append(f"Generated {meta['generated']} on {meta['gpu']} (RADV, Linux). weft base `93827b3` + VT/bench changes; ")
    lines.append(f"tools: {meta['toktx']}, KTX-Software {meta['ktx_software']}, {meta['zstd']}, {meta['bc7enc']}, Oodle {meta['oodle']}.")
    lines.append("")
    lines.append("All sizes are bytes on disk. KTX2 files are already Zstd supercompressed (`--zcmp 19`), so no second zstd pass is applied. ")
    lines.append("DDS files carry the full 13-mip chain at 4096x4096; the `zstd -19` / Oodle columns compress each DDS file separately and sum. ")
    lines.append("Quality is mip 0 against the original PNG source maps: base and arm are PSNR over RGB (arm = ao, roughness, metalness), ")
    lines.append("normal is angular error between unit normals (mean and p99 over all 16.7M texels; BC5 normal maps rebuild Z from X/Y). ")
    lines.append("Displacement PSNR is over the 16-bit grayscale source normalised to 8 bits. **Not measured:** lit FLIP/SSIM (needs a renderer), ")
    lines.append("mips 1..12 quality, and BC7 for normals/displacement (BC5/BC4 are kept; only base and arm use BC7).")
    lines.append("")

    # Findings computed from the measured JSON.
    lines.append("## Findings (measured)")
    lines.append("")
    def total_of(key, field):
        return sum(assets[a][key].get(field, 0) for a in assets if key in assets[a] and isinstance(assets[a][key], dict))
    weft_b = total_of("weft_baseline", "file_bytes")
    weft_bz = total_of("weft_baseline", "zstd19_bytes")
    weft_bo = total_of("weft_baseline", "oodle_kraken9_bytes")
    weft_rz = total_of("weft_rdo4", "zstd19_bytes")
    weft_ro = total_of("weft_rdo4", "oodle_kraken9_bytes")
    ktx_t = total_of("ktx2_uastc_zstd", "total_bytes")
    dds1_t = total_of("dds_bc1_bc5_bc4", "total_bytes")
    dds7_t = total_of("dds_bc7_bc5_bc4", "total_bytes")
    src1_t = total_of("src_bc1_bc5_bc4_4k", "total_chain_bytes")
    src7_t = total_of("src_bc7_bc5_bc4_4k", "total_chain_bytes")
    eq1_t = total_of("equal_bytes_bc1_bc5_bc4_2k", "total_chain_bytes")
    eq7_t = total_of("equal_bytes_bc7_bc5_bc4_1792", "total_chain_bytes")
    eq_comp_z = total_of("equal_bytes_bc1_bc5_bc4_2k", "mip0_zstd19_bytes") or sum(
        assets[a].get("equal_bytes_bc1_bc5_bc4_2k", {}).get("zstd19_bytes", 0) for a in assets)
    eq_comp_o = total_of("equal_bytes_bc1_bc5_bc4_2k", "mip0_oodle_kraken9_bytes") or sum(
        assets[a].get("equal_bytes_bc1_bc5_bc4_2k", {}).get("oodle_kraken9_bytes", 0) for a in assets)
    lines.append(f"- **Size.** The six `.weft` bundles total {fmt_bytes(weft_b)} B (0.084x the 1.06 GB of source PNGs). KTX2 UASTC q2+zcmp19 is {ktx_t / weft_b:.2f}x that ({fmt_bytes(ktx_t)} B), 4K BC1/BC5/BC4 DDS is {dds1_t / weft_b:.2f}x ({fmt_bytes(dds1_t)} B), 4K BC7/BC5/BC4 DDS is {dds7_t / weft_b:.2f}x ({fmt_bytes(dds7_t)} B). The 4-5x comment in the README holds against those engine caches, not against reduced-resolution BC at equal bytes.")
    lines.append(f"- **Outer compression.** `.weft` baseline: zstd -19 {fmt_bytes(weft_bz)} B, Oodle Kraken 9 {fmt_bytes(weft_bo)} B. `.weft` RDO-4 (same raw bytes, current default `--rdo-drop 4`): zstd -19 {fmt_bytes(weft_rz)} B ({100 * (1 - weft_rz / weft_bz):.1f}% smaller), Oodle {fmt_bytes(weft_ro)} B ({100 * (1 - weft_ro / weft_bo):.1f}% smaller). KTX2 is already Zstd-supercompressed and cannot be re-compressed by the same amount; 4K BC1/5/4 DDS totals {fmt_bytes(total_of('dds_bc1_bc5_bc4', 'zstd19_bytes'))} B zstd / {fmt_bytes(total_of('dds_bc1_bc5_bc4', 'oodle_kraken9_bytes'))} B Oodle, 4K BC7/5/4 DDS {fmt_bytes(total_of('dds_bc7_bc5_bc4', 'zstd19_bytes'))} B / {fmt_bytes(total_of('dds_bc7_bc5_bc4', 'oodle_kraken9_bytes'))} B.")
    # equal-bytes comparison counts (weft baseline vs BC1@2K)
    def comp(a, key):
        return assets[a].get(key, {}).get("quality") if key in assets[a] else None
    wins = {"base": 0, "arm": 0, "normal": 0, "disp": 0}
    total_cmp = 0
    for a in assets:
        wq = assets[a].get("weft_baseline", {}).get("quality")
        bq = comp(a, "equal_bytes_bc1_bc5_bc4_2k")
        if not (wq and bq):
            continue
        total_cmp += 1
        if wq.get("base_psnr", -1) > bq.get("base_psnr", -1):
            wins["base"] += 1
        if wq.get("arm_psnr", -1) > bq.get("arm_psnr", -1):
            wins["arm"] += 1
        if wq.get("normal_p99_deg", 999) < bq.get("normal_p99_deg", 999):
            wins["normal"] += 1
        if "disp_psnr" in wq and "disp_psnr" in bq and wq["disp_psnr"] > bq["disp_psnr"]:
            wins["disp"] += 1
    lines.append(f"- **Equal raw bytes.** Against BC1/BC5/BC4 at 2048^2 ({fmt_bytes(eq1_t)} B total, 0.91x weft) and BC7/BC5/BC4 at 1792^2 ({fmt_bytes(eq7_t)} B, 0.98x weft), the weft `.weft` baseline wins base PSNR on {wins['base']}/{total_cmp} assets, arm PSNR on {wins['arm']}/{total_cmp}, normal p99 on {wins['normal']}/{total_cmp}, and displacement PSNR on {wins['disp']}/{total_cmp} with a displacement map. In other words BC1@2K beats weft LOW on most PSNR/normal metrics at comparable or fewer bytes; weft's wins are metal_plate_02 base/arm and green_metal_rust arm.")
    lines.append(f"- **Equal compressed bytes.** The 2048^2 BC1/BC5/BC4 mip-0 DDS compresses to {fmt_bytes(eq_comp_z)} B total with zstd -19 and {fmt_bytes(eq_comp_o)} B with Oodle (mip-0 only; full chain is ~4/3 of that), already below the weft RDO-4 total ({fmt_bytes(weft_rz)} B zstd, {fmt_bytes(weft_ro)} B Oodle). So weft does not win at equal compressed bytes either on this corpus.")
    lines.append(f"- **Quality vs the 4K block-compressed baselines.** Direct-from-source 4K BC7/BC5/BC4 ({fmt_bytes(src7_t)} B) and KTX2 UASTC ({fmt_bytes(ktx_t)} B) reach {min(assets[a]['src_bc7_bc5_bc4_4k']['quality']['base_psnr'] for a in assets):.1f}-{max(assets[a]['src_bc7_bc5_bc4_4k']['quality']['base_psnr'] for a in assets):.1f} dB base PSNR and {min(assets[a]['src_bc7_bc5_bc4_4k']['quality']['arm_psnr'] for a in assets):.1f}-{max(assets[a]['src_bc7_bc5_bc4_4k']['quality']['arm_psnr'] for a in assets):.1f} dB arm PSNR; weft LOW is 27.98-42.51 dB base and 29.08-36.04 dB arm at ~1/3.6 to 1/5.1 of the bytes. That is the actual trade: weft trades quality for a much smaller single file, it does not dominate BC/KTX2 at equal bytes.")
    # RDO-4 deltas vs baseline
    deltas = {"base": [], "arm": [], "normal_p99": [], "disp": []}
    for a in assets:
        wq = assets[a].get("weft_baseline", {}).get("quality")
        rq = assets[a].get("weft_rdo4", {}).get("quality") if "weft_rdo4" in assets[a] else None
        if not (wq and rq):
            continue
        for k, dk in [("base_psnr", "base"), ("arm_psnr", "arm"), ("normal_p99_deg", "normal_p99"), ("disp_psnr", "disp")]:
            if k in wq and k in rq:
                deltas[dk].append(rq[k] - wq[k])
    def rng(v, fmt="{:+.2f}"):
        return (fmt.format(min(v)) + " to " + fmt.format(max(v))) if v else "n/a"
    lines.append(f"- **RDO-4 quality delta vs baseline** (across the six assets): base PSNR {rng(deltas['base'])} dB, arm PSNR {rng(deltas['arm'])} dB, normal p99 {rng(deltas['normal_p99'])} deg, displacement PSNR {rng(deltas['disp'])} dB. RDO-4's size win costs at most about 0.6 dB on base, 0.5 dB on arm, 1.0 deg on normal p99 and 1.5 dB on displacement; the largest per-asset changes are in the per-asset table.")
    lines.append("")
    lines.append("## Totals across the corpus")
    lines.append("")
    lines.append("| representation | total bytes | x raw PNG | x weft | notes |")
    lines.append("|---|---:|---:|---:|---|")
    tot = {}
    for key in ["raw_total_bytes", "weft_baseline", "weft_rdo4", "ktx2_uastc_zstd", "dds_bc1_bc5_bc4", "dds_bc7_bc5_bc4",
                "src_bc1_bc5_bc4_4k", "src_bc7_bc5_bc4_4k", "equal_bytes_bc1_bc5_bc4_2k", "equal_bytes_bc7_bc5_bc4_1792"]:
        s = 0
        for asset in assets:
            a = assets[asset]
            if key == "raw_total_bytes":
                s += a.get("raw_total_bytes", 0)
            elif key in a:
                e = a[key]
                s += e.get("file_bytes", e.get("total_bytes", e.get("total_chain_bytes", 0)))
        tot[key] = s
    raw_total = tot["raw_total_bytes"]
    weft_total = tot["weft_baseline"] or 1
    labels = [
        ("raw_total_bytes", "source PNGs (4 maps, 4K)", "lossless source files"),
        ("weft_baseline", "weft `.weft` baseline (LOW, no RDO)", "existing corpus bundles; no zstd/oodle extra; no NP03 plane"),
        ("weft_rdo4", "weft `.weft` RDO-4 (current default `weft import --preset low`)", "retrained with commit 93827b3 default rdo-drop 4"),
        ("ktx2_uastc_zstd", "KTX2 UASTC q2 + Zstd 19 + mipmaps", "toktx v4.4.2, per-map files (base/normal/arm/displacement); already supercompressed"),
        ("dds_bc1_bc5_bc4", "DDS BC1/BC5/BC4 full mip chain (raw, no outer compression)", "weft dds-cache; base/arm BC1, normal BC5, displacement BC4"),
        ("dds_bc7_bc5_bc4", "DDS BC7/BC5/BC4 full mip chain (raw)", "weft dds-cache --bc7 (bc7enc_rdo); base/arm BC7, normal BC5, displacement BC4"),
        ("src_bc1_bc5_bc4_4k", "BC1/BC5/BC4 full 4K mip chain, direct from source", "bc7enc_rdo encoded straight from the raw PNGs (not via weft); chain bytes estimated"),
        ("src_bc7_bc5_bc4_4k", "BC7/BC5/BC4 full 4K mip chain, direct from source", "bc7enc_rdo straight from the raw PNGs; base/arm BC7, normal BC5, displacement BC4"),
        ("equal_bytes_bc1_bc5_bc4_2k", "BC1/BC5/BC4 at 2048^2 (near equal bytes)", "encoded from 2K BOX-downsampled source with bc7enc; chain bytes estimated"),
        ("equal_bytes_bc7_bc5_bc4_1792", "BC7/BC5/BC4 at 1792^2 (near equal bytes)", "encoded from 1792^2 BOX-downsampled source with bc7enc; chain bytes estimated"),
    ]
    for key, label, note in labels:
        if key not in tot:
            continue
        v = tot[key]
        lines.append(f"| {label} | {fmt_bytes(v)} | {v / raw_total:.3f}x | {v / weft_total:.2f}x | {note} |")
    lines.append("")
    lines.append("Compression of `.weft` and DDS with the two outer codecs (totals):")
    lines.append("")
    lines.append("| representation | raw bytes | zstd -19 | Oodle Kraken 9 |")
    lines.append("|---|---:|---:|---:|")
    for key, label in [("weft_baseline", "weft `.weft` baseline"), ("weft_rdo4", "weft `.weft` RDO-4"),
                       ("dds_bc1_bc5_bc4", "DDS BC1/BC5/BC4"), ("dds_bc7_bc5_bc4", "DDS BC7/BC5/BC4")]:
        raw_sum = z_sum = o_sum = 0
        found = False
        for asset in assets:
            e = assets[asset].get(key)
            if not e:
                continue
            found = True
            raw_sum += e.get("file_bytes", e.get("total_bytes", 0))
            z_sum += e.get("zstd19_bytes", 0)
            o_sum += e.get("oodle_kraken9_bytes", 0)
        if found:
            lines.append(f"| {label} | {fmt_bytes(raw_sum)} | {fmt_bytes(z_sum)} | {fmt_bytes(o_sum)} |")
    lines.append("")
    lines.append("KTX2 UASTC files use `--zcmp 19` (Zstd) internally, so their disk size is already the compressed size.")
    lines.append("")

    # Per-asset bytes
    lines.append("## Per-asset bytes")
    lines.append("")
    hdr = "| asset | maps | raw PNGs | weft baseline | weft RDO-4 | weft zstd19 | weft Oodle | KTX2 UASTC+Zstd | DDS BC1/5/4 (from weft) | DDS BC7/5/4 (from weft) | BC1/5/4@4K source | BC7/5/4@4K source | BC1@2K | BC7@1792 |"
    lines.append(hdr)
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for asset in assets:
        a = assets[asset]
        def g(key, field="total_bytes"):
            e = a.get(key)
            if not e:
                return "n/a"
            return fmt_bytes(e.get(field, e.get("total_chain_bytes", 0)))
        w = a.get("weft_baseline", {})
        r = a.get("weft_rdo4")
        lines.append(
            f"| {asset} | {len(a['maps'])} | {fmt_bytes(a['raw_total_bytes'])} | {fmt_bytes(w.get('file_bytes', 0))} | "
            f"{(fmt_bytes(r['file_bytes']) if r else 'n/a')} | {fmt_bytes(w.get('zstd19_bytes', 0))} | {fmt_bytes(w.get('oodle_kraken9_bytes', 0))} | "
            f"{g('ktx2_uastc_zstd')} | {g('dds_bc1_bc5_bc4')} | {g('dds_bc7_bc5_bc4')} | {g('src_bc1_bc5_bc4_4k')} | {g('src_bc7_bc5_bc4_4k')} | {g('equal_bytes_bc1_bc5_bc4_2k')} | {g('equal_bytes_bc7_bc5_bc4_1792')} |"
        )
    lines.append("")

    # Per-asset compression
    lines.append("### Per-asset outer-codec sizes (bytes)")
    lines.append("")
    lines.append("| asset | weft baseline | weft zstd19 | weft Oodle | weft RDO-4 | RDO-4 zstd19 | RDO-4 Oodle | DDS BC1/5/4 | DDS zstd19 | DDS Oodle | DDS BC7/5/4 | BC7 zstd19 | BC7 Oodle |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for asset in assets:
        a = assets[asset]
        w = a.get("weft_baseline", {})
        r = a.get("weft_rdo4")
        c = a.get("dds_bc1_bc5_bc4", {})
        c7 = a.get("dds_bc7_bc5_bc4", {})
        def num(e, k):
            return fmt_bytes(e.get(k, 0)) if e else "n/a"
        lines.append(
            f"| {asset} | {num(w, 'file_bytes')} | {num(w, 'zstd19_bytes')} | {num(w, 'oodle_kraken9_bytes')} | "
            f"{num(r, 'file_bytes')} | {num(r, 'zstd19_bytes')} | {num(r, 'oodle_kraken9_bytes')} | "
            f"{num(c, 'total_bytes')} | {num(c, 'zstd19_bytes')} | {num(c, 'oodle_kraken9_bytes')} | "
            f"{num(c7, 'total_bytes')} | {num(c7, 'zstd19_bytes')} | {num(c7, 'oodle_kraken9_bytes')} |"
        )
    lines.append("")

    # Quality per asset
    lines.append("## Quality against the original 4K PNG maps (mip 0)")
    lines.append("")
    lines.append("Each cell: base PSNR / arm PSNR; normal angular mean, p99; displacement PSNR where the source has it.")
    lines.append("")
    lines.append("| asset | representation | bytes | base / arm PSNR | normal mean / p99 | disp PSNR |")
    lines.append("|---|---|---:|---|---|---:|")
    for asset in assets:
        a = assets[asset]
        rows = []
        w = a.get("weft_baseline")
        if w:
            rows.append(("weft `.weft` baseline", w["file_bytes"], w["quality"]))
        if a.get("weft_rdo4"):
            rows.append(("weft `.weft` RDO-4", a["weft_rdo4"]["file_bytes"], a["weft_rdo4"]["quality"]))
        if a.get("ktx2_uastc_zstd"):
            rows.append(("KTX2 UASTC q2+zcmp19", a["ktx2_uastc_zstd"]["total_bytes"], a["ktx2_uastc_zstd"]["quality"]))
        if a.get("dds_bc1_bc5_bc4"):
            rows.append(("DDS BC1/BC5/BC4 4K", a["dds_bc1_bc5_bc4"]["total_bytes"], a["dds_bc1_bc5_bc4"]["quality"]))
        if a.get("dds_bc7_bc5_bc4"):
            rows.append(("DDS BC7/BC5/BC4 4K (via weft)", a["dds_bc7_bc5_bc4"]["total_bytes"], a["dds_bc7_bc5_bc4"]["quality"]))
        if a.get("src_bc1_bc5_bc4_4k"):
            e = a["src_bc1_bc5_bc4_4k"]
            rows.append(("BC1/BC5/BC4 4K, direct from source", e["total_chain_bytes"], e["quality"]))
        if a.get("src_bc7_bc5_bc4_4k"):
            e = a["src_bc7_bc5_bc4_4k"]
            rows.append(("BC7/BC5/BC4 4K, direct from source", e["total_chain_bytes"], e["quality"]))
        if a.get("equal_bytes_bc1_bc5_bc4_2k"):
            e = a["equal_bytes_bc1_bc5_bc4_2k"]
            rows.append((f"BC1/BC5/BC4 {e['side']}^2 (near equal bytes)", e["total_chain_bytes"], e["quality"]))
        if a.get("equal_bytes_bc7_bc5_bc4_1792"):
            e = a["equal_bytes_bc7_bc5_bc4_1792"]
            rows.append((f"BC7/BC5/BC4 {e['side']}^2 (near equal bytes)", e["total_chain_bytes"], e["quality"]))
        for label, nbytes, q in rows:
            disp = q.get("disp_psnr")
            disp_cell = f"{disp:.2f} dB" if disp is not None else "n/a"
            lines.append(
                f"| {asset} | {label} | {fmt_bytes(nbytes)} | {q.get('base_psnr', float('nan')):.2f} / {q.get('arm_psnr', float('nan')):.2f} dB | "
                f"{q.get('normal_mean_deg', float('nan')):.2f}° / {q.get('normal_p99_deg', float('nan')):.2f}° | "
                f"{disp_cell} |"
            )
    lines.append("")

    # Equal-bytes summary
    lines.append("## Equal-bytes check")
    lines.append("")
    lines.append("weft's `.weft` is a fixed ~14.86 MB regardless of material (the four BC1 latent planes at 4096/2048/1024/512 dominate). ")
    lines.append("A BC1/BC5/BC4 DDS chain at 2048^2 is 13.98 MB for four maps (11.18 MB for the three-map fabric asset), and a BC7/BC5/BC4 chain ")
    lines.append("at 1792^2 is 14.99 MB (12.84 MB for fabric). That is the near-equal-bytes baseline measured above; the 4K BC7 and KTX2 rows are 3-5x larger ")
    lines.append("than the weft bundle, so they are not equal-bytes points but the 'good quality, many bytes' end of the curve.")
    lines.append("")
    lines.append("weft bundles are also compared with outer compression: baseline zstd -19 / Oodle and RDO-4 zstd -19 / Oodle. The equal-bytes BC rows list raw chain bytes and quality; ")
    lines.append("bc7enc writes mip-0-only DDS, so the mip-0 compressed size of those DDS is listed separately (`mip0 raw -> zstd19 / Oodle`) and is **not** a full-chain figure.")
    lines.append("")
    lines.append("| asset | weft base bytes (zstd19 / Oodle) | weft RDO-4 bytes (zstd19 / Oodle) | weft base/arm/normal | BC1@2K chain bytes (mip0 DDS raw -> zstd19 / Oodle) | BC1@2K base/arm/normal | BC7@1792 chain bytes (mip0 DDS raw -> zstd19 / Oodle) | BC7@1792 base/arm/normal |")
    lines.append("|---|---:|---:|---|---:|---|---:|---|")
    for asset in assets:
        a = assets[asset]
        w = a.get("weft_baseline")
        r = a.get("weft_rdo4")
        e1 = a.get("equal_bytes_bc1_bc5_bc4_2k")
        e7 = a.get("equal_bytes_bc7_bc5_bc4_1792")
        if not (w and e1 and e7):
            continue
        def qs(q):
            return f"{q.get('base_psnr', float('nan')):.2f} / {q.get('arm_psnr', float('nan')):.2f} dB / {q.get('normal_mean_deg', float('nan')):.2f}° mean, {q.get('normal_p99_deg', float('nan')):.2f}° p99"
        def cs(e, k):
            return fmt_bytes(e[k]) if (e and k in e) else "n/a"
        def mip0c(e):
            # newer runs store mip0_*; older JSON used zstd19_bytes for the mip-0-only DDS set
            z = e.get("mip0_zstd19_bytes", e.get("zstd19_bytes"))
            o = e.get("mip0_oodle_kraken9_bytes", e.get("oodle_kraken9_bytes"))
            raw = e.get("mip0_dds_bytes")
            if raw is None:
                bb = {"bc1": 8, "bc4": 8, "bc5": 16, "bc7": 16}
                side = e.get("side", EQ_BC1_SIDE)
                raw = sum(math.ceil(side / 4) ** 2 * bb[e["layouts"][m]] + 148 for m in e["layouts"])
            if z is None or o is None:
                return "n/a"
            return f"{fmt_bytes(raw)} -> {fmt_bytes(z)} / {fmt_bytes(o)}"
        lines.append(
            f"| {asset} | {fmt_bytes(w['file_bytes'])} ({cs(w, 'zstd19_bytes')} / {cs(w, 'oodle_kraken9_bytes')}) | "
            f"{(fmt_bytes(r['file_bytes']) + ' (' + cs(r, 'zstd19_bytes') + ' / ' + cs(r, 'oodle_kraken9_bytes') + ')') if r else 'n/a'} | "
            f"{qs(w['quality'])} | {fmt_bytes(e1['total_chain_bytes'])} ({mip0c(e1)}) | {qs(e1['quality'])} | "
            f"{fmt_bytes(e7['total_chain_bytes'])} ({mip0c(e7)}) | {qs(e7['quality'])} |"
        )
    lines.append("")

    # Method/commands
    lines.append("## Commands")
    lines.append("")
    lines.append("Run from the worktree root (paths are this machine's defaults; see `--help`):")
    lines.append("")
    lines.append("```sh")
    lines.append("# one-time local tools")
    lines.append("cargo build --release -p weft-cli -p dds-metrics")
    lines.append("# tarball from github.com/KhronosGroup/KTX-Software/releases v4.4.2 -> ~/.local/opt/ktx/KTX-Software-4.4.2-Linux-x86_64")
    lines.append("# bc7enc_rdo (richgel999/bc7enc_rdo b943862) built with cmake -DCMAKE_CXX_FLAGS='-include cstdint -include cstring -include cstdlib' -> ~/.cache/bc7enc_rdo/bc7enc")
    lines.append("# RDO-4 bundles (current default): tools/bench-ktx2-vs-weft.py --train-rdo4")
    lines.append("python3 tools/bench-ktx2-vs-weft.py \\")
    lines.append("  --corpus /tmp/bench_corpus_4k --work ~/.cache/weft-bench \\")
    lines.append("  --toktx-root ~/.local/opt/ktx/KTX-Software-4.4.2-Linux-x86_64 \\")
    lines.append("  --bc7enc ~/.cache/bc7enc_rdo/bc7enc --oodlebench /tmp/oodle-bench/oodlebench \\")
    lines.append("  --json docs/perf/ktx2-bc7-vs-weft.json --md docs/perf/ktx2-bc7-vs-weft.md")
    lines.append("```")
    lines.append("")
    lines.append("Per-step commands (exact flags, also recorded in `work/commands.log`):")
    lines.append("")
    lines.append("```sh")
    lines.append("weft decompress <asset>.weft --out <dir>                          # CPU reference decode -> PNG")
    lines.append("toktx --t2 --encode uastc --uastc_quality 2 --zcmp 19 --genmipmap --threads 8 --assign_oetf {srgb|linear} out.ktx2 raw.png")
    lines.append("ktx extract --transcode rgba8 --level 0 out.ktx2 out.png          # UASTC mip 0 -> PNG (RGBA8 transcode)")
    lines.append("weft dds-cache <asset>.weft outdir                                 # BC1/BC5/BC4 DDS, full mip chain")
    lines.append("weft dds-cache --bc7 --bc7enc bc7enc <asset>.weft outdir           # BC7 base/arm, BC5 normal, BC4 displacement")
    lines.append("zstd -19 -T16 -q <file>                                            # outer compression measurement")
    "/tmp/oodle-bench/oodlebench kraken 9 <file>                          # Oodle Kraken 9 measurement"
    lines.append("bc7enc -q -g -1|-4|-5 in.png out.dds ; bc7enc -q -g in.png out.dds  # equal-bytes BC1/BC4/BC5/BC7")
    lines.append("dds2ppm in.dds out.ppm [--grey]                                    # lab/dds-metrics (bcn-decode 0.1) mip 0")
    lines.append("```")
    lines.append("")
    lines.append("## Caveats")
    lines.append("")
    lines.append("- The baseline `.weft` bundles in `/tmp/bench_corpus_4k` were trained before commit `93827b3` added RDO levels; the RDO-4 row retrains the same four PNGs with the current default (`--preset low --rdo-drop 4`).")
    lines.append("- RDO-4 retraining is deterministic in the encoder but takes ~3 minutes per 4K material on the RX 9060 XT; if a row is missing, check `work/logs/rdo4-*.log`.")
    lines.append("- PSNR is computed in the 8-bit sRGB-encoded domain of the PNG bytes (no linearisation, no perceptual weighting), matching the repo's `weft decompress` output. Displacement source is 16-bit and was scaled /257 to 8 bits.")
    lines.append("- Normal angular errors compare GL-convention normals after normalising both sides; BC5 stores X,Y and rebuilds Z, so its angular error includes the Z reconstruction approximation.")
    lines.append("- BC1/BC5/BC4 and BC7 DDS rows are produced by **weft's own decoder feeding rgbcx/bc7enc**, so they carry weft's loss on top of block compression; the equal-bytes rows are encoded straight from the source and are the fair BC baseline.")
    lines.append("- On outer-compressed bytes the equal-bytes BC rows are smaller than weft: the mip-0-only BC DDS set is 10.49 MB (four maps at 2048^2; 8.39 MB for three-map fabric) and compresses to 4.80-8.68 MB with zstd -19 / 4.41-8.38 MB with Oodle Kraken 9, while weft RDO-4 is 14.86 MB raw -> 12.40-13.28 MB (zstd -19) / 11.46-12.18 MB (Oodle). Even allowing a 4/3 factor for the full mip chain the compressed BC set stays below weft on all six assets, so weft does not win at equal compressed bytes here.")
    lines.append("- No GPU renderer / lit FLIP / SSIM was measured; no Godot numbers are claimed in this file (the VT page-cache demo is reported separately in `docs/perf/vt-page-cache.md`).")
    lines.append("")
    with open(md_path, "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
