#!/usr/bin/env python3
"""Measure the *full* direct-from-source BCn DDS mip chain (not the mip-0 x 4/3 estimate).

bc7enc_rdo encodes mip 0 only, so for each map this script downsamples the source PNG with a BOX
filter to every mip level, encodes each level with bc7enc (BC1 for base/arm, BC5 for normal, BC4
for displacement), and concatenates the DDS files of levels 0..12 into one blob per map. The blob
is compressed with Oodle Kraken 9 (and zstd -19) exactly like the mip-0 experiment, so the number
is a measured full chain.

Layouts: BC1/5/4 (the gate baseline) and, with --bc7, BC7/5/4.
"""
import os, sys, json, subprocess, tempfile, concurrent.futures as cf
from PIL import Image
import numpy as np

BC = os.path.expanduser("~/.cache/bc7enc_rdo/bc7enc")
OB = "/tmp/oodle-bench/oodlebench"
ENV = dict(os.environ, LD_LIBRARY_PATH=os.path.expanduser("~/.local/lib") + ":" + os.environ.get("LD_LIBRARY_PATH", ""))
CORPUS = os.environ.get("SC5_CORPUS", "/tmp/bench_corpus_4k")
SCRATCH = os.environ.get("SC5_TMP", "/tmp/sc5")
ASSETS = ["metal_plate_02", "bark_willow", "green_metal_rust", "fabric_pattern_07", "cobblestone_floor_08", "corrugated_iron"]
RAW = {"base": "diffuse.png", "normal": "nor_gl.png", "arm": "arm.png", "displacement": "displacement.png"}
SIDE = 4096
MIPS = 13


def rgb8_from_displacement(im):
    a = np.asarray(im)
    if a.ndim == 3:
        a = a[:, :, 0]
    if a.dtype == np.uint16:
        a = (a.astype(np.float32) / 257.0 + 0.5).astype(np.uint8)
    return a


def load_source(asset, m):
    p = os.path.join(CORPUS, asset, "raw", RAW[m])
    im = Image.open(p)
    im.load()
    if m == "displacement":
        return Image.fromarray(rgb8_from_displacement(im), mode="L")
    return im.convert("RGB")


def encode(flag, png, dds):
    cmd = [BC, "-q", "-g"] + ([flag] if flag else []) + [png, dds]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def chain(asset, m, flag, outdir):
    blob = os.path.join(outdir, f"{asset}_{m}.bc")
    if os.path.exists(blob):
        return blob
    src = load_source(asset, m)
    os.makedirs(SCRATCH, exist_ok=True)
    td = tempfile.mkdtemp(dir=SCRATCH, prefix="mip")
    parts = []
    for level in range(MIPS):
        side = max(1, SIDE >> level)
        png = os.path.join(td, f"m{level}.png")
        dds = os.path.join(td, f"m{level}.dds")
        if side == SIDE:
            im = src
        else:
            im = src.resize((side, side), Image.BOX)
        im.save(png)
        encode(flag, png, dds)
        parts.append(open(dds, "rb").read())
    with open(blob, "wb") as f:
        for p in parts:
            f.write(p)
    subprocess.run(["rm", "-rf", td], check=False)
    return blob


def zstd(p):
    return len(subprocess.run(["zstd", "-19", "-T1", "-q", "-c", p], capture_output=True, check=True).stdout)


def oodle(a, p):
    r = subprocess.run([OB, a, "9", p], capture_output=True, check=True, env=ENV, text=True).stdout.split("\t")
    return int(r[2])


def main():
    bc7 = "--bc7" in sys.argv
    outdir = os.path.join(SCRATCH, "ddsc")
    os.makedirs(outdir, exist_ok=True)
    layout = {"base": "-1", "arm": "-1", "normal": "-5", "displacement": "-4"}
    if bc7:
        layout = {"base": None, "arm": None, "normal": "-5", "displacement": "-4"}
    res = {}
    jobs = []
    with cf.ThreadPoolExecutor(2) as ex:
        for a in ASSETS:
            for m, flag in layout.items():
                if not os.path.exists(os.path.join(CORPUS, a, "raw", RAW[m])):
                    print(a, m, "absent", flush=True)
                    continue
                jobs.append((a, m, ex.submit(chain, a, m, flag, outdir)))
        blobs = {}
        for a, m, fut in jobs:
            blobs[(a, m)] = fut.result()
            print(a, m, os.path.getsize(blobs[(a, m)]), flush=True)
    with cf.ThreadPoolExecutor(4) as ex:
        futs = {}
        for k, p in blobs.items():
            res["|".join(k + ("raw",))] = os.path.getsize(p)
            futs[k + ("z19",)] = ex.submit(zstd, p)
            futs[k + ("k9",)] = ex.submit(oodle, "kraken", p)
            futs[k + ("l9",)] = ex.submit(oodle, "leviathan", p)
        for k, f in futs.items():
            res["|".join(k)] = f.result()
    out = os.path.join(SCRATCH, "dds_chain_bc7.json" if bc7 else "dds_chain_bc154.json")
    json.dump(res, open(out, "w"), indent=1)
    for codec in ("raw", "z19", "k9", "l9"):
        print(codec, sum(v for k, v in res.items() if k.endswith("|" + codec)), flush=True)


if __name__ == "__main__":
    main()
