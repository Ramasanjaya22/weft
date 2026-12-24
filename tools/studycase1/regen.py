#!/usr/bin/env python3
"""Regenerate the Studycase 1 asset-pack summary (bytes, ratios, gates) from the
6-asset 4K corpus and the cached artifacts.

Default mode measures the weft family itself (zstd -19, Oodle Kraken 9, `weft
pack` btrans+zstd, and an external btrans+Kraken 9 experiment on the same
streams) plus the raw file sizes. `--quick` skips every compression run and
reuses the last measured codec sizes from a cache file (`--sizes-cache`,
default `~/.cache/weft-bench/studycase1/sizes.json`), falling back to the
committed `docs/perf/studycase-1-asset-pack.json`.

The DDS BC1/5/4 and BC7/5/4 block-compressed baselines are measured by
`tools/bench-ktx2-vs-weft.py` (full 4K mip chain, `weft dds-cache`); their raw
sizes are re-stat'd from the DDS cache here, and their zstd/Oodle numbers are
read from `docs/perf/ktx2-bc7-vs-weft.json` unless `--dds-codec` is passed.
KTX2 sizes are re-stat'd from the toktx cache.

Quality (base/arm PSNR, normal angular mean/p99, displacement PSNR) comes from
`docs/perf/ktx2-bc7-vs-weft.json`, which scores every representation's mip 0
against the source PNGs; re-scoring is a separate, hours-long run.

Usage:
  tools/studycase1/regen.py --quick              # verify headline totals from cache
  tools/studycase1/regen.py                      # re-measure the weft family (~4 min)
  tools/studycase1/regen.py --dds-codec          # also re-compress the DDS caches (long)

Exit code 0 when every expected headline total matches and the gates are
reported, 1 when a total drifts beyond tolerance.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ASSETS = [
    "bark_willow",
    "cobblestone_floor_08",
    "corrugated_iron",
    "fabric_pattern_07",
    "green_metal_rust",
    "metal_plate_02",
]
DEFAULT_CORPUS = "/tmp/bench_corpus_4k"
DEFAULT_WORK = os.path.expanduser("~/.cache/weft-bench")
DEFAULT_SIZES = os.path.join(DEFAULT_WORK, "studycase1", "sizes.json")
DOC_JSON = os.path.join(ROOT, "docs/perf/ktx2-bc7-vs-weft.json")
OUT_JSON = os.path.join(ROOT, "docs/perf/studycase-1-asset-pack.json")

# Headline totals from the consolidated study; tolerance covers a different
# zstd/Oodle build or a changed `weft pack` header, not a changed corpus.
EXPECT = {
    "weft_baseline_raw": 89138956,
    "weft_baseline_zstd19": 85672987,
    "weft_baseline_oodle_k9": 85715526,
    "weft_baseline_btrans_z19": 81929443,
    "weft_rdo4_raw": 89138956,
    "weft_rdo4_zstd19": 77436788,
    "weft_rdo4_oodle_k9": 71567338,
    "weft_rdo4_btrans_z19": 67390506,
    "weft_rdo4_btrans_k9": 66753185,
}
TOLERANCE = 4096  # bytes; pack headers/meta differ by ~0.6 KB between runs


def run(cmd, env=None, check=True, capture=True):
    merged = os.environ.copy()
    if env:
        merged.update(env)
    p = subprocess.run([str(c) for c in cmd], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, env=merged)
    if check and p.returncode != 0:
        raise RuntimeError("command failed (%s): %s\n%s" % (
            p.returncode, " ".join(str(c) for c in cmd),
            p.stderr.decode(errors="replace")[-2000:]))
    if capture:
        return p
    return p.returncode


def zstd19_size(path):
    t0 = time.time()
    out = run(["zstd", "-19", "-T1", "-q", "-c", path]).stdout
    return len(out), time.time() - t0


def oodle_size(path, algo="kraken", level=9, env=None):
    t0 = time.time()
    p = run([env["OODLEBENCH"], algo, str(level), path], env=env)
    fields = p.stdout.decode().split()
    if len(fields) < 3:
        raise RuntimeError("unexpected oodlebench output: %r" % p.stdout)
    return int(fields[2]), time.time() - t0


def weft_bin(explicit=None):
    if explicit:
        return explicit
    if os.environ.get("WEFT_BIN"):
        return os.environ["WEFT_BIN"]
    built = os.path.join(ROOT, "target/release/weft")
    if os.path.exists(built):
        return built
    shared = "/mnt/karya/@workspace/ntc-rs/target/release/weft"
    if os.path.exists(shared):
        return shared
    raise SystemExit("no weft binary: build `cargo build --release -p weft-cli` "
                     "or set WEFT_BIN")


def pack(weft, src, out, level=19, verbose=False):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = [weft, "pack", src, "-o", out, "--level", str(level)]
    if verbose:
        cmd.append("--verbose")
    t0 = time.time()
    p = run(cmd)
    return p.stdout.decode(), os.path.getsize(out), time.time() - t0


def btrans_streams(weft, src, scratch):
    """Split the btrans segments of `weft pack` into 5 streams per BC1 latent:
    c0_lo, c0_hi, c1_lo, c1_hi and the 4-byte indices. Returns paths + sizes."""
    tmp = os.path.join(scratch, "seg.weftp")
    out, _, _ = pack(weft, src, tmp, verbose=True)
    os.unlink(tmp)
    segs = [(int(m.group(1)), int(m.group(2)))
            for m in re.finditer(r"offset\s+(\d+)\s+btrans transform 1\s*\|\s*(\d+) ->", out)]
    if not segs:
        raise RuntimeError("could not parse btrans segments from `weft pack --verbose`")
    data = open(src, "rb").read()
    import numpy as np
    buf = np.frombuffer(data, dtype=np.uint8)
    paths = []
    for li, (off, n) in enumerate(segs):
        if n % 8:
            raise RuntimeError("btrans segment %d is not a multiple of 8 bytes" % li)
        a = buf[off:off + n].reshape(-1, 8)
        for ci, name in enumerate(["c0lo", "c0hi", "c1lo", "c1hi", "idx"]):
            raw = a[:, ci].tobytes() if ci < 4 else a[:, 4:8].tobytes()
            p = os.path.join(scratch, "s%d_%s.bin" % (li, name))
            open(p, "wb").write(raw)
            paths.append(p)
    # meta = every byte outside the btrans segments (packed meta segments)
    mask = np.ones(len(data), dtype=bool)
    for off, n in segs:
        mask[off:off + n] = False
    mp = os.path.join(scratch, "meta.bin")
    open(mp, "wb").write(buf[mask].tobytes())
    return paths, mp


def measure_weft_family(weft, corpus, work, do_btrans_oodle):
    env = dict(os.environ)
    env.setdefault("LD_LIBRARY_PATH",
                   os.path.expanduser("~/.local/lib") + ":" +
                   env.get("LD_LIBRARY_PATH", ""))
    oodlebench = os.environ.get("OODLEBENCH", "/tmp/oodle-bench/oodlebench")
    env["OODLEBENCH"] = oodlebench
    have_oodle = os.path.exists(oodlebench)
    rows = {}
    for asset in ASSETS:
        base = os.path.join(corpus, asset, asset + ".weft")
        rdo4 = os.path.join(work, "rdo4", asset + ".weft")
        if not os.path.exists(base):
            raise SystemExit("missing baseline bundle: " + base)
        row = {"raw_png_bytes": sum(
            os.path.getsize(os.path.join(corpus, asset, "raw", f))
            for f in os.listdir(os.path.join(corpus, asset, "raw")))}
        row["weft_baseline_raw"] = os.path.getsize(base)
        row["weft_baseline_zstd19"], t = zstd19_size(base)
        row["t_zstd_s"] = row.get("t_zstd_s", 0) + t
        if have_oodle:
            row["weft_baseline_oodle_k9"], t = oodle_size(base, env=env)
            row["t_oodle_s"] = row.get("t_oodle_s", 0) + t
        _, sz, t = pack(weft, base, os.path.join(work, "studycase1", "pack_base",
                                                 asset + ".weftp"))
        row["weft_baseline_btrans_z19"] = sz
        row["t_pack_s"] = row.get("t_pack_s", 0) + t
        if os.path.exists(rdo4):
            row["weft_rdo4_raw"] = os.path.getsize(rdo4)
            row["weft_rdo4_zstd19"], t = zstd19_size(rdo4)
            row["t_zstd_s"] += t
            if have_oodle:
                row["weft_rdo4_oodle_k9"], t = oodle_size(rdo4, env=env)
                row["t_oodle_s"] += t
            _, sz, t = pack(weft, rdo4, os.path.join(work, "studycase1",
                                                     "pack_rdo4", asset + ".weftp"))
            row["weft_rdo4_btrans_z19"] = sz
            row["t_pack_s"] += t
            if do_btrans_oodle and have_oodle:
                scratch = tempfile.mkdtemp(
                    dir=os.path.join(work, "studycase1"), prefix="bt-")
                try:
                    streams, meta = btrans_streams(weft, rdo4, scratch)
                    bt = 0
                    for p in streams:
                        n, t = oodle_size(p, env=env)
                        bt += n
                        row["t_oodle_s"] += t
                    n, t = oodle_size(meta, env=env)
                    row["weft_rdo4_btrans_k9"] = bt
                    row["weft_rdo4_btrans_k9_meta"] = n
                    row["weft_rdo4_btrans_k9_incl_meta"] = bt + n
                    row["t_oodle_s"] += t
                finally:
                    shutil.rmtree(scratch, ignore_errors=True)
        rows[asset] = row
    return rows



def load_baselines(doc, work):
    """DDS chain raw bytes (stat) and the committed codec totals."""
    out = {"bc1_chain_raw": 0, "bc7_chain_raw": 0,
           "bc1_chain_zstd19": 0, "bc1_chain_oodle_k9": 0,
           "bc7_chain_zstd19": 0, "bc7_chain_oodle_k9": 0,
           "ktx2_uastc_total": 0}
    if not doc:
        return out
    for asset in ASSETS:
        a = doc["assets"][asset]
        for kind, key in (("bc1", "dds_bc1_bc5_bc4"), ("bc7", "dds_bc7_bc5_bc4")):
            ent = a[key]
            for mapname in ent["per_map_bytes"]:
                p = os.path.join(work, "dds_" + kind, asset,
                                 "%s_%s.dds" % (asset, mapname))
                if os.path.exists(p):
                    out[kind + "_chain_raw"] += os.path.getsize(p)
            if not any(os.path.exists(os.path.join(work, "dds_" + kind, asset))
                       for _ in [0]):
                out[kind + "_chain_raw"] += ent["total_bytes"]
            out[kind + "_chain_zstd19"] += ent.get("zstd19_bytes", 0)
            out[kind + "_chain_oodle_k9"] += ent.get("oodle_kraken9_bytes", 0)
        out["ktx2_uastc_total"] += a["ktx2_uastc_zstd"]["total_bytes"]
    return out


def measure_dds_codecs(work):
    """Re-compress the DDS caches (long: ~470 MB through Oodle Kraken 9)."""
    out = {}
    oodlebench = os.environ.get("OODLEBENCH", "/tmp/oodle-bench/oodlebench")
    env = dict(os.environ)
    env.setdefault("LD_LIBRARY_PATH",
                   os.path.expanduser("~/.local/lib") + ":" +
                   env.get("LD_LIBRARY_PATH", ""))
    for kind in ("bc1", "bc7"):
        z = k = 0
        for asset in ASSETS:
            d = os.path.join(work, "dds_" + kind, asset)
            if not os.path.isdir(d):
                continue
            for f in sorted(os.listdir(d)):
                if not f.endswith(".dds"):
                    continue
                p = os.path.join(d, f)
                z += zstd19_size(p)[0]
                if os.path.exists(oodlebench):
                    k += oodle_size(p, env=dict(env, OODLEBENCH=oodlebench))[0]
        out[kind + "_chain_zstd19"] = z
        if k:
            out[kind + "_chain_oodle_k9"] = k
    return out


def read_doc_json(path):
    if not os.path.exists(path):
        return None
    return json.load(open(path))


def merge_cached(rows, cached):
    """Fill measured fields that --quick skipped from a cached run."""
    if not cached:
        return rows
    for asset, crow in cached.get("assets", {}).items():
        if asset not in rows:
            continue
        for k, v in crow.items():
            rows[asset].setdefault(k, v)
    return rows


def sum_field(rows, field):
    return sum(r.get(field, 0) for r in rows.values())


def fmt(n):
    return "{:,}".format(int(n))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true",
                    help="skip every compression run; reuse the sizes cache")
    ap.add_argument("--corpus", default=os.environ.get("CORPUS", DEFAULT_CORPUS))
    ap.add_argument("--work", default=DEFAULT_WORK,
                    help="cache root (rdo4/, e.g. dds_bc1/, dds_bc7/, ktx2/)")
    ap.add_argument("--weft",
                    help="weft binary (default: target/release/weft, $WEFT_BIN)")
    ap.add_argument("--sizes-cache", default=DEFAULT_SIZES,
                    help="where --quick reads / default mode writes codec sizes")
    ap.add_argument("--dds-codec", action="store_true",
                    help="re-compress the DDS caches with zstd -19 and Oodle (~10 min)")
    ap.add_argument("--no-btrans-oodle", action="store_true",
                    help="skip the external btrans+Kraken 9 experiment (saves ~80 s)")
    ap.add_argument("--json", default=OUT_JSON)
    ap.add_argument("--write-cache", action="store_true",
                    help="write the measured sizes cache (default mode implies it)")
    args = ap.parse_args()

    weft = None if args.quick else weft_bin(args.weft)
    cached = None
    if os.path.exists(args.sizes_cache):
        cached = json.load(open(args.sizes_cache))
    elif os.path.exists(OUT_JSON):
        cached = json.load(open(OUT_JSON))

    doc = read_doc_json(DOC_JSON)
    rows = {}
    if args.quick:
        if not cached:
            raise SystemExit("--quick needs a sizes cache at %s or a committed %s"
                             % (args.sizes_cache, OUT_JSON))
        for asset in ASSETS:
            rows[asset] = dict(cached["assets"].get(asset, {}))
            base = os.path.join(args.corpus, asset, asset + ".weft")
            rdo4 = os.path.join(args.work, "rdo4", asset + ".weft")
            rows[asset]["weft_baseline_raw"] = os.path.getsize(base)
            if os.path.exists(rdo4):
                rows[asset]["weft_rdo4_raw"] = os.path.getsize(rdo4)
            rows[asset]["raw_png_bytes"] = sum(
                os.path.getsize(os.path.join(args.corpus, asset, "raw", f))
                for f in os.listdir(os.path.join(args.corpus, asset, "raw")))
        # cached per-asset codec rows may predate a fix; keep them as measured
    else:
        tmp_cache = None
        rows = measure_weft_family(weft, args.corpus, args.work,
                                   not args.no_btrans_oodle)
        # merge anything the run did not cover (e.g. no Oodle binary) from cache
        if cached:
            merge_cached(rows, cached)
    totals = {k: sum_field(rows, k) for k in EXPECT}
    # assets the cache/measurement did not cover keep the recorded total at 0
    totals = {k: (v if v else (cached or {}).get("totals", {}).get(k, 0))
              for k, v in totals.items()}

    # DDS / KTX2 baselines. Raw block bytes are stat'd from the weft dds-cache
    # output (only the maps the asset actually has); codec sizes come from the
    # committed benchmark JSON, which measured the full 4K mip chains, unless
    # --dds-codec re-compresses them here.
    dds = load_baselines(doc, args.work)
    if args.dds_codec:
        dds.update(measure_dds_codecs(args.work))
    dds_cached = (cached or {}).get("dds", {})
    for k, v in dds_cached.items():
        dds.setdefault(k, v)
    ratios = {}
    for name, dds_key, weft_key in [
            ("bc1_chain_z19", "bc1_chain_zstd19", "weft_rdo4_btrans_z19"),
            ("bc1_chain_k9_rdo4", "bc1_chain_oodle_k9", "weft_rdo4_oodle_k9"),
            ("bc1_chain_k9_btrans", "bc1_chain_oodle_k9", "weft_rdo4_btrans_k9"),
            ("bc7_chain_k9_rdo4", "bc7_chain_oodle_k9", "weft_rdo4_oodle_k9"),
            ("bc7_chain_k9_btrans", "bc7_chain_oodle_k9", "weft_rdo4_btrans_k9"),
            ("ktx2_z19_rdo4", "ktx2_uastc_total", "weft_rdo4_zstd19"),
            ("ktx2_z19_btrans", "ktx2_uastc_total", "weft_rdo4_btrans_z19"),
    ]:
        den = totals.get(weft_key) or (cached or {}).get("totals", {}).get(weft_key)
        num = dds.get(dds_key)
        if num and den:
            ratios[name] = num / float(den)

    quality = {}
    if doc:
        for asset in ASSETS:
            a = doc["assets"][asset]
            base = a["weft_baseline"]["quality"]
            rdo4 = a["weft_rdo4"]["quality"]
            quality[asset] = {
                "base_psnr_delta": rdo4["base_psnr"] - base["base_psnr"],
                "arm_psnr_delta": rdo4["arm_psnr"] - base["arm_psnr"],
                "normal_p99_delta": rdo4["normal_p99_deg"] - base["normal_p99_deg"],
                "normal_mean_delta": rdo4["normal_mean_deg"] - base["normal_mean_deg"],
                "disp_psnr_delta": (rdo4["disp_psnr"] - base["disp_psnr"]
                                    if "disp_psnr" in base and base.get("disp_psnr") is not None
                                    else None),
            }
    qg = {}
    if quality:
        qg = {
            "base_worst": min(v["base_psnr_delta"] for v in quality.values()),
            "base_mean": sum(v["base_psnr_delta"] for v in quality.values()) / len(quality),
            "base_fail_assets": [a for a, v in quality.items()
                                 if v["base_psnr_delta"] < -0.3],
            "normal_p99_worst": max(v["normal_p99_delta"] for v in quality.values()),
        }

    gates = {}
    gates["size_2_5x_vs_bc1_k9"] = bool(ratios.get("bc1_chain_k9_rdo4", 0) >= 2.5)
    gates["size_2_5x_vs_bc1_z19"] = bool(ratios.get("bc1_chain_z19", 0) >= 2.5)
    gates["size_2_5x_vs_bc7_k9"] = bool(ratios.get("bc7_chain_k9_rdo4", 0) >= 2.5)
    gates["base_psnr_drop_le_0_3"] = bool(qg and qg["base_worst"] >= -0.3)
    gates["normal_p99_drop_le_2deg"] = bool(qg and qg["normal_p99_worst"] <= 2.0)

    # headline check
    print("== totals (bytes) ==")
    drift = 0
    for k, exp in EXPECT.items():
        got = totals[k]
        d = int(got) - exp
        drift += 0 if abs(d) <= TOLERANCE else 1
        print("  %-28s %14s expect %14s delta %+d %s"
              % (k, fmt(got), fmt(exp), d,
                 "OK" if abs(d) <= TOLERANCE else "DRIFT"))
    print("  %-28s %14s" % ("raw_png_bytes", fmt(sum_field(rows, "raw_png_bytes"))))
    for k in ("bc1_chain_raw", "bc1_chain_zstd19", "bc1_chain_oodle_k9",
              "bc7_chain_raw", "bc7_chain_zstd19", "bc7_chain_oodle_k9",
              "ktx2_uastc_total"):
        print("  %-28s %14s" % (k, fmt(dds.get(k, 0))))
    print("\n== per asset (bytes) ==")
    hdr = ("asset", "raw_png", "weft_base", "rdo4_z19", "rdo4_btrans_z19",
           "rdo4_k9", "rdo4_btrans_k9")
    print("  %-22s %12s %12s %12s %14s %12s %14s" % hdr)
    for a in ASSETS:
        r = rows[a]
        print("  %-22s %12s %12s %12s %14s %12s %14s" % (
            a, fmt(r.get("raw_png_bytes", 0)),
            fmt(r.get("weft_baseline_raw", 0)),
            fmt(r.get("weft_rdo4_zstd19", 0)),
            fmt(r.get("weft_rdo4_btrans_z19", 0)),
            fmt(r.get("weft_rdo4_oodle_k9", 0)),
            fmt(r.get("weft_rdo4_btrans_k9", 0))))
    print("\n== ratios at the same codec (DDS / weft) ==")
    for k in sorted(ratios):
        print("  %-16s %.3fx" % (k, ratios[k]))
    print("\n== quality delta RDO-4 minus baseline (mip 0 vs source) ==")
    for a, v in quality.items():
        print("  %-22s base %+6.3f dB  arm %+6.3f dB  normal p99 %+6.3f deg %s"
              % (a, v["base_psnr_delta"], v["arm_psnr_delta"], v["normal_p99_delta"],
                 "FAIL" if v["base_psnr_delta"] < -0.3 else ""))
    print("\n== gates ==")
    for k, v in gates.items():
        print("  %-30s %s" % (k, "PASS" if v else "FAIL"))

    out = {"mode": "cached" if args.quick else "measured",
           "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "corpus": args.corpus, "weft": weft, "assets": rows,
           "totals": totals, "baselines": dds, "ratios": ratios,
           "quality_delta": quality, "quality_gates": qg, "gates": gates,
           "expected": EXPECT}
    if not args.quick and not args.no_btrans_oodle:
        os.makedirs(os.path.dirname(args.sizes_cache), exist_ok=True)
        json.dump(out, open(args.sizes_cache, "w"), indent=1)
        print("\nwrote sizes cache " + args.sizes_cache)
    elif not args.quick:
        print("\n(--no-btrans-oodle: sizes cache not updated)")
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)
        print("wrote " + args.json)
    return 0 if drift == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
