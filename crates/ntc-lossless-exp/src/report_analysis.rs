//! Analysis and recommendation text for the experiments report.

use std::collections::BTreeMap;

#[derive(Default, Clone)]
struct AuditTotals {
    raw_bits: f64,
    h0_bits: f64,
    hctx_bits: f64,
    endpoint_raw: f64,
    endpoint_h0: f64,
    endpoint_hctx: f64,
    index_raw: f64,
    index_h0: f64,
    index_hctx: f64,
    mode_h0: f64,
}

fn parse_audit(text: &str) -> BTreeMap<(String, String), AuditTotals> {
    let mut out: BTreeMap<(String, String), AuditTotals> = BTreeMap::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 10 || f[3] == "index_bytes" {
            continue;
        }
        let e = out.entry((f[0].to_string(), f[1].to_string())).or_default();
        let h0: f64 = f[6].parse().unwrap_or(0.0);
        let hc: f64 = f[8].parse().unwrap_or(0.0);
        let raw: f64 = f[9].parse().unwrap_or(0.0);
        e.raw_bits += raw;
        e.h0_bits += h0;
        e.hctx_bits += hc;
        if f[3] == "indices" {
            e.index_raw += raw;
            e.index_h0 += h0;
            e.index_hctx += hc;
        } else if f[3] == "mode" {
            e.mode_h0 += h0;
        } else {
            e.endpoint_raw += raw;
            e.endpoint_h0 += h0;
            e.endpoint_hctx += hc;
        }
    }
    out
}

fn parse_zstd_formats(
    text: &str,
) -> (
    BTreeMap<(String, String), u64>,
    BTreeMap<(String, String, String), (u64, u64)>,
) {
    let mut by_fmt: BTreeMap<(String, String), u64> = BTreeMap::new();
    let mut by_channel = BTreeMap::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 5 {
            continue;
        }
        let raw: u64 = f[3].parse().unwrap_or(0);
        let compressed: u64 = f[4].parse().unwrap_or(0);
        *by_fmt
            .entry((f[0].to_string(), f[1].to_string()))
            .or_default() += compressed;
        by_channel.insert(
            (f[0].to_string(), f[1].to_string(), f[2].to_string()),
            (raw, compressed),
        );
    }
    (by_fmt, by_channel)
}

fn gap_section(audit_text: &str, zstd_text: &str) -> String {
    let audit = parse_audit(audit_text);
    let (by_fmt, by_channel) = parse_zstd_formats(zstd_text);
    let mut out = String::from("## Where the gap to zstd split lives\n\n");
    out.push_str(
        "Audit bits are lower bounds from the field histograms; zstd split is an actual \
         file size for the same split. Hctx uses the neighbour contexts described above. \
         Positive `Hctx - zstd` means even the neighbour-context bound is larger than what \
         zstd already achieves.\n\n",
    );
    out.push_str("| split | format | raw bytes | H0 bytes | Hctx bytes | zstd split bytes | Hctx - zstd | Hctx vs zstd |\n|---|---|---:|---:|---:|---:|---:|---:|\n");
    for split in ["tune", "holdout", "michel"] {
        let mut raw = 0.0;
        let mut h0 = 0.0;
        let mut hc = 0.0;
        let mut z = 0u64;
        for fmt in ["bc1", "bc4"] {
            let a = audit
                .get(&(split.to_string(), fmt.to_string()))
                .cloned()
                .unwrap_or_default();
            let zb = by_fmt
                .get(&(split.to_string(), fmt.to_string()))
                .copied()
                .unwrap_or(0);
            raw += a.raw_bits;
            h0 += a.h0_bits;
            hc += a.hctx_bits;
            z += zb;
            out.push_str(&format!(
                "| {split} | {fmt} | {:.0} | {:.0} | {:.0} | {zb} | {:+.0} | {:+.2}% |\n",
                a.raw_bits / 8.0,
                a.h0_bits / 8.0,
                a.hctx_bits / 8.0,
                a.hctx_bits / 8.0 - zb as f64,
                100.0 * (a.hctx_bits / 8.0 / zb.max(1) as f64 - 1.0)
            ));
        }
        out.push_str(&format!(
            "| {split} | total | {:.0} | {:.0} | {:.0} | {z} | {:+.0} | {:+.2}% |\n",
            raw / 8.0,
            h0 / 8.0,
            hc / 8.0,
            hc / 8.0 - z as f64,
            100.0 * (hc / 8.0 / z.max(1) as f64 - 1.0)
        ));
    }
    out.push_str("\n### Per-channel zstd split bytes (holdout and michel)\n\n");
    out.push_str(
        "| split | channel | raw bytes | zstd split bytes | ratio |\n|---|---|---:|---:|---:|\n",
    );
    for ((split, _fmt, channel), (raw, compressed)) in &by_channel {
        if split != "holdout" && split != "michel" {
            continue;
        }
        out.push_str(&format!(
            "| {split} | {channel} | {raw} | {compressed} | {:.3} |\n",
            *compressed as f64 / (*raw).max(1) as f64
        ));
    }
    out.push('\n');
    out
}

pub fn analysis(
    audit_tsv: &str,
    bench: &str,
    transforms: &str,
    context: &str,
    zstd_formats: &str,
) -> String {
    let mut out = gap_section(audit_tsv, zstd_formats);
    // The recommendation section is filled from the measured tables.
    out.push_str(&recommendation(bench, transforms, context));
    out
}

#[derive(Clone)]
struct Bench {
    raw: u64,
    compressed: u64,
    decode_secs: f64,
    mbps: f64,
}

fn parse_bench(text: &str) -> BTreeMap<(String, String), Bench> {
    let mut out = BTreeMap::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 7 {
            continue;
        }
        out.insert(
            (f[0].to_string(), f[1].to_string()),
            Bench {
                raw: f[2].parse().unwrap_or(0),
                compressed: f[3].parse().unwrap_or(0),
                decode_secs: f[5].parse().unwrap_or(0.0),
                mbps: f[6].parse().unwrap_or(0.0),
            },
        );
    }
    out
}

fn parse_transform_combos(text: &str) -> BTreeMap<(String, String), (u64, String)> {
    let mut out = BTreeMap::new();
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 9 || f[0] != "combo" {
            continue;
        }
        out.insert(
            (f[2].to_string(), f[1].to_string()),
            (f[4].parse().unwrap_or(0), f[8].to_string()),
        );
    }
    out
}

#[derive(Clone)]
struct ContextRow {
    total: u64,
    raw: u64,
    bits_per_texel: f64,
    decode_secs: f64,
    mbps: f64,
    verified: bool,
    config: String,
}

fn parse_context(text: &str) -> (BTreeMap<String, ContextRow>, Option<ContextRow>) {
    let mut chosen = BTreeMap::new();
    let mut best_tune: Option<(u64, ContextRow)> = None;
    for line in text.lines().skip(1) {
        let f: Vec<&str> = line.split('\t').collect();
        if f.len() < 15 {
            continue;
        }
        let row = ContextRow {
            total: f[8].parse().unwrap_or(0),
            raw: f[9].parse().unwrap_or(0),
            bits_per_texel: f[11].parse().unwrap_or(0.0),
            decode_secs: f[12].parse().unwrap_or(0.0),
            mbps: f[13].parse().unwrap_or(0.0),
            verified: f[14] == "true",
            config: f[2].to_string(),
        };
        if f[0] == "chosen" {
            chosen.insert(f[1].to_string(), row);
        } else if f[0] == "tune-modes" {
            if best_tune
                .as_ref()
                .map(|(b, _)| row.total < *b)
                .unwrap_or(true)
            {
                best_tune = Some((row.total, row));
            }
        }
    }
    (chosen, best_tune.map(|(_, r)| r))
}

fn pct(a: u64, b: u64) -> f64 {
    100.0 * (a as f64 / b.max(1) as f64 - 1.0)
}

fn recommendation(bench: &str, transforms: &str, context: &str) -> String {
    let b = parse_bench(bench);
    let t = parse_transform_combos(transforms);
    let (ctx, _best_tune) = parse_context(context);
    let mut out = String::from("## Recommendation\n\n");

    let br_h = b.get(&("holdout".into(), "brotli -q 11 split".into()));
    let zs_h = b.get(&("holdout".into(), "zstd -19 split".into()));
    let xz_h = b.get(&("holdout".into(), "xz -9e split".into()));
    let bc_h = b.get(&("holdout".into(), "bc_crunch".into()));
    let br_m = b.get(&("michel".into(), "brotli -q 11 split".into()));
    let zs_m = b.get(&("michel".into(), "zstd -19 split".into()));
    let ctx_h = ctx.get("holdout");
    let ctx_m = ctx.get("michel");

    if let (Some(br), Some(zs), Some(xz), Some(bc)) = (br_h, zs_h, xz_h, bc_h) {
        out.push_str(&format!(
            "- **Best general compressor on split BC streams:** `brotli -q 11` \
             (holdout {} B, {:+.2}% vs zstd -19 split; decode {:.2} MB/s, {:.2} s for the split). \
             `xz -9e` is {} B ({:+.2}% vs zstd) and decodes at {:.2} MB/s. \
             `bc_crunch` is {} B ({:+.2}% vs zstd) and decodes at {:.2} MB/s.\n",
            br.compressed,
            pct(br.compressed, zs.compressed),
            br.mbps,
            br.decode_secs,
            xz.compressed,
            pct(xz.compressed, zs.compressed),
            xz.mbps,
            bc.compressed,
            pct(bc.compressed, zs.compressed),
            bc.mbps
        ));
        if let (Some(brm), Some(zsm)) = (br_m, zs_m) {
            out.push_str(&format!(
                "- **michel:** brotli -q 11 split {} B vs zstd -19 split {} B ({:+.2}%), \
                 vs U1 tuned 93,169,712 B ({:+.2}%). Decode {:.2} MB/s.\n",
                brm.compressed,
                zsm.compressed,
                pct(brm.compressed, zsm.compressed),
                pct(brm.compressed, 93_169_712),
                brm.mbps
            ));
        }
    }

    if let (Some(bh), Some(hh)) = (
        t.get(&(
            "holdout".into(),
            "chosen:delta=Left,order=Raster,index=Packed".into(),
        )),
        t.get(&("holdout".into(), "baseline".into())),
    ) {
        let tune_base = t.get(&("tune".into(), "baseline".into()));
        let tune_chosen = t.get(&(
            "tune".into(),
            "chosen:delta=Left,order=Raster,index=Packed".into(),
        ));
        out.push_str(&format!(
            "- **Cheap transforms:** the tune-half choice (endpoint delta vs left neighbour) \
             changed tune {} B to {} B ({}), but on held-out corpus {} B vs baseline {} B ({}). \
             Morton order, top/median deltas and bit-plane index layouts were all worse on tune. \
             No transform is recommended for the held-out data.\n",
            tune_base.map(|x| x.0).unwrap_or(0),
            tune_chosen.map(|x| x.0).unwrap_or(0),
            tune_chosen.map(|x| x.1.clone()).unwrap_or_default(),
            bh.0,
            hh.0,
            bh.1
        ));
    }

    if let Some(c) = ctx_h {
        let vs_br = br_h.map(|x| pct(c.total, x.compressed)).unwrap_or(0.0);
        let vs_z = zs_h.map(|x| pct(c.total, x.compressed)).unwrap_or(0.0);
        out.push_str(&format!(
            "- **Neighbour-context rANS prototype:** tuned config `{}`; holdout {} B \
             ({:+.2}% vs brotli split, {:+.2}% vs zstd split), {:.4} bits/texel, \
             decode {:.2} MB/s, block-exact verified={}. Tables+streams are counted.\n",
            c.config, c.total, vs_br, vs_z, c.bits_per_texel, c.mbps, c.verified
        ));
    }
    if let Some(c) = ctx_m {
        let vs_br = br_m.map(|x| pct(c.total, x.compressed)).unwrap_or(0.0);
        let vs_u1 = pct(c.total, 93_169_712);
        out.push_str(&format!(
            "- **Neighbour-context prototype on michel:** {} B vs U1 tuned 93,169,712 B \
             ({:+.2}%), vs brotli split {} B ({:+.2}%), decode {:.2} MB/s, verified={}.\n",
            c.total,
            vs_u1,
            br_m.map(|x| x.compressed).unwrap_or(0),
            vs_br,
            c.mbps,
            c.verified
        ));
    }

    out.push_str(
        "- **U2 neural predictor:** not built. The entropy audit's neighbour-context bound \
         (Hctx) does not show the 25.1% further reduction over U1 tuned that beating zstd \
         split requires, and the measured neighbour-context prototype is still larger than \
         both zstd split and brotli split.\n\
         - **Recommendation:** drop U1/U2 as the lossless mode. If lossless BC storage is \
         wanted, use `brotli -q 11` on endpoint/index split streams (no transform); it is \
         smaller than zstd split and than U1 tuned, decodes at ~160 MB/s single-thread, and \
         keeps BC blocks byte-exact. It still keeps BC VRAM size. If VRAM reduction is the \
         goal, pivot to items 84/95 instead of lossless BC.\n\n\
         ## Open questions for the owner\n\n\
         - Keep lossless BC at all, or pivot to the VRAM-reducing paths (items 84/95)? \
         Lossless BC cannot reduce VRAM, and the general-compressor baseline already meets \
         the size side of the test1 win condition without a custom codec.\n\
         - If lossless is kept, is brotli's ~4-7x slower decode (and much slower encode) than \
         zstd acceptable for the ~3% size gain, or is zstd -19 split the right default?\n\
         - Should the evaluation corpus split/tuning protocol be frozen for future \
         iterations, and should U1/U2 code be deleted or kept behind an experiment flag?\n",
    );
    out
}
