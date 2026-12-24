//! `weft pack` / `weft unpack`: opt-in lossless packing for `.weft` containers and bare `.tsnc`
//! bundles.
//!
//! The packed form (`WPKD`, suggested extension `.weftp`) is a transport layer, not a new
//! decoder format: `weft unpack` restores the original file byte for byte and verifies its
//! SHA-256. Every BC1 latent payload is split into the five byte-transposed streams
//! `[c0_lo | c0_hi | c1_lo | c1_hi | indices]` and each stream is compressed on its own with
//! zstd; the container header, network and sidecars (the "meta" segments) are compressed as
//! one zstd frame per segment. A stream that does not shrink is stored raw.
//!
//! The byte layout is documented in `docs/bible/reference/formats.md`. Packing rejects
//! anything the existing `.weft` and `.tsnc` parsers reject, and unpacking rejects malformed,
//! truncated or corrupted packed files without panicking or allocating without bound.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use clap::Args;
use sha2::{Digest, Sha256};
use weft::tsnc::Tsnc;
use weft::tsnx::Weft;

const MAGIC: &[u8; 4] = b"WPKD";
const VERSION: u16 = 1;
/// Split-stream byte transpose of BC1 blocks, each stream zstd compressed.
const METHOD_BTRANS_ZSTD: u8 = 1;
/// Header: magic 4, version u16, method u8, flags u8, original length u64, SHA-256 32,
/// segment count u32.
const HEADER_LEN: usize = 52;
/// Segment table entry: offset u64, raw length u64, stored length u64, transform u8,
/// codec u8, reserved 2 + 4 bytes of zero.
const ENTRY_LEN: usize = 32;
const MAX_FILE_BYTES: u64 = 1 << 30;
const MAX_SEGMENTS: usize = 1024;
/// Plausibility bound: zstd never turns a few stored bytes into hundreds of raw megabytes
/// on real files. It keeps a crafted header from asking for a huge allocation.
const MAX_RATIO: u64 = 1024;
const MAX_ZSTD_SLACK: u64 = 64 * 1024;
const CODEC_STORED: u8 = 0;
const CODEC_ZSTD: u8 = 1;
const TRANSFORM_NONE: u8 = 0;
pub(crate) const TRANSFORM_BTRANS5: u8 = 1;
const SUBSTREAMS: usize = 5;
const SUBSTREAM_HEADER: usize = 9;
const DEFAULT_LEVEL: u32 = 19;

/// One BC1 latent block stream layout: `[c0_lo | c0_hi | c1_lo | c1_hi | indices]`.
fn btrans_split(blocks: &[u8]) -> [Vec<u8>; SUBSTREAMS] {
    debug_assert_eq!(blocks.len() % 8, 0);
    let n = blocks.len() / 8;
    let mut c0_lo = Vec::with_capacity(n);
    let mut c0_hi = Vec::with_capacity(n);
    let mut c1_lo = Vec::with_capacity(n);
    let mut c1_hi = Vec::with_capacity(n);
    let mut idx = Vec::with_capacity(n * 4);
    for b in blocks.chunks_exact(8) {
        c0_lo.push(b[0]);
        c0_hi.push(b[1]);
        c1_lo.push(b[2]);
        c1_hi.push(b[3]);
        idx.extend_from_slice(&b[4..8]);
    }
    [c0_lo, c0_hi, c1_lo, c1_hi, idx]
}

/// Inverse of [`btrans_split`]: rebuild the original BC1 block bytes.
fn btrans_join(streams: &[Vec<u8>; SUBSTREAMS], block_count: usize) -> Vec<u8> {
    let mut out = vec![0u8; block_count * 8];
    let (c0_lo, c0_hi, c1_lo, c1_hi, idx) = (
        &streams[0],
        &streams[1],
        &streams[2],
        &streams[3],
        &streams[4],
    );
    for b in 0..block_count {
        let at = b * 8;
        out[at] = c0_lo[b];
        out[at + 1] = c0_hi[b];
        out[at + 2] = c1_lo[b];
        out[at + 3] = c1_hi[b];
        out[at + 4..at + 8].copy_from_slice(&idx[b * 4..b * 4 + 4]);
    }
    out
}

/// The byte ranges of the original file that packing rewrites: the meta gaps stay as one
/// blob each, every BC1 latent payload becomes a transposed segment.
#[derive(Clone, Debug)]
pub(crate) struct Planned {
    pub offset: u64,
    pub raw_len: u64,
    pub transform: u8,
}

/// One row of the segment table, as reported by `weft pack --verbose`.
#[derive(Clone, Debug)]
pub(crate) struct SegmentStat {
    /// Start of the segment in the original file.
    pub offset: u64,
    /// Uncompressed length in the original file.
    pub raw_len: u64,
    /// Bytes this segment occupies in the packed file.
    pub stored_len: u64,
    /// `0` for meta, `1` for the split BC1 transform.
    pub transform: u8,
}

/// Compress one meta or substream chunk, falling back to a raw store when zstd does not help.
fn compress_chunk(
    compressor: &mut zstd::bulk::Compressor<'_>,
    data: &[u8],
) -> Result<(u8, Vec<u8>)> {
    let compressed = compressor.compress(data).context("zstd compression")?;
    if compressed.len() < data.len() {
        Ok((CODEC_ZSTD, compressed))
    } else {
        Ok((CODEC_STORED, data.to_vec()))
    }
}

/// Find the TSNC byte range inside a `.weft` container (or the whole file for a `.tsnc`).
/// Validates the container with the shared parser first, so pack never accepts a file the
/// normal readers reject.
pub(crate) fn locate_tsnc(bytes: &[u8]) -> Result<(usize, usize)> {
    if Weft::is_weft(bytes) {
        let _ = Weft::parse(bytes).context("parsing .weft container")?;
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let mut at = 12usize;
        for _ in 0..count {
            let tag = &bytes[at..at + 4];
            let len = u64::from_le_bytes(bytes[at + 4..at + 12].try_into().unwrap()) as usize;
            let body = at + 12;
            if tag == b"TSNC" {
                return Ok((body, body + len));
            }
            at = body + len;
        }
        bail!("no TSNC section");
    }
    if bytes.starts_with(b"TSNC") {
        return Ok((0, bytes.len()));
    }
    bail!("input is neither a .weft container nor a .tsnc bundle");
}

/// Plan the segments: compute every latent payload range from the parsed TSNC chunk layout
/// (the parser already enforced packed chunks and no trailing bytes).
pub(crate) fn plan_segments(input: &[u8]) -> Result<Vec<Planned>> {
    let (tsnc_start, tsnc_end) = locate_tsnc(input)?;
    let tsnc_bytes = &input[tsnc_start..tsnc_end];
    let tsnc = Tsnc::parse(tsnc_bytes).context("parsing TSNC bundle")?;
    let header = 25 + 8 * tsnc.latents.len();
    let network: usize = 6 + tsnc
        .layers
        .iter()
        .map(|l| 16 + 2 * (l.weights.len() + l.bias.len()))
        .sum::<usize>();
    let mut at = header
        .checked_add(network)
        .ok_or_else(|| anyhow!("network size overflow"))?;
    let mut ranges = Vec::with_capacity(tsnc.latents.len());
    for (i, latent) in tsnc.latents.iter().enumerate() {
        ensure!(
            latent.data.len() % 8 == 0,
            "latent {i} payload is not whole BC1 blocks"
        );
        let data_start = at
            .checked_add(22)
            .ok_or_else(|| anyhow!("latent {i} header overflow"))?;
        let data_end = data_start
            .checked_add(latent.data.len())
            .ok_or_else(|| anyhow!("latent {i} size overflow"))?;
        ensure!(
            data_end <= tsnc_bytes.len(),
            "latent {i} runs past the TSNC section"
        );
        ranges.push((tsnc_start + data_start, tsnc_start + data_end));
        at = data_end;
    }
    ensure!(
        at == tsnc_bytes.len(),
        "TSNC bundle is {} bytes, parsed layout covers {at}",
        tsnc_bytes.len()
    );
    let mut planned = Vec::new();
    let mut cursor = 0usize;
    for (start, end) in ranges {
        if start > cursor {
            planned.push(Planned {
                offset: cursor as u64,
                raw_len: (start - cursor) as u64,
                transform: TRANSFORM_NONE,
            });
        }
        planned.push(Planned {
            offset: start as u64,
            raw_len: (end - start) as u64,
            transform: TRANSFORM_BTRANS5,
        });
        cursor = end;
    }
    if cursor < input.len() {
        planned.push(Planned {
            offset: cursor as u64,
            raw_len: (input.len() - cursor) as u64,
            transform: TRANSFORM_NONE,
        });
    }
    Ok(planned)
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Pack a `.weft` or `.tsnc` buffer into the `WPKD` format.
pub(crate) fn pack_bytes(input: &[u8], level: i32) -> Result<(Vec<u8>, Vec<SegmentStat>)> {
    ensure!(!input.is_empty(), "empty input");
    ensure!(
        input.len() as u64 <= MAX_FILE_BYTES,
        "input is {} bytes; the packed format caps a file at {MAX_FILE_BYTES} bytes",
        input.len()
    );
    if input.starts_with(MAGIC) {
        bail!("input is already a WPKD packed file; run `weft unpack` on it");
    }
    let segments = plan_segments(input)?;
    ensure!(
        segments.len() <= MAX_SEGMENTS,
        "{} segments exceeds the format limit of {MAX_SEGMENTS}",
        segments.len()
    );
    let mut compressor =
        zstd::bulk::Compressor::new(level).context("creating the zstd compressor")?;
    let mut table = Vec::with_capacity(segments.len() * ENTRY_LEN);
    let mut payload = Vec::new();
    let mut stats = Vec::with_capacity(segments.len());
    for seg in &segments {
        let start = seg.offset as usize;
        let end = start + seg.raw_len as usize;
        let raw = &input[start..end];
        let (codec, body) = match seg.transform {
            TRANSFORM_NONE => compress_chunk(&mut compressor, raw)?,
            TRANSFORM_BTRANS5 => {
                let streams = btrans_split(raw);
                let mut body = Vec::new();
                for stream in &streams {
                    let (sub_codec, compressed) = compress_chunk(&mut compressor, stream)?;
                    body.push(sub_codec);
                    push_u64(&mut body, compressed.len() as u64);
                    body.extend_from_slice(&compressed);
                }
                (CODEC_STORED, body)
            }
            other => bail!("internal error: unknown transform {other}"),
        };
        push_u64(&mut table, seg.offset);
        push_u64(&mut table, seg.raw_len);
        push_u64(&mut table, body.len() as u64);
        table.push(seg.transform);
        table.push(codec);
        table.extend_from_slice(&[0u8; 6]);
        stats.push(SegmentStat {
            offset: seg.offset,
            raw_len: seg.raw_len,
            stored_len: body.len() as u64,
            transform: seg.transform,
        });
        payload.extend_from_slice(&body);
    }
    let mut out = Vec::with_capacity(HEADER_LEN + table.len() + payload.len());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.push(METHOD_BTRANS_ZSTD);
    out.push(0); // flags
    push_u64(&mut out, input.len() as u64);
    out.extend_from_slice(&Sha256::digest(input));
    out.extend_from_slice(&(segments.len() as u32).to_le_bytes());
    out.extend_from_slice(&table);
    out.extend_from_slice(&payload);
    Ok((out, stats))
}

/// A validated segment table entry, borrowing its payload bytes from the packed file.
struct Entry<'a> {
    offset: u64,
    raw_len: u64,
    transform: u8,
    codec: u8,
    payload: &'a [u8],
}

struct Parsed<'a> {
    original_len: u64,
    sha256: [u8; 32],
    entries: Vec<Entry<'a>>,
}

fn ratio_ok(raw_len: u64, stored_len: u64, streams: u64) -> bool {
    let slack = MAX_ZSTD_SLACK.saturating_add(SUBSTREAM_HEADER as u64);
    raw_len
        <= stored_len
            .saturating_mul(MAX_RATIO)
            .saturating_add(slack.saturating_mul(streams))
}

/// Parse and structurally validate a `WPKD` buffer. No allocation scales with a field from
/// the file before every length has been bounds checked.
fn parse_packed(bytes: &[u8]) -> Result<Parsed<'_>> {
    if bytes.len() < HEADER_LEN {
        bail!("truncated WPKD header ({} bytes)", bytes.len());
    }
    if &bytes[..4] != MAGIC {
        bail!("bad magic: not a WPKD packed file");
    }
    let version = u16::from_le_bytes(bytes[4..6].try_into().unwrap());
    if version != VERSION {
        bail!("unsupported packed version {version} (this reader knows {VERSION})");
    }
    let method = bytes[6];
    if method != METHOD_BTRANS_ZSTD {
        bail!("unsupported packed method {method} (this reader knows {METHOD_BTRANS_ZSTD})");
    }
    let flags = bytes[7];
    if flags != 0 {
        bail!("reserved flags {flags:#x} are not zero");
    }
    let original_len = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    if original_len == 0 || original_len > MAX_FILE_BYTES {
        bail!("original length {original_len} outside 1..={MAX_FILE_BYTES}");
    }
    let sha256: [u8; 32] = bytes[16..48].try_into().unwrap();
    let count = u32::from_le_bytes(bytes[48..52].try_into().unwrap()) as usize;
    if count == 0 || count > MAX_SEGMENTS {
        bail!("segment count {count} outside 1..={MAX_SEGMENTS}");
    }
    let table_len = count
        .checked_mul(ENTRY_LEN)
        .ok_or_else(|| anyhow!("segment table size overflow"))?;
    let table_end = HEADER_LEN
        .checked_add(table_len)
        .filter(|&end| end <= bytes.len())
        .ok_or_else(|| anyhow!("truncated segment table"))?;
    let mut payload_at = table_end;
    let mut expected_offset = 0u64;
    let mut entries = Vec::with_capacity(count);
    for i in 0..count {
        let row = &bytes[HEADER_LEN + i * ENTRY_LEN..HEADER_LEN + (i + 1) * ENTRY_LEN];
        let offset = u64::from_le_bytes(row[0..8].try_into().unwrap());
        let raw_len = u64::from_le_bytes(row[8..16].try_into().unwrap());
        let stored_len = u64::from_le_bytes(row[16..24].try_into().unwrap());
        let transform = row[24];
        let codec = row[25];
        if row[26..32].iter().any(|&b| b != 0) {
            bail!("segment {i}: reserved bytes are not zero");
        }
        if raw_len == 0 || raw_len > MAX_FILE_BYTES {
            bail!("segment {i}: raw length {raw_len} outside 1..={MAX_FILE_BYTES}");
        }
        if offset != expected_offset {
            bail!("segment {i}: offset {offset}, expected {expected_offset}");
        }
        match transform {
            TRANSFORM_NONE => match codec {
                CODEC_STORED => {
                    if stored_len != raw_len {
                        bail!("segment {i}: stored segment has raw length {raw_len} but {stored_len} stored bytes");
                    }
                }
                CODEC_ZSTD => {
                    if stored_len == 0 {
                        bail!("segment {i}: empty zstd payload");
                    }
                    if !ratio_ok(raw_len, stored_len, 1) {
                        bail!("segment {i}: raw/stored ratio is implausible");
                    }
                }
                other => bail!("segment {i}: unknown codec {other}"),
            },
            TRANSFORM_BTRANS5 => {
                if codec != CODEC_STORED {
                    bail!("segment {i}: btrans segment carries codec {codec}, expected 0");
                }
                if raw_len % 8 != 0 {
                    bail!("segment {i}: btrans raw length {raw_len} is not a multiple of 8");
                }
                let minimum = (SUBSTREAMS * SUBSTREAM_HEADER) as u64;
                if stored_len < minimum {
                    bail!("segment {i}: btrans payload of {stored_len} bytes is shorter than its {minimum}-byte stream headers");
                }
                if !ratio_ok(raw_len, stored_len, SUBSTREAMS as u64) {
                    bail!("segment {i}: btrans raw/stored ratio is implausible");
                }
            }
            other => bail!("segment {i}: unknown transform {other}"),
        }
        let stored = usize::try_from(stored_len)
            .ok()
            .filter(|&len| len <= bytes.len() - payload_at)
            .ok_or_else(|| anyhow!("segment {i}: payload runs past the end"))?;
        let payload = &bytes[payload_at..payload_at + stored];
        payload_at += stored;
        expected_offset = expected_offset
            .checked_add(raw_len)
            .filter(|&end| end <= MAX_FILE_BYTES)
            .ok_or_else(|| anyhow!("segment {i}: file length overflows the format cap"))?;
        entries.push(Entry {
            offset,
            raw_len,
            transform,
            codec,
            payload,
        });
    }
    if expected_offset != original_len {
        bail!("segments cover {expected_offset} bytes, header says {original_len}");
    }
    if payload_at != bytes.len() {
        bail!(
            "{} trailing bytes after the last payload",
            bytes.len() - payload_at
        );
    }
    Ok(Parsed {
        original_len,
        sha256,
        entries,
    })
}

/// zstd-decompress `payload` into exactly `want` bytes.
fn decompress_exact(payload: &[u8], want: usize, what: &str) -> Result<Vec<u8>> {
    let out = zstd::bulk::decompress(payload, want)
        .with_context(|| format!("zstd stream for {what} is corrupt"))?;
    ensure!(
        out.len() == want,
        "{what}: decompressed {} bytes, expected {want}",
        out.len()
    );
    Ok(out)
}

/// Rebuild one transposed BC1 payload from its five substreams.
fn join_btrans(payload: &[u8], raw_len: usize, index: usize) -> Result<Vec<u8>> {
    ensure!(
        raw_len % 8 == 0,
        "segment {index}: btrans raw length {raw_len} is not a multiple of 8"
    );
    let n = raw_len / 8;
    let expected = [
        n,
        n,
        n,
        n,
        n.checked_mul(4)
            .ok_or_else(|| anyhow!("segment {index}: size overflow"))?,
    ];
    let mut streams: [Vec<u8>; SUBSTREAMS] = std::array::from_fn(|_| Vec::new());
    let mut rest = payload;
    for (s, want) in expected.iter().enumerate() {
        ensure!(
            rest.len() >= SUBSTREAM_HEADER,
            "segment {index}: truncated header for substream {s}"
        );
        let codec = rest[0];
        let len = u64::from_le_bytes(rest[1..9].try_into().unwrap());
        rest = &rest[SUBSTREAM_HEADER..];
        let len = usize::try_from(len)
            .ok()
            .filter(|&len| len <= rest.len())
            .ok_or_else(|| {
                anyhow!("segment {index}: substream {s} runs past the segment payload")
            })?;
        let (comp, tail) = rest.split_at(len);
        rest = tail;
        if !ratio_ok(*want as u64, comp.len() as u64, 1) {
            bail!("segment {index}: substream {s} raw/stored ratio is implausible");
        }
        streams[s] = match codec {
            CODEC_STORED => {
                ensure!(
                    comp.len() == *want,
                    "segment {index}: substream {s} stores {} bytes, expected {want}",
                    comp.len()
                );
                comp.to_vec()
            }
            CODEC_ZSTD => decompress_exact(comp, *want, &format!("segment {index} substream {s}"))?,
            other => bail!("segment {index}: substream {s} has unknown codec {other}"),
        };
    }
    ensure!(
        rest.is_empty(),
        "segment {index}: trailing bytes after the last substream"
    );
    Ok(btrans_join(&streams, n))
}

/// Unpack a `WPKD` buffer back to the exact original `.weft` or `.tsnc` bytes.
pub(crate) fn unpack_bytes(input: &[u8]) -> Result<Vec<u8>> {
    let parsed = parse_packed(input)?;
    let mut out = Vec::with_capacity(parsed.original_len as usize);
    for (i, entry) in parsed.entries.iter().enumerate() {
        let raw_len = entry.raw_len as usize;
        let bytes = match entry.transform {
            TRANSFORM_NONE => match entry.codec {
                CODEC_STORED => {
                    ensure!(
                        entry.payload.len() == raw_len,
                        "segment {i}: stored payload is {} bytes, expected {raw_len}",
                        entry.payload.len()
                    );
                    entry.payload.to_vec()
                }
                CODEC_ZSTD => decompress_exact(entry.payload, raw_len, &format!("segment {i}"))?,
                other => bail!("segment {i}: unknown codec {other}"),
            },
            TRANSFORM_BTRANS5 => join_btrans(entry.payload, raw_len, i)?,
            other => bail!("segment {i}: unknown transform {other}"),
        };
        let _ = entry.offset;
        out.extend_from_slice(&bytes);
    }
    ensure!(
        out.len() as u64 == parsed.original_len,
        "rebuilt {} bytes, header says {}",
        out.len(),
        parsed.original_len
    );
    let digest = Sha256::digest(&out);
    ensure!(
        digest.as_slice() == parsed.sha256,
        "SHA-256 mismatch: the packed payload is corrupt or was modified"
    );
    Ok(out)
}

fn default_packed_path(input: &Path) -> PathBuf {
    input.with_extension("weftp")
}

fn default_unpacked_path(input: &Path) -> PathBuf {
    input.with_extension("unpacked")
}

#[derive(Args)]
pub struct PackArgs {
    /// Input `.weft` container or bare `.tsnc` bundle.
    input: PathBuf,
    /// Output packed file (default: INPUT with the extension replaced by `.weftp`).
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// zstd level for every split stream (1-22). 19 is the default; lower is faster and larger.
    #[arg(long, default_value_t = DEFAULT_LEVEL, value_parser = clap::value_parser!(u32).range(1..=22))]
    level: u32,
    /// Print one line per stored segment.
    #[arg(long)]
    verbose: bool,
}

#[derive(Args)]
pub struct UnpackArgs {
    /// Packed `.weftp` file written by `weft pack`.
    input: PathBuf,
    /// Output file (default: INPUT with the extension replaced by `.unpacked`).
    #[arg(short, long)]
    out: Option<PathBuf>,
}

pub fn run_pack(args: PackArgs) -> Result<()> {
    let input =
        std::fs::read(&args.input).with_context(|| format!("reading {}", args.input.display()))?;
    let out = args
        .out
        .clone()
        .unwrap_or_else(|| default_packed_path(&args.input));
    ensure!(
        out != args.input,
        "refusing to overwrite {}; pass --out",
        args.input.display()
    );
    let (bytes, stats) = pack_bytes(&input, args.level as i32)?;
    std::fs::write(&out, &bytes).with_context(|| format!("writing {}", out.display()))?;
    let saved = 100.0 * (1.0 - bytes.len() as f64 / input.len() as f64);
    println!(
        "packed {} -> {} ({} -> {} bytes, {:.1}% saved, {:.3}x)",
        args.input.display(),
        out.display(),
        input.len(),
        bytes.len(),
        saved,
        input.len() as f64 / bytes.len().max(1) as f64
    );
    println!(
        "  zstd level {} | {} segments ({} btrans, {} meta)",
        args.level,
        stats.len(),
        stats
            .iter()
            .filter(|s| s.transform == TRANSFORM_BTRANS5)
            .count(),
        stats
            .iter()
            .filter(|s| s.transform == TRANSFORM_NONE)
            .count(),
    );
    println!("  sha256 {}", hex(&Sha256::digest(&input)));
    if args.verbose {
        for (i, s) in stats.iter().enumerate() {
            println!(
                "  [{i}] offset {:>10} {:>7} transform {} | {:>10} -> {:>10} bytes ({:.1}%)",
                s.offset,
                if s.transform == 0 { "meta" } else { "btrans" },
                s.transform,
                s.raw_len,
                s.stored_len,
                100.0 * (1.0 - s.stored_len as f64 / s.raw_len.max(1) as f64),
            );
        }
    }
    Ok(())
}

pub fn run_unpack(args: UnpackArgs) -> Result<()> {
    let input =
        std::fs::read(&args.input).with_context(|| format!("reading {}", args.input.display()))?;
    let out = args
        .out
        .clone()
        .unwrap_or_else(|| default_unpacked_path(&args.input));
    ensure!(
        out != args.input,
        "refusing to overwrite {}; pass --out",
        args.input.display()
    );
    let bytes =
        unpack_bytes(&input).with_context(|| format!("unpacking {}", args.input.display()))?;
    std::fs::write(&out, &bytes).with_context(|| format!("writing {}", out.display()))?;
    println!(
        "unpacked {} -> {} ({} bytes, sha256 {})",
        args.input.display(),
        out.display(),
        bytes.len(),
        hex(&Sha256::digest(&bytes))
    );
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small, valid TSNC bundle built by hand: three fp16-free (all zero weights) layers
    /// and the requested latent dimensions.
    fn synthetic_tsnc(latents: &[(u32, u32, u32)]) -> Vec<u8> {
        let layers = [(4u32, 12u32), (4, 4), (3, 4)];
        let network: usize = 6 + layers
            .iter()
            .map(|&(w, h)| 16 + 2 * ((w * h) as usize + w as usize))
            .sum::<usize>();
        let header = 25 + 8 * latents.len();
        let mut out = Vec::new();
        out.extend_from_slice(b"TSNC");
        out.push(2);
        out.extend_from_slice(&0u64.to_le_bytes()); // hash
        out.extend_from_slice(&(header as u64).to_le_bytes());
        out.extend_from_slice(&(latents.len() as u32).to_le_bytes());
        let mip_bytes = |w: u32, h: u32, m: u32| -> usize {
            let (bw, bh) = ((w >> m).max(1).div_ceil(4), (h >> m).max(1).div_ceil(4));
            bw as usize * bh as usize * 8
        };
        let mut offset = (header + network) as u64;
        for &(w, h, n_mips) in latents {
            out.extend_from_slice(&offset.to_le_bytes());
            offset += 22 + (0..n_mips).map(|m| mip_bytes(w, h, m)).sum::<usize>() as u64;
        }
        out.extend_from_slice(&3u32.to_le_bytes());
        out.push(1); // fp16
        out.push(0); // relu
        for &(w, h) in &layers {
            for v in [w, h, w * h, w] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.resize(out.len() + 2 * (w * h + w) as usize, 0);
        }
        for &(w, h, n_mips) in latents {
            for v in [w, h, n_mips, 0, 0] {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out.push(0); // BC1
            out.push(0); // sampler
            for m in 0..n_mips {
                let len = mip_bytes(w, h, m);
                let start = out.len();
                out.resize(start + len, 0);
                // Distinct, compressible-ish pattern per latent block.
                for (i, byte) in out[start..start + len].iter_mut().enumerate() {
                    *byte = ((i / 7 + m as usize * 13) & 0xff) as u8;
                }
            }
        }
        out
    }

    fn synthetic_weft() -> Vec<u8> {
        let tsnc = synthetic_tsnc(&[(64, 64, 4), (32, 32, 4), (16, 16, 3), (8, 8, 2)]);
        Weft {
            tsnc,
            plane: Some(b"NP03-synthetic-plane".to_vec()),
            channels: Some(vec!["base_r".into(), "base_g".into(), "ao".into()]),
            dims: Some((4096, 2048)),
        }
        .to_bytes()
    }

    #[test]
    fn btrans_is_an_exact_inverse() {
        for blocks in [0usize, 1, 2, 7, 64, 333] {
            let data: Vec<u8> = (0..blocks * 8)
                .map(|i| (i.wrapping_mul(31).wrapping_add(i / 8) & 0xff) as u8)
                .collect();
            let split = btrans_split(&data);
            assert_eq!(
                split.iter().map(Vec::len).collect::<Vec<_>>(),
                vec![blocks, blocks, blocks, blocks, blocks * 4]
            );
            let joined = btrans_join(&split, blocks);
            assert_eq!(joined, data, "{blocks} blocks");
        }
    }

    #[test]
    fn round_trips_synthetic_weft_and_tsnc() {
        let weft = synthetic_weft();
        let (packed, stats) = pack_bytes(&weft, 3).unwrap();
        assert!(packed.starts_with(b"WPKD"));
        assert!(packed.len() < weft.len(), "synthetic file should shrink");
        assert_eq!(
            stats
                .iter()
                .filter(|s| s.transform == TRANSFORM_BTRANS5)
                .count(),
            4
        );
        assert_eq!(unpack_bytes(&packed).unwrap(), weft, "weft byte for byte");

        // Bare `.tsnc` input: the whole file is the container-less bundle.
        let tsnc = synthetic_tsnc(&[(64, 64, 4), (32, 32, 4), (16, 16, 3), (8, 8, 2)]);
        let (packed_tsnc, _) = pack_bytes(&tsnc, 3).unwrap();
        assert_eq!(
            stats.iter().map(|s| s.raw_len).sum::<u64>(),
            weft.len() as u64
        );
        assert_eq!(
            unpack_bytes(&packed_tsnc).unwrap(),
            tsnc,
            "tsnc byte for byte"
        );
    }

    #[test]
    fn round_trips_conformance_vector() {
        let vector = include_bytes!("../../../conformance/vector.tsncx");
        // The vector uses the legacy TSNX magic: packing must preserve it exactly.
        let (packed, _) = pack_bytes(vector, 3).unwrap();
        assert_eq!(unpack_bytes(&packed).unwrap(), vector.as_slice());
    }

    #[test]
    fn stored_chunks_are_used_when_zstd_does_not_help() {
        // Tiny segments: zstd frames are larger than the data, so the packer stores them.
        let weft = synthetic_weft();
        let (packed, stats) = pack_bytes(&weft, 3).unwrap();
        assert!(stats
            .iter()
            .any(|s| s.transform == TRANSFORM_NONE && s.stored_len == s.raw_len));
        assert_eq!(unpack_bytes(&packed).unwrap(), weft);
    }

    #[test]
    fn pack_rejects_inputs_the_normal_parsers_reject() {
        for bad in [
            b"".as_slice(),
            b"not a weft file at all",
            b"TSNC\x02",
            b"WEFT\x01\x00\x00\x00\x01\x00\x00\x00",
        ] {
            assert!(
                pack_bytes(bad, 3).is_err(),
                "{}",
                String::from_utf8_lossy(bad)
            );
        }
        // A container that passes the .weft parser but carries a broken TSNC section.
        let container = Weft {
            tsnc: b"TSNC\x02garbage".to_vec(),
            plane: None,
            channels: None,
            dims: None,
        }
        .to_bytes();
        assert!(Weft::parse(&container).is_ok());
        assert!(pack_bytes(&container, 3).is_err());
        // Already packed input is rejected.
        let weft = synthetic_weft();
        let (packed, _) = pack_bytes(&weft, 3).unwrap();
        assert!(pack_bytes(&packed, 3).is_err());
        // Trailing bytes inside the TSNC section are rejected by Tsnc::parse.
        let mut broken = synthetic_tsnc(&[(64, 64, 4), (32, 32, 4), (16, 16, 3), (8, 8, 2)]);
        broken.push(0);
        let container = Weft {
            tsnc: broken,
            plane: None,
            channels: None,
            dims: None,
        }
        .to_bytes();
        assert!(pack_bytes(&container, 3).is_err());
    }

    fn valid_packed() -> Vec<u8> {
        let weft = synthetic_weft();
        let (packed, _) = pack_bytes(&weft, 3).unwrap();
        assert_eq!(unpack_bytes(&packed).unwrap(), weft);
        packed
    }

    #[test]
    fn unpack_rejects_malformed_headers_cleanly() {
        let good = valid_packed();
        // Empty and short input.
        for n in [0, 1, 4, 8, 51] {
            assert!(unpack_bytes(&good[..n]).is_err(), "truncated to {n}");
        }
        // Magic, version, method, flags, reserved.
        let mut v = good.clone();
        v[0] = b'X';
        assert!(unpack_bytes(&v).is_err(), "bad magic");
        let mut v = good.clone();
        v[4..6].copy_from_slice(&2u16.to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "bad version");
        let mut v = good.clone();
        v[6] = 2;
        assert!(unpack_bytes(&v).is_err(), "bad method");
        let mut v = good.clone();
        v[7] = 1;
        assert!(unpack_bytes(&v).is_err(), "reserved flags");
        // Absurd original length must be rejected before allocating.
        let mut v = good.clone();
        v[8..16].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "huge original length");
        let mut v = good.clone();
        v[8..16].copy_from_slice(&(MAX_FILE_BYTES + 1).to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "original length over cap");
        // Segment count.
        let mut v = good.clone();
        v[48..52].copy_from_slice(&0u32.to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "zero segments");
        let mut v = good.clone();
        v[48..52].copy_from_slice(&(MAX_SEGMENTS as u32 + 1).to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "too many segments");
        let mut v = good.clone();
        v[48..52].copy_from_slice(&(1_000_000u32).to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "segment table past the end");
    }

    #[test]
    fn unpack_rejects_malformed_segments_cleanly() {
        let good = valid_packed();
        let count = u32::from_le_bytes(good[48..52].try_into().unwrap()) as usize;
        let entry0 = HEADER_LEN;
        // Reserved bytes.
        let mut v = good.clone();
        v[entry0 + 26] = 1;
        assert!(unpack_bytes(&v).is_err(), "reserved entry byte");
        let mut v = good.clone();
        v[entry0 + 28] = 1;
        assert!(unpack_bytes(&v).is_err(), "reserved entry byte 2");
        // Offset gap / overlap.
        let mut v = good.clone();
        v[entry0..entry0 + 8].copy_from_slice(&1u64.to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "offset does not start at 0");
        let mut v = good.clone();
        let off1 = u64::from_le_bytes(
            v[entry0 + ENTRY_LEN..entry0 + ENTRY_LEN + 8]
                .try_into()
                .unwrap(),
        );
        v[entry0 + ENTRY_LEN..entry0 + ENTRY_LEN + 8].copy_from_slice(&(off1 + 1).to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "offset gap");
        // Zero raw length and cap overflow.
        let mut v = good.clone();
        v[entry0 + 8..entry0 + 16].copy_from_slice(&0u64.to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "zero raw length");
        let mut v = good.clone();
        v[entry0 + 8..entry0 + 16].copy_from_slice(&(MAX_FILE_BYTES + 8).to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "raw length over cap");
        // Unknown transform / codec.
        let mut v = good.clone();
        v[entry0 + 24] = 9;
        assert!(unpack_bytes(&v).is_err(), "unknown transform");
        let mut v = good.clone();
        v[entry0 + 25] = 9;
        assert!(unpack_bytes(&v).is_err(), "unknown codec");
        // Stored meta segment whose stored length disagrees with raw length.
        let mut v = good.clone();
        let stored0 = u64::from_le_bytes(v[entry0 + 16..entry0 + 24].try_into().unwrap());
        v[entry0 + 16..entry0 + 24].copy_from_slice(&(stored0 + 1).to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "stored length mismatch");
        // A zstd segment that claims a huge raw length from tiny stored bytes (ratio bomb).
        let mut v = good.clone();
        v[entry0 + 16..entry0 + 24].copy_from_slice(&45u64.to_le_bytes());
        v[entry0 + 8..entry0 + 16].copy_from_slice(&(MAX_FILE_BYTES / 2).to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "ratio bomb");
        // btrans segment with codec 1 (must be stored/0) or raw length not a multiple of 8.
        let btrans = (0..count)
            .find(|&i| good[HEADER_LEN + i * ENTRY_LEN + 24] == TRANSFORM_BTRANS5)
            .expect("synthetic weft has btrans segments");
        let row = HEADER_LEN + btrans * ENTRY_LEN;
        let mut v = good.clone();
        v[row + 25] = CODEC_ZSTD;
        assert!(unpack_bytes(&v).is_err(), "btrans codec");
        let mut v = good.clone();
        v[row + 8..row + 16].copy_from_slice(&7u64.to_le_bytes());
        assert!(
            unpack_bytes(&v).is_err(),
            "btrans raw length not multiple of 8"
        );
        // Payload shorter than the five substream headers.
        let mut v = good.clone();
        v[row + 16..row + 24].copy_from_slice(&10u64.to_le_bytes());
        assert!(unpack_bytes(&v).is_err(), "truncated btrans payload");
        // Segments that do not cover the original length.
        let last = HEADER_LEN + (count - 1) * ENTRY_LEN;
        let mut v = good.clone();
        let last_raw = u64::from_le_bytes(v[last + 8..last + 16].try_into().unwrap());
        v[last + 8..last + 16].copy_from_slice(&(last_raw + 1).to_le_bytes());
        assert!(
            unpack_bytes(&v).is_err(),
            "segments do not cover original length"
        );
        // Trailing bytes after the last payload.
        let mut v = good.clone();
        v.push(0);
        assert!(unpack_bytes(&v).is_err(), "trailing byte");
    }

    #[test]
    fn unpack_rejects_corruption_and_truncation() {
        let good = valid_packed();
        // Every truncation must fail cleanly (never panic).
        for n in 0..good.len() {
            assert!(
                unpack_bytes(&good[..n]).is_err(),
                "truncated packed file at {n}"
            );
        }
        // Flip a byte in each table field and in the payload: must error or (only if the flip
        // lands in a stored segment's payload) be caught by the SHA-256 check.
        let weft = synthetic_weft();
        for i in 0..good.len() {
            let mut v = good.clone();
            v[i] ^= 1 << (i % 8);
            if let Ok(out) = unpack_bytes(&v) {
                assert_eq!(out, weft, "flip at byte {i} changed the output silently");
            }
        }
    }

    #[test]
    fn unpack_never_panics_on_mutated_or_random_packed_bytes() {
        let good = valid_packed();
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut lcg = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        for round in 0..2000u32 {
            let mut bytes = good.clone();
            match round % 3 {
                0 => {
                    let n = lcg() % bytes.len().max(1);
                    bytes.truncate(n);
                }
                1 => {
                    for _ in 0..=lcg() % 4 {
                        let i = lcg() % bytes.len();
                        bytes[i] ^= 1u8 << (lcg() % 8);
                    }
                }
                _ => bytes = (0..lcg() % 256).map(|_| lcg() as u8).collect(),
            }
            let _ = unpack_bytes(&bytes);
        }
    }
}
