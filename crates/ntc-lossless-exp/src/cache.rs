//! Self-verifying BC stream cache and atomic report outputs.
//!
//! A cache file is `magic || sha256(payload) || payload`. Loading parses the
//! whole payload and checks its hash; any missing, truncated, stale or corrupt
//! file is rebuilt. Writes go to a temp file in the same directory and are
//! renamed into place.

use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use sha2::{Digest, Sha256};

use crate::source::{CachedTexture, MaterialStream};
use ntc_lossless::{Format, Level};

const MAGIC: &[u8; 8] = b"NTCST002";

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u32).to_le_bytes());
    out.extend(s.as_bytes());
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend(v.to_le_bytes());
}

fn serialize(m: &MaterialStream) -> Vec<u8> {
    let mut out = Vec::new();
    put_str(&mut out, &m.name);
    put_str(&mut out, &m.set);
    put_str(&mut out, &m.split);
    put_u32(&mut out, m.textures.len() as u32);
    for t in &m.textures {
        put_str(&mut out, &t.name);
        put_str(&mut out, &t.channel);
        out.push(match t.format {
            Format::Bc1 => 0,
            Format::Bc4 => 1,
        });
        put_u32(&mut out, t.levels.len() as u32);
        for l in &t.levels {
            put_u32(&mut out, l.width);
            put_u32(&mut out, l.height);
            put_u32(&mut out, l.blocks.len() as u32);
            out.extend(&l.blocks);
        }
    }
    out
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.0.len() < n {
            bail!("truncated");
        }
        let (h, t) = self.0.split_at(n);
        self.0 = t;
        Ok(h)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u32()? as usize;
        Ok(std::str::from_utf8(self.take(n)?)?.to_string())
    }
}

fn deserialize(payload: &[u8]) -> Result<MaterialStream> {
    let mut r = Reader(payload);
    let name = r.string()?;
    let set = r.string()?;
    let split = r.string()?;
    let textures_n = r.u32()? as usize;
    let mut textures = Vec::with_capacity(textures_n);
    for _ in 0..textures_n {
        let name = r.string()?;
        let channel = r.string()?;
        let format = match r.u8()? {
            0 => Format::Bc1,
            1 => Format::Bc4,
            other => bail!("bad format {other}"),
        };
        let levels_n = r.u32()? as usize;
        let mut levels = Vec::with_capacity(levels_n);
        for _ in 0..levels_n {
            let width = r.u32()?;
            let height = r.u32()?;
            let len = r.u32()? as usize;
            let blocks = r.take(len)?.to_vec();
            if blocks.len() != width.div_ceil(4) as usize * height.div_ceil(4) as usize * 8 {
                bail!("bad block payload length");
            }
            levels.push(Level {
                width,
                height,
                blocks,
            });
        }
        textures.push(CachedTexture {
            name,
            channel,
            format,
            levels,
        });
    }
    if !r.0.is_empty() {
        bail!("trailing bytes");
    }
    Ok(MaterialStream {
        name,
        set,
        split,
        textures,
    })
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

pub fn read_cache(path: &Path) -> Option<MaterialStream> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < MAGIC.len() + 32 || &bytes[..MAGIC.len()] != MAGIC {
        return None;
    }
    let (head, payload) = bytes.split_at(MAGIC.len() + 32);
    let want = &head[MAGIC.len()..];
    if Sha256::digest(payload).as_slice() != want {
        return None;
    }
    deserialize(payload).ok()
}

/// Write `bytes` to `path` via a temp file in the same directory.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    std::fs::create_dir_all(dir)?;
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        // Remove stale temps from an interrupted previous run.
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                if let Some(f) = entry.file_name().to_str() {
                    if f.starts_with(&format!(".{name}.tmp.")) {
                        let _ = std::fs::remove_file(entry.path());
                    }
                }
            }
        }
    }
    let tmp = dir.join(format!(
        ".{}.tmp.{}.{}",
        path.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("out"),
        std::process::id(),
        unique()
    ));
    {
        let mut f = std::fs::File::create(&tmp)
            .with_context(|| format!("creating {}", tmp.display()))?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path).with_context(|| format!("renaming to {}", path.display()))?;
    Ok(())
}

fn unique() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    N.fetch_add(1, Ordering::Relaxed)
}

pub fn write_cache(path: &Path, m: &MaterialStream) -> Result<()> {
    let payload = serialize(m);
    let digest = Sha256::digest(&payload);
    let mut out = Vec::with_capacity(MAGIC.len() + 32 + payload.len());
    out.extend(MAGIC);
    out.extend(digest);
    out.extend(payload);
    write_atomic(path, &out)
}

pub fn load_or_build(
    path: &Path,
    build: impl FnOnce() -> Result<MaterialStream>,
) -> Result<(MaterialStream, bool)> {
    if let Some(m) = read_cache(path) {
        return Ok((m, true));
    }
    let m = build()?;
    write_cache(path, &m)?;
    Ok((m, false))
}

pub fn cache_name(material: &str) -> String {
    let mut out = String::new();
    for c in material.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.') {
            out.push(c);
        } else {
            out.push('_');
        }
    }
    out.push_str(".bin");
    out
}

/// Fingerprint of a set of input files, used to decide whether a report can
/// be reused.
pub fn inputs_fingerprint(paths: &[PathBuf]) -> String {
    let mut h = Sha256::new();
    for p in paths {
        h.update(p.to_string_lossy().as_bytes());
        match std::fs::read(p) {
            Ok(bytes) => h.update(Sha256::digest(&bytes)),
            Err(_) => h.update(b"missing"),
        }
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// Run `compute` only when `out` is missing, truncated, or does not match the
/// recorded fingerprint/hash. The result is always an atomically replaced file.
pub fn idempotent_output(
    out: &Path,
    fingerprint: &str,
    compute: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<bool> {
    let fp_path = out.with_extension(format!(
        "{}.input",
        out.extension().and_then(|e| e.to_str()).unwrap_or("out")
    ));
    let sha_path = out.with_extension(format!(
        "{}.sha256",
        out.extension().and_then(|e| e.to_str()).unwrap_or("out")
    ));
    if let (Ok(fp), Ok(want)) = (
        std::fs::read_to_string(&fp_path),
        std::fs::read_to_string(&sha_path),
    ) {
        if fp.trim() == fingerprint {
            if let Ok(bytes) = std::fs::read(out) {
                if sha256_hex(&bytes) == want.trim() {
                    return Ok(false);
                }
            }
        }
    }
    let bytes = compute()?;
    write_atomic(out, &bytes)?;
    write_atomic(&fp_path, format!("{fingerprint}\n").as_bytes())?;
    write_atomic(&sha_path, format!("{}\n", sha256_hex(&bytes)).as_bytes())?;
    Ok(true)
}

/// Like [`idempotent_output`], but `force` always recomputes and replaces.
pub fn output(
    out: &Path,
    fingerprint: &str,
    force: bool,
    compute: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<bool> {
    if !force {
        return idempotent_output(out, fingerprint, compute);
    }
    let fp_path = out.with_extension(format!(
        "{}.input",
        out.extension().and_then(|e| e.to_str()).unwrap_or("out")
    ));
    let sha_path = out.with_extension(format!(
        "{}.sha256",
        out.extension().and_then(|e| e.to_str()).unwrap_or("out")
    ));
    let bytes = compute()?;
    write_atomic(out, &bytes)?;
    write_atomic(&fp_path, format!("{fingerprint}\n").as_bytes())?;
    write_atomic(&sha_path, format!("{}\n", sha256_hex(&bytes)).as_bytes())?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source::CachedTexture;

    fn tmp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ntc-lossless-exp-test-{tag}-{}-{}",
            std::process::id(),
            unique()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sample() -> MaterialStream {
        MaterialStream {
            name: "sample".into(),
            set: "corpus".into(),
            split: "tune".into(),
            textures: vec![CachedTexture {
                name: "sample/base".into(),
                channel: "base".into(),
                format: Format::Bc1,
                levels: vec![Level {
                    width: 8,
                    height: 8,
                    blocks: (0..32u8).collect(),
                }],
            }],
        }
    }

    #[test]
    fn cache_rebuilds_missing_truncated_and_corrupt() {
        let dir = tmp_dir("cache");
        let path = dir.join("m.bin");
        let (m, built) = load_or_build(&path, || Ok(sample())).unwrap();
        assert!(!built);
        assert_eq!(m.name, "sample");
        // Reuse valid file.
        let (_, built) = load_or_build(&path, || panic!("must reuse")).unwrap();
        assert!(built);
        // Truncated file is repaired.
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();
        assert!(read_cache(&path).is_none());
        let (m, built) = load_or_build(&path, || Ok(sample())).unwrap();
        assert!(!built);
        assert_eq!(m.textures[0].levels[0].blocks.len(), 32);
        // One flipped byte is repaired.
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xff;
        std::fs::write(&path, bytes).unwrap();
        assert!(read_cache(&path).is_none());
        let (_, built) = load_or_build(&path, || Ok(sample())).unwrap();
        assert!(!built);
        // Stale temp is removed by the next atomic write.
        let stale = dir.join(".m.bin.tmp.999.1");
        std::fs::write(&stale, b"partial").unwrap();
        write_cache(&path, &sample()).unwrap();
        assert!(!stale.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn idempotent_output_repairs_and_reuses() {
        let dir = tmp_dir("output");
        let out = dir.join("result.tsv");
        let mut calls = 0usize;
        let first = idempotent_output(&out, "fp1", || {
            calls += 1;
            Ok(b"one\n".to_vec())
        })
        .unwrap();
        assert!(first);
        let second = idempotent_output(&out, "fp1", || {
            calls += 1;
            Ok(b"two\n".to_vec())
        })
        .unwrap();
        assert!(!second);
        assert_eq!(calls, 1);
        assert_eq!(std::fs::read(&out).unwrap(), b"one\n");
        // Truncated/mismatched output is recomputed.
        std::fs::write(&out, b"on").unwrap();
        let repaired = idempotent_output(&out, "fp1", || {
            calls += 1;
            Ok(b"three\n".to_vec())
        })
        .unwrap();
        assert!(repaired);
        assert_eq!(std::fs::read(&out).unwrap(), b"three\n");
        // New fingerprint forces recompute.
        let changed = idempotent_output(&out, "fp2", || {
            calls += 1;
            Ok(b"four\n".to_vec())
        })
        .unwrap();
        assert!(changed);
        assert_eq!(std::fs::read(&out).unwrap(), b"four\n");
        assert_eq!(calls, 3);
        // A leftover temp file does not survive the next write.
        let stale = dir.join(".result.tsv.tmp.1.1");
        std::fs::write(&stale, b"junk").unwrap();
        write_atomic(&out, b"five\n").unwrap();
        assert!(!stale.exists());
        assert_eq!(std::fs::read(&out).unwrap(), b"five\n");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
