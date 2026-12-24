//! Load a bundle from either a `.tsnc` (with its `.channels` / `.dims` sidecars) or a `.tsncx`.

use std::path::Path;

use anyhow::{Context, Result};
use weft::tsnc::Tsnc;
use weft::tsnx::Weft;

/// A bundle and everything that travels with it.
pub struct Loaded {
    pub tsnc: Tsnc,
    /// The `.tsnc` bytes (what `Tsnc::parse` read).
    pub tsnc_bytes: Vec<u8>,
    /// NP03 plane bytes, only from a `.tsncx`.
    pub plane: Option<Vec<u8>>,
    pub channels: Option<Vec<String>>,
    pub dims: Option<(u32, u32)>,
    /// Size of the file on disk.
    pub file_bytes: u64,
    pub is_container: bool,
}

pub fn read_dims(text: &str) -> Option<(u32, u32)> {
    let mut it = text.split_whitespace();
    Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
}

pub fn load(path: &Path) -> Result<Loaded> {
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    let file_bytes = bytes.len() as u64;
    if Weft::is_weft(&bytes) {
        let x = Weft::parse(&bytes).with_context(|| format!("parsing {}", path.display()))?;
        let tsnc = Tsnc::parse(&x.tsnc)
            .with_context(|| format!("parsing the TSNC section of {}", path.display()))?;
        return Ok(Loaded {
            tsnc,
            tsnc_bytes: x.tsnc,
            plane: x.plane,
            channels: x.channels,
            dims: x.dims,
            file_bytes,
            is_container: true,
        });
    }
    let tsnc = Tsnc::parse(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    let channels = std::fs::read_to_string(path.with_extension("channels"))
        .ok()
        .map(|s| s.trim().split(',').map(str::to_string).collect());
    let dims = std::fs::read_to_string(path.with_extension("dims"))
        .ok()
        .and_then(|s| read_dims(&s));
    Ok(Loaded {
        tsnc,
        tsnc_bytes: bytes,
        plane: None,
        channels,
        dims,
        file_bytes,
        is_container: false,
    })
}
