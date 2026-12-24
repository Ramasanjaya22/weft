//! `.weft`: one file holding a `.tsnc` bundle, an optional direct normal plane (NP03) and the
//! sidecar facts that `weft compress` otherwise writes next to the bundle. Legacy `.tsncx` files
//! (magic `TSNX`) are still accepted on read; new files use magic `WEFT`.
//!
//! ```text
//! "WEFT" (or legacy "TSNX") | version u16 = 1 | reserved u16 = 0 | section count u32
//! per section: tag [u8; 4] | length u64 | bytes
//!   "TSNC"  required  the `.tsnc` file, byte for byte
//!   "NP03"  optional  the normal plane file, byte for byte
//!   "CHAN"  optional  UTF-8, the output channel names, comma separated
//!   "DIMS"  optional  UTF-8, "WIDTH HEIGHT" of the source before padding
//! ```
//!
//! All integers are little endian. Unknown tags are skipped when reading (and dropped when the
//! file is written again); a repeated tag, a length past the end, trailing bytes, another version
//! or a missing `TSNC` section are errors. The sections are not parsed here: pass `tsnc` to
//! [`crate::tsnc::Tsnc::parse`].

use crate::{Error, Result};

const MAGIC: &[u8; 4] = b"WEFT";
const LEGACY_MAGIC: &[u8; 4] = b"TSNX";
const VERSION: u16 = 1;
const TAG_TSNC: [u8; 4] = *b"TSNC";
const TAG_PLANE: [u8; 4] = *b"NP03";
const TAG_CHANNELS: [u8; 4] = *b"CHAN";
const TAG_DIMS: [u8; 4] = *b"DIMS";

/// The parts of a `.weft` (or legacy `.tsncx`) file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Weft {
    /// The `.tsnc` file.
    pub tsnc: Vec<u8>,
    /// The NP03 normal plane file, when the bundle carries direct normals.
    pub plane: Option<Vec<u8>>,
    /// Output channel names in output order.
    pub channels: Option<Vec<String>>,
    /// Width and height of the source before padding to a power-of-two square.
    pub dims: Option<(u32, u32)>,
}

fn bad(message: impl Into<String>) -> Error {
    Error::format("weft", message)
}

impl Weft {
    /// True when `bytes` starts with the container magic (`WEFT` or legacy `TSNX`).
    pub fn is_weft(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC) || bytes.starts_with(LEGACY_MAGIC)
    }

    /// Legacy alias for [`Weft::is_weft`].
    pub fn is_tsnx(bytes: &[u8]) -> bool {
        Self::is_weft(bytes)
    }

    /// Serialise. Sections come in a fixed order, so equal values give equal bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut sections: Vec<([u8; 4], Vec<u8>)> = vec![(TAG_TSNC, self.tsnc.clone())];
        if let Some(plane) = &self.plane {
            sections.push((TAG_PLANE, plane.clone()));
        }
        if let Some(names) = &self.channels {
            sections.push((TAG_CHANNELS, names.join(",").into_bytes()));
        }
        if let Some((w, h)) = self.dims {
            sections.push((TAG_DIMS, format!("{w} {h}").into_bytes()));
        }
        let mut out =
            Vec::with_capacity(12 + sections.iter().map(|(_, b)| 12 + b.len()).sum::<usize>());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
        for (tag, bytes) in sections {
            out.extend_from_slice(&tag);
            out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            out.extend_from_slice(&bytes);
        }
        out
    }

    /// Parse a `.weft` or legacy `.tsncx` buffer.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 12 || (!bytes.starts_with(MAGIC) && !bytes.starts_with(LEGACY_MAGIC)) {
            return Err(bad("bad magic"));
        }
        let version = u16::from_le_bytes([bytes[4], bytes[5]]);
        if version != VERSION {
            return Err(bad(format!(
                "version {version}, this reader knows {VERSION}"
            )));
        }
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
        let (mut at, mut seen) = (12usize, Vec::<[u8; 4]>::new());
        let (mut tsnc, mut plane, mut channels, mut dims) = (None, None, None, None);
        for _ in 0..count {
            if bytes.len() < at + 12 {
                return Err(bad("truncated section header"));
            }
            let tag: [u8; 4] = bytes[at..at + 4].try_into().unwrap();
            let len = u64::from_le_bytes(bytes[at + 4..at + 12].try_into().unwrap());
            at += 12;
            let len = usize::try_from(len)
                .ok()
                .filter(|l| bytes.len() - at >= *l)
                .ok_or_else(|| {
                    bad(format!(
                        "section {} runs past the end",
                        String::from_utf8_lossy(&tag)
                    ))
                })?;
            let body = &bytes[at..at + len];
            at += len;
            if seen.contains(&tag) {
                return Err(bad(format!(
                    "section {} appears twice",
                    String::from_utf8_lossy(&tag)
                )));
            }
            seen.push(tag);
            match tag {
                TAG_TSNC => tsnc = Some(body.to_vec()),
                TAG_PLANE => plane = Some(body.to_vec()),
                TAG_CHANNELS => {
                    let s = std::str::from_utf8(body).map_err(|_| bad("CHAN is not UTF-8"))?;
                    channels = Some(s.split(',').map(|n| n.trim().to_string()).collect());
                }
                TAG_DIMS => {
                    let s = std::str::from_utf8(body).map_err(|_| bad("DIMS is not UTF-8"))?;
                    let mut it = s.split_whitespace().map(str::parse::<u32>);
                    match (it.next(), it.next(), it.next()) {
                        (Some(Ok(w)), Some(Ok(h)), None) if w > 0 && h > 0 => dims = Some((w, h)),
                        _ => return Err(bad("DIMS is not \"WIDTH HEIGHT\"")),
                    }
                }
                _ => {}
            }
        }
        if at != bytes.len() {
            return Err(bad("trailing bytes"));
        }
        Ok(Self {
            tsnc: tsnc.ok_or_else(|| bad("no TSNC section"))?,
            plane,
            channels,
            dims,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full() -> Weft {
        Weft {
            tsnc: vec![1, 2, 3, 4, 5],
            plane: Some(b"NP03....".to_vec()),
            channels: Some(vec!["base_r".into(), "ao".into()]),
            dims: Some((96, 64)),
        }
    }

    #[test]
    fn round_trip_and_determinism() {
        let t = full();
        let bytes = t.to_bytes();
        assert_eq!(bytes, t.to_bytes());
        assert!(Weft::is_weft(&bytes));
        assert_eq!(Weft::parse(&bytes).unwrap(), t);
        let minimal = Weft {
            tsnc: vec![9],
            plane: None,
            channels: None,
            dims: None,
        };
        assert_eq!(Weft::parse(&minimal.to_bytes()).unwrap(), minimal);
    }

    #[test]
    fn unknown_sections_are_skipped() {
        let mut bytes = full().to_bytes();
        let count = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) + 1;
        bytes[8..12].copy_from_slice(&count.to_le_bytes());
        bytes.extend_from_slice(b"ZZZZ");
        bytes.extend_from_slice(&3u64.to_le_bytes());
        bytes.extend_from_slice(&[7, 7, 7]);
        assert_eq!(Weft::parse(&bytes).unwrap(), full());
    }

    #[test]
    fn rejects_malformed_input() {
        let good = full().to_bytes();
        assert!(Weft::parse(b"TSNC0000000000").is_err(), "bad magic");
        let mut v = good.clone();
        v[4] = 2;
        assert!(Weft::parse(&v).is_err(), "other version");
        assert!(Weft::parse(&good[..good.len() - 1]).is_err(), "truncated");
        let mut t = good.clone();
        t.push(0);
        assert!(Weft::parse(&t).is_err(), "trailing byte");
        let no_tsnc = {
            let mut b = b"TSNX".to_vec();
            b.extend([1, 0, 0, 0, 0, 0, 0, 0]);
            b
        };
        assert!(Weft::parse(&no_tsnc).is_err(), "no TSNC section");
        let mut dup = good.clone();
        let count = u32::from_le_bytes(dup[8..12].try_into().unwrap()) + 1;
        dup[8..12].copy_from_slice(&count.to_le_bytes());
        dup.extend_from_slice(b"TSNC");
        dup.extend_from_slice(&0u64.to_le_bytes());
        assert!(Weft::parse(&dup).is_err(), "duplicate section");
        let mut huge = good;
        huge[16..24].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(Weft::parse(&huge).is_err(), "length past the end");
    }

    #[test]
    fn bad_dims_are_rejected() {
        let mut t = full().to_bytes();
        let at = t.len() - 5; // "96 64"
        t[at..].copy_from_slice(b"96 xx");
        assert!(Weft::parse(&t).is_err());
    }
}
