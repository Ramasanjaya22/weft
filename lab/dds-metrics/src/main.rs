//! `dds2ppm`: decode mip 0 of a BC1/BC4/BC5/BC7 DDS to a binary PPM (P6) for
//! metric scripts. Supports legacy FourCC and DX10 headers.

use std::io::Write as _;

use bcn_decode::{decode_rgba8, Format};

fn u32_at(bytes: &[u8], at: usize) -> Result<u32, String> {
    bytes
        .get(at..at + 4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .ok_or_else(|| format!("truncated DDS header at {at}"))
}

fn fourcc(bytes: &[u8], at: usize) -> &[u8] {
    bytes.get(at..at + 4).unwrap_or(&[])
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: dds2ppm <in.dds> <out.ppm> [--grey]");
        std::process::exit(2);
    }
    let bytes = std::fs::read(&args[0])?;
    if bytes.len() < 128 || &bytes[..4] != b"DDS " {
        return Err("not a DDS file".into());
    }
    let height = u32_at(&bytes, 12)? as usize;
    let width = u32_at(&bytes, 16)? as usize;
    let cc = fourcc(&bytes, 84);
    let (format, data_offset) = if cc == b"DX10" {
        let dxgi = u32_at(&bytes, 128)?;
        let f = match dxgi {
            70..=72 => Format::Bc1,
            77..=78 => Format::Bc3,
            79..=80 => Format::Bc4,
            82..=84 => Format::Bc5,
            97..=98 => Format::Bc7,
            other => return Err(format!("unsupported DXGI format {other}").into()),
        };
        (f, 148usize)
    } else {
        let f = match cc {
            b"DXT1" => Format::Bc1,
            b"DXT5" => Format::Bc3,
            b"ATI1" | b"BC4U" => Format::Bc4,
            b"ATI2" | b"BC5U" => Format::Bc5,
            other => return Err(format!("unsupported FourCC {other:?}").into()),
        };
        (f, 128usize)
    };
    let blocks_x = width.div_ceil(4);
    let blocks_y = height.div_ceil(4);
    let block_bytes = match format {
        Format::Bc1 | Format::Bc4 => 8,
        _ => 16,
    };
    let need = blocks_x * blocks_y * block_bytes;
    let src = bytes.get(data_offset..data_offset + need).ok_or_else(|| {
        format!(
            "truncated BC data: need {need} bytes at {data_offset}, file {}",
            bytes.len()
        )
    })?;
    let mut rgba = vec![0u8; width * height * 4];
    decode_rgba8(format, src, width, height, &mut rgba)?;
    let grey = args.get(2).is_some_and(|a| a == "--grey");
    let mut out = std::fs::File::create(&args[1])?;
    write!(out, "P6\n{width} {height}\n255\n")?;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for p in rgba.chunks_exact(4) {
        if grey {
            rgb.extend_from_slice(&[p[0], p[0], p[0]]);
        } else {
            rgb.extend_from_slice(&p[..3]);
        }
    }
    out.write_all(&rgb)?;
    eprintln!(
        "dds2ppm: {width}x{height} {format:?} -> {} ({} bytes RGB)",
        args[1],
        rgb.len()
    );
    Ok(())
}
