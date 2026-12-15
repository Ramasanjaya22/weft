//! The visual check: reference crop, lossless crop, their difference times 16,
//! and where the index stream spends its bits. Crop positions are the ones of
//! the earlier NTC compare sheets.

use std::path::Path;

use anyhow::{Context, Result};
use ntc_lossless::{texels, Level};

use crate::dataset::Texture;

const CROPS: [(&str, usize, usize); 3] = [("A", 2560, 512), ("B", 512, 256), ("C", 512, 3328)];
const SIDE: usize = 256;
const CELL: usize = SIDE * 2;
const GAP: usize = 8;
const LABEL: usize = 32;

/// 5x7 glyphs for the labels, one row per byte, high bit of five left.
fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [14, 17, 17, 31, 17, 17, 17],
        'B' => [30, 17, 30, 17, 17, 17, 30],
        'C' => [14, 17, 16, 16, 16, 17, 14],
        'D' => [30, 17, 17, 17, 17, 17, 30],
        'E' => [31, 16, 30, 16, 16, 16, 31],
        'F' => [31, 16, 30, 16, 16, 16, 16],
        'G' => [14, 17, 16, 23, 17, 17, 14],
        'H' => [17, 17, 31, 17, 17, 17, 17],
        'I' => [14, 4, 4, 4, 4, 4, 14],
        'L' => [16, 16, 16, 16, 16, 16, 31],
        'M' => [17, 27, 21, 17, 17, 17, 17],
        'N' => [17, 25, 21, 19, 17, 17, 17],
        'O' => [14, 17, 17, 17, 17, 17, 14],
        'R' => [30, 17, 17, 30, 20, 18, 17],
        'S' => [15, 16, 14, 1, 1, 17, 14],
        'T' => [31, 4, 4, 4, 4, 4, 4],
        'U' => [17, 17, 17, 17, 17, 17, 14],
        'X' => [17, 10, 4, 4, 4, 10, 17],
        '1' => [4, 12, 4, 4, 4, 4, 14],
        '6' => [14, 16, 30, 17, 17, 17, 14],
        _ => [0; 7],
    }
}

struct Canvas {
    width: usize,
    rgb: Vec<u8>,
}

impl Canvas {
    fn put(&mut self, x: usize, y: usize, color: [u8; 3]) {
        let at = (y * self.width + x) * 3;
        self.rgb[at..at + 3].copy_from_slice(&color);
    }

    fn text(&mut self, x: usize, y: usize, text: &str) {
        for (n, c) in text.chars().enumerate() {
            for (row, bits) in glyph(c).iter().enumerate() {
                for col in 0..5 {
                    if bits >> (4 - col) & 1 == 1 {
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 2)] {
                            self.put(x + n * 18 + col * 3 + dx, y + row * 3 + dy, [255; 3]);
                        }
                    }
                }
            }
        }
    }
}

/// Black, red, yellow, white over `0..=1`.
fn heat(v: f32) -> [u8; 3] {
    let v = v.clamp(0.0, 1.0) * 3.0;
    let step = |at: f32| ((v - at).clamp(0.0, 1.0) * 255.0) as u8;
    [step(0.0), step(1.0), step(2.0)]
}

/// One material view: the textures that make its R, G and B, with their decode
/// of the lossless file and their mip 0 index bits per block.
pub struct View<'a> {
    pub label: &'static str,
    pub planes: Vec<(&'a Texture, &'a Level, &'a [f32])>,
}

fn rgb_of(planes: &[Vec<u8>], at: usize) -> [u8; 3] {
    match planes {
        [one] => [one[at * 4], one[at * 4 + 1], one[at * 4 + 2]],
        _ => std::array::from_fn(|c| planes[c][at * 4]),
    }
}

/// Writes the sheet and returns the largest texel difference inside the crops.
pub fn write(path: &Path, views: &[View]) -> Result<u8> {
    let width = 4 * CELL + 5 * GAP;
    let height = views.len() * CROPS.len() * (CELL + LABEL + GAP) + GAP;
    let mut canvas = Canvas {
        width,
        rgb: vec![32; width * height * 3],
    };
    let mut worst = 0u8;
    let mut row = 0;
    for view in views {
        let grey = view.planes.len() == 1 && view.label == "ROUGH";
        let decode = |reference: bool| -> Result<Vec<Vec<u8>>> {
            view.planes
                .iter()
                .map(|(t, ours, _)| {
                    let level = if reference { &t.chain[0] } else { *ours };
                    let mut rgba = texels(t.format, level)?;
                    if grey {
                        for px in rgba.as_chunks_mut::<4>().0 {
                            px[1] = px[0];
                            px[2] = px[0];
                        }
                    }
                    Ok(rgba)
                })
                .collect()
        };
        let (reference, ours) = (decode(true)?, decode(false)?);
        let level = &view.planes[0].0.chain[0];
        let (tw, blocks) = (level.width as usize, level.blocks_wide());
        let top = if view.planes[0].0.format.index_bits() == 2 {
            2.0
        } else {
            3.0
        };
        for (name, cx, cy) in CROPS {
            let y0 = GAP + row * (CELL + LABEL + GAP);
            let column = |c: usize| GAP + c * (CELL + GAP);
            for (c, title) in ["REF", "OURS", "DIFF X16", "INDEX BITS"].iter().enumerate() {
                let label = format!("{} {name} {title}", view.label);
                canvas.text(column(c), y0 + 6, &label);
            }
            for y in 0..CELL {
                for x in 0..CELL {
                    let (sx, sy) = (cx + x / 2, cy + y / 2);
                    let at = sy * tw + sx;
                    let (a, b) = (rgb_of(&reference, at), rgb_of(&ours, at));
                    let diff: [u8; 3] = std::array::from_fn(|i| a[i].abs_diff(b[i]));
                    worst = worst.max(diff.into_iter().max().unwrap_or(0));
                    let block = (sy / 4) * blocks + sx / 4;
                    let bits: f32 = view.planes.iter().map(|p| p.2[block]).sum::<f32>()
                        / (16.0 * view.planes.len() as f32);
                    let py = y0 + LABEL + y;
                    canvas.put(column(0) + x, py, a);
                    canvas.put(column(1) + x, py, b);
                    canvas.put(column(2) + x, py, diff.map(|d| d.saturating_mul(16)));
                    canvas.put(column(3) + x, py, heat(bits / top));
                }
            }
            row += 1;
        }
    }
    let file = std::fs::File::create(path).with_context(|| path.display().to_string())?;
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(file), width as u32, height as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.write_header()?.write_image_data(&canvas.rgb)?;
    Ok(worst)
}
