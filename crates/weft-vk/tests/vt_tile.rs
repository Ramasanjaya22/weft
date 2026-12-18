//! Virtual Texture tile decode: signed edge origins, border padding, and
//! reusable zero-reupload dispatch. Skips on a machine without the reference
//! data or a Vulkan device, like the other GPU tests.

use weft::data::{michel_available, michel_dir};
use weft::latent::{CpuMode, LatentSet, decode_tile_cpu};
use weft::mlp::Mlp;
use weft_vk::{Backend, GpuDecoder, OutputDtype, TileSpec};

fn quant(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[test]
fn vt_tile_edge_border_replicates_edge_pixels() {
    if !michel_available() {
        eprintln!("skipping: reference data missing (run tools/fetch-data.sh)");
        return;
    }
    let gpu = match GpuDecoder::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping: no usable Vulkan device: {e}");
            return;
        }
    };
    let dir = michel_dir().join("bc1_mip");
    let latents = LatentSet::open(&dir, 0).unwrap();
    let mlp = Mlp::open(dir.join("mlp_0.bin")).unwrap();
    let f16_mlp = mlp.to_f16();
    let mips = latents.load_mips(0).unwrap();

    let spec = TileSpec::VT_128_B4;
    let phys = spec.physical_size() as usize;
    assert_eq!(phys, 136);
    let mut job = gpu
        .prepare_vt_tile(
            &latents,
            &mlp,
            0,
            4096,
            4096,
            spec,
            Backend::Auto,
            OutputDtype::Unorm8,
        )
        .unwrap();

    // Top-left edge tile has origin (-4, -4). Its 4-px left/top border and the
    // interior 0..127 must match the CPU decode of the image's 132x132 corner,
    // with border pixels clamped to the image edge (pixel 0).
    let out_edge = job.decode_tile(0, 0, spec).unwrap();
    assert_eq!(out_edge.len(), phys * phys * 16);
    let cpu_edge = decode_tile_cpu(
        &mips,
        &mlp,
        &f16_mlp,
        4096,
        4096,
        0,
        0,
        132,
        132,
        CpuMode::F32,
    );
    let mut worst = 0i32;
    for ly in 0..phys {
        for lx in 0..phys {
            let rx = (lx as i32 - 4).clamp(0, 131) as usize;
            let ry = (ly as i32 - 4).clamp(0, 131) as usize;
            for c in 0..13 {
                let gpu = out_edge[(ly * phys + lx) * 16 + c] as i32;
                let cpu = quant(cpu_edge[(ry * 132 + rx) * 13 + c]) as i32;
                worst = worst.max((gpu - cpu).abs());
            }
        }
    }
    assert!(worst <= 1, "edge border differs from CPU edge pixels: {worst}/255");

    // Interior tile (1,1) at origin (124,124) is an ordinary 136x136 region.
    let out_int = job.decode_tile(1, 1, spec).unwrap();
    let cpu_int = decode_tile_cpu(
        &mips,
        &mlp,
        &f16_mlp,
        4096,
        4096,
        124,
        124,
        136,
        136,
        CpuMode::F32,
    );
    let mut worst_i = 0i32;
    for p in 0..(phys * phys) {
        for c in 0..13 {
            let gpu = out_int[p * 16 + c] as i32;
            let cpu = quant(cpu_int[p * 13 + c]) as i32;
            worst_i = worst_i.max((gpu - cpu).abs());
        }
    }
    assert!(worst_i <= 1, "interior tile differs from CPU: {worst_i}/255");

    // Re-dispatching the same tile must not depend on the previous tile.
    let again = job.decode_tile(0, 0, spec).unwrap();
    assert_eq!(out_edge, again, "re-dispatch changed bytes");
}

/// Neighbouring pages must agree on the pixels they share: the right border of
/// tile (1,1) and the left interior of tile (2,1) cover the same image columns,
/// so the page cache can sample across a page seam without a visible step.
#[test]
fn vt_tile_neighbor_seam_matches_within_one_lsb() {
    if !michel_available() {
        eprintln!("skipping: reference data missing (run tools/fetch-data.sh)");
        return;
    }
    let gpu = match GpuDecoder::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping: no usable Vulkan device: {e}");
            return;
        }
    };
    let dir = michel_dir().join("bc1_mip");
    let latents = LatentSet::open(&dir, 0).unwrap();
    let mlp = Mlp::open(dir.join("mlp_0.bin")).unwrap();
    let spec = TileSpec::VT_128_B4;
    let phys = spec.physical_size() as usize;
    let mut job = gpu
        .prepare_vt_tile(&latents, &mlp, 0, 4096, 4096, spec, Backend::Auto, OutputDtype::Unorm8)
        .unwrap();
    let a = job.decode_tile(1, 1, spec).unwrap();
    let b = job.decode_tile(2, 1, spec).unwrap();
    // Tile (tx,ty) origin = tx*128 - 4. Tile (1,1) right border columns are
    // lx 132..135 (image x 256..259); tile (2,1) shows the same image columns
    // at lx 4..7. Same for rows via the shared ty.
    let mut worst = 0i32;
    for ly in 0..phys {
        for k in 0..4 {
            for c in 0..13 {
                let va = a[(ly * phys + 132 + k) * 16 + c] as i32;
                let vb = b[(ly * phys + 4 + k) * 16 + c] as i32;
                worst = worst.max((va - vb).abs());
            }
        }
    }
    eprintln!("neighbour seam worst diff: {worst}/255");
    assert!(worst <= 1, "adjacent pages disagree on shared pixels: {worst}/255");
}
