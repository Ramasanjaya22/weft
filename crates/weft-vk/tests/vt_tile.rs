//! Virtual Texture tile decode: signed edge origins, border padding, and
//! reusable zero-reupload dispatch. Skips on a machine without the reference
//! data or a Vulkan device, like the other GPU tests.

use weft::data::{michel_available, michel_dir};
use weft::latent::{decode_tile_cpu, CpuMode, LatentSet};
use weft::mlp::Mlp;
use weft_vk::{Backend, GpuDecoder, OutputDtype, TileSpec};

fn quant(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}

#[test]
fn vt_tile_edge_border_replicates_edge_pixels() {
    if !michel_available() {
        weft::data::skip_test("reference data missing (run tools/fetch-data.sh)");
        return;
    }
    let gpu = match GpuDecoder::new() {
        Ok(g) => g,
        Err(e) => {
            weft::data::skip_test(&format!("no usable Vulkan device: {e}"));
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
    assert!(
        worst <= 1,
        "edge border differs from CPU edge pixels: {worst}/255"
    );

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
    assert!(
        worst_i <= 1,
        "interior tile differs from CPU: {worst_i}/255"
    );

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
        weft::data::skip_test("reference data missing (run tools/fetch-data.sh)");
        return;
    }
    let gpu = match GpuDecoder::new() {
        Ok(g) => g,
        Err(e) => {
            weft::data::skip_test(&format!("no usable Vulkan device: {e}"));
            return;
        }
    };
    let dir = michel_dir().join("bc1_mip");
    let latents = LatentSet::open(&dir, 0).unwrap();
    let mlp = Mlp::open(dir.join("mlp_0.bin")).unwrap();
    let spec = TileSpec::VT_128_B4;
    let phys = spec.physical_size() as usize;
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
    assert!(
        worst <= 1,
        "adjacent pages disagree on shared pixels: {worst}/255"
    );
}

/// The 16-hidden network (`slice/material.weft`, 12->16->16->12) has its own
/// cooperative-matrix kernel: one 16x16 weight tile per layer instead of the
/// reference network's four. Same quality bar as the 64-hidden tests above:
/// border and interior tiles must agree with the CPU decoder within one LSB,
/// and neighbouring pages must agree on the pixels they share.
///
/// The bundle is not committed to the repo. Point `WEFT_SLICE_BUNDLE` at it, or
/// leave `slice/material.weft` in the source tree; otherwise the test skips.
#[test]
fn vt_tile_16_hidden_bundle_border_and_seam() {
    let Some(bundle) = slice_bundle_path() else {
        weft::data::skip_test(
            "no slice bundle (set WEFT_SLICE_BUNDLE or place slice/material.weft)",
        );
        return;
    };
    let gpu = match GpuDecoder::new() {
        Ok(g) => g,
        Err(e) => {
            weft::data::skip_test(&format!("no usable Vulkan device: {e}"));
            return;
        }
    };
    let bytes = std::fs::read(&bundle).unwrap();
    let tsnc = if weft::tsnx::Weft::is_weft(&bytes) {
        weft::tsnc::Tsnc::parse(&weft::tsnx::Weft::parse(&bytes).unwrap().tsnc).unwrap()
    } else {
        weft::tsnc::Tsnc::parse(&bytes).unwrap()
    };
    // The kernel choice is by layer shape; assert this bundle really is the
    // narrow one so the test cannot silently cover the 64-hidden path.
    let shape: Vec<(u32, u32)> = tsnc.layers.iter().map(|l| (l.height, l.width)).collect();
    assert_eq!(
        shape,
        vec![(12, 16), (16, 16), (16, 12)],
        "expected the 12->16->16->12 LOW network in {}",
        bundle.display()
    );

    let dir = TempDir::new();
    weft::latent::export_latent_set(&tsnc, dir.path()).unwrap();
    let (latents, mlp) = LatentSet::open_with_mlp(dir.path(), 0).unwrap();
    let f16_mlp = mlp.to_f16();
    let (full_w, full_h) = (latents.base_width, latents.base_height);
    let spec = TileSpec::VT_128_B4;
    let phys = spec.physical_size() as usize;
    let mut job = gpu
        .prepare_vt_tile(
            &latents,
            &mlp,
            0,
            full_w,
            full_h,
            spec,
            Backend::Auto,
            OutputDtype::Unorm8,
        )
        .unwrap();
    assert!(
        matches!(job.path, weft_vk::DecodePath::CoopMat),
        "16-hidden network did not take the cooperative-matrix kernel: {:?} ({})",
        job.path,
        job.reason
    );
    let channels = mlp.real_channel_count();

    // Edge tile (0,0): origin (-4,-4). Border pixels clamp to the image edge,
    // so compare against the CPU decode of the 132x132 corner.
    let out_edge = job.decode_tile(0, 0, spec).unwrap();
    let cpu_edge = decode_tile_cpu(
        &mips_of(&latents),
        &mlp,
        &f16_mlp,
        full_w,
        full_h,
        0,
        0,
        132,
        132,
        CpuMode::F16WeightsF32Accum,
    );
    let mut worst = 0i32;
    let mut sum = 0u64;
    let mut count = 0u64;
    for ly in 0..phys {
        for lx in 0..phys {
            let rx = (lx as i32 - 4).clamp(0, 131) as usize;
            let ry = (ly as i32 - 4).clamp(0, 131) as usize;
            for c in 0..channels {
                let gpu = out_edge[(ly * phys + lx) * 16 + c] as i32;
                let cpu = quant(cpu_edge[(ry * 132 + rx) * 13 + c]) as i32;
                worst = worst.max((gpu - cpu).abs());
                sum += (gpu - cpu).unsigned_abs() as u64;
                count += 1;
            }
        }
    }
    eprintln!(
        "16-hidden edge tile vs CPU: max {worst}/255, mean {:.4}/255 over {count} samples",
        sum as f64 / count as f64
    );
    assert!(
        worst <= 1,
        "16-hidden edge border differs from CPU: {worst}/255"
    );

    // Interior tile (1,1) at origin (124,124).
    let out_int = job.decode_tile(1, 1, spec).unwrap();
    let cpu_int = decode_tile_cpu(
        &mips_of(&latents),
        &mlp,
        &f16_mlp,
        full_w,
        full_h,
        124,
        124,
        136,
        136,
        CpuMode::F16WeightsF32Accum,
    );
    let mut worst_i = 0i32;
    for p in 0..(phys * phys) {
        for c in 0..channels {
            let gpu = out_int[p * 16 + c] as i32;
            let cpu = quant(cpu_int[p * 13 + c]) as i32;
            worst_i = worst_i.max((gpu - cpu).abs());
        }
    }
    assert!(
        worst_i <= 1,
        "16-hidden interior tile differs from CPU: {worst_i}/255"
    );

    // Neighbour seam: tile (1,1)'s right border columns (lx 132..135) are tile
    // (2,1)'s lx 4..7 pixels.
    let a = out_int;
    let b = job.decode_tile(2, 1, spec).unwrap();
    let mut worst_s = 0i32;
    for ly in 0..phys {
        for k in 0..4 {
            for c in 0..channels {
                let va = a[(ly * phys + 132 + k) * 16 + c] as i32;
                let vb = b[(ly * phys + 4 + k) * 16 + c] as i32;
                worst_s = worst_s.max((va - vb).abs());
            }
        }
    }
    eprintln!("16-hidden neighbour seam worst diff: {worst_s}/255");
    assert!(
        worst_s <= 1,
        "16-hidden adjacent pages disagree: {worst_s}/255"
    );
}

/// Scratch latent directory, removed on every exit path including a failed
/// assertion (the export is ~20 MB and /tmp is a small tmpfs here).
struct TempDir(std::path::PathBuf);

impl TempDir {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("weft-vt-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        Self(dir)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn mips_of(latents: &LatentSet) -> weft::latent::LatentMips {
    latents.load_mips(0).unwrap()
}

/// `WEFT_SLICE_BUNDLE`, else `slice/material.weft` next to the workspace root.
fn slice_bundle_path() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("WEFT_SLICE_BUNDLE") {
        let p = std::path::PathBuf::from(p);
        return p.is_file().then_some(p);
    }
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../slice/material.weft");
    p.is_file().then_some(p)
}
