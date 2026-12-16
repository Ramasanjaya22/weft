//! GPU cross-checks: GPU scalar, GPU cooperative matrix and the CPU reference
//! must agree on the same real tile. Skips cleanly on a machine without the
//! reference data or a Vulkan device.

use latent_texture::data::{michel_available, michel_dir};
use latent_texture::latent::{decode_tile_cpu, CpuMode, LatentSet};
use latent_texture::mlp::Mlp;
use latent_texture_vk::{Backend, DecodePath, GpuDecoder, OutputDtype, PackFormat};

const TILE: u32 = 64;

fn max_abs(a: &[f32], b: &[f32], stride: usize) -> f32 {
    let mut worst = 0.0f32;
    for i in 0..a.len() / stride {
        for c in 0..13 {
            worst = worst.max((a[i * stride + c] - b[i * stride + c]).abs());
        }
    }
    worst
}

fn gpu13(out: &[f32], pixels: usize) -> Vec<f32> {
    let mut result = vec![0.0f32; pixels * 13];
    for i in 0..pixels {
        result[i * 13..(i + 1) * 13].copy_from_slice(&out[i * 16..i * 16 + 13]);
    }
    result
}

#[test]
fn gpu_paths_match_cpu_on_real_tile() {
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
    let (full_w, full_h) = (4096, 4096);
    let (x0, y0) = (2048, 2048);
    let mips = latents.load_mips(0).unwrap();
    let cpu_f32 = decode_tile_cpu(
        &mips,
        &mlp,
        &f16_mlp,
        full_w,
        full_h,
        x0,
        y0,
        TILE,
        TILE,
        CpuMode::F32,
    );
    let cpu_wire = decode_tile_cpu(
        &mips,
        &mlp,
        &f16_mlp,
        full_w,
        full_h,
        x0,
        y0,
        TILE,
        TILE,
        CpuMode::F16WeightsF32Accum,
    );
    let pixels = (TILE * TILE) as usize;

    let mut gpu_scalar = None;
    let mut gpu_coop = None;
    for backend in [Backend::Scalar, Backend::CoopMat] {
        let job = match gpu.prepare(
            &latents, &mlp, 0, TILE, TILE, x0, y0, full_w, full_h, backend,
        ) {
            Ok(j) => j,
            Err(e) => {
                println!("{backend:?} unavailable: {e}");
                continue;
            }
        };
        let out = job.run().unwrap();
        let out13 = gpu13(&out, pixels);
        match job.path {
            DecodePath::Scalar => gpu_scalar = Some(out13),
            DecodePath::CoopMat => gpu_coop = Some(out13),
            DecodePath::CoopMatLegacy | DecodePath::CoopMatWide => {}
        }
    }

    let scalar = gpu_scalar.expect("scalar must be available on a Vulkan device");
    let e_scalar_f32 = max_abs(&cpu_f32, &scalar, 13);
    let e_scalar_wire = max_abs(&cpu_wire, &scalar, 13);
    println!("GPU scalar vs CPU f32  : {e_scalar_f32:.6}");
    println!("GPU scalar vs CPU wire : {e_scalar_wire:.6}");
    assert!(e_scalar_f32 < 1.0e-3, "scalar vs CPU f32 {e_scalar_f32}");
    assert!(e_scalar_wire < 1.0e-3, "scalar vs CPU wire {e_scalar_wire}");

    if let Some(coop) = gpu_coop {
        let e_coop_f32 = max_abs(&cpu_f32, &coop, 13);
        let e_coop_scalar = max_abs(&scalar, &coop, 13);
        println!("GPU coopmat vs CPU f32 : {e_coop_f32:.6}");
        println!("GPU coopmat vs scalar  : {e_coop_scalar:.6}");
        assert!(e_coop_f32 < 1.0e-3, "coop vs CPU f32 {e_coop_f32}");
        assert!(e_coop_scalar < 1.0e-3, "coop vs scalar {e_coop_scalar}");
    } else {
        println!("coopmat unavailable: {}", gpu.info.selected_reason());
    }
}

/// The pack pass must produce the bytes the CPU would from a full readback.
#[test]
fn packed_matches_full_readback() {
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
    let channels = [12u32, 1, 6];
    let pixels = (TILE * TILE) as usize;

    for dtype in [OutputDtype::F32, OutputDtype::F16, OutputDtype::Unorm8] {
        let prepare = || {
            gpu.prepare_with_output(
                &latents,
                &mlp,
                0,
                TILE,
                TILE,
                2048,
                2048,
                4096,
                4096,
                Backend::Auto,
                dtype,
            )
        };
        let job = match prepare() {
            Ok(job) => job,
            Err(e) => {
                println!("{dtype:?} unavailable: {e}");
                continue;
            }
        };
        // `run` is f32 only; unorm8 is checked against the f16-weight path's
        // own bytes below.
        let full = match dtype {
            OutputDtype::F32 => Some(job.run().unwrap()),
            _ => None,
        };
        let mut f32_rgb = vec![0u8; pixels * 12];
        let packed = job.packed(channels, PackFormat::F32, false).unwrap();
        let times = packed.run(&mut f32_rgb).unwrap();
        let values: Vec<f32> = f32_rgb
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if let Some(full) = &full {
            for (i, v) in values.iter().enumerate() {
                let want = full[i / 3 * 16 + channels[i % 3] as usize];
                assert_eq!(v.to_bits(), want.to_bits(), "{dtype:?} element {i}");
            }
        }

        let row = TILE as usize * 3;
        for flip in [false, true] {
            let mut bytes = vec![0u8; pixels * 3];
            let packed = prepare()
                .unwrap()
                .packed(channels, PackFormat::Unorm8, flip)
                .unwrap();
            packed.run(&mut bytes).unwrap();
            for (i, b) in bytes.iter().enumerate() {
                let line = i / row;
                let line = if flip { TILE as usize - 1 - line } else { line };
                let v = values[line * row + i % row];
                let want = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                assert_eq!(*b, want, "{dtype:?} flip {flip} byte {i}");
            }
        }

        if gpu.timestamp_valid_bits() > 0 && gpu.info.timestamp_period > 0.0 {
            assert!(times.gpu_dispatch_ns.is_some_and(|n| n > 0));
            assert!(times.gpu_pack_ns.is_some_and(|n| n > 0));
        } else {
            assert_eq!((times.gpu_dispatch_ns, times.gpu_pack_ns), (None, None));
        }
    }
}
