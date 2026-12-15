//! GPU cross-checks: GPU scalar, GPU cooperative matrix and the CPU reference
//! must agree on the same real tile. Skips cleanly on a machine without the
//! reference data or a Vulkan device.

use ntc_core::data::{michel_available, michel_dir};
use ntc_core::latent::{decode_tile_cpu, CpuMode, LatentSet};
use ntc_core::mlp::Mlp;
use ntc_vk::{Backend, DecodePath, GpuDecoder};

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

#[test]
fn run_timed_matches_run() {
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
    let job = gpu
        .prepare(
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
        )
        .unwrap();

    // Timed first: on a fresh job, a run_timed that never dispatches cannot
    // pass on output left behind by run.
    let (timed, times) = job.run_timed().unwrap();
    let plain = job.run().unwrap();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert!(
        bits(&plain) == bits(&timed),
        "run and run_timed outputs differ"
    );

    println!(
        "gpu {:?} ns, record {:?}, submit {:?}, wait {:?}, readback {:?}",
        times.gpu_dispatch_ns, times.record, times.submit, times.wait, times.readback
    );
    if gpu.timestamp_valid_bits() > 0 && gpu.info.timestamp_period > 0.0 {
        assert!(
            times.gpu_dispatch_ns.is_some_and(|n| n > 0),
            "expected a positive GPU time, got {:?}",
            times.gpu_dispatch_ns
        );
    } else {
        assert_eq!(times.gpu_dispatch_ns, None);
    }
}
