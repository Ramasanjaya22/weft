//! The `.tsnc` compute kernel against the CPU reference.
//!
//! Skips without a Vulkan device. The fixture test also needs
//! `data/tsnc/test1.tsnc` (tools/fetch-tsnc.sh).

use half::f16;
use latent_texture::data::tsnc_fixture;
use latent_texture::tsnc::{Activation, Tsnc, TsncLatent, TsncLayer};
use latent_texture_vk::tsnc::{Accumulator, FrameOptions, TsncGpu};
use latent_texture_vk::GpuDecoder;

fn device() -> Option<GpuDecoder> {
    match GpuDecoder::new() {
        Ok(g) => Some(g),
        Err(e) => {
            eprintln!("skipping: no usable Vulkan device: {e}");
            None
        }
    }
}

fn max_error(gpu: &TsncGpu, tsnc: &Tsnc, level: u32, acc: Accumulator) -> f32 {
    let (_, _, cpu) = tsnc.decode_mip(level).unwrap();
    let out = gpu.decode_mip(level, acc).unwrap();
    assert_eq!(out.len(), cpu.len());
    cpu.iter()
        .zip(&out)
        .map(|(a, b)| (a - b).abs())
        .map(|d| if d.is_nan() { f32::INFINITY } else { d })
        .fold(0.0, f32::max)
}

/// Deterministic noise, so a failure reproduces.
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn weight(&mut self, scale: f32) -> f16 {
        f16::from_f32((self.next() as f32 / u32::MAX as f32 - 0.5) * scale)
    }
}

/// Random bundle: two 64x64 and two 32x32 latents with full mip chains.
fn random(depth: u32, outputs: u32, activation: Activation) -> Tsnc {
    let mut rng = Rng(0x9e37_79b9);
    let mut layer = |width: u32, height: u32| {
        let rows = width.div_ceil(4) * 4;
        let scale = 2.0 / (height as f32).sqrt();
        TsncLayer {
            width,
            height,
            weights: (0..rows * height).map(|_| rng.weight(scale)).collect(),
            bias: (0..rows).map(|_| rng.weight(0.5)).collect(),
        }
    };
    let layers = [layer(depth, 12), layer(depth, depth), layer(outputs, depth)];
    let latents = [64u32, 64, 32, 32]
        .into_iter()
        .map(|side| {
            let n_mips = side.ilog2() + 1;
            let blocks: u32 = (0..n_mips)
                .map(|m| (side >> m).max(1).div_ceil(4).pow(2))
                .sum();
            TsncLatent {
                width: side,
                height: side,
                n_mips,
                sampler: 0,
                data: (0..blocks * 2)
                    .flat_map(|_| rng.next().to_le_bytes())
                    .collect(),
            }
        })
        .collect();
    Tsnc {
        hash: 0,
        activation,
        layers,
        latents,
    }
}

#[test]
fn every_depth_output_count_and_activation_matches_the_cpu() {
    let Some(dec) = device() else { return };
    for depth in [16, 32] {
        for outputs in [6, 9, 12] {
            for activation in [Activation::Relu, Activation::Silu, Activation::Gelu] {
                let tsnc = random(depth, outputs, activation);
                let gpu = TsncGpu::new(&dec, &tsnc).unwrap();
                for level in [0, 2] {
                    let e = max_error(&gpu, &tsnc, level, Accumulator::F32);
                    assert!(
                        e < 1.0e-3,
                        "D={depth} out={outputs} {activation:?} mip {level}: {e}"
                    );
                }
            }
        }
    }
}

#[test]
fn fixture_full_mip_matches_the_cpu() {
    let Ok(tsnc) = Tsnc::open(tsnc_fixture()) else {
        eprintln!("skipping: fixture missing (run tools/fetch-tsnc.sh)");
        return;
    };
    let Some(dec) = device() else { return };
    let gpu = TsncGpu::new(&dec, &tsnc).unwrap();
    for level in [0, 3] {
        let wide = max_error(&gpu, &tsnc, level, Accumulator::F32);
        let half = max_error(&gpu, &tsnc, level, Accumulator::F16);
        println!("mip {level}: max error f32 acc {wide:.6}, f16 acc {half:.6}");
        assert!(wide < 1.0e-3, "mip {level}: {wide}");
        // fp16 accumulation is what Intel's FMA path does. Its error is a
        // property of the precision, bounded at about one 8-bit step.
        assert!(half < 1.0 / 128.0, "mip {level}: {half}");
    }
}

/// Sample-time path: arbitrary `(u, v, mip)` per pixel, one latent mip each.
#[test]
fn frame_of_samples_matches_the_cpu() {
    let Some(dec) = device() else { return };
    let tsnc = random(16, 9, Activation::Relu);
    let gpu = TsncGpu::new(&dec, &tsnc).unwrap();
    let (width, height) = (96, 40);
    let mut rng = Rng(7);
    let mut unit = |_| rng.next() as f32 / u32::MAX as f32;
    let samples: Vec<[f32; 4]> = (0..width * height)
        .map(|i| [unit(0), unit(1), (i % 7) as f32, 0.0])
        .collect();
    let options = FrameOptions {
        acc: Accumulator::F32,
        network: true,
        unorm8: false,
    };
    let run = gpu
        .run_frame(width, height, &samples, options, 1, 3)
        .unwrap();
    assert_eq!(run.gpu_ns.len(), 3);
    assert_eq!(run.output.len(), (width * height) as usize * 9);
    for (s, texel) in samples.iter().zip(run.output.chunks(9)) {
        let cpu = tsnc.decode_sample(s[0], s[1], s[2] as u32);
        for (c, word) in texel.iter().enumerate() {
            let e = (f32::from_bits(*word) - cpu[c]).abs();
            assert!(e < 1.0e-3, "sample {s:?} channel {c}: {e}");
        }
    }
}
