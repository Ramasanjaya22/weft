//! Intel's `backward` kernel: one L1-loss training sample per thread, gradients accumulated with
//! atomics into every parameter it touched. Checked against a finite-difference oracle and
//! priced across three ways to store a gradient.
//!
//! The test makes every sample identical so the expected totals need no model of Intel's random
//! sampling: every texel of every latent holds the same selector and endpoints, so any sample
//! position decodes to the same 12 inputs, and both targets are 1x1 constant textures. Each of
//! the N threads then adds the same per-sample gradient, so
//!   weight gradient total   = N * dL/dw
//!   sum of endpoint-0 grads = N * dL/dx_c * (1 - s),   endpoint-1 = N * dL/dx_c * s
//!   sum of selector grads   = N * sum_c dL/dx_c * (e1_c - e0_c)
//! where s, e0, e1 are the sigmoids of the raw values (Intel's straight-through rule, read from
//! `tsncLatentPixelBackward`), and dL/dw, dL/dx come from central differences of an f64 forward
//! pass written here. Finite differences cannot pass through the quantizer, which is exactly why
//! the latent check is a conservation law and the MLP check is a derivative.

use ash::vk;

use crate::gpu::{fnv, member_offsets, Bind, Buffer, Gpu};
use crate::{gradient_at, le_words, set_gradient, Rng, GRADIENT_STRIDE};

const IN: usize = 12;
const H0: usize = 16;
const H1: usize = 16;
const OUT: usize = 6;
const LAYER: [(usize, usize); 3] = [(IN, H0), (H0, H1), (H1, OUT)];
const LOSS_SCALES: [f32; OUT] = [1.0, 0.5, 2.0, 1.5, 0.75, 1.25];
const BITS: [u32; 3] = [5, 6, 5];

/// `ConstantBackward`: Intel asserts sizeof 128, `latent` at 16, `lossScales` at 80.
/// Members: dispatchDimensions, maximumMipLevel, backwardPadding, latentTextureConstants[4],
/// lossScales[3].
const BACKWARD_OFFSETS: [u32; 5] = [0, 8, 12, 16, 80];

/// Tolerance, fixed before the first run. N equal-sign f32 adds have a relative error of at most
/// (N-1) * 2^-24; at N = 4096 that is 2.4e-4. The per-sample f32 forward/backward adds ~1e-6.
const BAR_REL: f64 = 3.0e-4;

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Distance, in quantization steps, from `v * 2^bits` to the nearest step boundary. The GPU
/// evaluates the sigmoid in f32 with its own exp, so a value sitting on a boundary could
/// quantize differently there; the setup rejects anything closer than 0.05 steps.
fn margin(v: f64, bits: u32) -> f64 {
    let x = v * (1u32 << bits) as f64;
    (x - x.floor()).min(x.ceil() - x)
}

/// Intel's BC1 emulation in the forward pass (`tsncGetLatentValue`), from sigmoid values.
fn latent_value(s: f64, e0: f64, e1: f64, bits: u32) -> f64 {
    let q = |v: f64, b: u32| ((v * (1u32 << b) as f64).floor() as u32).min((1 << b) - 1);
    let qs = q(s, 2);
    let endpoint = |v: f64| {
        let e = q(v, bits) << (8 - bits);
        e + (e >> bits)
    };
    (((endpoint(e0) * (3 - qs) + endpoint(e1) * qs) / 3) & 0xff) as f64 / 255.0
}

struct Model {
    layers: [Vec<f64>; 3],
}

impl Model {
    /// Weights at `input * out + output`, biases after them at `in * out + output`, the layout
    /// `tsncModelLayer*Forward` indexes.
    fn forward(&self, x: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
        let mut act = x.to_vec();
        let mut pre_all = Vec::new();
        for (l, (n_in, n_out)) in LAYER.iter().enumerate() {
            let w = &self.layers[l];
            let pre: Vec<f64> = (0..*n_out)
                .map(|o| {
                    w[n_in * n_out + o] + (0..*n_in).map(|i| w[i * n_out + o] * act[i]).sum::<f64>()
                })
                .collect();
            pre_all.push(pre.clone());
            act = if l < 2 {
                pre.iter().map(|v| v.max(0.0)).collect()
            } else {
                pre
            };
        }
        (act, pre_all)
    }

    fn loss(&self, x: &[f64], t: &[f64]) -> f64 {
        let (y, _) = self.forward(x);
        (0..OUT)
            .map(|k| LOSS_SCALES[k] as f64 * (y[k] - t[k]).abs())
            .sum()
    }
}

pub struct Variant {
    pub name: &'static str,
    pub code: Vec<u32>,
}

struct Setup {
    model: Model,
    s_raw: f32,
    e_raw: [[[f32; 3]; 2]; 4],
    x: Vec<f64>,
    t: Vec<f64>,
}

/// Draw weights and latent raw values until every ReLU pre-activation is at least 1e-3 from
/// its kink and every quantized value is at least 0.05 steps from a boundary, so the f64 oracle
/// and the f32 GPU agree on which side of every discontinuity each sample sits.
fn setup(seed: u64) -> Setup {
    let mut rng = Rng(seed);
    for _ in 0..1000 {
        let mut uniform = |a: f32| (rng.next() * 2.0 - 1.0) * a;
        let layers = LAYER.map(|(i, o)| {
            (0..i * o + o)
                .map(|_| uniform(0.6) as f64)
                .collect::<Vec<_>>()
        });
        let s_raw = uniform(2.0);
        let e_raw = [0; 4].map(|_| [0; 2].map(|_| [0; 3].map(|_| uniform(2.5))));
        let s = sigmoid(s_raw as f64);
        let mut ok = margin(s, 2) > 0.05;
        let mut x = Vec::with_capacity(IN);
        for l in 0..4 {
            for c in 0..3 {
                let e0 = sigmoid(e_raw[l][0][c] as f64);
                let e1 = sigmoid(e_raw[l][1][c] as f64);
                ok &= margin(e0, BITS[c]) > 0.05 && margin(e1, BITS[c]) > 0.05;
                x.push(latent_value(s, e0, e1, BITS[c]));
            }
        }
        // Round the weights to f32 now: the GPU only ever sees f32 weights.
        let model = Model {
            layers: layers.map(|w| w.iter().map(|v| *v as f32 as f64).collect()),
        };
        let (y, pre) = model.forward(&x);
        ok &= pre[..2].iter().flatten().all(|p| p.abs() > 1e-3);
        if ok {
            // Targets a quarter away from the output, alternating sides: the L1 sign is fixed.
            let t = (0..OUT)
                .map(|k| y[k] + if k % 2 == 0 { 0.25 } else { -0.25 })
                .collect();
            return Setup {
                model,
                s_raw,
                e_raw,
                x,
                t,
            };
        }
    }
    panic!("no setup with safe margins in 1000 draws");
}

struct Oracle {
    dw: [Vec<f64>; 3],
    dx: Vec<f64>,
}

/// Central differences of the f64 loss. The loss is piecewise linear in every parameter and the
/// setup keeps each kink far away, so h = 1e-6 gives the derivative to ~1e-10.
fn oracle(s: &Setup) -> Oracle {
    const H: f64 = 1e-6;
    let mut m = Model {
        layers: s.model.layers.clone(),
    };
    let mut dw = [vec![], vec![], vec![]];
    for l in 0..3 {
        for i in 0..m.layers[l].len() {
            let keep = m.layers[l][i];
            m.layers[l][i] = keep + H;
            let up = m.loss(&s.x, &s.t);
            m.layers[l][i] = keep - H;
            let down = m.loss(&s.x, &s.t);
            m.layers[l][i] = keep;
            dw[l].push((up - down) / (2.0 * H));
        }
    }
    let dx = (0..IN)
        .map(|c| {
            let mut a = s.x.clone();
            let mut b = s.x.clone();
            a[c] += H;
            b[c] -= H;
            (s.model.loss(&a, &s.t) - s.model.loss(&b, &s.t)) / (2.0 * H)
        })
        .collect();
    Oracle { dw, dx }
}

struct Buffers {
    ubo: Buffer,
    random: Buffer,
    latents: Vec<Buffer>,
    dims: Vec<Buffer>,
    offsets: Vec<Buffer>,
    layers: Vec<Buffer>,
}

unsafe fn make_buffers(gpu: &Gpu, s: &Setup, dim: u32, latent: u32) -> anyhow::Result<Buffers> {
    let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let mut ubo = gpu.buffer(128, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    let mut cb = le_words(&[dim, dim]);
    cb.extend_from_slice(&0.0f32.to_le_bytes()); // maximumMipLevel: mip 0 only
    cb.extend_from_slice(&0u32.to_le_bytes());
    for _ in 0..4 {
        cb.extend_from_slice(&le_words(&[1, 0, 0, 0])); // one mip, no coordinate shift
    }
    let mut scales = [0.0f32; 12];
    scales[..OUT].copy_from_slice(&LOSS_SCALES);
    // Mutation test: SPV_MUTATE=1 hands the GPU a loss scale 1% off from the oracle's, which the
    // checks must catch. Proves the oracle can fail, not just pass.
    if std::env::var("SPV_MUTATE").is_ok_and(|v| v == "1") {
        scales[0] *= 1.01;
    }
    for v in scales {
        cb.extend_from_slice(&v.to_le_bytes());
    }
    ubo.bytes_mut().copy_from_slice(&cb);

    let mut random = gpu.buffer((dim * dim) as usize * 4, storage)?;
    let seeds: Vec<u32> = (0..dim * dim)
        .map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(1))
        .collect();
    random.bytes_mut().copy_from_slice(&le_words(&seeds));

    let texels = (latent * latent) as usize;
    let blocks = texels / 16;
    let (mut latents, mut dims, mut offsets) = (vec![], vec![], vec![]);
    for l in 0..4 {
        let mut b = gpu.buffer((texels + blocks * 6) * GRADIENT_STRIDE, storage)?;
        for i in 0..texels {
            set_gradient(&mut b, i, [s.s_raw.to_bits(), 0, 0, 0]);
        }
        for blk in 0..blocks {
            for e in 0..2 {
                for c in 0..3 {
                    set_gradient(
                        &mut b,
                        texels + blk * 6 + e * 3 + c,
                        [s.e_raw[l][e][c].to_bits(), 0, 0, 0],
                    );
                }
            }
        }
        latents.push(b);
        let mut d = gpu.buffer(8, storage)?;
        d.bytes_mut().copy_from_slice(&le_words(&[latent, latent]));
        dims.push(d);
        offsets.push(gpu.buffer(4, storage)?);
    }
    let mut layers = vec![];
    for w in &s.model.layers {
        let mut b = gpu.buffer(w.len() * GRADIENT_STRIDE, storage)?;
        for (i, v) in w.iter().enumerate() {
            set_gradient(&mut b, i, [(*v as f32).to_bits(), 0, 0, 0]);
        }
        layers.push(b);
    }
    Ok(Buffers {
        ubo,
        random,
        latents,
        dims,
        offsets,
        layers,
    })
}

unsafe fn pipeline(
    gpu: &Gpu,
    code: &[u32],
    b: &Buffers,
    targets: [vk::ImageView; 2],
    sampler: vk::Sampler,
) -> anyhow::Result<crate::gpu::Pipe> {
    let mut binds = vec![(0, Bind::Uniform(&b.ubo)), (20, Bind::Storage(&b.random))];
    for l in 0..4 {
        binds.push((10 + 2 * l as u32, Bind::Storage(&b.dims[l])));
        binds.push((11 + 2 * l as u32, Bind::Storage(&b.offsets[l])));
        binds.push((21 + l as u32, Bind::Storage(&b.latents[l])));
    }
    for l in 0..3 {
        binds.push((25 + l as u32, Bind::Storage(&b.layers[l])));
    }
    binds.push((18, Bind::SampledImage(targets[0])));
    binds.push((19, Bind::SampledImage(targets[1])));
    binds.push((30, Bind::Sampler(sampler)));
    // SPV_WAVE=32|64 forces the subgroup size, so the oracle covers both.
    let wave = std::env::var("SPV_WAVE").ok().and_then(|v| v.parse().ok());
    let kinds: Vec<_> = binds.iter().map(|(b, r)| (*b, r.kind())).collect();
    let kernel = gpu.kernel_with(code, "backward", &kinds, 1, wave)?;
    let set = gpu.set(&kernel, &binds)?;
    Ok(kernel.pipe(set))
}

fn grad(b: &Buffer, i: usize) -> f64 {
    f32::from_bits(gradient_at(b, i)[1]) as f64
}

pub unsafe fn run(variants: &[Variant]) -> anyhow::Result<()> {
    const DIM: u32 = 64; // N = 4096 samples
    const LATENT: u32 = 16;
    let n = (DIM * DIM) as f64;
    let s = setup(0x5eed);
    let o = oracle(&s);

    let gpu = Gpu::new()?;
    println!("device      : {}", gpu.name);
    let offsets = member_offsets(&variants[0].code, "type.BackwardConstants");
    let layout_ok = offsets.as_deref() == Some(&BACKWARD_OFFSETS[..]);
    println!(
        "cbuffer     : {:?}, expected {BACKWARD_OFFSETS:?} (Intel: sizeof 128, latent @16, lossScales @80) -> {}",
        offsets.unwrap_or_default(),
        if layout_ok { "PASS" } else { "FAIL" }
    );
    let targets = [
        gpu.constant_image([s.t[0] as f32, s.t[1] as f32, s.t[2] as f32, 1.0])?,
        gpu.constant_image([s.t[3] as f32, s.t[4] as f32, s.t[5] as f32, 1.0])?,
    ];
    let sampler = gpu.linear_sampler()?;
    println!(
        "samples     : {} ({DIM}x{DIM}), latents {LATENT}x{LATENT}, model 12-16-16-6 ReLU, L1 loss",
        n
    );
    println!();

    let mut all = layout_ok;
    for v in variants {
        let b = make_buffers(&gpu, &s, DIM, LATENT)?;
        let before: Vec<u64> = b
            .latents
            .iter()
            .chain(&b.layers)
            .map(|x| values_hash(x))
            .collect();
        let pipe = pipeline(&gpu, &v.code, &b, targets, sampler)?;
        gpu.dispatch(&pipe, (DIM / 16, DIM / 16, 1))?;

        let mut rows: Vec<(String, bool, String)> = Vec::new();
        // MLP weights and biases: every element against N * dL/dw.
        for l in 0..3 {
            let scale = o.dw[l].iter().fold(0f64, |a, g| a.max(g.abs())) * n;
            let worst = (0..o.dw[l].len())
                .map(|i| (grad(&b.layers[l], i) - n * o.dw[l][i]).abs() / scale)
                .fold(0f64, f64::max);
            rows.push((
                format!("layer {l} weights+biases ({})", o.dw[l].len()),
                worst <= BAR_REL,
                format!("max err {worst:.2e} of scale"),
            ));
        }
        // Latents: conservation of each endpoint channel and the selector.
        let sig = |x: f32| sigmoid(x as f64);
        let texels = (LATENT * LATENT) as usize;
        let blocks = texels / 16;
        let mut worst = 0f64;
        for l in 0..4 {
            let scale = n * o.dx[3 * l..3 * l + 3]
                .iter()
                .fold(0f64, |a, g| a.max(g.abs()));
            let sel: f64 = (0..texels).map(|i| grad(&b.latents[l], i)).sum();
            let mut sel_expect = 0.0;
            for c in 0..3 {
                let dx = o.dx[3 * l + c];
                let e0: f64 = (0..blocks)
                    .map(|k| grad(&b.latents[l], texels + k * 6 + c))
                    .sum();
                let e1: f64 = (0..blocks)
                    .map(|k| grad(&b.latents[l], texels + k * 6 + 3 + c))
                    .sum();
                let sv = sig(s.s_raw);
                worst = worst.max((e0 - n * dx * (1.0 - sv)).abs() / scale);
                worst = worst.max((e1 - n * dx * sv).abs() / scale);
                sel_expect += n * dx * (sig(s.e_raw[l][1][c]) - sig(s.e_raw[l][0][c]));
            }
            worst = worst.max((sel - sel_expect).abs() / scale);
        }
        rows.push((
            "latent endpoint + selector conservation".into(),
            worst <= BAR_REL,
            format!("max err {worst:.2e} of scale"),
        ));
        // Parameters, moments and the random state.
        let after: Vec<u64> = b
            .latents
            .iter()
            .chain(&b.layers)
            .map(|x| values_hash(x))
            .collect();
        rows.push((
            "parameters and moments untouched".into(),
            before == after,
            String::new(),
        ));
        let rng_ok = (0..DIM * DIM).all(|i| {
            let seed = i.wrapping_mul(2_654_435_761).wrapping_add(1);
            let w = &b.random.bytes()[4 * i as usize..4 * i as usize + 4];
            u32::from_le_bytes([w[0], w[1], w[2], w[3]])
                == seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
        });
        rows.push((
            "random state advanced by one LCG step".into(),
            rng_ok,
            String::new(),
        ));
        let finite = b
            .latents
            .iter()
            .chain(&b.layers)
            .all(|x| (0..x.len / GRADIENT_STRIDE).all(|i| grad(x, i).is_finite()));
        rows.push(("no NaN or Inf".into(), finite, String::new()));

        println!("[{}]", v.name);
        for (name, ok, detail) in &rows {
            all &= ok;
            println!("  {:<5} {name} {detail}", if *ok { "PASS" } else { "FAIL" });
        }
    }
    println!(
        "\n{}",
        if all {
            "backward: OK"
        } else {
            "backward: MISMATCH"
        }
    );
    if !all {
        anyhow::bail!("backward did not match the oracle");
    }
    Ok(())
}

/// Hash of everything except the gradient word: value and both moments.
fn values_hash(b: &Buffer) -> u64 {
    let mut bytes = Vec::with_capacity(b.len);
    for i in 0..b.len / GRADIENT_STRIDE {
        let [v, _, m1, m2] = gradient_at(b, i);
        bytes.extend_from_slice(&le_words(&[v, m1, m2]));
    }
    fnv(&bytes)
}

/// Wall clock per dispatch, median of 7, at a size where the GPU work dominates the submit.
pub unsafe fn time(variants: &[Variant]) -> anyhow::Result<()> {
    const DIM: u32 = 512; // 262,144 samples
    const LATENT: u32 = 256;
    let s = setup(0x5eed);
    let gpu = Gpu::new()?;
    let targets = [
        gpu.constant_image([0.5, 0.5, 0.5, 1.0])?,
        gpu.constant_image([0.5, 0.5, 0.5, 1.0])?,
    ];
    let sampler = gpu.linear_sampler()?;
    println!(
        "timing      : {DIM}x{DIM} samples, latents {LATENT}x{LATENT}, median of 7, wall clock"
    );
    for v in variants {
        let b = make_buffers(&gpu, &s, DIM, LATENT)?;
        let pipe = pipeline(&gpu, &v.code, &b, targets, sampler)?;
        gpu.dispatch(&pipe, (DIM / 16, DIM / 16, 1))?; // warm-up, also compiles
        let mut t: Vec<f64> = (0..7)
            .map(|_| {
                let start = std::time::Instant::now();
                gpu.dispatch(&pipe, (DIM / 16, DIM / 16, 1))
                    .map(|_| start.elapsed().as_secs_f64() * 1e3)
            })
            .collect::<Result<_, _>>()?;
        t.sort_by(f64::total_cmp);
        println!(
            "  {:<10} {:>9.2} ms   ({:.2}..{:.2})",
            v.name, t[3], t[0], t[6]
        );
    }
    Ok(())
}
