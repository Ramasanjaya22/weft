//! Host Intel's TSNC training kernels, compiled from their HLSL by dxc, on this GPU, and check
//! each one against an independent expectation.
//!
//! Route A of the encoder decision: instead of reimplementing Intel's training math, host
//! their shaders with our own Vulkan code.
//!
//!   spv-dispatch init-latent <init_latent.spv> [--width 64] [--height 64]
//!   spv-dispatch adam <adam.spv> [--steps 100] [--seed 1]
//!   spv-dispatch accumulate <cas.spv> [--adds 16777216]   (native.spv next to it)
//!   spv-dispatch backward <dir>        (backward_{shim,waterfall,perlane}.spv in <dir>)
//!   spv-dispatch backward-time <dir>

mod adam_ref;
mod backward;
// The trainer, its Vulkan host and the BC1 exporter ship in crates/weft-encode; the lab
// uses that code instead of keeping a copy.
use weft_encode::{gpu, train};

use ash::vk;

use adam_ref::{ulp, State, PAPER};
use gpu::{fnv, load_spirv, member_offsets, Bind, Buffer, Gpu};

/// `TsncGradientData` in `tsnc_training.hlsl`: value, gradient (f32 bits in a u32),
/// firstMoment, secondMoment. Intel asserts `sizeof(BufferGradient) == 16`.
const GRADIENT_STRIDE: usize = 16;

/// `spv-dispatch train <spv-dir> --preset NAME --material DIR --out FILE [--iterations N]`
fn train_main(mut args: impl Iterator<Item = String>) -> anyhow::Result<()> {
    let spv_dir = std::path::PathBuf::from(
        args.next()
            .ok_or_else(|| anyhow::anyhow!("train needs <spv-dir>"))?,
    );
    let mut flags = std::collections::HashMap::new();
    while let Some(flag) = args.next() {
        flags.insert(
            flag.clone(),
            args.next()
                .ok_or_else(|| anyhow::anyhow!("{flag} needs a value"))?,
        );
    }
    let get = |name: &str| {
        flags
            .get(name)
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("train needs {name}"))
    };
    let name = get("--preset")?;
    let preset = train::PRESETS
        .iter()
        .find(|p| p.name.eq_ignore_ascii_case(&name))
        .ok_or_else(|| anyhow::anyhow!("unknown preset {name}"))?;
    let material = std::path::PathBuf::from(get("--material")?);
    let asset = material
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or_default()
        .to_string();
    let (size, channels) = train::load(&material, &asset)?;
    let outputs = channels.len().div_ceil(3) * 3;
    let iterations = flags.get("--iterations").map(|v| v.parse()).transpose()?;
    let load = |file: String| load_spirv(spv_dir.join(file).to_str().unwrap_or_default());
    let act = if preset.activation == weft::tsnc::Activation::Silu {
        "silu"
    } else {
        "relu"
    };
    let backward = match flags.get("--backward") {
        Some(file) => load(file.clone())?,
        None => load(format!(
            "train_backward_d{}_o{outputs}_{act}.spv",
            preset.depth
        ))?,
    };
    let options = train::Options {
        // wave32 is the measured default for backward on RDNA4 (README, stage 5); --wave 64 restores
        // the driver default.
        subgroup: Some(
            flags
                .get("--wave")
                .map(|v| v.parse())
                .transpose()?
                .unwrap_or(32),
        ),
        profile: flags.get("--profile").is_some_and(|v| v == "1"),
        verbose: true,
        // --loss-scale aware keeps the standardised scale on normals (CompressOptions::prefer_normals);
        // the default is Intel's scale, kept after the held-out check in docs/bible/decisions.md.
        intel_loss_scale: match flags.get("--loss-scale").map(String::as_str) {
            None | Some("intel") => true,
            Some("aware") => false,
            Some(other) => anyhow::bail!("--loss-scale {other}: intel or aware"),
        },
        // --normal-loss l2: L2 on normal outputs, L1 (Intel) elsewhere.
        normal_boost: flags.get("--normal-boost").map(|v| v.parse()).transpose()?,
        normal_l2: match flags.get("--normal-loss").map(String::as_str) {
            None | Some("l1") => false,
            Some("l2") => true,
            Some(other) => anyhow::bail!("--normal-loss {other}: l1 or l2"),
        },
        // RDO off: the lab measures the trainer without endpoint quantization.
        rdo_drop: 0,
        rdo_round: false,
    };
    let init = load("dxc_init_latent_dispatch.spv".into())?;
    let adam = load("dxc_adam_paper_dispatch.spv".into())?;
    let out = std::path::PathBuf::from(get("--out")?);
    let trained = unsafe {
        train::train(
            preset,
            iterations,
            size,
            &channels,
            train::Shaders {
                init_latent: &init,
                adam: &adam,
                backward: &backward,
            },
            &out.display().to_string(),
            options,
        )?
    };
    if let Some(bytes) = trained.bytes {
        std::fs::write(&out, &bytes)?;
        let names: Vec<&str> = channels.iter().map(|c| c.name.as_str()).collect();
        std::fs::write(out.with_extension("channels"), names.join(","))?;
        // rd.sh greps this line.
        println!(
            "{}\t{}\t{}\t{:.1}\t{:.1}\t{}",
            preset.name,
            out.display(),
            iterations.unwrap_or(preset.iterations()),
            trained.setup_seconds,
            trained.train_seconds,
            bytes.len()
        );
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    if std::env::args().nth(1).as_deref() == Some("train") {
        args.next();
        return train_main(args);
    }
    let usage = "usage: spv-dispatch <init-latent|adam> <file.spv> [flags]";
    let mode = args.next().ok_or_else(|| anyhow::anyhow!(usage))?;
    let spv = args.next().ok_or_else(|| anyhow::anyhow!(usage))?;
    let mut flags = std::collections::HashMap::new();
    while let Some(flag) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| anyhow::anyhow!("{flag} needs a value"))?;
        flags.insert(flag, value.parse::<u64>()?);
    }
    let flag = |name: &str, default: u64| flags.get(name).copied().unwrap_or(default);
    if mode.starts_with("backward") {
        let variants = ["shim", "waterfall", "perlane"]
            .into_iter()
            .map(|name| {
                let path = std::path::Path::new(&spv).join(format!("backward_{name}.spv"));
                Ok(backward::Variant {
                    name,
                    code: load_spirv(path.to_str().unwrap_or_default())?,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        return unsafe {
            if mode == "backward-time" {
                backward::time(&variants)
            } else {
                backward::run(&variants)
            }
        };
    }
    let code = load_spirv(&spv)?;
    unsafe {
        match mode.as_str() {
            "init-latent" => init_latent(
                &code,
                flag("--width", 64) as u32,
                flag("--height", 64) as u32,
            ),
            "adam" => adam(&code, flag("--steps", 100) as u32, flag("--seed", 1)),
            "accumulate" => {
                let native = std::path::Path::new(&spv).with_file_name("native.spv");
                let native = load_spirv(native.to_str().unwrap_or_default())?;
                accumulate(&code, &native, flag("--adds", 1 << 24) as u32)
            }
            other => anyhow::bail!("unknown mode {other}; {usage}"),
        }
    }
}

fn gradient_at(buf: &Buffer, i: usize) -> [u32; 4] {
    let e = &buf.bytes()[i * GRADIENT_STRIDE..(i + 1) * GRADIENT_STRIDE];
    [0, 1, 2, 3].map(|k| u32::from_le_bytes([e[4 * k], e[4 * k + 1], e[4 * k + 2], e[4 * k + 3]]))
}

fn set_gradient(buf: &mut Buffer, i: usize, words: [u32; 4]) {
    let e = &mut buf.bytes_mut()[i * GRADIENT_STRIDE..(i + 1) * GRADIENT_STRIDE];
    for k in 0..4 {
        e[4 * k..4 * k + 4].copy_from_slice(&words[k].to_le_bytes());
    }
}

fn le_words(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

// ---------------------------------------------------------------------------------------------
// init_latent: for every 4x4 block, value = 0.1 * value + 3.0 in the three endpoint-0 lanes and
// - 3.0 in the three endpoint-1 lanes. One mip is width*height selector slots followed by
// blocks*6 endpoint slots (`tsncGetLatentEndpoint0Index`).

unsafe fn init_latent(code: &[u32], width: u32, height: u32) -> anyhow::Result<()> {
    if width % 4 != 0 || height % 4 != 0 || width == 0 || height == 0 {
        anyhow::bail!("width and height must be non-zero multiples of 4");
    }
    let (bw, bh) = (width / 4, height / 4);
    let blocks = (bw * bh) as usize;
    let selectors = (width * height) as usize;
    let slots = selectors + blocks * 6;

    let gpu = Gpu::new()?;
    println!("device      : {}", gpu.name);
    let mut ubo = gpu.buffer(32, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    let mut dims = gpu.buffer(8, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    let offsets = gpu.buffer(4, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    let gradient = gpu.buffer(
        slots * GRADIENT_STRIDE,
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?;
    dims.bytes_mut()
        .copy_from_slice(&le_words(&[width, height]));
    // LatentConstants: dispatchDimensions, mipLevel, {mipLevelCount, coordinateShift, padding}.
    ubo.bytes_mut()
        .copy_from_slice(&le_words(&[bw, bh, 1, 0, 1, 0, 0, 0]));

    let pipe = gpu.pipeline(
        code,
        "init_latent",
        &[
            (0, Bind::Uniform(&ubo)),
            (10, Bind::Storage(&dims)),
            (11, Bind::Storage(&offsets)),
            (20, Bind::Storage(&gradient)),
        ],
    )?;
    let groups = (bw.div_ceil(32), bh.div_ceil(32), 1);
    gpu.dispatch(&pipe, groups)?;

    let values: Vec<f32> = (0..slots)
        .map(|i| f32::from_bits(gradient_at(&gradient, i)[0]))
        .collect();
    let touched = values[..selectors].iter().filter(|v| **v != 0.0).count();
    let plus = values[selectors..]
        .iter()
        .filter(|v| (**v - 3.0).abs() < 1e-6)
        .count();
    let minus = values[selectors..]
        .iter()
        .filter(|v| (**v + 3.0).abs() < 1e-6)
        .count();
    let other = values[selectors..].iter().filter(|v| **v != 0.0).count() - plus - minus;
    let expected = blocks * 3;
    println!(
        "gradient    : {slots} slots ({selectors} selector, {} endpoint)",
        slots - selectors
    );
    println!("dispatch    : {} x {} groups of 32x32", groups.0, groups.1);
    println!("endpoint0   : {plus} slots at +3.0 (expected {expected})");
    println!("endpoint1   : {minus} slots at -3.0 (expected {expected})");
    println!("unexpected  : {other} slots with another value");
    println!("selectors   : {touched} selector slots written (expected 0)");
    println!("buffer hash : {:016x}", fnv(gradient.bytes()));
    let ok = plus == expected && minus == expected && other == 0 && touched == 0;
    println!(
        "\n{}",
        if ok {
            "init_latent: OK"
        } else {
            "init_latent: MISMATCH"
        }
    );
    if !ok {
        anyhow::bail!("init_latent did not write what its HLSL says");
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// accumulate: Intel's CAS-loop float add against VK_EXT_shader_atomic_float, same adds.

/// The value stream `accumulate.comp` adds, reproduced on the host.
fn value_of(i: u32) -> f32 {
    let mut h = i.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    h = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
    h = (h >> 22) ^ h;
    (h >> 8) as f32 * (1.0 / 16_777_216.0)
}

unsafe fn accumulate(cas: &[u32], native: &[u32], adds: u32) -> anyhow::Result<()> {
    const REPS: usize = 7;
    let gpu = Gpu::new()?;
    println!("device      : {}", gpu.name);
    println!(
        "float add   : shaderBufferFloat32AtomicAdd = {}",
        gpu.atomic_float_add
    );
    if !gpu.atomic_float_add {
        anyhow::bail!("this device has no float atomic add; the native path cannot run");
    }
    println!("adds        : {adds} per run, {REPS} runs per cell, wall clock around submit+wait");
    println!();
    println!(
        "  slots    path     median ms   max rel err vs f64   distinct results in {REPS} runs"
    );
    for slots in [16u32, 1024, 65536] {
        // Exact reference: the same stream summed in f64.
        let mut exact = vec![0f64; slots as usize];
        for i in 0..adds {
            exact[(i.wrapping_mul(2_654_435_761) % slots) as usize] += value_of(i) as f64;
        }
        for (path, code) in [("CAS", cas), ("native", native)] {
            let mut params = gpu.buffer(8, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            params
                .bytes_mut()
                .copy_from_slice(&le_words(&[slots, adds]));
            let mut out = gpu.buffer(slots as usize * 4, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            let pipe = gpu.pipeline(
                code,
                "main",
                &[(0, Bind::Storage(&params)), (1, Bind::Storage(&out))],
            )?;
            let mut times = Vec::new();
            let mut hashes = std::collections::BTreeSet::new();
            let mut worst = 0f64;
            for _ in 0..REPS {
                out.bytes_mut().fill(0);
                let start = std::time::Instant::now();
                gpu.dispatch(&pipe, (adds.div_ceil(256), 1, 1))?;
                times.push(start.elapsed().as_secs_f64() * 1e3);
                hashes.insert(fnv(out.bytes()));
                for (s, e) in exact.iter().enumerate() {
                    let b = &out.bytes()[s * 4..s * 4 + 4];
                    let got = f32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f64;
                    worst = worst.max((got - e).abs() / e.abs().max(1e-30));
                }
            }
            times.sort_by(|a, b| a.total_cmp(b));
            println!(
                "  {slots:<8} {path:<8} {:>9.3}   {:>18.3e}   {}",
                times[REPS / 2],
                worst,
                hashes.len()
            );
        }
    }
    println!("memory      : {:?}", gpu.placements.borrow());
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// adam

/// Intel's `ConstantAdam`: `TSNC_STATIC_ASSERT(sizeof(ConstantAdam) == 40)` and
/// `offsetof(ConstantAdam, learningRate) == 16`. Members in cbuffer order: element count,
/// dispatch size (u32x3), learning rate, beta1, beta2, inverse bias 1, inverse bias 2, step.
const ADAM_OFFSETS: [u32; 8] = [0, 4, 16, 20, 24, 28, 32, 36];
const ADAM_BYTES: usize = 40;

/// Not a multiple of 4: the last thread covers 4096..4099 and must leave 4097.. alone.
const COUNT: usize = 4097;
const SENTINELS: usize = 7;
const SENTINEL: u32 = 0xdead_beef;
/// Populations, by element index.
const ZERO_GRADIENT: std::ops::Range<usize> = 0..64;
const FIXED_SIGN: std::ops::Range<usize> = 64..2080;
const MIXED_SIGN: std::ops::Range<usize> = 2080..COUNT;
/// Garbage in the moments before step 0. A kernel that skips the reset carries it forward.
const STALE_MOMENT: f32 = 7.5;

/// Pass bars, fixed before the first run and derived from the arithmetic, not from output.
/// Vulkan rounds add and mul correctly, but a driver may contract `a*b+c` into one fma, which
/// moves a result by at most 1 ULP per step. Errors then persist as the recurrence carries them:
///   m: decays by b1 = 0.9 each step       -> worst sum 1/(1-0.9)          = 10 ULP
///   v: decays by b2 = 0.999 each step     -> worst sum over 100 steps   ~= 100 ULP
///   theta: never decays, 0.5 ULP per step from a contracted `theta - lr*n` -> 50, plus the
///          update's own error (< 0.1 ULP of theta per step at alpha 1e-3) -> 64 ULP.
/// For the mixed-sign population ULP is meaningless near zero, so the same budgets are scaled
/// by the gradient magnitude instead.
const BAR_M_ULP: u64 = 10;
const BAR_V_ULP: u64 = 100;
const BAR_THETA_ULP: u64 = 64;
const F32_EPS: f32 = 1.192_092_9e-7;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
}

/// What Intel's host computes for step `index` (`tsnc_compress_private.cpp:1600-1610`):
/// t = index + 1, invBias = 1 / max(1 - b^t, TSNC_EPSILON) with TSNC_EPSILON = 1e-12.
fn intel_inverse_bias(b: f32, index: u32) -> (f32, bool) {
    const TSNC_EPSILON: f32 = 1.0e-12;
    let denom = 1.0 - b.powf(index as f32 + 1.0);
    let clamped = denom <= TSNC_EPSILON;
    (1.0 / if clamped { TSNC_EPSILON } else { denom }, clamped)
}

#[derive(Default, Clone, Copy)]
struct Worst {
    value: f64,
    step: u32,
}
impl Worst {
    fn see(&mut self, value: f64, step: u32) {
        if value > self.value {
            *self = Worst { value, step };
        }
    }
}

unsafe fn adam(code: &[u32], steps: u32, seed: u64) -> anyhow::Result<()> {
    let mut verdicts: Vec<(&str, bool, String)> = Vec::new();

    // 1. The layout the compiled module will use, read from the module itself.
    let offsets = member_offsets(code, "type.AdamConstants")
        .ok_or_else(|| anyhow::anyhow!("no type.AdamConstants in the module"))?;
    let layout_ok = offsets == ADAM_OFFSETS;
    verdicts.push((
        "cbuffer layout = Intel's static asserts",
        layout_ok,
        format!("SPIR-V offsets {offsets:?}, expected {ADAM_OFFSETS:?}, 40 B"),
    ));

    let gpu = Gpu::new()?;
    println!("device      : {}", gpu.name);
    let mut ubo = gpu.buffer(ADAM_BYTES, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    let mut data = gpu.buffer(
        (COUNT + SENTINELS) * GRADIENT_STRIDE,
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?;
    let pipe = gpu.pipeline(
        code,
        "adam",
        &[(0, Bind::Uniform(&ubo)), (20, Bind::Storage(&data))],
    )?;

    // Intel's dispatch shape (`optimizeMultilayerPerceptron`): 4 scalars per thread,
    // dispatchX = min(threads, 32), dispatchY = ceil(threads / dispatchX), groups of 32x32.
    let threads = COUNT.div_ceil(4) as u32;
    let dispatch_x = threads.min(32).max(1);
    let dispatch_y = threads.div_ceil(dispatch_x).max(1);
    let groups = (dispatch_x.div_ceil(32), dispatch_y.div_ceil(32), 1);
    println!(
        "elements    : {COUNT} (+{SENTINELS} sentinels), {threads} threads, {}x{} groups",
        groups.0, groups.1
    );

    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ seed);
    let mut sign = vec![1.0f32; COUNT];
    let mut magnitude = vec![1.0f32; COUNT];
    let mut theta0 = vec![0.0f32; COUNT];
    for i in 0..COUNT {
        sign[i] = if rng.next() < 0.5 { -1.0 } else { 1.0 };
        magnitude[i] = 10f32.powf(-3.0 * rng.next()); // log-uniform in [1e-3, 1]
        theta0[i] = 1.0 + rng.next(); // [1, 2): one binade, so ULP means one thing
        set_gradient(
            &mut data,
            i,
            [
                theta0[i].to_bits(),
                0,
                STALE_MOMENT.to_bits(),
                STALE_MOMENT.to_bits(),
            ],
        );
    }
    for i in COUNT..COUNT + SENTINELS {
        set_gradient(&mut data, i, [SENTINEL; 4]);
    }

    let mut paper: Vec<State> = theta0
        .iter()
        .map(|t| State {
            theta: *t,
            m: 0.0,
            v: 0.0,
        })
        .collect();
    let mut hlsl = paper.clone();

    let (mut w_m, mut w_v, mut w_t) = (Worst::default(), Worst::default(), Worst::default());
    let (mut wh_m, mut wh_v, mut wh_t) = (Worst::default(), Worst::default(), Worst::default());
    // ULP only means one thing inside one binade. Theta starts in [1, 2) and drifts by up to
    // alpha per step, so long runs leave the binade; track the absolute error too.
    let mut abs_t = Worst::default();
    let mut min_theta = f32::MAX;
    let (mut x_m, mut x_v, mut x_t) = (Worst::default(), Worst::default(), Worst::default());
    let mut gradient_left = 0usize;
    let mut sentinel_hits = 0usize;
    let mut zero_moved = 0usize;
    let mut non_finite = 0usize;
    let mut clamp_hits = 0u32;
    let mut min_denom2 = f32::MAX;
    let mut hash_step0 = 0u64;

    for index in 0..steps {
        let t = index + 1;
        let (ib1, c1) = intel_inverse_bias(PAPER.b1, index);
        let (ib2, c2) = intel_inverse_bias(PAPER.b2, index);
        clamp_hits += (c1 || c2) as u32;
        min_denom2 = min_denom2.min(1.0 / ib2);

        let mut g = vec![0.0f32; COUNT];
        for i in 0..COUNT {
            let u = rng.next();
            g[i] = if ZERO_GRADIENT.contains(&i) {
                0.0
            } else if FIXED_SIGN.contains(&i) {
                sign[i] * magnitude[i] * (0.5 + 0.5 * u)
            } else {
                magnitude[i] * (2.0 * u - 1.0)
            };
            let mut e = gradient_at(&data, i);
            e[1] = g[i].to_bits();
            set_gradient(&mut data, i, e);
        }
        let mut cb = le_words(&[COUNT as u32, dispatch_x, dispatch_y, 1]);
        for f in [PAPER.alpha, PAPER.b1, PAPER.b2, ib1, ib2] {
            cb.extend_from_slice(&f.to_le_bytes());
        }
        cb.extend_from_slice(&index.to_le_bytes());
        ubo.bytes_mut().copy_from_slice(&cb);

        gpu.dispatch(&pipe, groups)?;
        if index == 0 {
            hash_step0 = fnv(data.bytes());
        }

        for i in 0..COUNT {
            paper[i] = adam_ref::step(paper[i], g[i], t, PAPER);
            // What RADV/ACO actually executes, read from the ISA (RADV_DEBUG=shaders):
            //   m = v_fma(b1, m - g, g)          lerp lowered as g + b1*(m - g)
            //   v = v_fmac(b2, v - g*g, g*g)
            //   n = (ib1*m) * v_rcp(v_sqrt(ib2*v) + eps)
            //   theta = v_fma(-alpha, n, theta)
            // v_rcp is an approximation, so this column matches to ~1 ULP, not bit for bit.
            let h = hlsl[i];
            let gg = g[i] * g[i];
            let m = (h.m - g[i]).mul_add(PAPER.b1, g[i]);
            let v = (h.v - gg).mul_add(PAPER.b2, gg);
            let n = (ib1 * m) * (1.0 / ((ib2 * v).sqrt() + 1.0e-8));
            hlsl[i] = State {
                theta: (-PAPER.alpha).mul_add(n, h.theta),
                m,
                v,
            };

            let [theta_b, grad_b, m_b, v_b] = gradient_at(&data, i);
            let got = State {
                theta: f32::from_bits(theta_b),
                m: f32::from_bits(m_b),
                v: f32::from_bits(v_b),
            };
            if !(got.theta.is_finite() && got.m.is_finite() && got.v.is_finite()) {
                non_finite += 1;
                continue;
            }
            gradient_left += (grad_b != 0) as usize;
            if ZERO_GRADIENT.contains(&i) {
                // Reset at step 0 makes m = v = 0; a skipped reset leaves 0.9 * 7.5.
                zero_moved += (got.theta.to_bits() != theta0[i].to_bits()
                    || got.m != 0.0
                    || got.v != 0.0) as usize;
            } else if FIXED_SIGN.contains(&i) {
                let p = paper[i];
                w_m.see(ulp(got.m, p.m) as f64, index);
                w_v.see(ulp(got.v, p.v) as f64, index);
                w_t.see(ulp(got.theta, p.theta) as f64, index);
                abs_t.see((got.theta - p.theta).abs() as f64 / F32_EPS as f64, index);
                min_theta = min_theta.min(got.theta.abs());
                let q = hlsl[i];
                wh_m.see(ulp(got.m, q.m) as f64, index);
                wh_v.see(ulp(got.v, q.v) as f64, index);
                wh_t.see(ulp(got.theta, q.theta) as f64, index);
            } else {
                let p = paper[i];
                let s = magnitude[i] as f64;
                x_m.see((got.m - p.m).abs() as f64 / (s * F32_EPS as f64), index);
                x_v.see((got.v - p.v).abs() as f64 / (s * s * F32_EPS as f64), index);
                x_t.see((got.theta - p.theta).abs() as f64 / F32_EPS as f64, index);
            }
        }
        for i in COUNT..COUNT + SENTINELS {
            sentinel_hits += (gradient_at(&data, i) != [SENTINEL; 4]) as usize;
        }
    }

    println!(
        "steps       : {steps}, alpha {} b1 {} b2 {} eps 1e-8",
        PAPER.alpha, PAPER.b1, PAPER.b2
    );
    println!("bias clamp  : active on {clamp_hits} steps; smallest 1 - b2^t = {min_denom2:e} (TSNC_EPSILON = 1e-12)");
    println!();
    println!(
        "fixed-sign population ({} elements), max error over all steps:",
        FIXED_SIGN.len()
    );
    println!("  field   vs paper (ULP, step)   vs ACO-form (ULP, step)    bar");
    for (name, p, h, bar) in [
        ("m", w_m, wh_m, BAR_M_ULP),
        ("v", w_v, wh_v, BAR_V_ULP),
        ("theta", w_t, wh_t, BAR_THETA_ULP),
    ] {
        println!(
            "  {name:<7} {:>6} @ {:<14} {:>6} @ {:<18} <= {bar}",
            p.value, p.step, h.value, h.step
        );
    }
    println!(
        "  theta absolute: {:.2} eps @ {}; smallest |theta| seen {min_theta:e}",
        abs_t.value, abs_t.step
    );
    println!(
        "mixed-sign population ({} elements), max |gpu - paper| in units of eps*scale:",
        MIXED_SIGN.len()
    );
    println!(
        "  m {:.2} @ {}   v {:.2} @ {}   theta {:.2} @ {}",
        x_m.value, x_m.step, x_v.value, x_v.step, x_t.value, x_t.step
    );

    let hash = fnv(data.bytes());
    println!("hash step 0 : {hash_step0:016x}");
    println!("hash final  : {hash:016x}");

    verdicts.push((
        "fixed-sign m, v, theta within the declared ULP bars",
        w_m.value <= BAR_M_ULP as f64
            && w_v.value <= BAR_V_ULP as f64
            && w_t.value <= BAR_THETA_ULP as f64,
        format!("m {} v {} theta {}", w_m.value, w_v.value, w_t.value),
    ));
    verdicts.push((
        "mixed-sign m, v, theta within the same budgets, scaled",
        x_m.value <= BAR_M_ULP as f64
            && x_v.value <= BAR_V_ULP as f64
            && x_t.value <= BAR_THETA_ULP as f64,
        format!(
            "m {:.2} v {:.2} theta {:.2}",
            x_m.value, x_v.value, x_t.value
        ),
    ));
    verdicts.push((
        "step 0 resets stale moments; zero gradient leaves theta bit-identical",
        zero_moved == 0,
        format!(
            "{zero_moved} of {} element-steps moved",
            ZERO_GRADIENT.len() * steps as usize
        ),
    ));
    verdicts.push((
        "gradient field zeroed after every step",
        gradient_left == 0,
        format!("{gradient_left} element-steps left a gradient"),
    ));
    verdicts.push((
        "tail: elements past the count untouched (count % 4 = 1)",
        sentinel_hits == 0,
        format!("{sentinel_hits} sentinel-steps changed"),
    ));
    verdicts.push((
        "no NaN or Inf",
        non_finite == 0,
        format!("{non_finite} element-steps"),
    ));

    println!();
    let mut all = true;
    for (name, ok, detail) in &verdicts {
        all &= ok;
        println!("{:<5} {name}: {detail}", if *ok { "PASS" } else { "FAIL" });
    }
    println!("\n{}", if all { "adam: OK" } else { "adam: MISMATCH" });
    if !all {
        anyhow::bail!("adam did not match");
    }
    Ok(())
}
