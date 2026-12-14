//! Throwaway probe: can Intel's shipped NTC decoder be continue-trained on this AMD GPU, in Rust,
//! and does it get better at the same bytes?
//!
//! Order: parity against a straight f32 CPU decode, then Adam fine-tuning of the latent planes
//! and/or the MLP through a real BC1 encode/decode, then PSNR on train and held-out texels.
//!
//! Reproduction: `tools/run-finetune-probe.sh`.

mod cpu_ref;
mod data;
mod gpu;

use burn::tensor::{Device, Tensor, TensorData};
use data::{GtSet, Plane};
use gpu::{Geom, Gpu, TapSet, Tim, BATCH};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::time::Instant;

const TILE: usize = 256;
const TILES: usize = 16; // 16 x 16 tiles of 256 x 256 == 4096 x 4096
const LANES: usize = 13;
const NAMES: [&str; 13] = [
    "ao", "diff.r", "diff.g", "diff.b", "disp", "mask.x", "mask.y", "metal", "nrm.x", "nrm.y",
    "nrm.z", "rough", "thick",
];

/// Batch size of every training step, recorded in the artifact's README.
const BATCH_TEXELS: usize = BATCH;
/// Seed of the artifact-producing MLP-only run. The full probe's MLP-only control uses the same
/// seed, so the fixed-step export reproduces that run's first `N` updates exactly.
const MLP_SEED: u64 = 424_242;

struct Args {
    data: String,
    minutes: f64,
    ctrl_minutes: f64,
    lr: f32,
    lr_mlp: f32,
    bench: usize,
    out: String,
    skip_cpu_psnr: bool,
    /// Stop after a fixed number of MLP-only Adam steps and export the weights.
    steps: usize,
    /// Where the exported `mlp_<set>.bin` goes.
    save_mlp: Option<String>,
}

fn parse_args() -> Args {
    let mut a = Args {
        data: std::env::var("NTC_DATA_ROOT")
            .unwrap_or_else(|_| "/tmp/poteto-ntc/TextureSetNeuralCompressionSample".to_string()),
        minutes: 20.0,
        ctrl_minutes: 5.0,
        lr: 1e-4,
        lr_mlp: 1e-4,
        bench: 0,
        out: "report.md".to_string(),
        skip_cpu_psnr: false,
        steps: 0,
        save_mlp: None,
    };
    let v: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < v.len() {
        match v[i].as_str() {
            "--data" => {
                a.data = v[i + 1].clone();
                i += 2;
            }
            "--minutes" => {
                a.minutes = v[i + 1].parse().unwrap();
                i += 2;
            }
            "--ctrl-minutes" => {
                a.ctrl_minutes = v[i + 1].parse().unwrap();
                i += 2;
            }
            "--lr" => {
                a.lr = v[i + 1].parse().unwrap();
                i += 2;
            }
            "--lr-mlp" => {
                a.lr_mlp = v[i + 1].parse().unwrap();
                i += 2;
            }
            "--bench" => {
                a.bench = v[i + 1].parse().unwrap();
                i += 2;
            }
            "--out" => {
                a.out = v[i + 1].clone();
                i += 2;
            }
            "--steps" => {
                a.steps = v[i + 1].parse().unwrap();
                i += 2;
            }
            "--save-mlp" => {
                a.save_mlp = Some(v[i + 1].clone());
                i += 2;
            }
            "--skip-cpu-psnr" => {
                a.skip_cpu_psnr = true;
                i += 1;
            }
            other => panic!("unknown argument {other}"),
        }
    }
    a
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
}

/// 1 in 4 tiles is held out from training, picked by a hash of the tile coordinates so the split
/// is deterministic and not a regular checkerboard.
fn held_out(tx: usize, ty: usize) -> bool {
    let mut z = (tx as u64).wrapping_mul(0x9e3779b97f4a7c15)
        ^ (ty as u64).wrapping_mul(0xc2b2ae3d27d4eb4f)
        ^ 0x2545f4914f6cdd1d;
    z = (z ^ (z >> 31)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 29)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 32;
    (z % 4) == 0
}

#[derive(Clone, Copy)]
struct Pg {
    w: usize,
    h: usize,
    uv: [f32; 2],
}

fn geometry(planes: &[Plane; 4]) -> [Pg; 4] {
    [
        Pg { w: planes[0].w, h: planes[0].h, uv: planes[0].uv },
        Pg { w: planes[1].w, h: planes[1].h, uv: planes[1].uv },
        Pg { w: planes[2].w, h: planes[2].h, uv: planes[2].uv },
        Pg { w: planes[3].w, h: planes[3].h, uv: planes[3].uv },
    ]
}

fn taps_for(xs: &[i32], ys: &[i32], geom: &[Pg; 4]) -> Vec<TapSet> {
    (0..4)
        .map(|p| gpu::build_taps(xs, ys, geom[p].w, geom[p].h, geom[p].uv, 4096))
        .collect()
}

struct Batch {
    sets: Vec<TapSet>,
    gt: Vec<f32>,
}

fn make_batch(rng: &mut Rng, tiles: &[(usize, usize)], geom: &[Pg; 4], gt: &GtSet) -> Batch {
    let mut xs = Vec::with_capacity(BATCH);
    let mut ys = Vec::with_capacity(BATCH);
    for _ in 0..BATCH {
        let t = tiles[(rng.next() % tiles.len() as u64) as usize];
        let r = rng.next();
        xs.push((t.0 * TILE + (r % TILE as u64) as usize) as i32);
        ys.push((t.1 * TILE + ((r >> 20) % TILE as u64) as usize) as i32);
    }
    let mut gv = vec![0.0f32; BATCH * LANES];
    let mut l = [0.0f32; LANES];
    for i in 0..BATCH {
        gt.lanes(xs[i] as usize, ys[i] as usize, &mut l);
        gv[i * LANES..i * LANES + LANES].copy_from_slice(&l);
    }
    Batch { sets: taps_for(&xs, &ys, geom), gt: gv }
}

fn tile_texels(tx: usize, ty: usize) -> (Vec<i32>, Vec<i32>) {
    let mut xs = Vec::with_capacity(TILE * TILE);
    let mut ys = Vec::with_capacity(TILE * TILE);
    for y in 0..TILE {
        for x in 0..TILE {
            xs.push((tx * TILE + x) as i32);
            ys.push((ty * TILE + y) as i32);
        }
    }
    (xs, ys)
}

#[derive(Clone, Copy)]
struct EvalStat {
    sse: [f64; 13],
    n: f64,
}

impl Default for EvalStat {
    fn default() -> Self {
        EvalStat { sse: [0.0; 13], n: 0.0 }
    }
}

impl EvalStat {
    fn add(&mut self, o: &EvalStat) {
        for l in 0..13 {
            self.sse[l] += o.sse[l];
        }
        self.n += o.n;
    }
    fn psnr(&self) -> [f64; 13] {
        let mut r = [0.0; 13];
        for l in 0..13 {
            let mse = self.sse[l] / self.n.max(1.0);
            r[l] = 10.0 * (1.0 / mse.max(1e-12)).log10();
        }
        r
    }
    fn mean(&self) -> f64 {
        let p = self.psnr();
        p.iter().sum::<f64>() / 13.0
    }
}

/// Full mip 0 evaluation tile by tile. Index 0 = all texels, 1 = train, 2 = held out.
fn evaluate(g: &Gpu, geom: &[Pg; 4], gt: &GtSet, quant: bool) -> [EvalStat; 3] {
    let views = g.views(false);
    let mut out = [EvalStat::default(); 3];
    let mut l = [0.0f32; LANES];
    let mut gv = vec![0.0f32; BATCH * LANES];
    for ty in 0..TILES {
        for tx in 0..TILES {
            let (xs, ys) = tile_texels(tx, ty);
            let tim = Tim::new(&taps_for(&xs, &ys, geom), &g.d);
            let pred = gpu::forward(g, &views, &tim, quant);
            for i in 0..BATCH {
                gt.lanes(xs[i] as usize, ys[i] as usize, &mut l);
                gv[i * LANES..i * LANES + LANES].copy_from_slice(&l);
            }
            let gtt = Tensor::<1>::from_data(TensorData::from(gv.as_slice()), &g.d)
                .reshape([BATCH, LANES]);
            let diff = pred - gtt;
            let sse = (diff.clone() * diff).sum_dim(0);
            let v: Vec<f32> = sse.reshape([LANES]).into_data().try_to_vec::<f32>().unwrap();
            let mut st = EvalStat::default();
            for k in 0..LANES {
                st.sse[k] = v[k] as f64;
            }
            st.n = BATCH as f64;
            let cls = if held_out(tx, ty) { 2 } else { 1 };
            out[0].add(&st);
            out[cls].add(&st);
        }
    }
    out
}

struct TrainStats {
    steps: usize,
    seconds: f64,
    first_loss: f64,
    last_loss: f64,
}

fn train(
    g: &mut Gpu,
    geom: &[Pg; 4],
    gt: &GtSet,
    seconds: f64,
    seed: u64,
    lr: f32,
    lr_mlp: f32,
    label: &str,
    bench: usize,
    quant: bool,
) -> TrainStats {
    let mut tiles = Vec::new();
    for ty in 0..TILES {
        for tx in 0..TILES {
            if !held_out(tx, ty) {
                tiles.push((tx, ty));
            }
        }
    }
    let mut lrs = [lr; 10];
    for x in lrs.iter_mut().skip(4) {
        *x = lr_mlp;
    }
    let (txc, rxc) = mpsc::sync_channel::<Batch>(3);
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    let t0 = Instant::now();
    let mut step = 0usize;
    let mut first_acc = 0.0f64;
    let mut first_n = 0usize;
    let mut last_acc = 0.0f64;
    let mut last_n = 0usize;
    let mut first = f64::NAN;
    let mut last = f64::NAN;
    let dv = g.d.clone();

    let res = std::thread::scope(|sc| {
        let stop2 = stop.clone();
        let handle = sc.spawn(move || {
            let mut rng = Rng(seed);
            while !stop2.load(Ordering::Relaxed) {
                let b = make_batch(&mut rng, &tiles, geom, gt);
                if txc.send(b).is_err() {
                    break;
                }
            }
        });
        let out = loop {
            if (bench == 0 && t0.elapsed().as_secs_f64() >= seconds)
                || (bench > 0 && step >= bench)
            {
                break (step, first, last);
            }
            let b = match rxc.recv() {
                Ok(b) => b,
                Err(_) => break (step, first, last),
            };
            let tb = Instant::now();
            let tim = Tim::new(&b.sets, &dv);
            let t_up = t0.elapsed().as_secs_f64();
            let t1 = Instant::now();
            let views = g.views(true);
            let pred = gpu::forward(g, &views, &tim, quant);
            let gtt = Tensor::<1>::from_data(TensorData::from(b.gt.as_slice()), &dv)
                .reshape([BATCH, LANES]);
            let diff = pred - gtt;
            let loss = (diff.clone() * diff).mean();
            let t_fwd = t1.elapsed().as_secs_f64();
            let t2 = Instant::now();
            let l: f32 = loss.clone().into_scalar::<f32>();
            let t_sc = t2.elapsed().as_secs_f64();
            let t3 = Instant::now();
            let grads = loss.backward();
            let gr: Vec<Option<Tensor<1>>> = (0..10)
                .map(|i| if g.train[i] { views[i].grad(&grads) } else { None })
                .collect();
            let t_bw = t3.elapsed().as_secs_f64();
            let t4 = Instant::now();
            gpu::adam(g, &gr, &lrs, (step + 1) as u32);
            let t_ad = t4.elapsed().as_secs_f64();
            if step < 3 {
                println!(
                    "   timing: upload {:.0} ms, forward {:.0} ms, loss readback {:.0} ms, backward {:.0} ms, adam {:.0} ms (total {:.0} ms)",
                    t_up * 1e3, t_fwd * 1e3, t_sc * 1e3, t_bw * 1e3, t_ad * 1e3,
                    tb.elapsed().as_secs_f64() * 1e3
                );
            }
            if step == 0 {
                first = l as f64;
            }
            last = l as f64;
            if step < 100 {
                first_acc += l as f64;
                first_n += 1;
            }
            last_acc += l as f64;
            last_n += 1;
            if step % 25 == 0 || step < 3 {
                println!(
                    "   [{label}] step {step} loss {l:.6} ({:.0} ms/step)",
                    tb.elapsed().as_secs_f64() * 1000.0
                );
            }
            step += 1;
        };
        stop.store(true, Ordering::Relaxed);
        drop(rxc);
        let _ = handle.join();
        out
    });
    let el = t0.elapsed().as_secs_f64();
    TrainStats { steps: res.0, seconds: el, first_loss: res.1, last_loss: res.2 }
}

fn gpu_name() -> String {
    if let Ok(o) = std::process::Command::new("rocminfo").output() {
        let s = String::from_utf8_lossy(&o.stdout);
        let lines: Vec<&str> = s.lines().collect();
        for (i, l) in lines.iter().enumerate() {
            if l.contains("Name:") && l.contains("gfx") {
                for l2 in lines.iter().skip(i + 1).take(4) {
                    if l2.contains("Marketing Name") {
                        return l2.split(':').nth(1).unwrap_or("").trim().to_string();
                    }
                }
            }
        }
    }
    "unknown".into()
}

fn vram_used() -> u64 {
    std::fs::read_to_string("/sys/class/drm/card1/device/mem_info_vram_used")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

fn row(name: &str, s: &EvalStat) -> String {
    let p = s.psnr();
    let mut r = format!("| {name} |");
    for l in 0..13 {
        r.push_str(&format!(" {:.2} |", p[l]));
    }
    r.push_str(&format!(" **{:.2}** |\n", s.mean()));
    r
}

fn encoder_check(g: &Gpu, planes: &[Plane; 4], which: usize) -> String {
    let nb = g.geom.nb[which];
    let blocks = g.p[which].clone().reshape([nb, 16, 3]);
    let (dec, ix) = gpu::bc1_roundtrip(blocks.clone(), &g.d);
    let (c0, c1) = gpu::bc1_words(blocks, &g.d);
    let ixv: Vec<f32> = ix.into_data().try_to_vec::<f32>().unwrap();
    let decv: Vec<f32> = dec.into_data().try_to_vec::<f32>().unwrap();
    let bw = planes[which].w / 4;
    let bh = planes[which].h / 4;
    let mut bytes = Vec::with_capacity(20 + nb * 8);
    bytes.extend_from_slice(&(bw as u32).to_le_bytes());
    bytes.extend_from_slice(&(bh as u32).to_le_bytes());
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&planes[which].uv[0].to_le_bytes());
    bytes.extend_from_slice(&planes[which].uv[1].to_le_bytes());
    let mut swapped = 0usize;
    for b in 0..nb {
        let mut a0 = c0[b] as u32;
        let mut a1 = c1[b] as u32;
        if a0 <= a1 {
            std::mem::swap(&mut a0, &mut a1);
            swapped += 1;
        }
        bytes.extend_from_slice(&(a0 as u16).to_le_bytes());
        bytes.extend_from_slice(&(a1 as u16).to_le_bytes());
        let mut bits = 0u32;
        for s in 0..16 {
            bits |= ((ixv[b * 16 + s].round() as u32) & 3) << (2 * s);
        }
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    // debug: dump the first blocks' CPU truth next to the encoder's output
    {
        let bm = data::to_block_major(&planes[which].rgb, planes[which].w, planes[which].h);
        for b in 0..3 {
            let mut mx = [0.0f32; 3];
            let mut mn = [1.0f32; 3];
            for s in 0..16 {
                for c in 0..3 {
                    let v = bm[(b * 16 + s) * 3 + c];
                    mx[c] = mx[c].max(v);
                    mn[c] = mn[c].min(v);
                }
            }
            let dec0: Vec<f32> = decv[b * 16 * 3..(b * 16 + 3) * 3].to_vec();
            println!(
                "   blk{b}: cpu mx {:?} mn {:?} | word c0 {:#06x} c1 {:#06x} | dec[0..3] {:?}",
                mx, mn, c0[b], c1[b], dec0
            );
        }
    }
    let tmp = std::env::temp_dir().join("finetune_probe_enc.bc1");
    std::fs::write(&tmp, &bytes).unwrap();
    let back = data::load_bc1(tmp.to_str().unwrap());
    let back_bm = data::to_block_major(&back.rgb, planes[which].w, planes[which].h);
    let mut maxd = 0.0f32;
    for i in 0..decv.len() {
        let f = (decv[i] - back_bm[i]).abs();
        if f > maxd {
            maxd = f;
        }
    }
    format!(
        "plane {which}: wrote {} bytes ({}x{}, {nb} blocks, {swapped} blocks had to be reordered so c0>c1); \
         re-read with the file decoder and compared to the GPU decode: max diff {maxd:.3e} -> {}",
        bytes.len(),
        planes[which].w,
        planes[which].h,
        if maxd <= 1e-6 { "consistent within 1 ulp" } else { "MISMATCH" }
    )
}

fn main() {
    let a = parse_args();
    let root = a.data.clone();
    println!("== data: {root}");

    let planes: [Plane; 4] = [
        data::load_bc1(&format!("{root}/models/michel/bc1_mip/tex0_0.bc1")),
        data::load_bc1(&format!("{root}/models/michel/bc1_mip/tex1_0.bc1")),
        data::load_bc1(&format!("{root}/models/michel/bc1_mip/tex2_0.bc1")),
        data::load_bc1(&format!("{root}/models/michel/bc1_mip/tex3_0.bc1")),
    ];
    for (i, p) in planes.iter().enumerate() {
        println!(
            "   latent plane {i}: {}x{}, mipCountField {} -> {} real mips, uv offset ({}, {}), {} mip0 bytes",
            p.w, p.h, p.mip_count_field, p.mip_count, p.uv[0], p.uv[1], p.blocks.len()
        );
    }
    let mut tex = Vec::new();
    let mut gt_bytes = 0usize;
    for i in 0..5 {
        let t = data::load_tex_bin(&format!("{root}/models/michel/uncompressed/tex{i}.tex_bin"));
        println!(
            "   tex{i}.tex_bin: {}x{} depth {} mips {} format {} type {} dataSize {} (32+dataSize == fileLen)",
            t.w, t.h, t.depth, t.mips, t.format, t.typ, t.data_size
        );
        gt_bytes += t.rgba.len();
        tex.push(t);
    }
    let gt = GtSet { tex };
    let mlp = data::load_mlp(&format!("{root}/models/michel/bc1_mip/mlp_0.bin"));
    println!(
        "   mlp_0.bin: nbMlp {} finalChannelCount {} layers {:?}",
        mlp.nb_mlp, mlp.final_channel_count, mlp.dims
    );
    println!("   ground truth resident on cpu: {:.0} MB", gt_bytes as f64 / 1e6);

    println!("\n== device");
    let dev = Device::rocm(0);
    let name = gpu_name();
    println!("   GPU: {name} (burn Device::rocm(0))");
    let vram_base = vram_used();
    println!("   VRAM in use before start: {:.2} GB (whole card)", vram_base as f64 / 1e9);

    let peak = std::sync::Arc::new(AtomicU64::new(0));
    let stop_mon = std::sync::Arc::new(AtomicBool::new(false));
    {
        let peak2 = peak.clone();
        let stop2 = stop_mon.clone();
        std::thread::spawn(move || {
            while !stop2.load(Ordering::Relaxed) {
                peak2.fetch_max(vram_used(), Ordering::Relaxed);
                std::thread::sleep(std::time::Duration::from_millis(200));
            }
        });
    }

    let geom = Geom {
        nb: [
            planes[0].w * planes[0].h / 16,
            planes[1].w * planes[1].h / 16,
            planes[2].w * planes[2].h / 16,
            planes[3].w * planes[3].h / 16,
        ],
        np: [
            planes[0].w * planes[0].h * 3,
            planes[1].w * planes[1].h * 3,
            planes[2].w * planes[2].h * 3,
            planes[3].w * planes[3].h * 3,
        ],
    };
    let npar: usize = geom.np.iter().sum();
    println!(
        "   latent parameters: {} ({:.1} M, {:.0} MB f32); Adam state doubles that",
        npar,
        npar as f64 / 1e6,
        npar as f64 * 4.0 / 1e6
    );

    let mut g = Gpu::new(geom, dev);
    for i in 0..4 {
        g.load(i, &data::to_block_major(&planes[i].rgb, planes[i].w, planes[i].h));
    }
    g.load(gpu::P_W0, &mlp.w[0]);
    g.load(gpu::P_B0, &mlp.b[0]);
    g.load(gpu::P_W1, &mlp.w[1]);
    g.load(gpu::P_B1, &mlp.b[1]);
    g.load(gpu::P_W2, &mlp.w[2]);
    g.load(gpu::P_B2, &mlp.b[2]);
    let initial: Vec<Vec<f32>> = (0..10).map(|i| g.read(i)).collect();
    let pgeom = geometry(&planes);

    let mut train_tiles = Vec::new();
    let mut hold_tiles = Vec::new();
    for ty in 0..TILES {
        for tx in 0..TILES {
            if held_out(tx, ty) {
                hold_tiles.push((tx, ty));
            } else {
                train_tiles.push((tx, ty));
            }
        }
    }
    println!(
        "   split: {} train tiles, {} held-out tiles, held out = hash(tile coords) % 4 == 0",
        train_tiles.len(),
        hold_tiles.len()
    );

    if std::env::var("PROBE_DBG").is_ok() {
        let (xs, ys) = tile_texels(hold_tiles[0].0, hold_tiles[0].1);
        let tim = Tim::new(&taps_for(&xs, &ys, &pgeom), &g.d);
        let v = g.views(false);
        let f: Vec<f32> = gpu::forward(&g, &v, &tim, false)
            .into_data()
            .try_to_vec()
            .unwrap();
        let q: Vec<f32> = gpu::forward(&g, &v, &tim, true)
            .into_data()
            .try_to_vec()
            .unwrap();
        let mut gt0 = [0.0f32; 13];
        for i in 0..5 {
            gt0[..].fill(0.0);
            gt.lanes(xs[i] as usize, ys[i] as usize, &mut gt0);
            println!("dbg texel {i} ({},{})", xs[i], ys[i]);
            println!("   float13 {:?}", &f[i * 13..i * 13 + 13]);
            println!("   quant13 {:?}", &q[i * 13..i * 13 + 13]);
            println!("   gt13    {:?}", gt0);
        }
        // how good is the quantised latent itself, in lane space?
        let mut sf = 0.0f64;
        let mut sq = 0.0f64;
        for i in 0..BATCH {
            for l in 0..13 {
                let a = f[i * 13 + l] as f64;
                let b = q[i * 13 + l] as f64;
                sf += (a - b) * (a - b);
                sq += (b) * (b);
            }
        }
        println!(
            "dbg batch rms(float-quant) {:.4} rms(quant) {:.4}",
            (sf / (BATCH * 13) as f64).sqrt(),
            (sq / (BATCH * 13) as f64).sqrt()
        );
        return;
    }

    // ---- parity
    println!("\n== parity: GPU decode vs straight f32 CPU decode, shipped mlp_0.bin + shipped BC1 planes");
    let mut rng = Rng(0xC0FFEE_1234_5678);
    let mut pxs = Vec::with_capacity(BATCH);
    let mut pys = Vec::with_capacity(BATCH);
    for _ in 0..BATCH {
        let t = hold_tiles[(rng.next() % hold_tiles.len() as u64) as usize];
        let r = rng.next();
        pxs.push((t.0 * TILE + (r % TILE as u64) as usize) as i32);
        pys.push((t.1 * TILE + ((r >> 20) % TILE as u64) as usize) as i32);
    }
    let ptim = Tim::new(&taps_for(&pxs, &pys, &pgeom), &g.d);
    let pviews = g.views(false);
    let gpu_par: Vec<f32> = gpu::forward(&g, &pviews, &ptim, false)
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let cpu_planes: [cpu_ref::CpuPlane; 4] = [
        cpu_ref::CpuPlane::from(&planes[0]),
        cpu_ref::CpuPlane::from(&planes[1]),
        cpu_ref::CpuPlane::from(&planes[2]),
        cpu_ref::CpuPlane::from(&planes[3]),
    ];
    let rmlp = cpu_ref::ref_mlp(&mlp);
    let ux: Vec<u32> = pxs.iter().map(|x| *x as u32).collect();
    let uy: Vec<u32> = pys.iter().map(|x| *x as u32).collect();
    let cpu_par = cpu_ref::decode_ref(&cpu_planes, &rmlp, &ux, &uy);
    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;
    for i in 0..gpu_par.len() {
        let d = (gpu_par[i] - cpu_par[i]).abs() as f64;
        max_abs = max_abs.max(d);
        sum_abs += d;
    }
    println!(
        "   {BATCH} texels x 13 lanes: max |gpu-cpu| = {max_abs:.3e}, mean = {:.3e}",
        sum_abs / gpu_par.len() as f64
    );

    let mut cpu_sse = [0.0f64; 13];
    if !a.skip_cpu_psnr {
        let t0 = Instant::now();
        cpu_sse = cpu_ref::psnr_sse(&cpu_planes, &rmlp, &gt, 8);
        println!("   cpu full-mip decode + psnr: {:.1} s", t0.elapsed().as_secs_f64());
    }

    let ev_shipped = evaluate(&g, &pgeom, &gt, false);
    let mut parity_ok = max_abs < 1e-3;
    if !a.skip_cpu_psnr {
        let n = 4096.0 * 4096.0;
        let gps = ev_shipped[0].psnr();
        let mut cm = 0.0;
        let mut gm = 0.0;
        for l in 0..13 {
            let cps = 10.0 * (1.0 / (cpu_sse[l] / n).max(1e-12)).log10();
            cm += cps / 13.0;
            gm += gps[l] / 13.0;
            println!(
                "      lane {l:2} {:<7} cpu {cps:.3}  gpu {:.3}  delta {:+.3}",
                NAMES[l],
                gps[l],
                gps[l] - cps
            );
        }
        println!(
            "   PSNR vs tex_bin, whole mip 0: cpu {cm:.4} dB, gpu {gm:.4} dB, delta {:+.4} dB",
            gm - cm
        );
        if (gm - cm).abs() >= 0.01 {
            parity_ok = false;
        }
    }
    println!(
        "   PARITY: {}",
        if parity_ok { "PASS" } else { "FAIL (model does not match the HLSL reference)" }
    );
    if !parity_ok {
        println!("\nStopping: parity is the gate.");
        std::fs::write(
            &a.out,
            format!("# finetune-probe: PARITY FAILED\n\nmax abs error {max_abs:.3e}; see stdout.\n"),
        )
        .ok();
        stop_mon.store(true, Ordering::Relaxed);
        std::process::exit(2);
    }

    println!("\n== BC1 encoder self-check");
    let enc_note = encoder_check(&g, &planes, 0);
    println!("   {enc_note}");

    let ev_re0 = evaluate(&g, &pgeom, &gt, true);
    println!(
        "\n== step 0, latent re-encoded through real BC1: mean PSNR {:.3} dB (held-out {:.3})",
        ev_re0[0].mean(),
        ev_re0[2].mean()
    );

    let restore = |g: &mut Gpu, initial: &Vec<Vec<f32>>| {
        for i in 0..10 {
            g.load(i, &initial[i]);
            g.train[i] = true;
        }
    };

    if a.bench > 0 {
        restore(&mut g, &initial);
        let st = train(&mut g, &pgeom, &gt, 0.0, 42, a.lr, a.lr_mlp, "bench", a.bench, true);
        println!(
            "   {} steps in {:.2} s -> {:.1} ms/step, {:.1} steps/s",
            st.steps,
            st.seconds,
            st.seconds * 1000.0 / st.steps.max(1) as f64,
            st.steps as f64 / st.seconds
        );
        println!("   peak VRAM {:.2} GB", peak.load(Ordering::Relaxed) as f64 / 1e9);
        stop_mon.store(true, Ordering::Relaxed);
        return;
    }

    if a.steps > 0 {
        // The artifact run: a fixed number of MLP-only Adam steps, seeded, so the exported
        // weights are reproducible without a wall clock entering the result. The four latent
        // planes are frozen at Intel's shipped bytes, so the byte count does not move.
        restore(&mut g, &initial);
        for i in 0..4 {
            g.train[i] = false;
        }
        println!(
            "\n== artifact run: MLP only (shipped latent bytes), {} fixed steps, Adam lr {:.1e}, seed {MLP_SEED}, batch {BATCH_TEXELS}",
            a.steps, a.lr_mlp
        );
        let st = train(
            &mut g,
            &pgeom,
            &gt,
            0.0,
            MLP_SEED,
            a.lr,
            a.lr_mlp,
            "mlp-fixed",
            a.steps,
            false,
        );
        let q = evaluate(&g, &pgeom, &gt, false);
        println!(
            "   fixed-step run: {} steps in {:.1} s, loss {:.6} -> {:.6}, mean-of-lanes PSNR all {:.3} / held-out {:.3} dB",
            st.steps,
            st.seconds,
            st.first_loss,
            st.last_loss,
            q[0].mean(),
            q[2].mean()
        );

        let mut md = String::new();
        md.push_str("# finetune-probe: fixed-step MLP export\n\n");
        md.push_str(&format!("GPU: {name}. burn 0.22.1 + cubecl-hip (ROCm).\n\n"));
        md.push_str(&format!(
            "Intel's shipped `mlp_0.bin` continued-trained with Adam, MLP only, Intel's four BC1 latent planes untouched. {} steps, batch {}, Adam lr {:+.1e} on every MLP parameter, seed {}, no wall-clock cap, loss is MSE in linear space over the 13 lanes at mip 0.\n\n",
            st.steps, BATCH_TEXELS, a.lr_mlp, MLP_SEED
        ));
        md.push_str(&format!(
            "Wall clock {:.1} s ({:.1} steps/s). Mean-of-lanes PSNR vs `tex_bin`, mip 0: all {:.3} dB, held-out 25 % tiles {:.3} dB.\n",
            st.seconds,
            st.steps as f64 / st.seconds,
            q[0].mean(),
            q[2].mean()
        ));
        if let Some(path) = &a.save_mlp {
            let dims = [(13usize, 64usize), (64, 64), (64, 13)];
            let w = [
                g.read(gpu::P_W0),
                g.read(gpu::P_W1),
                g.read(gpu::P_W2),
            ];
            let b = [
                g.read(gpu::P_B0),
                g.read(gpu::P_B1),
                g.read(gpu::P_B2),
            ];
            let n = data::save_mlp(path, 3, 13, 1, dims, &w, &b);
            println!("   wrote {path} ({n} bytes, Intel mlp_0.bin container)");
            md.push_str(&format!(
                "\nExported `{path}` ({n} bytes, 13 -> 64 -> 64 -> 13, f32, Intel's `mlp_0.bin` container).\n"
            ));
        }
        std::fs::write(&a.out, &md).expect("write report");
        println!("wrote {}", a.out);
        stop_mon.store(true, Ordering::Relaxed);
        return;
    }

    struct Run {
        name: String,
        st: TrainStats,
        q: [EvalStat; 3],
        f: Option<[EvalStat; 3]>,
    }
    let mut runs: Vec<Run> = Vec::new();

    restore(&mut g, &initial);
    println!(
        "\n== training: all parameters, {:.0} min cap, lr latent {:.1e} / mlp {:.1e}",
        a.minutes, a.lr, a.lr_mlp
    );
    let st = train(&mut g, &pgeom, &gt, a.minutes * 60.0, 42, a.lr, a.lr_mlp, "main", 0, true);
    let q = evaluate(&g, &pgeom, &gt, true);
    let f = evaluate(&g, &pgeom, &gt, false);
    println!(
        "   main: {} steps, loss {:.6} -> {:.6}, PSNR all {:.3} / held-out {:.3} dB [BC1], {:.3} [float latent]",
        st.steps, st.first_loss, st.last_loss, q[0].mean(), q[2].mean(), f[0].mean()
    );
    runs.push(Run { name: "after training, all params (my BC1 latent)".into(), st, q, f: Some(f) });

    restore(&mut g, &initial);
    for i in 4..10 {
        g.train[i] = false;
    }
    println!("\n== control: latent only (MLP frozen), {:.0} min", a.ctrl_minutes);
    let st = train(&mut g, &pgeom, &gt, a.ctrl_minutes * 60.0, 4242, a.lr, a.lr_mlp, "latent", 0, true);
    let q = evaluate(&g, &pgeom, &gt, true);
    let f = evaluate(&g, &pgeom, &gt, false);
    println!(
        "   latent-only: {} steps, loss {:.6} -> {:.6}, PSNR all {:.3} / held-out {:.3} dB [BC1], {:.3} [float]",
        st.steps, st.first_loss, st.last_loss, q[0].mean(), q[2].mean(), f[0].mean()
    );
    runs.push(Run { name: "control: latent only, MLP frozen".into(), st, q, f: Some(f) });

    restore(&mut g, &initial);
    for i in 0..4 {
        g.train[i] = false;
    }
    println!("\n== control: MLP only (latent frozen), {:.0} min", a.ctrl_minutes);
    // MLP only: the latent is Intel's shipped BC1 bytes, so nothing is re-encoded here and the
    // quantiser stays out of the loop entirely. This row is directly comparable to `shipped`.
    let st = train(&mut g, &pgeom, &gt, a.ctrl_minutes * 60.0, 424242, a.lr, a.lr_mlp, "mlp", 0, false);
    let q = evaluate(&g, &pgeom, &gt, false);
    println!(
        "   mlp-only (shipped latent bytes, no re-encode): {} steps, loss {:.6} -> {:.6}, PSNR all {:.3} / held-out {:.3} dB",
        st.steps, st.first_loss, st.last_loss, q[0].mean(), q[2].mean()
    );
    runs.push(Run { name: "control: MLP only, Intel's latent bytes untouched".into(), st, q, f: None });

    stop_mon.store(true, Ordering::Relaxed);
    let peak_v = peak.load(Ordering::Relaxed);
    restore(&mut g, &initial);

    // ---- report
    let mut md = String::new();
    md.push_str("# finetune-probe - continuing Intel's shipped NTC network on an AMD GPU (burn/ROCm)\n\n");
    md.push_str(&format!("GPU: {name}. burn 0.22.1 + cubecl-hip (ROCm). Latent re-encoded through a real BC1 encoder, MLP weights fp16-quantised every step.\n\n"));
    md.push_str(&format!(
        "Held out: {} of {} 256x256 tiles (hash of tile coords), never sampled during training. Every PSNR is vs `tex_bin`, mip 0.\n\n",
        hold_tiles.len(),
        TILES * TILES
    ));
    md.push_str("## Per-lane PSNR, held-out texels (dB)\n\n| model |");
    for l in 0..13 {
        md.push_str(&format!(" {} |", NAMES[l]));
    }
    md.push_str(" mean |\n|---|");
    for _ in 0..13 {
        md.push_str("---|");
    }
    md.push_str("---|\n");
    md.push_str(&row("shipped (Intel bytes, Intel MLP)", &ev_shipped[2]));
    md.push_str(&row("step 0, my BC1 re-encode of the shipped latent", &ev_re0[2]));
    for r in &runs {
        md.push_str(&row(&r.name, &r.q[2]));
        if let Some(f) = &r.f {
            md.push_str(&row(&format!("  {} (float latent)", r.name), &f[2]));
        }
    }
    md.push_str("\n## Mean PSNR by texel set\n\n");
    md.push_str("| model | all | train (75%) | held out (25%) | steps | wall | loss first -> last |\n|---|---|---|---|---|---|---|\n");
    md.push_str(&format!(
        "| shipped | {:.3} | {:.3} | {:.3} | - | - | - |\n",
        ev_shipped[0].mean(),
        ev_shipped[1].mean(),
        ev_shipped[2].mean()
    ));
    md.push_str(&format!(
        "| step 0 re-encoded | {:.3} | {:.3} | {:.3} | - | - | - |\n",
        ev_re0[0].mean(),
        ev_re0[1].mean(),
        ev_re0[2].mean()
    ));
    for r in &runs {
        md.push_str(&format!(
            "| {} | {:.3} | {:.3} | {:.3} | {} | {:.0} s | {:.6} -> {:.6} |\n",
            r.name,
            r.q[0].mean(),
            r.q[1].mean(),
            r.q[2].mean(),
            r.st.steps,
            r.st.seconds,
            r.st.first_loss,
            r.st.last_loss
        ));
        if let Some(f) = &r.f {
            md.push_str(&format!(
                "|  (float latent, no BC1) | {:.3} | {:.3} | {:.3} | {} | | |\n",
                f[0].mean(),
                f[1].mean(),
                f[2].mean(),
                r.st.steps
            ));
        }
    }
    md.push_str(&format!(
        "\n## Time and memory\n\n- GPU: {name}\n- peak VRAM on the card during the run: {:.2} GB (whole card; {:.2} GB was already in use by the desktop when we started)\n- main run: {} steps in {:.0} s = {:.1} steps/s at batch {} (65536 texels)\n- latent parameters: {} ({:.1} M floats)\n",
        peak_v as f64 / 1e9,
        vram_base as f64 / 1e9,
        runs[0].st.steps,
        runs[0].st.seconds,
        runs[0].st.steps as f64 / runs[0].st.seconds,
        BATCH,
        npar,
        npar as f64 / 1e6
    ));
    md.push_str(&format!("\n## BC1 encoder check\n\n{enc_note}\n"));

    println!("\n===== REPORT =====\n{md}");
    std::fs::write(&a.out, &md).expect("write report");
    println!("wrote {}", a.out);
}
