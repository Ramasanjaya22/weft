#![allow(clippy::excessive_precision)]
//! CPU decode tests: accumulation-mode bounds and the 8-texel golden test.

use latent_texture::data::{michel_available, michel_dir};
use latent_texture::latent::{decode_tile_cpu, CpuMode, LatentSet};
use latent_texture::mlp::{Mlp, PAD};

fn load() -> Option<(LatentSet, Mlp)> {
    if !michel_available() {
        eprintln!("skipping: reference data missing (run tools/fetch-data.sh)");
        return None;
    }
    let dir = michel_dir().join("bc1_mip");
    let latents = LatentSet::open(&dir, 0).unwrap();
    let mlp = Mlp::open(dir.join("mlp_0.bin")).unwrap();
    Some((latents, mlp))
}

#[test]
fn cpu_f32_vs_f16_accumulation_bound() {
    let Some((latents, mlp)) = load() else { return };
    let f16_mlp = mlp.to_f16();
    let mips = latents.load_mips(0).unwrap();
    let tile = |mode| decode_tile_cpu(&mips, &mlp, &f16_mlp, 4096, 4096, 2048, 2048, 64, 64, mode);
    let exact = tile(CpuMode::F32);
    let wire = tile(CpuMode::F16WeightsF32Accum);
    let emul = tile(CpuMode::F16Accum);

    let max = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let e_wire = max(&exact, &wire);
    let e_emul = max(&exact, &emul);
    println!("CPU f32 vs f16-weights/f32-accum max |err| = {e_wire:.6}");
    println!("CPU f32 vs f16-accum (rounded every fma) max |err| = {e_emul:.6}");
    // The f16-rounded weights alone stay well inside the 1e-3 cross-path bar.
    assert!(e_wire < 1.0e-3, "f16 weight rounding error {e_wire}");
    // The upstream f16 accumulator is looser; this is the measured bound.
    assert!(e_emul < 1.0e-2, "f16 accumulator error {e_emul}");
}

/// Eight fixed texels. `lat` is the 13-lane latent vector the sampler produces
/// (12 latents + LOD 0). `expected` was produced by an independent scalar
/// implementation of the three layers from the same file, indexed as
/// `weight[input * out_dim + output]`, and is used only as a coarse guard;
/// the exact expectation is recomputed by `reference` below in f64.
const GOLDEN: [([f32; 13], [f32; 13]); 8] = [
    (
        [
            0.580392182,
            0.125490203,
            0.807843149,
            0.138562098,
            0.465359509,
            0.345098048,
            0.000000000,
            0.396078438,
            1.000000000,
            0.526470602,
            0.354411781,
            0.364460796,
            0.000000000,
        ],
        [
            0.883938491,
            0.310241252,
            0.188233480,
            0.061669707,
            0.561778069,
            0.290607452,
            0.881453931,
            0.290641814,
            0.536986113,
            0.452864021,
            0.975884199,
            0.378456146,
            -0.000732709,
        ],
    ),
    (
        [
            0.580392182,
            0.125490203,
            0.807843149,
            0.069281049,
            0.477777779,
            0.317647070,
            0.000000000,
            0.396078438,
            1.000000000,
            0.551960766,
            0.371732026,
            0.368545771,
            0.000000000,
        ],
        [
            0.886099696,
            0.300152779,
            0.183507174,
            0.059489809,
            0.563422740,
            0.358157456,
            0.883907497,
            0.358306885,
            0.542199910,
            0.447612286,
            0.981627226,
            0.355719328,
            -0.000731507,
        ],
    ),
    (
        [
            0.462745100,
            0.619607866,
            0.709803939,
            0.450980395,
            0.694771290,
            0.893464088,
            0.630147099,
            0.388235301,
            0.416421592,
            0.466666669,
            0.427450985,
            0.386274517,
            0.000000000,
        ],
        [
            0.612283587,
            0.334750533,
            0.209912211,
            0.099105142,
            0.603728473,
            -0.000490015,
            0.611181736,
            0.000204012,
            0.787207782,
            0.623045266,
            0.827233672,
            0.605592310,
            0.000286322,
        ],
    ),
    (
        [
            0.419607848,
            0.764705896,
            0.160784319,
            0.135294124,
            0.415686280,
            0.500980377,
            0.800571918,
            0.672549009,
            0.419771254,
            0.143137261,
            0.206617653,
            0.091911763,
            0.000000000,
        ],
        [
            0.111444339,
            0.173545092,
            0.094590440,
            0.053210914,
            0.507438123,
            -0.000631498,
            0.109767489,
            0.000244014,
            0.542650282,
            0.478292793,
            0.993068099,
            0.816232383,
            0.033892799,
        ],
    ),
    (
        [
            0.450980395,
            0.094117649,
            0.870588243,
            0.223529413,
            0.509803951,
            0.388235301,
            0.000000000,
            0.890196085,
            0.419607848,
            0.223529413,
            0.219607845,
            0.517647088,
            0.000000000,
        ],
        [
            0.913237691,
            0.210227862,
            0.076141596,
            -0.006984970,
            0.518164515,
            -0.001124683,
            0.912510097,
            -0.000362595,
            0.580827951,
            0.471020103,
            0.992413759,
            0.510550618,
            -0.000500594,
        ],
    ),
    (
        [
            0.581699371,
            0.528104603,
            0.580392182,
            0.435620934,
            0.798366010,
            0.483333349,
            0.176470593,
            0.523529410,
            0.305882365,
            0.220751643,
            0.194771245,
            0.304493487,
            0.000000000,
        ],
        [
            0.550380826,
            0.201635450,
            0.080869675,
            0.005482689,
            0.553335369,
            -0.001104924,
            0.549198866,
            -0.000368053,
            0.586622536,
            0.695020616,
            0.935544789,
            0.485175878,
            -0.000241463,
        ],
    ),
    (
        [
            0.647058845,
            0.203921571,
            0.678431392,
            0.676470637,
            0.424509823,
            0.361764729,
            0.485866010,
            0.594117641,
            0.630392194,
            0.995996714,
            0.414787591,
            0.837908506,
            0.000000000,
        ],
        [
            0.962969661,
            0.330175489,
            0.213612080,
            0.106962629,
            0.573444724,
            -0.000393946,
            0.962040007,
            -0.000080084,
            0.408503413,
            0.509856403,
            0.988359213,
            0.582253635,
            -0.000614790,
        ],
    ),
    (
        [
            0.409150332,
            0.811764717,
            0.345098048,
            0.807843149,
            0.535947740,
            0.263398707,
            0.557843149,
            0.464379102,
            0.562091529,
            0.327941179,
            0.575000048,
            0.028186275,
            0.000000000,
        ],
        [
            0.386549830,
            0.369404793,
            0.248493910,
            0.133856356,
            0.555085957,
            -0.000227855,
            0.384945095,
            -0.000129238,
            0.450367361,
            0.559249818,
            0.980394781,
            0.602876186,
            -0.000407547,
        ],
    ),
];

fn reference(mlp: &Mlp, input: &[f32; PAD]) -> [f32; 13] {
    // Hand-written triple loop over the padded weights, deliberately *not*
    // calling Mlp::decode_f32. `weights[input * out_dim + output]` is the only
    // layout assumption, and it is the one the HLSL scalar fallback uses.
    let mut h0 = vec![0.0f64; mlp.layers[0].out_dim];
    for x in 0..mlp.layers[0].out_dim {
        let mut acc = 0.0f64;
        for l in 0..mlp.layers[0].in_dim {
            acc += f64::from(input[l])
                * f64::from(mlp.layers[0].weights[l * mlp.layers[0].out_dim + x]);
        }
        acc += f64::from(mlp.layers[0].bias[x]);
        h0[x] = acc.max(0.0);
    }
    let mut h1 = vec![0.0f64; mlp.layers[1].out_dim];
    for x in 0..mlp.layers[1].out_dim {
        let mut acc = 0.0f64;
        for l in 0..mlp.layers[1].in_dim {
            acc += h0[l] * f64::from(mlp.layers[1].weights[l * mlp.layers[1].out_dim + x]);
        }
        acc += f64::from(mlp.layers[1].bias[x]);
        h1[x] = acc.max(0.0);
    }
    let mut out = [0.0f32; 13];
    for x in 0..13 {
        let mut acc = 0.0f64;
        for l in 0..mlp.layers[2].in_dim {
            acc += h1[l] * f64::from(mlp.layers[2].weights[l * mlp.layers[2].out_dim + x]);
        }
        acc += f64::from(mlp.layers[2].bias[x]);
        out[x] = acc as f32;
    }
    out
}

#[test]
fn golden_eight_texels() {
    let Some(_) = load() else { return };
    let dir = michel_dir().join("bc1_mip");
    let latents = LatentSet::open(&dir, 0).unwrap();
    let mlp = Mlp::open(dir.join("mlp_0.bin")).unwrap();
    let mips = latents.load_mips(0).unwrap();

    // The hard-coded latent vectors must match the sampler at the same texels.
    let texels = [
        (0u32, 0u32),
        (1, 0),
        (100, 200),
        (2048, 2048),
        (4095, 4095),
        (17, 4009),
        (3000, 1000),
        (1234, 3210),
    ];
    for (i, ((x, y), (golden_lat, _))) in texels.iter().zip(GOLDEN.iter()).enumerate() {
        let u = (*x as f32 + 0.5) / 4096.0;
        let v = (*y as f32 + 0.5) / 4096.0;
        let sampled = mips.sample(u, v);
        for c in 0..13 {
            assert!(
                (sampled[c] - golden_lat[c]).abs() < 2.0e-6,
                "texel {i} lane {c}: sampled {} vs golden {}",
                sampled[c],
                golden_lat[c]
            );
        }
    }

    let mut worst_ref = 0.0f32;
    let mut worst_expected = 0.0f32;
    for (i, (lat, expected)) in GOLDEN.iter().enumerate() {
        let mut input = [0.0f32; PAD];
        input[..13].copy_from_slice(lat);
        let mut got = [0.0f32; PAD];
        mlp.decode_f32(&input, &mut got);
        let want = reference(&mlp, &input);
        for c in 0..13 {
            worst_ref = worst_ref.max((got[c] - want[c]).abs());
            worst_expected = worst_expected.max((got[c] - expected[c]).abs());
        }
        println!(
            "golden texel {i}: out[0..4] = {:.6} {:.6} {:.6} {:.6}",
            got[0], got[1], got[2], got[3]
        );
    }
    println!("golden: max |decoder - in-test f64 reference| = {worst_ref:.8}");
    println!("golden: max |decoder - independent expected|    = {worst_expected:.8}");
    assert!(worst_ref < 2.0e-6, "layout/reference mismatch: {worst_ref}");
    // Independent values were accumulated in f64; f32 accumulation is within
    // a few ulps of them.
    assert!(
        worst_expected < 2.0e-5,
        "independent values disagree: {worst_expected}"
    );
}
