//! `weft godot-export`: write the decoded-network inputs for the Godot vertical slice in one flat
//! file (`RLGK`). It contains f32 weights, the BC1 latent block stream, the mip mapping table and
//! channel names, so the engine compute shader needs no parser and no f16 support.

use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Args;

#[derive(Args)]
pub struct GodotExportArgs {
    /// Input `.tsnc` or `.tsncx`.
    input: PathBuf,
    /// Output `NAME.rlgk`.
    out: PathBuf,
}

fn w32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
fn wf(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn run(args: GodotExportArgs) -> Result<()> {
    let loaded = crate::bundle::load(&args.input)
        .with_context(|| format!("reading {}", args.input.display()))?;
    let tsnc = &loaded.tsnc;
    let n_mips = tsnc.latents[0].n_mips;
    let mut out = Vec::new();
    out.extend_from_slice(b"RLGK");
    w32(&mut out, 1);
    w32(&mut out, tsnc.latents[0].width);
    w32(&mut out, n_mips);
    w32(&mut out, tsnc.layers[0].width);
    w32(&mut out, tsnc.layers[2].width);
    w32(&mut out, tsnc.activation.code() as u32);
    w32(&mut out, tsnc.latents.len() as u32);
    let names = loaded.channels.unwrap_or_default().join(",");
    w32(&mut out, names.len() as u32);
    out.extend_from_slice(names.as_bytes());

    // Network weights as f32: bias[rows], then weights[in][rows].
    for layer in &tsnc.layers {
        w32(&mut out, layer.width);
        w32(&mut out, layer.height);
        for r in 0..layer.width as usize {
            wf(&mut out, f32::from(layer.bias[r]));
        }
        for c in 0..layer.height as usize {
            for r in 0..layer.width as usize {
                wf(&mut out, f32::from(layer.weight(r, c)));
            }
        }
    }

    // Latent-mip table and data offsets (in 16-byte BC1 blocks).
    let mut base = 0u32;
    for latent in &tsnc.latents {
        w32(&mut out, latent.width);
        w32(&mut out, latent.height);
        w32(&mut out, latent.n_mips);
        let mut off = 0u32;
        for m in 0..n_mips {
            if m < latent.n_mips {
                let (w, h, blocks) = latent.mip(m).expect("mip in range");
                w32(&mut out, base + off);
                w32(&mut out, w);
                w32(&mut out, h);
                off += (blocks.len() / 8) as u32;
            } else {
                w32(&mut out, 0);
                w32(&mut out, 0);
                w32(&mut out, 0);
            }
        }
        base += (latent.data.len() / 8) as u32;
    }
    // Output-mip -> (low latent mip, high latent mip, blend).
    for level in 0..n_mips {
        for i in 0..tsnc.latents.len() {
            let (low, high, blend) = tsnc.latent_mips(i, level);
            w32(&mut out, low);
            w32(&mut out, high);
            wf(&mut out, blend);
        }
    }
    for latent in &tsnc.latents {
        out.extend_from_slice(&latent.data);
    }
    if let Some(dir) = args.out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(&args.out, &out)?;
    println!(
        "wrote {} ({} bytes, {} latent blocks, {} mips, channels {})",
        args.out.display(),
        out.len(),
        base,
        n_mips,
        names
    );
    Ok(())
}
