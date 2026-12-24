//! `weft tsnx`: pack a `.tsnc`, its sidecars and an NP03 plane into one `.tsncx`, inspect it, and
//! unpack it again.

use std::path::PathBuf;

use anyhow::{bail, ensure, Context, Result};
use clap::{Args, Subcommand};
use weft::tsnx::Weft;

use crate::bundle;

#[derive(Args)]
pub struct ContainerArgs {
    #[command(subcommand)]
    cmd: TsnxCmd,
}

#[derive(Subcommand)]
enum TsnxCmd {
    /// Write one `.tsncx` from a `.tsnc` (its `.channels` and `.dims` sidecars are picked up) and an optional NP03 plane.
    Pack {
        /// The `.tsnc` bundle.
        #[arg(long)]
        tsnc: PathBuf,
        /// NP03 plane from `weft normal-plane --method np03 --out`.
        #[arg(long)]
        plane: Option<PathBuf>,
        /// Output `.tsncx`.
        #[arg(long)]
        out: PathBuf,
    },
    /// Print the sections of a `.tsncx`.
    Info { file: PathBuf },
    /// Write the sections of a `.tsncx` back as `NAME.tsnc`, `.np`, `.channels` and `.dims`.
    Unpack {
        file: PathBuf,
        /// Output folder.
        #[arg(short, long)]
        out: PathBuf,
    },
}

pub fn run(args: ContainerArgs) -> Result<()> {
    match args.cmd {
        TsnxCmd::Pack { tsnc, plane, out } => {
            let l = bundle::load(&tsnc)?;
            ensure!(!l.is_container, "{} is already a .tsncx", tsnc.display());
            let plane = plane
                .map(|p| -> Result<Vec<u8>> {
                    let bytes =
                        std::fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
                    crate::normal_plane::validate_np03(&bytes)
                        .with_context(|| format!("{} is not a valid NP03 plane", p.display()))?;
                    Ok(bytes)
                })
                .transpose()?;
            let x = Weft {
                tsnc: l.tsnc_bytes,
                plane,
                channels: l.channels,
                dims: l.dims,
            };
            let bytes = x.to_bytes();
            std::fs::write(&out, &bytes).with_context(|| format!("writing {}", out.display()))?;
            let parts = x.tsnc.len() + x.plane.as_ref().map_or(0, Vec::len);
            println!(
                "wrote {} ({} bytes = {} tsnc + {} plane + {} container)",
                out.display(),
                bytes.len(),
                x.tsnc.len(),
                x.plane.as_ref().map_or(0, Vec::len),
                bytes.len() - parts
            );
        }
        TsnxCmd::Info { file } => {
            let l = bundle::load(&file)?;
            ensure!(l.is_container, "{} is not a .tsncx", file.display());
            println!("{}: {} bytes", file.display(), l.file_bytes);
            println!(
                "  TSNC {} bytes, {} outputs, latents {:?}",
                l.tsnc_bytes.len(),
                l.tsnc.output_channels(),
                l.tsnc.latents.iter().map(|x| x.width).collect::<Vec<_>>()
            );
            match &l.plane {
                Some(p) => println!(
                    "  NP03 {} bytes, {} levels",
                    p.len(),
                    crate::normal_plane::np03_level_ranges(p)?.len()
                ),
                None => println!("  NP03 none"),
            }
            println!(
                "  CHAN {}",
                l.channels
                    .as_ref()
                    .map_or("none".to_string(), |c| c.join(","))
            );
            println!(
                "  DIMS {}",
                l.dims
                    .map_or("none".to_string(), |(w, h)| format!("{w} {h}"))
            );
        }
        TsnxCmd::Unpack { file, out } => {
            let l = bundle::load(&file)?;
            if !l.is_container {
                bail!("{} is not a .tsncx", file.display());
            }
            let stem = file
                .file_stem()
                .and_then(|s| s.to_str())
                .context("file name")?;
            std::fs::create_dir_all(&out)?;
            std::fs::write(out.join(format!("{stem}.tsnc")), &l.tsnc_bytes)?;
            if let Some(p) = &l.plane {
                std::fs::write(out.join(format!("{stem}.np")), p)?;
            }
            if let Some(c) = &l.channels {
                std::fs::write(out.join(format!("{stem}.channels")), c.join(","))?;
            }
            if let Some((w, h)) = l.dims {
                std::fs::write(out.join(format!("{stem}.dims")), format!("{w} {h}\n"))?;
            }
            println!("unpacked {} into {}", file.display(), out.display());
        }
    }
    Ok(())
}
