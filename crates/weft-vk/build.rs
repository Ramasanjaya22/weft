//! Build the GLSL compute shaders with `glslc` when it is installed, and fall
//! back to the committed SPIR-V blobs otherwise. A machine without `glslc`
//! still builds; a machine with `glslc` gets a loud failure if a shader breaks.

use std::path::PathBuf;
use std::process::Command;

const SHADER_LIST: &str = include_str!("shaders.list");

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    // <source.comp> <output.spv> [glslc defines...], shared with tools/build-spirv.sh.
    let shaders: Vec<(&str, &str, Vec<&str>)> = SHADER_LIST
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| {
            let mut parts = line.split_whitespace();
            let src = parts.next().expect("shaders.list: missing source");
            let dst = parts.next().expect("shaders.list: missing output");
            (src, dst, parts.collect())
        })
        .collect();

    println!("cargo:rerun-if-changed=shaders.list");
    println!("cargo:rerun-if-env-changed=WEFT_FORCE_SPIRV_FALLBACK");

    let glslc_available = std::env::var_os("WEFT_FORCE_SPIRV_FALLBACK").is_none()
        && Command::new("glslc")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);

    for (src, dst, defines) in &shaders {
        println!("cargo:rerun-if-changed=shaders/{src}");
        println!("cargo:rerun-if-changed=spirv/{dst}");
        let out_path = out.join(dst);
        if glslc_available {
            let status = Command::new("glslc")
                .args(["--target-env=vulkan1.3", "-fshader-stage=compute"])
                .args(defines)
                .arg(manifest.join("shaders").join(src))
                .arg("-o")
                .arg(&out_path)
                .status()
                .expect("failed to run glslc");
            assert!(status.success(), "glslc failed for {dst}");
        } else {
            std::fs::copy(manifest.join("spirv").join(dst), &out_path)
                .unwrap_or_else(|e| panic!("cannot copy committed SPIR-V {dst}: {e}"));
        }
    }
}
