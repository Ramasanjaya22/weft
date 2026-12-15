//! Build the GLSL compute shaders with `glslc` when it is installed, and fall
//! back to the committed SPIR-V blobs otherwise. A machine without `glslc`
//! still builds; a machine with `glslc` gets a loud failure if a shader breaks.

use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let shaders = [
        ("decode.comp", "decode.spv"),
        ("decode_coopmat.comp", "decode_coopmat.spv"),
        ("decode_coopmat32.comp", "decode_coopmat32.spv"),
        ("decode_coopmat32_wide.comp", "decode_coopmat32_wide.spv"),
        ("pack.comp", "pack.spv"),
    ];

    let glslc_available = std::env::var_os("NTC_FORCE_SPIRV_FALLBACK").is_none()
        && Command::new("glslc")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);

    for (src, dst) in shaders {
        println!("cargo:rerun-if-changed=shaders/{src}");
        println!("cargo:rerun-if-changed=spirv/{dst}");
        let out_path = out.join(dst);
        if glslc_available {
            let status = Command::new("glslc")
                .args(["--target-env=vulkan1.3", "-fshader-stage=compute"])
                .arg(manifest.join("shaders").join(src))
                .arg("-o")
                .arg(&out_path)
                .status()
                .expect("failed to run glslc");
            assert!(status.success(), "glslc failed for {src}");
        } else {
            std::fs::copy(manifest.join("spirv").join(dst), &out_path)
                .unwrap_or_else(|e| panic!("cannot copy committed SPIR-V {dst}: {e}"));
        }
    }
}
