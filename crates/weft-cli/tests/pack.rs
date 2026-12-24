//! End-to-end CLI test for `weft pack` / `weft unpack`: the binary must round-trip real
//! files byte for byte and fail cleanly on bad input.
//!
//! The 4K corpus test only runs when `/tmp/bench_corpus_4k` exists on the machine.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_weft")
}

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("weft-pack-{tag}-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn vector() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../conformance/vector.tsncx")
}

#[test]
fn pack_unpack_cli_round_trips_the_conformance_vector() {
    let dir = temp_dir("vector");
    let input = vector();
    let packed = dir.join("vector.weftp");
    let restored = dir.join("vector.restored.tsncx");

    let pack = Command::new(bin())
        .args(["pack", "--level", "3"])
        .arg(&input)
        .arg("--out")
        .arg(&packed)
        .output()
        .expect("run weft pack");
    assert!(
        pack.status.success(),
        "pack failed: {}",
        String::from_utf8_lossy(&pack.stderr)
    );
    let packed_bytes = fs::read(&packed).unwrap();
    assert!(packed_bytes.starts_with(b"WPKD"));
    assert!(String::from_utf8_lossy(&pack.stdout).contains("packed"));

    let unpack = Command::new(bin())
        .arg("unpack")
        .arg(&packed)
        .arg("--out")
        .arg(&restored)
        .output()
        .expect("run weft unpack");
    assert!(
        unpack.status.success(),
        "unpack failed: {}",
        String::from_utf8_lossy(&unpack.stderr)
    );
    assert_eq!(fs::read(&input).unwrap(), fs::read(&restored).unwrap());
    assert!(String::from_utf8_lossy(&unpack.stdout).contains("sha256"));

    fs::remove_dir_all(&dir).ok();
}

#[test]
fn pack_unpack_cli_defaults_and_error_paths() {
    let dir = temp_dir("defaults");
    let input = dir.join("vector.tsncx");
    fs::copy(vector(), &input).unwrap();

    // Default output path: INPUT with extension replaced by .weftp / .unpacked.
    let pack = Command::new(bin())
        .args(["pack", "--level", "1"])
        .arg(&input)
        .output()
        .unwrap();
    assert!(
        pack.status.success(),
        "{}",
        String::from_utf8_lossy(&pack.stderr)
    );
    let packed = dir.join("vector.weftp");
    assert!(packed.is_file(), "default packed path not written");

    let unpack = Command::new(bin())
        .arg("unpack")
        .arg(&packed)
        .output()
        .unwrap();
    assert!(
        unpack.status.success(),
        "{}",
        String::from_utf8_lossy(&unpack.stderr)
    );
    let unpacked = dir.join("vector.unpacked");
    assert_eq!(
        fs::read(&input).unwrap(),
        fs::read(&unpacked).unwrap(),
        "default unpack path"
    );

    // Truncated packed file must fail cleanly with a non-zero exit and no output file.
    let trunc = dir.join("trunc.weftp");
    let bytes = fs::read(&packed).unwrap();
    fs::write(&trunc, &bytes[..bytes.len() / 2]).unwrap();
    let bad_out = dir.join("should-not-exist.tsncx");
    let fail = Command::new(bin())
        .arg("unpack")
        .arg(&trunc)
        .arg("--out")
        .arg(&bad_out)
        .output()
        .unwrap();
    assert!(
        !fail.status.success(),
        "truncated packed file must be rejected"
    );
    assert!(
        !bad_out.exists(),
        "no output may be written on a rejected pack"
    );

    // Packing a file that is neither .weft nor .tsnc must fail cleanly too.
    let junk = dir.join("junk.weft");
    fs::write(&junk, b"definitely not a weft file").unwrap();
    let fail = Command::new(bin())
        .args(["pack", "--level", "1"])
        .arg(&junk)
        .arg("--out")
        .arg(dir.join("junk.weftp"))
        .output()
        .unwrap();
    assert!(!fail.status.success(), "junk input must be rejected");

    fs::remove_dir_all(&dir).ok();
}

/// Integration run on the real 4K corpus when it is present on this machine.
#[test]
fn pack_unpack_cli_round_trips_a_real_4k_weft_if_present() {
    let corpus = Path::new("/tmp/bench_corpus_4k");
    let Ok(entries) = fs::read_dir(corpus) else {
        weft::data::skip_test(&format!("{} is not present", corpus.display()));
        return;
    };
    let Some(file) = entries
        .filter_map(|e| e.ok())
        .map(|e| {
            e.path()
                .join(format!("{}.weft", e.file_name().to_string_lossy()))
        })
        .find(|p| p.is_file())
    else {
        weft::data::skip_test(&format!("no .weft under {}", corpus.display()));
        return;
    };
    let dir = temp_dir("4k");
    let packed = dir.join("material.weftp");
    let restored = dir.join("material.weft");
    let pack = Command::new(bin())
        .args(["pack", "--level", "3"])
        .arg(&file)
        .arg("--out")
        .arg(&packed)
        .output()
        .unwrap();
    assert!(
        pack.status.success(),
        "pack failed: {}",
        String::from_utf8_lossy(&pack.stderr)
    );
    assert!(
        fs::metadata(&packed).unwrap().len() < fs::metadata(&file).unwrap().len(),
        "packed 4K .weft must shrink"
    );
    let unpack = Command::new(bin())
        .arg("unpack")
        .arg(&packed)
        .arg("--out")
        .arg(&restored)
        .output()
        .unwrap();
    assert!(
        unpack.status.success(),
        "unpack failed: {}",
        String::from_utf8_lossy(&unpack.stderr)
    );
    assert_eq!(
        fs::read(&file).unwrap(),
        fs::read(&restored).unwrap(),
        "4K .weft byte for byte"
    );
    fs::remove_dir_all(&dir).ok();
}
