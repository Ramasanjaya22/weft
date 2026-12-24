//! Locating the reference data set.
//!
//! Every test and CLI path resolves the data directory the same way:
//! `$WEFT_DATA` (or the old `$WEFT_DATA`) first, then `./data`, then\n//! `<workspace>/data`. The files stay
//! out of git; `tools/fetch-data.sh` clones the upstream sample and pulls the
//! LFS assets.

use std::path::{Path, PathBuf};

/// Root that contains `models/michel/...`.
pub fn data_dir() -> PathBuf {
    if let Some(v) = std::env::var_os("WEFT_DATA").or_else(|| std::env::var_os("NTC_DATA")) {
        return PathBuf::from(v);
    }
    let cwd = Path::new("data");
    if cwd.is_dir() {
        return cwd.to_path_buf();
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data")
}

/// `data_dir()/models/michel`, the directory of the michel reference set.
pub fn michel_dir() -> PathBuf {
    data_dir().join("models/michel")
}

/// True when the michel set (latent + mlp + one uncompressed file) is present.
pub fn michel_available() -> bool {
    let d = michel_dir();
    d.join("bc1_mip/mlp_0.bin").is_file()
        && d.join("bc1_mip/tex0_0.bc1").is_file()
        && d.join("bc1_mip/tex1_0.bc1").is_file()
        && d.join("bc1_mip/tex2_0.bc1").is_file()
        && d.join("bc1_mip/tex3_0.bc1").is_file()
}

/// True when the five uncompressed material textures are present.
pub fn uncompressed_available() -> bool {
    let d = michel_dir().join("uncompressed");
    (0..5).all(|i| d.join(format!("tex{i}.tex_bin")).is_file())
}

/// True when the five BC6H baseline textures are present.
pub fn bc6_available() -> bool {
    let d = michel_dir().join("bc6");
    (0..5).all(|i| d.join(format!("tex{i}.bc6")).is_file())
}

/// Intel TSNC's `tests/data/test1.tsnc`, fetched by `tools/fetch-tsnc.sh`.
pub fn tsnc_fixture() -> PathBuf {
    data_dir().join("tsnc/test1.tsnc")
}

/// Reports that a test cannot run because a GPU, reference data or a corpus is missing.
///
/// The caller returns afterwards, which the test harness counts as a pass. Set
/// `WEFT_NO_SKIP=1` to turn every such skip into a failure.
#[doc(hidden)]
pub fn skip_test(reason: &str) {
    if std::env::var_os("WEFT_NO_SKIP").is_some_and(|v| v == "1") {
        panic!("WEFT_NO_SKIP=1 but the test cannot run: {reason}");
    }
    eprintln!("skipping: {reason}");
}
