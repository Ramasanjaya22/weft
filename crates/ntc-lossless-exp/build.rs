fn main() {
    println!("cargo:rerun-if-changed=vendor/bc_crunch/bc_crunch.c");
    println!("cargo:rerun-if-changed=vendor/bc_crunch/bc_crunch.h");
    cc::Build::new()
        .file("vendor/bc_crunch/bc_crunch.c")
        .include("vendor/bc_crunch")
        .opt_level(3)
        .warnings(false)
        .compile("bc_crunch");
    #[cfg(target_os = "linux")]
    println!("cargo:rustc-link-lib=m");
}
