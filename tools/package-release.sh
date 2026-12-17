#!/usr/bin/env bash
# Linux x86_64 release tarball: rdtx CLI, C ABI shared library + header, quickstart, license.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
NAME="rdna-latent-${VERSION}-linux-x86_64"
cargo build --release -p rdna-latent-cli -p rdna-latent-ffi
rm -rf "dist/${NAME}" && mkdir -p "dist/${NAME}"
cp target/release/rdtx "dist/${NAME}/"
cp target/release/librdna_latent_ffi.so "dist/${NAME}/"
cp crates/rdna-latent-ffi/include/rdna_latent.h "dist/${NAME}/"
cp slice/README.md "dist/${NAME}/QUICKSTART-slice.md"
cp LICENSE NOTICE "dist/${NAME}/"
tar -C dist -czf "dist/${NAME}.tar.gz" "${NAME}"
(cd dist && sha256sum "${NAME}.tar.gz" > "${NAME}.tar.gz.sha256")
ls -lh "dist/${NAME}.tar.gz" "dist/${NAME}.tar.gz.sha256"
