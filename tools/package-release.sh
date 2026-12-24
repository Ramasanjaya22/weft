#!/usr/bin/env bash
# Linux x86_64 release tarball: weft CLI, C ABI shared library + header, quickstart, license.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)
NAME="weft-${VERSION}-linux-x86_64"
cargo build --release -p weft-cli -p weft-ffi
rm -rf "dist/${NAME}" && mkdir -p "dist/${NAME}"
cp target/release/weft "dist/${NAME}/"
cp target/release/libweft_ffi.so "dist/${NAME}/"
cp crates/weft-ffi/include/weft.h "dist/${NAME}/"
cp slice/README.md "dist/${NAME}/QUICKSTART-slice.md"
cp LICENSE NOTICE README.md "dist/${NAME}/"
cp -r conformance "dist/${NAME}/"
tar -C dist -czf "dist/${NAME}.tar.gz" "${NAME}"
(cd dist && sha256sum "${NAME}.tar.gz" > "${NAME}.tar.gz.sha256")
ls -lh "dist/${NAME}.tar.gz" "dist/${NAME}.tar.gz.sha256"
