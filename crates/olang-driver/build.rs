// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Cargo build script for `olang-driver` configuring a `16 MiB` PE stack reserve on Windows MSVC.

/// Emits `/STACK:16777216` (`16 MiB`) on Windows MSVC so debug and `llvm-cov`-instrumented builds
/// of `olang.exe`, `olang-mklib.exe`, and integration test binaries do not overflow Windows's
/// `1 MiB` default `IMAGE_OPTIONAL_HEADER64.SizeOfStackReserve` while compiling `stdlib`.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo::rustc-link-arg=/STACK:16777216");
    }
}
