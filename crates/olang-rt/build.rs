// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Cargo build script for `olang-rt` configuring ELF dynamic symbol export on Linux test targets.

/// Emits `-Wl,--export-dynamic` for Linux integration test binaries so `dlopen`-loaded C FFI
/// conformance stubs resolve in-process `caml_*` runtime symbols from `.dynsym`.
fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo::rustc-link-arg-tests=-Wl,--export-dynamic");
    }
}
