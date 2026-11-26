// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Pure-Rust Flang-inspired `llvm-lit` semantic, symbol, module-interface, and config drivers.
//!
//! Replaces LLVM Flang's Python helper scripts (`test_errors.py`, `test_symbols.py`,
//! `test_modfile.py`) with strongly typed, 100% branch-tested Rust modules.

/// `.ocmi` compiled interface signature roundtrip verifier (`check-cmi`).
pub mod check_cmi;
/// Inline `ERROR:` / `WARNING:` / `ORACLE-REJECT` directive verifier (`check-errors`).
pub mod check_errors;
/// Lexical/type/effect symbol dump verifier (`check-symbols`).
pub mod check_symbols;
/// Nested OCaml comment and raw-string-aware comment extractor.
pub mod comment_lexer;
/// `tests/lit.site.cfg.py` generator with binary existence validation.
pub mod lit_config;
