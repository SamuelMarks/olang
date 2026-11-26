// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, and branch coverage for `olang-quality`.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs, StdFs};
use olang_quality::{
    coverage_audit::{
        VerifiedCoverageReport, audit_llvm_cov_summary_json, audit_llvm_cov_summary_str,
    },
    doc_audit::{audit_irdl_source, audit_python_source, audit_rust_source, audit_workspace_docs},
    hygiene::{
        audit_cargo_lock_bans, audit_rust_hygiene, audit_workspace_hygiene, verify_pre_push_blocker,
    },
    spdx::{audit_workspace_spdx, markdown_heading_slug},
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "quality_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Generic `Clone` helper avoiding `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned value.
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Resolves the repository root path from `CARGO_MANIFEST_DIR`.
///
/// # Returns
/// Borrowed repository root [`Path`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if parent directories are missing.
fn workspace_root() -> OlangResult<&'static Path> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "quality_coverage",
            message: String::from("missing workspace root"),
        })
}

/// Exercises `spdx.rs` across real workspace files and synthetic positive/negative cases.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn spdx_auditor_covers_all_branches_and_real_workspace() -> OlangResult<()> {
    check(markdown_heading_slug("not a heading").is_none(), "non-heading None")?;
    check(
        markdown_heading_slug("# -- Leading & Trailing --").as_deref()
            == Some("leading-trailing"),
        "leading dash slug",
    )?;
    check(
        markdown_heading_slug("### Deep & Shallow_Handlers --- ").as_deref()
            == Some("deep-shallow-handlers"),
        "heading slug normalization",
    )?;

    let real_count = audit_workspace_spdx(workspace_root()?, &StdFs)?;
    check(real_count >= 10, "real workspace SPDX audited")?;

    let mem = InMemoryFs::new();
    mem.write_bytes(Path::new("/r/.git/HEAD"), b"ref: refs/heads/main")?;
    mem.write_bytes(Path::new("/r/target/out"), b"bin")?;
    mem.write_bytes(Path::new("/r/.DS_Store"), b"mac")?;
    mem.write_bytes(Path::new("/r/Cargo.lock"), b"version = 4")?;
    mem.write_bytes(Path::new("/r/tests/lit.site.cfg.py"), b"# generated")?;
    mem.write_bytes(
        Path::new("/r/specs/01-lex.md"),
        br"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# Int Literals
",
    )?;
    mem.write_bytes(
        Path::new("/r/tests/lit/Lexer/Inputs/helper.ml"),
        br"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
let h = 1
",
    )?;
    mem.write_bytes(
        Path::new("/r/tests/lit/README.txt"),
        br"SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
note
",
    )?;
    mem.write_bytes(
        Path::new("/r/tests/conformance/01/ok.ml"),
        br"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(* SPEC: specs/01-lex.md#int-literals *)
",
    )?;
    check(audit_workspace_spdx(Path::new("/r"), &mem)? == 4, "virtual ok")?;

    let bad_cases: [(&str, &[u8]); 6] = [
        ("/r/bad.ml", b"(* SPDX-License-Identifier: LGPL-2.1-only *)"),
        ("/r/no.ml", b"let x = 1"),
        (
            "/r/tests/lit/a.ml",
            b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)",
        ),
        (
            "/r/tests/lit/a.ml",
            br"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(* SPEC: invalid_no_hash *)",
        ),
        (
            "/r/tests/lit/a.ml",
            br"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(* SPEC: specs/missing.md#sec *)",
        ),
        (
            "/r/tests/lit/a.mlir",
            br"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/01.md#missing",
        ),
    ];
    for &(path_str, payload) in &bad_cases {
        let vfs = InMemoryFs::new();
        vfs.write_bytes(
            Path::new("/r/specs/01.md"),
            br"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# Present Heading",
        )?;
        vfs.write_bytes(Path::new(path_str), payload)?;
        check(
            audit_workspace_spdx(Path::new("/r"), &vfs).is_err(),
            "invalid provenance rejected",
        )?;
    }

    let io_vfs = InMemoryFs::new();
    io_vfs.write_bytes(Path::new("/r/bad_utf8.txt"), &[0xFF_u8])?;
    check(
        audit_workspace_spdx(Path::new("/r"), &io_vfs).is_err(),
        "spdx read_to_string err",
    )?;
    io_vfs.inject_io_failure("/r");
    check(
        audit_workspace_spdx(Path::new("/r"), &io_vfs).is_err(),
        "spdx list_files err",
    )?;
    Ok(())
}

/// Exercises `coverage_audit.rs` across 100%, zero-total, and failing function/line/branch summaries.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn coverage_auditor_covers_all_branches() -> OlangResult<()> {
    let perfect_json = r#"{"data":[{"totals":{
        "functions":{"count":10,"covered":10},
        "lines":{"count":100,"covered":100},
        "branches":{"count":20,"covered":20,"notcovered":0}
    }}]}"#;
    let rep = audit_llvm_cov_summary_str("mem", perfect_json)?;
    let rep_zero = audit_llvm_cov_summary_str(
        "zero",
        r#"{"data":[{"totals":{
            "functions":{"count":0,"covered":0},
            "lines":{"count":0,"covered":0},
            "branches":{"count":0,"covered":0,"notcovered":0}
        }}]}"#,
    )?;
    check(
        rep == VerifiedCoverageReport {
            covered_functions: 10,
            covered_lines: 100,
            covered_branches: 20,
        } && rep == clone_val(&rep)
            && rep != rep_zero
            && !format!("{rep:?}").is_empty(),
        "VerifiedCoverageReport eq/debug",
    )?;

    let bad_jsons = [
        "not json",
        r#"{"data":[]}"#,
        r#"{"data":[{"totals":{"functions":{"count":5,"covered":4},"lines":{"count":0,"covered":0},"branches":{"count":0,"covered":0,"notcovered":0}}}]}"#,
        r#"{"data":[{"totals":{"functions":{"count":0,"covered":0},"lines":{"count":5,"covered":4},"branches":{"count":0,"covered":0,"notcovered":0}}}]}"#,
        r#"{"data":[{"totals":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":4,"covered":3,"notcovered":1}}}]}"#,
    ];
    for bad in &bad_jsons {
        check(
            audit_llvm_cov_summary_str("bad", bad).is_err(),
            "failing coverage json rejected",
        )?;
    }

    let mem = InMemoryFs::new();
    mem.write_bytes(Path::new("/cov.json"), perfect_json.as_bytes())?;
    check(
        audit_llvm_cov_summary_json(Path::new("/cov.json"), &mem)? == rep,
        "audit_llvm_cov_summary_json ok",
    )?;
    check(
        audit_llvm_cov_summary_json(Path::new("/missing.json"), &mem).is_err(),
        "missing cov file err",
    )?;
    Ok(())
}

/// Exercises `doc_audit.rs` on Rust AST constructs and the real `olang` workspace.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn rust_doc_auditor_covers_all_ast_branches_and_real_workspace() -> OlangResult<()> {
    let real_docs = audit_workspace_docs(workspace_root()?, &StdFs)?;
    check(real_docs >= 10, "real workspace 100% doc coverage verified")?;

    let valid_rs = r#"//! File doc.
#![path = "x"]
/// Mod doc.
#[doc = FOO]
#[doc = 1]
pub mod inner {
    /// External submod declaration without inline body.
    pub mod sub;
    /// Type alias.
    pub type Alias = u32;
    /// Const doc.
    pub const C: u32 = 1;
    /// Tuple struct.
    pub struct Tup(u32);
    /// Trait doc.
    pub trait Tr {
        /// Associated type.
        type Out;
        /// Method doc.
        /// # Arguments
        /// * `x` - input.
        /// # Errors
        /// Err.
        fn run(&self, x: u32, (_a, _b): (u8, u8), _ignored: u8) -> Result<u32, ()>;
    }
    impl Tup {
        /// Inherent const.
        pub const K: u32 = 2;
        /// Method doc.
        pub fn noop(&self) {}
        type PrivAssoc = u8;
    }
}
"#;
    audit_rust_source(Path::new("ok.rs"), valid_rs)?;

    let invalid_rust_cases = [
        "fn syntax_err(",
        "pub fn no_file_doc() {}",
        r"//! File.
pub struct Undoc;",
        r"//! File.
/// S.
pub struct S { pub f: u8 }",
        r"//! File.
pub fn undoc_fn() {}",
        r"//! File.
/// F.
pub fn f(x: u8) {}",
        r"//! File.
/// F.
/// # Arguments
/// * `other` - wrong.
pub fn f(x: u8) {}",
        r"//! File.
/// F.
pub fn f() -> OlangResult<()> { loop {} }",
        r"//! File.
/// F.
pub fn f() -> Result<(), u8> { Ok(()) }",
        r"//! File.
pub mod m {}",
        r"//! File.
/// M.
pub mod m { pub struct S; }",
        r"//! File.
pub enum E { A }",
        r"//! File.
/// E.
pub enum E { A }",
        r"//! File.
/// E.
pub enum E {
    /// V.
    V { x: u8 }
}",
        r"//! File.
pub trait T {}",
        r"//! File.
/// T.
pub trait T { fn m(); }",
        r"//! File.
/// S.
pub struct S;
impl S { pub fn m() {} }",
        r"//! File.
/// S.
pub struct S;
impl S { pub const K: u8 = 1; }",
        r"//! File.
pub type A = u8;",
        r"//! File.
pub const C: u8 = 0;",
    ];
    for snippet in &invalid_rust_cases {
        check(
            audit_rust_source(Path::new("bad.rs"), snippet).is_err(),
            "undocumented rust snippet rejected",
        )?;
    }
    Ok(())
}

/// Exercises `doc_audit.rs` on Python (`lit.cfg.py`), IRDL (`*.irdl.mlir`), and virtual workspace walk.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn python_and_irdl_doc_auditors_cover_all_branches() -> OlangResult<()> {
    let valid_py = r#"
# SPDX
"""Module doc."""
def helper():
    """Fn doc."""
    return 1
class C:
    """Class doc."""
    pass
"#;
    audit_python_source(Path::new("lit.cfg.py"), valid_py)?;
    check(
        audit_python_source(Path::new("bad.py"), "x = 1").is_err(),
        "py missing module doc",
    )?;
    check(
        audit_python_source(
            Path::new("bad2.py"),
            r#""""Mod."""
def f():
    return 1
"#,
        )
        .is_err(),
        "py missing fn doc",
    )?;

    let valid_irdl = r"//===--- hloml ---===//
/// Dialect.
irdl.dialect @hloml {
  /// Type.
  irdl.type @int
  /// Op.
  irdl.operation @add
}
";
    audit_irdl_source(Path::new("d.irdl.mlir"), valid_irdl)?;
    check(
        audit_irdl_source(Path::new("b.irdl.mlir"), "irdl.dialect @x {}").is_err(),
        "irdl missing banner",
    )?;
    check(
        audit_irdl_source(
            Path::new("b2.irdl.mlir"),
            r"//===---
irdl.dialect @x {}",
        )
        .is_err(),
        "irdl missing entity doc",
    )?;

    let mem = InMemoryFs::new();
    mem.write_bytes(Path::new("/w/.git/x.rs"), b"bad")?;
    mem.write_bytes(Path::new("/w/target/x.rs"), b"bad")?;
    mem.write_bytes(Path::new("/w/tests/lit.site.cfg.py"), b"bad")?;
    mem.write_bytes(Path::new("/w/README.md"), b"# hi")?;
    mem.write_bytes(Path::new("/w/a.rs"), b"//! File doc.
")?;
    mem.write_bytes(Path::new("/w/tests/lit.cfg.py"), valid_py.as_bytes())?;
    mem.write_bytes(Path::new("/w/dialects/d.irdl.mlir"), valid_irdl.as_bytes())?;
    check(
        audit_workspace_docs(Path::new("/w"), &mem)? == 3,
        "virtual workspace docs",
    )?;
    for &(bad_path, bad_bytes) in &[
        ("/e/a.rs", b"pub fn x() {}".as_slice()),
        ("/e/a.py", b"x = 1".as_slice()),
        ("/e/a.irdl.mlir", b"irdl.dialect @x {}".as_slice()),
        ("/e/u.rs", &[0xFF_u8]),
        ("/e/u.py", &[0xFF_u8]),
        ("/e/u.irdl.mlir", &[0xFF_u8]),
    ] {
        let efs = InMemoryFs::new();
        efs.write_bytes(Path::new(bad_path), bad_bytes)?;
        check(audit_workspace_docs(Path::new("/e"), &efs).is_err(), "ws doc err")?;
    }
    let ffs = InMemoryFs::new();
    ffs.inject_io_failure("/e");
    check(audit_workspace_docs(Path::new("/e"), &ffs).is_err(), "ws list err")?;
    Ok(())
}

/// Exercises `hygiene.rs` across token-stream checks, `Cargo.lock` bans, `pre-push`, and real workspace.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn hygiene_auditor_covers_all_branches_and_real_workspace() -> OlangResult<()> {
    let real_rs = audit_workspace_hygiene(workspace_root()?, &StdFs)?;
    check(real_rs >= 10, "real workspace hygiene clean")?;

    audit_rust_hygiene(
        Path::new("clean.rs"),
        r#"#![forbid(missing_docs)] #[derive(Debug)] pub fn ok() { let _s = "x.unwrap() panic!()"; let _ = 1.max(2); }"#,
    )?;
    audit_rust_hygiene(
        Path::new("tokens.rs"),
        "#[] #(a) #!(a) #!x #x #- panic+1 panic x Box+1 Box>+1 Box<+1> Box<u8> Box",
    )?;

    let bad_hygiene_cases = [
        "fn unclosed_delim(",
        "#[allow(dead_code)] fn f() {}",
        "#![coverage(off)] fn f() {}",
        "fn f() { let _ = Some(1).unwrap(); }",
        r#"fn f() { let _ = Some(1).expect("msg"); }"#,
        r#"fn f() { panic!("boom"); }"#,
        "fn f() { todo!(); }",
        "fn f() { unimplemented!(); }",
        "fn f() { unreachable!(); }",
        "fn f() -> Box<dyn std::error::Error> { loop {} }",
    ];
    for snippet in &bad_hygiene_cases {
        check(
            audit_rust_hygiene(Path::new("dirty.rs"), snippet).is_err(),
            "dirty snippet rejected",
        )?;
    }

    let mem = InMemoryFs::new();
    check(
        verify_pre_push_blocker(Path::new("/r"), &mem).is_err(),
        "missing pre-push rejected",
    )?;
    mem.write_bytes(Path::new("/r/.git/hooks/pre-push"), b"exit 0")?;
    check(
        verify_pre_push_blocker(Path::new("/r"), &mem).is_err(),
        "non-executable pre-push rejected",
    )?;
    mem.set_executable(Path::new("/r/.git/hooks/pre-push"))?;
    check(
        verify_pre_push_blocker(Path::new("/r"), &mem).is_err(),
        "exit 0 pre-push rejected",
    )?;
    mem.write_bytes(Path::new("/r/.git/hooks/pre-push"), b"exit 1")?;
    verify_pre_push_blocker(Path::new("/r"), &mem)?;

    mem.write_bytes(Path::new("/r/Cargo.lock"), b"not valid toml = =")?;
    check(
        audit_cargo_lock_bans(Path::new("/r/Cargo.lock"), &mem).is_err(),
        "invalid Cargo.lock rejected",
    )?;
    mem.write_bytes(
        Path::new("/r/Cargo.lock"),
        br#"[[package]]
name = "anyhow"
version = "1.0.0"
"#,
    )?;
    check(
        audit_cargo_lock_bans(Path::new("/r/Cargo.lock"), &mem).is_err(),
        "banned anyhow in Cargo.lock rejected",
    )?;
    mem.write_bytes(
        Path::new("/r/Cargo.lock"),
        br#"[[package]]
name = "olang-bad"
version = "0.1.0"
dependencies = ["thiserror 2.0.0"]
"#,
    )?;
    check(
        audit_cargo_lock_bans(Path::new("/r/Cargo.lock"), &mem).is_err(),
        "first-party olang crate depending on thiserror rejected",
    )?;
    mem.write_bytes(
        Path::new("/r/Cargo.lock"),
        br#"[[package]]
name = "derive_more"
version = "2.1.1"
"#,
    )?;
    mem.write_bytes(Path::new("/r/.git/ignored.rs"), b"fn x() { panic!(); }")?;
    mem.write_bytes(Path::new("/r/target/ignored.rs"), b"fn x() { panic!(); }")?;
    mem.write_bytes(Path::new("/r/README.md"), b"# clean")?;
    mem.write_bytes(Path::new("/r/src/lib.rs"), b"//! Doc.")?;
    check(
        audit_workspace_hygiene(Path::new("/r"), &mem)? == 1,
        "virtual workspace hygiene",
    )?;
    Ok(())
}

/// Exercises `audit_workspace_hygiene` I/O and failure propagation paths.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn hygiene_workspace_error_propagation_covers_all_regions() -> OlangResult<()> {
    let hfs = InMemoryFs::new();
    check(
        audit_workspace_hygiene(Path::new("/h"), &hfs).is_err(),
        "ws hygiene missing hook",
    )?;
    hfs.write_bytes(Path::new("/h/.git/hooks/pre-push"), &[0xFF_u8])?;
    hfs.set_executable(Path::new("/h/.git/hooks/pre-push"))?;
    check(
        verify_pre_push_blocker(Path::new("/h"), &hfs).is_err(),
        "hook read utf8 err",
    )?;
    hfs.write_bytes(Path::new("/h/.git/hooks/pre-push"), b"exit 1")?;
    check(
        audit_workspace_hygiene(Path::new("/h"), &hfs).is_err(),
        "ws hygiene missing Cargo.lock",
    )?;
    hfs.write_bytes(Path::new("/h/Cargo.lock"), b"version = 4")?;
    hfs.write_bytes(Path::new("/h/src/bad.rs"), b"fn f() { panic!(); }")?;
    check(
        audit_workspace_hygiene(Path::new("/h"), &hfs).is_err(),
        "ws hygiene bad rs",
    )?;
    hfs.write_bytes(Path::new("/h/src/bad.rs"), &[0xFF_u8])?;
    check(
        audit_workspace_hygiene(Path::new("/h"), &hfs).is_err(),
        "ws hygiene utf8 rs",
    )?;

    let lock_only = InMemoryFs::new();
    lock_only.write_bytes(Path::new("/l/.git/hooks/pre-push"), b"exit 1")?;
    lock_only.set_executable(Path::new("/l/.git/hooks/pre-push"))?;
    lock_only.write_bytes(Path::new("/l/Cargo.lock"), b"version = 4")?;
    lock_only.inject_io_failure("/l");
    check(
        audit_workspace_hygiene(Path::new("/l"), &lock_only).is_err(),
        "ws hygiene list err",
    )?;
    Ok(())
}
