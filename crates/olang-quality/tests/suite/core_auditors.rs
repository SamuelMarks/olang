// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, and branch coverage for `olang-quality`.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs, StdFs};
use olang_quality::{
    WorkspacePathClass, classify_repo_rel_path,
    coverage_audit::{
        CoverageSummaryMetrics, VerifiedCoverageReport, audit_llvm_cov_summary_json,
        audit_llvm_cov_summary_str, compute_basis_points, measure_llvm_cov_summary_json,
        measure_llvm_cov_summary_str,
    },
    doc_audit::{
        audit_c_header_source, audit_irdl_source, audit_js_ts_module_source,
        audit_ocaml_unit_source, audit_powershell_source, audit_python_source, audit_rust_source,
        audit_wat_source, audit_wit_source, audit_workspace_docs, is_js_or_ts_module,
        is_stdlib_ocaml_unit,
    },
    hygiene::{audit_cargo_lock_bans, audit_rust_hygiene, audit_workspace_hygiene},
    normalize_repo_rel_path,
    shields::{
        DocCoverageMetrics, ShieldKind, format_basis_points, measure_workspace_doc_coverage,
        render_shield_markdown, shield_color, update_readme_doc_shield, update_readme_test_shield,
        upsert_shield_in_markdown,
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
    check(
        markdown_heading_slug("not a heading").is_none()
            && markdown_heading_slug("# -- Leading & Trailing --").as_deref()
                == Some("leading-trailing")
            && markdown_heading_slug("### Deep & Shallow_Handlers --- ").as_deref()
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
    mem.write_bytes(Path::new("/r/REPLY1.md"), b"scratch draft")?;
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
    mem.write_bytes(
        Path::new("/r/crates/olang-rt/include/caml/mlvalues.h"),
        b"/* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception */\n",
    )?;
    check(
        audit_workspace_spdx(Path::new("/r"), &mem)? == 5,
        "virtual ok",
    )?;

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

    check(
        compute_basis_points(50, 100) == 5_000 && compute_basis_points(0, 0) == 10_000,
        "compute_basis_points cases",
    )?;
    let partial_json = r#"{"data":[{"totals":{
        "functions":{"count":10,"covered":9},
        "lines":{"count":100,"covered":85},
        "branches":{"count":20,"covered":15,"notcovered":5}
    }}]}"#;
    let measured = measure_llvm_cov_summary_str("partial", partial_json)?;
    let perfect_metrics = measure_llvm_cov_summary_json(Path::new("/cov.json"), &mem)?;
    check(
        measured
            == CoverageSummaryMetrics {
                functions_bps: 9_000,
                lines_bps: 8_500,
                branches_bps: 7_500,
                overall_bps: 7_500,
            }
            && measured == clone_val(&measured)
            && measured != perfect_metrics
            && perfect_metrics.overall_bps == 10_000
            && !format!("{measured:?}").is_empty(),
        "CoverageSummaryMetrics values and traits",
    )?;
    check(
        measure_llvm_cov_summary_str("bad", "not json").is_err()
            && measure_llvm_cov_summary_str("empty", r#"{"data":[]}"#).is_err()
            && measure_llvm_cov_summary_json(Path::new("/missing.json"), &mem).is_err(),
        "measure_llvm_cov errors",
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
        /// # Returns
        /// Computed `u32`.
        /// # Errors
        /// Err.
        fn run(&self, x: u32, (_a, _b): (u8, u8), _ignored: u8) -> Result<u32, ()>;
    }
    impl Tup {
        /// Inherent const.
        pub const K: u32 = 2;
        /// Method doc.
        pub fn noop(&self) {}
        /// Explicit unit return doc.
        pub fn explicit_unit(&self) -> () {}
        /// Diverging return doc.
        pub fn diverges(&self) -> ! { loop {} }
        /// Fallible unit return via `OlangResult<()>`.
        /// # Errors
        /// Never fails in synthetic snippet.
        pub fn fallible_olang_unit(&self) -> OlangResult<()> { loop {} }
        /// Fallible unit return via `Result<(), u8>`.
        /// # Errors
        /// Never fails in synthetic snippet.
        pub fn fallible_std_unit(&self) -> Result<(), u8> { Ok(()) }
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
pub fn f() -> u8 { 0 }",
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
    mem.write_bytes(
        Path::new("/w/a.rs"),
        b"//! File doc.
",
    )?;
    mem.write_bytes(Path::new("/w/tests/lit.cfg.py"), valid_py.as_bytes())?;
    mem.write_bytes(Path::new("/w/dialects/d.irdl.mlir"), valid_irdl.as_bytes())?;
    mem.write_bytes(
        Path::new("/w/crates/olang-rt/include/caml/mlvalues.h"),
        b"//===--- mlvalues.h ---===//\n",
    )?;
    mem.write_bytes(
        Path::new("/w/crates/olang-rt/include/caml/alloc.h"),
        b"/** Alloc doc. */\n",
    )?;
    mem.write_bytes(Path::new("/w/stdlib/stdlib.mli"), b"(** Stdlib sig. *)\n")?;
    mem.write_bytes(Path::new("/w/stdlib/stdlib.ml"), b"(** Stdlib impl. *)\n")?;
    mem.write_bytes(Path::new("/w/stdlib/NOTES.txt"), b"notes\n")?;
    check(
        is_stdlib_ocaml_unit("stdlib/a.ml")
            && is_stdlib_ocaml_unit("stdlib/a.mli")
            && !is_stdlib_ocaml_unit("stdlib/NOTES.txt")
            && !is_stdlib_ocaml_unit("tests/a.ml"),
        "is_stdlib_ocaml_unit branches",
    )?;
    check(
        audit_c_header_source(Path::new("bad.h"), "typedef long value;").is_err()
            && audit_ocaml_unit_source(Path::new("stdlib/bad.ml"), "let x = 1").is_err(),
        "c header and ocaml unit negative checks",
    )?;
    check(
        audit_workspace_docs(Path::new("/w"), &mem)? == 7,
        "virtual workspace docs",
    )
}

/// Exercises `audit_workspace_docs` failure and UTF-8 error propagation across all file kinds.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn doc_auditor_workspace_errors_cover_all_branches() -> OlangResult<()> {
    for &(bad_path, bad_bytes) in &[
        ("/e/a.rs", b"pub fn x() {}".as_slice()),
        ("/e/a.py", b"x = 1".as_slice()),
        ("/e/a.ps1", b"$x = 1".as_slice()),
        ("/e/a.irdl.mlir", b"irdl.dialect @x {}".as_slice()),
        ("/e/a.h", b"int x;".as_slice()),
        ("/e/stdlib/a.ml", b"let x = 1".as_slice()),
        ("/e/a.mjs", b"export const X = 1;".as_slice()),
        ("/e/a.wat", b"(module)".as_slice()),
        ("/e/a.wit", b"package a:b;".as_slice()),
        ("/e/u.rs", &[0xFF_u8]),
        ("/e/u.py", &[0xFF_u8]),
        ("/e/u.ps1", &[0xFF_u8]),
        ("/e/u.irdl.mlir", &[0xFF_u8]),
        ("/e/u.h", &[0xFF_u8]),
        ("/e/stdlib/u.ml", &[0xFF_u8]),
        ("/e/u.mjs", &[0xFF_u8]),
        ("/e/u.wat", &[0xFF_u8]),
        ("/e/u.wit", &[0xFF_u8]),
    ] {
        let efs = InMemoryFs::new();
        efs.write_bytes(Path::new(bad_path), bad_bytes)?;
        check(
            audit_workspace_docs(Path::new("/e"), &efs).is_err(),
            "ws doc err",
        )?;
    }
    let ffs = InMemoryFs::new();
    ffs.inject_io_failure("/e");
    check(
        audit_workspace_docs(Path::new("/e"), &ffs).is_err(),
        "ws list err",
    )?;
    Ok(())
}

/// Exercises `hygiene.rs` across token-stream checks, `Cargo.lock` bans, and real workspace.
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
        "fn f() { let _ = dbg!(1); }",
        "fn f() -> Box<dyn std::error::Error> { loop {} }",
    ];
    for snippet in &bad_hygiene_cases {
        check(
            audit_rust_hygiene(Path::new("dirty.rs"), snippet).is_err(),
            "dirty snippet rejected",
        )?;
    }

    let mem = InMemoryFs::new();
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
version = "0.0.1"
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
    lock_only.write_bytes(Path::new("/l/Cargo.lock"), b"version = 4")?;
    lock_only.inject_io_failure("/l");
    check(
        audit_workspace_hygiene(Path::new("/l"), &lock_only).is_err(),
        "ws hygiene list err",
    )?;
    Ok(())
}

/// Read-succeeding, write-failing [`FsPort`] decorator used to test `README.md` write error branches.
#[derive(Debug)]
struct ReadOkWriteFailFs<'a> {
    /// Backing [`InMemoryFs`] supplying read and directory enumeration calls.
    inner: &'a InMemoryFs,
}

impl FsPort for ReadOkWriteFailFs<'_> {
    fn read_to_string(&self, path: &Path) -> OlangResult<String> {
        self.inner.read_to_string(path)
    }

    fn read_bytes(&self, path: &Path) -> OlangResult<Vec<u8>> {
        self.inner.read_bytes(path)
    }

    fn write_bytes(&self, path: &Path, _bytes: &[u8]) -> OlangResult<()> {
        Err(OlangError::io(
            path,
            std::io::Error::other("simulated write failure"),
        ))
    }

    fn remove_file(&self, path: &Path) -> OlangResult<()> {
        self.inner.remove_file(path)
    }

    fn create_dir_all(&self, dir: &Path) -> OlangResult<()> {
        self.inner.create_dir_all(dir)
    }

    fn remove_dir_all(&self, dir: &Path) -> OlangResult<()> {
        self.inner.remove_dir_all(dir)
    }

    fn list_files_recursive(&self, root: &Path) -> OlangResult<Vec<PathBuf>> {
        self.inner.list_files_recursive(root)
    }

    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }

    fn set_executable(&self, path: &Path) -> OlangResult<()> {
        self.inner.set_executable(path)
    }

    fn is_executable(&self, path: &Path) -> bool {
        self.inner.is_executable(path)
    }

    fn file_stat(&self, path: &Path) -> OlangResult<olang_ports::fs::FileStatMetadata> {
        self.inner.file_stat(path)
    }
}

/// Exercises `shields.rs` formatting, color selection, and Markdown badge insertion/replacement branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn shields_formatting_and_markdown_upsert_cover_all_branches() -> OlangResult<()> {
    let dk = ShieldKind::DocCoverage;
    let tk = ShieldKind::TestCoverage;
    check(
        dk == clone_val(&dk)
            && dk != tk
            && dk.alt_label() == "doc coverage"
            && tk.alt_label() == "test coverage"
            && dk.badge_key() == "doc_coverage"
            && tk.badge_key() == "test_coverage"
            && !format!("{dk:?}{tk:?}").is_empty(),
        "ShieldKind traits and labels",
    )?;
    check(
        format_basis_points(10_000) == "100%"
            && format_basis_points(12_000) == "100%"
            && format_basis_points(9_875) == "98.75%"
            && shield_color(10_000) == "brightgreen"
            && shield_color(9_500) == "green"
            && shield_color(8_000) == "yellow"
            && shield_color(5_000) == "red"
            && render_shield_markdown(dk, 10_000)
                == "![doc coverage](https://img.shields.io/badge/doc_coverage-100%25-brightgreen)"
            && render_shield_markdown(tk, 9_850)
                == "![test coverage](https://img.shields.io/badge/test_coverage-98.50%25-green)",
        "shield formatting and color tiers",
    )?;

    let base_md = "<!-- SPDX -->\n\n# Olang\n\nBody.\n";
    let with_doc = upsert_shield_in_markdown(base_md, dk, 9_000);
    let with_both = upsert_shield_in_markdown(&with_doc, tk, 10_000);
    let updated_doc = upsert_shield_in_markdown(&with_both, dk, 10_000);
    check(
        updated_doc.contains("doc_coverage-100%25-brightgreen")
            && updated_doc.contains("test_coverage-100%25-brightgreen"),
        "insert after heading + sibling insert + in-place update",
    )?;

    let test_only = upsert_shield_in_markdown(base_md, tk, 8_000);
    let doc_before_test = upsert_shield_in_markdown(&test_only, dk, 10_000);
    check(
        doc_before_test.find("doc_coverage") < doc_before_test.find("test_coverage"),
        "doc shield inserted before existing test shield",
    )?;

    let unclosed = "# H\n![doc coverage](https://img.shields.io/badge/doc_coverage-broken\n";
    check(
        upsert_shield_in_markdown(unclosed, dk, 10_000).contains("doc_coverage-100%25-brightgreen"),
        "malformed unclosed shield handled cleanly",
    )?;
    let headless = "Plain paragraph without heading\n";
    check(
        upsert_shield_in_markdown(headless, tk, 5_000).contains("test_coverage-50%25-red"),
        "headless markdown appends shield",
    )
}

/// Exercises `shields.rs` workspace measurement, `README.md` file updates, idempotency, and I/O errors.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn shields_workspace_updaters_and_errors_cover_all_branches() -> OlangResult<()> {
    let mem = InMemoryFs::new();
    mem.write_bytes(Path::new("/w/.git/skip.rs"), b"fn x() {}")?;
    mem.write_bytes(Path::new("/w/target/skip.rs"), b"fn x() {}")?;
    mem.write_bytes(Path::new("/w/tests/lit.site.cfg.py"), b"x = 1")?;
    mem.write_bytes(Path::new("/w/README.md"), b"<!-- SPDX -->\n\n# Olang\n")?;
    mem.write_bytes(Path::new("/w/src/ok.rs"), b"//! Doc.\n")?;
    mem.write_bytes(Path::new("/w/src/bad.rs"), b"fn undoc() {}\n")?;
    mem.write_bytes(Path::new("/w/tests/ok.py"), b"\"\"\"Doc.\"\"\"\n")?;
    mem.write_bytes(Path::new("/w/tests/bad.py"), b"x = 1\n")?;
    mem.write_bytes(
        Path::new("/w/dialects/ok.irdl.mlir"),
        b"//===--- ok ---===//\n/// D.\nirdl.dialect @d {}\n",
    )?;
    mem.write_bytes(
        Path::new("/w/dialects/bad.irdl.mlir"),
        b"irdl.dialect @d {}\n",
    )?;
    mem.write_bytes(Path::new("/w/include/ok.h"), b"/** Doc. */\n")?;
    mem.write_bytes(Path::new("/w/include/bad.h"), b"int x;\n")?;
    mem.write_bytes(Path::new("/w/stdlib/ok.ml"), b"(** Doc. *)\n")?;
    mem.write_bytes(Path::new("/w/stdlib/bad.mli"), b"val x : int\n")?;
    mem.write_bytes(
        Path::new("/w/cov.json"),
        br#"{"data":[{"totals":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":1,"covered":1,"notcovered":0}}}]}"#,
    )?;

    let doc_m = update_readme_doc_shield(Path::new("/w"), &mem)?;
    let doc_m2 = update_readme_doc_shield(Path::new("/w"), &mem)?;
    let test_m = update_readme_test_shield(Path::new("/w"), Path::new("/w/cov.json"), &mem)?;
    let test_m2 = update_readme_test_shield(Path::new("/w"), Path::new("/w/cov.json"), &mem)?;
    check(
        doc_m
            == DocCoverageMetrics {
                compliant_files: 5,
                total_files: 10,
                percent_bps: 5_000,
            }
            && doc_m == clone_val(&doc_m)
            && doc_m == doc_m2
            && test_m == test_m2
            && !format!("{doc_m:?}").is_empty(),
        "doc and test shield updates + idempotent re-runs",
    )?;

    let wf_mem = InMemoryFs::new();
    wf_mem.write_bytes(Path::new("/wf/README.md"), b"# Title\n")?;
    wf_mem.write_bytes(
        Path::new("/wf/cov.json"),
        br#"{"data":[{"totals":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":1,"covered":1,"notcovered":0}}}]}"#,
    )?;
    wf_mem.write_bytes(Path::new("/wf/tmp.txt"), b"x")?;
    let wf = ReadOkWriteFailFs { inner: &wf_mem };
    wf.remove_file(Path::new("/wf/tmp.txt"))?;
    wf.create_dir_all(Path::new("/wf/sub"))?;
    wf.set_executable(Path::new("/wf/README.md"))?;
    check(
        !format!("{wf:?}").is_empty()
            && wf.exists(Path::new("/wf/README.md"))
            && wf.is_executable(Path::new("/wf/README.md"))
            && !wf.read_bytes(Path::new("/wf/README.md"))?.is_empty(),
        "ReadOkWriteFailFs delegated methods",
    )?;
    wf.remove_dir_all(Path::new("/wf/sub"))?;
    check(
        update_readme_doc_shield(Path::new("/wf"), &wf).is_err()
            && update_readme_test_shield(Path::new("/wf"), Path::new("/wf/cov.json"), &wf).is_err(),
        "write_bytes failures propagated",
    )
}

/// Exercises `shields.rs` missing-file, UTF-8, and directory-listing error propagation branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn shields_missing_and_utf8_errors_cover_all_branches() -> OlangResult<()> {
    let err_fs = InMemoryFs::new();
    check(
        update_readme_doc_shield(Path::new("/empty"), &err_fs).is_err()
            && update_readme_test_shield(
                Path::new("/empty"),
                Path::new("/empty/cov.json"),
                &err_fs,
            )
            .is_err(),
        "missing README / cov.json propagated",
    )?;
    err_fs.write_bytes(Path::new("/empty/cov.json"), perfect_cov_bytes())?;
    check(
        update_readme_test_shield(Path::new("/empty"), Path::new("/empty/cov.json"), &err_fs)
            .is_err(),
        "missing README after valid cov.json propagated",
    )?;

    for bad_file in [
        "/f/a.rs",
        "/f/b.py",
        "/f/b2.ps1",
        "/f/c.irdl.mlir",
        "/f/d.h",
        "/f/stdlib/e.ml",
        "/f/g.mjs",
        "/f/h.wat",
        "/f/i.wit",
    ] {
        let ffs = InMemoryFs::new();
        ffs.write_bytes(Path::new(bad_file), &[0xFF_u8])?;
        check(
            measure_workspace_doc_coverage(Path::new("/f"), &ffs).is_err(),
            "utf8 read failure per doc source kind",
        )?;
    }
    let lfs = InMemoryFs::new();
    lfs.inject_io_failure("/f");
    let lfs2 = InMemoryFs::new();
    lfs2.inject_io_failure("/f");
    check(
        measure_workspace_doc_coverage(Path::new("/f"), &lfs).is_err()
            && update_readme_doc_shield(Path::new("/f"), &lfs2).is_err(),
        "list_files failure propagated",
    )
}

/// Returns a minimal valid 100% `llvm-cov` summary JSON byte slice for unit tests.
///
/// # Returns
/// Static JSON byte slice.
const fn perfect_cov_bytes() -> &'static [u8] {
    br#"{"data":[{"totals":{"functions":{"count":1,"covered":1},"lines":{"count":1,"covered":1},"branches":{"count":1,"covered":1,"notcovered":0}}}]}"#
}

/// Exercises Windows backslash (`\`) path normalization and PowerShell `.ps1` doc auditing across all auditors.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn windows_backslash_paths_and_powershell_doc_audits_cover_all_branches() -> OlangResult<()> {
    check(
        normalize_repo_rel_path(Path::new(r".\crates\olang-rt\src\lib.rs"))
            == "crates/olang-rt/src/lib.rs"
            && normalize_repo_rel_path(Path::new(r".git\objects\pack\a.pack"))
                == ".git/objects/pack/a.pack"
            && is_stdlib_ocaml_unit(r"stdlib\stdlib.ml")
            && !is_stdlib_ocaml_unit(r"crates\stdlib.ml"),
        "normalize_repo_rel_path and backslash stdlib check",
    )?;

    audit_powershell_source(
        Path::new("run.ps1"),
        "#!/usr/bin/env pwsh\n# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n# Benchmark runner.\n$x = 1\n",
    )?;
    audit_powershell_source(
        Path::new("block.ps1"),
        "# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n<# PowerShell block doc #>\n$x = 1\n",
    )?;
    check(
        audit_powershell_source(
            Path::new("undoc.ps1"),
            "#!/usr/bin/env pwsh\n# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n#\n$x = 1\n",
        )
        .is_err(),
        "undocumented PowerShell script rejected",
    )?;

    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new(r"/win/.git\objects\pack\a.pack"), &[0xFF_u8])?;
    vfs.write_bytes(
        Path::new(r"/win/target\debug\build\out.rs"),
        b"fn bad() { panic!(); }",
    )?;
    vfs.write_bytes(
        Path::new(r"/win/tests\lit.site.cfg.py"),
        b"# generated without spdx or docstring",
    )?;
    vfs.write_bytes(
        Path::new("/win/Cargo.lock"),
        b"[[package]]\nname = \"derive_more\"\nversion = \"2.1.1\"\n",
    )?;
    vfs.write_bytes(
        Path::new("/win/specs/01.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n# Win Spec\n",
    )?;
    vfs.write_bytes(
        Path::new(r"/win/tests\lit\OML\Inputs\helper.mlir"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n",
    )?;
    vfs.write_bytes(
        Path::new(r"/win/tests\conformance\01\t.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)\n(* SPEC: specs/01.md#win-spec *)\n",
    )?;
    vfs.write_bytes(
        Path::new(r"/win/crates\olang-rt\src\lib.rs"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n//! Crate doc.\n",
    )?;
    vfs.write_bytes(
        Path::new(r"/win/stdlib\stdlib.ml"),
        b"(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)\n(** Stdlib doc. *)\n",
    )?;
    vfs.write_bytes(
        Path::new(r"/win/benchmarks\run_benchmarks.ps1"),
        b"# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n# Windows benchmark launcher.\n",
    )?;

    let spdx_n = audit_workspace_spdx(Path::new("/win"), &vfs)?;
    let hyg_n = audit_workspace_hygiene(Path::new("/win"), &vfs)?;
    let doc_n = audit_workspace_docs(Path::new("/win"), &vfs)?;
    let shield_m = measure_workspace_doc_coverage(Path::new("/win"), &vfs)?;
    vfs.write_bytes(
        Path::new(r"/win/benchmarks\bad.ps1"),
        b"# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n$x = 1\n",
    )?;
    let shield_partial = measure_workspace_doc_coverage(Path::new("/win"), &vfs)?;
    check(
        spdx_n == 6
            && hyg_n == 1
            && doc_n == 3
            && shield_m.percent_bps == 10_000
            && shield_partial.compliant_files == 3
            && shield_partial.total_files == 4,
        "Windows backslash paths audited cleanly across spdx, hygiene, doc_audit, and shields",
    )
}

/// Exercises [`WorkspacePathClass`] and [`classify_repo_rel_path`] across tool caches and PGO profiles.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn workspace_path_classification_covers_all_branches() -> OlangResult<()> {
    let cls_src = classify_repo_rel_path(Path::new(".cargo/config.toml"));
    let cls_eph = classify_repo_rel_path(Path::new(r".ruff_cache\.gitignore"));
    let cls_exm = classify_repo_rel_path(Path::new("Cargo.lock"));
    check(
        cls_src == WorkspacePathClass::AuditableSource
            && cls_eph == WorkspacePathClass::EphemeralArtifact
            && cls_exm == WorkspacePathClass::SpdxExemptMetadata
            && cls_src == clone_val(&cls_src)
            && cls_src != cls_eph
            && cls_eph != cls_exm
            && !format!("{cls_src:?}{cls_eph:?}{cls_exm:?}").is_empty()
            && !cls_src.is_ephemeral()
            && !cls_exm.is_ephemeral()
            && cls_eph.is_ephemeral()
            && !cls_src.is_spdx_ignored()
            && cls_eph.is_spdx_ignored()
            && cls_exm.is_spdx_ignored()
            && classify_repo_rel_path(Path::new("REPLY5.md"))
                == WorkspacePathClass::SpdxExemptMetadata
            && classify_repo_rel_path(Path::new("pgo.PROFRAW"))
                == WorkspacePathClass::EphemeralArtifact
            && classify_repo_rel_path(Path::new("pgo.PROFDATA"))
                == WorkspacePathClass::EphemeralArtifact,
        "WorkspacePathClass traits, predicates, and path classification",
    )?;

    let vfs = InMemoryFs::new();
    vfs.write_bytes(Path::new("/c/.ruff_cache/.gitignore"), b"# ruff\n*\n")?;
    vfs.write_bytes(Path::new("/c/.ruff_cache/0.16.1/blob"), &[0xFF_u8])?;
    vfs.write_bytes(Path::new("/c/tests/__pycache__/lit.pyc"), &[0xFF_u8])?;
    vfs.write_bytes(Path::new("/c/.pytest_cache/bad.py"), b"x = 1\n")?;
    vfs.write_bytes(Path::new("/c/.mypy_cache/bad.rs"), b"fn f() { panic!(); }")?;
    vfs.write_bytes(Path::new("/c/default_1.profraw"), &[0xFF_u8])?;
    vfs.write_bytes(Path::new("/c/merged.profdata"), &[0xFF_u8])?;
    vfs.write_bytes(Path::new("/c/.coverage"), &[0xFF_u8])?;
    vfs.write_bytes(Path::new("/c/Cargo.lock"), b"version = 4\n")?;
    vfs.write_bytes(
        Path::new("/c/src/lib.rs"),
        b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n//! Clean crate.\n",
    )?;
    check(
        audit_workspace_spdx(Path::new("/c"), &vfs)? == 1
            && audit_workspace_docs(Path::new("/c"), &vfs)? == 1
            && audit_workspace_hygiene(Path::new("/c"), &vfs)? == 1
            && measure_workspace_doc_coverage(Path::new("/c"), &vfs)?.percent_bps == 10_000,
        "ephemeral caches and profiles ignored across spdx, doc_audit, hygiene, and shields",
    )
}

/// Exercises `.mjs`, `.js`, `.d.ts`, and `.ts` `JSDoc`/`TSDoc` auditing across valid and invalid exports.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn js_and_ts_module_doc_auditors_cover_all_branches() -> OlangResult<()> {
    check(
        is_js_or_ts_module("sdk/olang.mjs")
            && is_js_or_ts_module("sdk/olang.js")
            && is_js_or_ts_module("sdk/olang.d.ts")
            && is_js_or_ts_module("sdk/olang.ts")
            && !is_js_or_ts_module("sdk/olang.wasm"),
        "is_js_or_ts_module extension predicates",
    )?;

    let valid_mjs = r"/* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception */
/**
 * Browser ES module wrapper for olang-frontend.wasm.
 */

/** Exported constant version string. */
export const VERSION = '0.0.2';

/**
 * Frontend class wrapper.
 */
export class OlangFrontend {}

/**
 * Runs a side-effecting reset without returning a value.
 * @param this - ignored receiver.
 * @param _unused - ignored underscore parameter.
 * @param {object} opts - reset configuration.
 */
export function resetState(this, _unused, opts = { a: [1, 2] }) {
  if (!opts) {
    return ;
  }
  const inner = { ok: true };
}

/**
 * Multi-line async factory returning an instance.
 * @param {string} wasmUrl - URL of the wasm binary.
 * @param {(msg: string) => void} onLog - logger callback.
 * @param {...string} flags - extra flags.
 * @returns {Promise<OlangFrontend>} instantiated frontend.
 */
export async function createFrontend(
  wasmUrl,
  onLog,
  ...flags
) {
  if (flags.length > 0) {
    onLog(wasmUrl);
  }
  return new OlangFrontend();
}

export { OlangFrontend as DefaultFrontend };
";
    audit_js_ts_module_source(Path::new("olang.mjs"), valid_mjs)?;

    let valid_dts = r"/* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception */
/** Single-line module TSDoc header. */
/** Result record interface. */
export interface CheckResult { ok: boolean; }
/** Diagnostic severity union. */
export type Severity = 'error' | 'warning';
/** Disposes resources synchronously. */
export declare function dispose(): void;
/** Flushes async state. */
export declare async function flushAsync(): Promise<void>;
/**
 * Checks OCaml source code.
 * @param $src - UTF-8 OCaml source string.
 * @param opts - generic map option.
 * @return {CheckResult} structured diagnostics.
 */
export declare function $check_source<T>(
  $src: string,
  opts?: Map<string, Array<T>>,
): CheckResult;
/**
 * Invokes a typed callback.
 * @param cb - nested arrow callback.
 */
export declare function runWithCallback
  (cb: (a: number) => void): void;
/** Void declaration before another export without braces. */
export declare function bareDecl()
/** Exported flag after bareDecl. */
export const READY: boolean = true;
";
    audit_js_ts_module_source(Path::new("olang.d.ts"), valid_dts)?;

    let bad_js_cases = [
        "export const NO_MOD_DOC = 1;",
        "/** Mod. */\n\nexport const UNDOC = 1;",
        "/** Mod. */\n/** Fn. */\nexport function () {}",
        "/** Mod. */\n/** Fn. */\nexport function unclosed(\n  x",
        "/** Mod. */\n/** Fn. @param other - wrong. */\nexport function f(x) {}",
        "/** Mod. */\n/** Fn. @param x - ok. */\nexport function f(x) {\n  return x;\n}",
        "/** Mod. */\n/** Fn. @param x - ok. */\nexport declare function f(x: number): number;",
    ];
    for snippet in &bad_js_cases {
        check(
            audit_js_ts_module_source(Path::new("bad.mjs"), snippet).is_err(),
            "invalid JS/TS JSDoc rejected",
        )?;
    }
    Ok(())
}

/// Exercises `.wat`, `.wit`, and `.wat` `SPEC:` provenance auditing across valid and invalid inputs.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn wat_and_wit_doc_and_spec_auditors_cover_all_branches() -> OlangResult<()> {
    let valid_wat = r#";; SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
;;===--- sample.wat ---===;;
;; Top-level WebAssembly module.
(module
  (func $internal_helper (param i32) (result i32)
    local.get 0)
  ;; Exported 64-bit addition entrypoint.
  (func $add (export "add") (param i64 i64) (result i64)
    local.get 0
    local.get 1
    i64.add)
)
"#;
    audit_wat_source(Path::new("sample.wat"), valid_wat)?;
    for bad_wat in [
        "(module)",
        ";;===--- banner ---===;;\n\n(module)",
        ";;===--- banner ---===;;\n;; Mod.\n(module\n\n  (func (export \"f\"))\n)",
        "(module)\n;;===--- banner after line 0 ---===;;",
    ] {
        check(
            audit_wat_source(Path::new("bad.wat"), bad_wat).is_err(),
            "invalid WAT doc rejected",
        )?;
    }

    let component_wit = r"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
/// Clean-room OCaml WebAssembly component package.
package olang:runtime@0.1.0;

/// Host diagnostics interface.
interface diagnostics {
  /// Severity level enum.
  enum level { info, err }
  /// Source span record.
  record span { line: u32 }
  /// Outcome variant.
  variant outcome { ok, fail(string) }
  /// Resets host buffers without parameters.
  reset: func();
  /// Ignores anonymous colon token gracefully.
  anon: func(: u32);
  /// Emits `msg` at `lvl` and returns accepted byte count.
  emit: func(msg: string, lvl: level) -> u32;
}

/// Exported component world.
world olang-component {
  /// Exported sub-interface.
  export interface guest {
    /// Evaluates `src` -> formatted string.
    export eval: func(src: string) -> string;
  }
}
";
    audit_wit_source(Path::new("runtime.wit"), component_wit)?;
    for rejected_wit in [
        "// no package header\n",
        "package olang:bad;\n",
        "/// Pkg.\npackage olang:p;\ninterface undoc {}\n",
        "/// Pkg.\npackage olang:p;\n/// Iface.\ninterface i {\n  /// Malformed.\n  f: func(x: u32\n}\n",
        "/// Pkg.\npackage olang:p;\n/// Iface.\ninterface i {\n  /// Missing param name.\n  f: func(secret: u32);\n}\n",
        "/// Pkg.\npackage olang:p;\n/// Iface.\ninterface i {\n  /// Mentions x only.\n  f: func(x: u32) -> u32;\n}\n",
    ] {
        check(
            audit_wit_source(Path::new("bad.wit"), rejected_wit).is_err(),
            "invalid WIT doc rejected",
        )?;
    }

    let vfs = InMemoryFs::new();
    vfs.write_bytes(
        Path::new("/w/specs/06.md"),
        b"<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->\n# Wasm Eh\n",
    )?;
    vfs.write_bytes(
        Path::new("/w/tests/lit/WASM/eh.wat"),
        format!(
            ";; SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n;; SPEC: specs/06.md#wasm-eh\n{}",
            valid_wat.trim_start_matches(";; SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n")
        )
        .as_bytes(),
    )?;
    vfs.write_bytes(Path::new("/w/sdk/olang.mjs"), valid_mjs_bytes())?;
    vfs.write_bytes(Path::new("/w/wit/runtime.wit"), component_wit.as_bytes())?;
    check(
        audit_workspace_spdx(Path::new("/w"), &vfs)? == 4
            && audit_workspace_docs(Path::new("/w"), &vfs)? == 3
            && measure_workspace_doc_coverage(Path::new("/w"), &vfs)?.percent_bps == 10_000,
        "virtual workspace audits .mjs, .wat (with SPEC:), and .wit",
    )?;
    vfs.write_bytes(
        Path::new("/w/tests/lit/WASM/no_spec.wat"),
        b";; SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n;;===--- x ---===;;\n;; M.\n(module)\n",
    )?;
    check(
        audit_workspace_spdx(Path::new("/w"), &vfs).is_err(),
        "WAT file in tests/lit without SPEC: rejected",
    )
}

/// Returns a minimal valid SPDX + `JSDoc` `.mjs` module byte slice for workspace tests.
///
/// # Returns
/// Static UTF-8 `.mjs` byte slice.
const fn valid_mjs_bytes() -> &'static [u8] {
    b"// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception\n/** Module doc. */\n/** Exported constant. */\nexport const OK = 1;\n"
}

/// Exercises C `<caml/*.h>` and OCaml `stdlib/*.mli` item and parameter doc auditors across all branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn c_header_and_ocaml_mli_item_and_param_auditors_cover_all_branches() -> OlangResult<()> {
    let valid_h = r"//===--- sample.h ---===//
#ifndef SAMPLE_GUARD_H
#define SAMPLE_GUARD_H
#include <stdint.h>
/* plain comment */
/**
 * Multi-line doc for `x` and `arr`.
 */
#define MACRO_CONST 1
/** Zero-arg macro. */
#define MACRO_ZERO() 0
/** Variadic macro for `x`. */
#define MACRO_VAR(x, _ign, ...) (x)
/** Split macro line. */
#define MACRO_SPLIT(x \
/// Triple-slash doc
/// second line.
typedef int my_int_t;
/** Struct doc. */
struct my_s { int f; };
/** Extern global variable. */
CAMLextern int caml_global_v;
/** Empty param list prototype. */
CAMLextern void caml_empty_fn();
/** Void param list prototype. */
CAMLextern void caml_void_fn(void);
/** Prototype with `x` and `arr`. */
CAMLextern void caml_args_fn(int x, int _ign, int arr[], ...);
/** Multi-line prototype with `a`. */
CAMLextern void caml_multi_fn(
    int a
);
/** Unclosed paren prototype (`no_close` without closing paren). */
CAMLextern void caml_unclosed_fn(int no_close;
/** Unterminated EOF prototype (`no_paren` without args). */
CAMLextern void caml_eof_fn(
    void
)
#endif
";
    audit_c_header_source(Path::new("sample.h"), valid_h)?;
    for bad_h in [
        "/** Banner. */\n#include <x.h>\n#define UNDOC 1\n",
        "//===---\n/** Missing param. */\n#define BAD_M(secret) (secret)\n",
        "//===---\ntypedef int bad_t;\n",
        "//===---\nstruct bad_s { int x; };\n",
        "//===---\nCAMLextern void bad_fn(void);\n",
        "//===---\n/// Mentions x.\nCAMLextern void bad_fn(int x, int secret);\n",
        "//===---\n/// Anonymous.\nCAMLextern (int secret);\n",
    ] {
        check(
            audit_c_header_source(Path::new("bad.h"), bad_h).is_err(),
            "undocumented C header item or parameter rejected",
        )?;
    }

    let valid_mli = "(**\n * Multi-line module doc.\n *)\n(* single plain *)\n(* multi\nmiddle\nplain *)\nopen Stdlib\n(** Val with [x], [opt], and [lbl]. *)\nval f :x:int -> ?opt:int -> ~lbl:string -> M.q:int -> Upper:int -> 'a :: 'a list -> :int -> int\n(** Multi-line external with [step]. *)\nexternal ext :\n  step:int ->\n  unit = \"c_ext\"\n(** Val without colon. *)\nval no_colon\n(** Type doc. *)\ntype t = int\n(** Exn doc. *)\nexception E\n(** Mod doc. *)\nmodule M : sig end\n(** Class doc. *)\nclass c : object end\n";
    audit_ocaml_unit_source(Path::new("stdlib/ok.mli"), valid_mli)?;
    let single_top_mli =
        "(** Single-line mod doc. *)\n(** Multi-line item\ndoc for [k]. *)\nval g : k:int -> int\n";
    audit_ocaml_unit_source(Path::new("stdlib/ok2.mli"), single_top_mli)?;
    for bad_mli in [
        "(** Mod doc. *)\nval undoc : int -> int\n",
        "(** Mod doc. *)\n(** Mentions nothing. *)\nval bad : secret:int -> int\n",
    ] {
        check(
            audit_ocaml_unit_source(Path::new("stdlib/bad.mli"), bad_mli).is_err(),
            "undocumented OCaml .mli item or parameter rejected",
        )?;
    }
    Ok(())
}

/// Exercises Rust `union`/`static`/trait items and hygiene raw-`bool` / counterfeit-magic bans.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn rust_union_static_trait_and_hygiene_bool_magic_bans_cover_all_branches() -> OlangResult<()> {
    let valid_rs = r"//! File doc.
macro_rules! noop_item { () => {}; }
/// Static doc.
pub static G: u32 = 1;
/// Union doc.
pub union U {
    /// Field a.
    pub a: u32,
}
/// Trait doc.
pub trait TrFull {
    /// Assoc type.
    type Out;
    /// Assoc const.
    const K: u32;
    noop_item!();
}
";
    audit_rust_source(Path::new("full.rs"), valid_rs)?;
    for bad_rs in [
        "//! F.\npub static S: u8 = 0;",
        "//! F.\npub union U { pub a: u8 }",
        "//! F.\n/// U.\npub union U { pub a: u8 }",
        "//! F.\n/// T.\npub trait T { type Out; }",
        "//! F.\n/// T.\npub trait T { const K: u8; }",
    ] {
        check(
            audit_rust_source(Path::new("bad_full.rs"), bad_rs).is_err(),
            "undocumented static/union/trait-item rejected",
        )?;
    }

    audit_rust_hygiene(
        Path::new("bool_ok.rs"),
        r#"
        pub const fn from_bool(b: bool) -> u8 { if b { 1 } else { 0 } }
        pub fn from_binary_flag_on(b: bool) -> u8 { if b { 1 } else { 0 } }
        pub async unsafe fn generic<T>(x: T, v: Vec<bool>, p: m::bool) {}
        pub(crate) fn internal(b: bool) {}
        pub struct Clean;
        const PPX_M: &str = "Caml1999M035";
        const NUM: usize = 42;
        "#,
    )?;
    audit_rust_hygiene(
        Path::new("bool_tokens.rs"),
        "pub fn(u8) pub fn weird[u8](: u8, + : u8, a: bool + Send, b: bool [0]) pub fn dangling pub",
    )?;
    let bad_magic_exec = format!("const BAD_MAGIC: &str = \"{}{}\";", "Caml1999", "X035");
    let bad_magic_cmi = format!("const BAD_CMI: &str = \"{}{}\";", "Caml1999", "I035");
    for bad_hygiene in [
        "pub fn bad_tail(enabled: bool) {}",
        "pub const fn bad_mid(x: u8, flag: bool, y: u8) {}",
        bad_magic_exec.as_str(),
        bad_magic_cmi.as_str(),
    ] {
        check(
            audit_rust_hygiene(Path::new("bad_hygiene.rs"), bad_hygiene).is_err(),
            "raw bool pub fn and counterfeit magic literal rejected",
        )?;
    }
    Ok(())
}
