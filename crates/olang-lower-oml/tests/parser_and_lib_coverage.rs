// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comprehensive coverage tests for `olang_lower_oml::lib`, `mlir_parser`, LIT fixtures, and owned-crate doc/hygiene audits.

use std::fs;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_lower_oml::{
    crate_id, lower_hloml_spec_to_llvm_dialect, lower_hloml_spec_to_oml,
    mlir_parser::{parse_mlir_type, parse_verified_mlir_to_spec},
    oml_to_llvm::sanitize_frametable_unit,
    run_opt_pipeline,
};
use olang_mlir::{
    MeliorBackend, MlirEngine, Unregistered, VerifiedMlirText,
    builder::{MlirModuleBuilder, SymbolVisibility},
};
use olang_quality::{doc_audit::audit_rust_source, hygiene::audit_rust_hygiene};
use olang_types::{compiler::OptPassPipeline, paths::MlirSourcePath};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Diagnostic message on failure.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "parser_and_lib_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Recursively collects `.rs` files inside `dir` into `out`.
///
/// # Arguments
/// * `dir` - Directory path to scan.
/// * `out` - Output vector of `.rs` paths.
///
/// # Errors
/// Returns [`OlangError`] on filesystem read failure.
fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) -> OlangResult<()> {
    let entries = fs::read_dir(dir).map_err(|source| OlangError::Io {
        path: dir.to_path_buf(),
        source,
    })?;
    for entry_res in entries {
        let entry = entry_res.map_err(|source| OlangError::Io {
            path: dir.to_path_buf(),
            source,
        })?;
        let p = entry.path();
        if p.is_dir() {
            collect_rs_files(&p, out)?;
        } else if p.extension().and_then(|s| s.to_str()) == Some("rs") {
            out.push(p);
        }
    }
    Ok(())
}

/// Verifies 100% documentation and hygiene compliance on all owned Wave `02A` Rust files.
///
/// # Errors
/// Returns [`OlangError`] on any doc-coverage or hygiene violation.
#[test]
fn owned_crates_pass_doc_and_hygiene_audits() -> OlangResult<()> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let crates_root = manifest_dir.parent().ok_or_else(|| OlangError::CliUsage {
        tool: "parser_and_lib_coverage",
        message: String::from("missing crates parent"),
    })?;
    let mut rs_files = Vec::new();
    for owned in ["olang-lower-oml", "olang-opt", "olang-fc1"] {
        collect_rs_files(&crates_root.join(owned), &mut rs_files)?;
    }
    check(!rs_files.is_empty(), "owned rs files discovered")?;
    for file in &rs_files {
        let src = fs::read_to_string(file).map_err(|source| OlangError::Io {
            path: file.clone(),
            source,
        })?;
        audit_rust_source(file, &src)?;
        audit_rust_hygiene(file, &src)?;
    }
    Ok(())
}

/// Covers `crate_id`, `sanitize_frametable_unit`, `run_opt_pipeline` variants, and `lower_hloml_spec_to_*`.
///
/// # Errors
/// Returns [`OlangError`] on pipeline or verification failures.
#[test]
fn lib_entrypoints_and_pipelines_covered() -> OlangResult<()> {
    check(crate_id() == "olang-lower-oml", "crate_id matches")?;
    check(
        sanitize_frametable_unit("") == "unit",
        "empty unit sanitized",
    )?;
    check(
        sanitize_frametable_unit("---/...") == "unit",
        "non-alnum unit sanitized",
    )?;
    check(
        sanitize_frametable_unit("a-b/c.ml") == "a_b_c_ml",
        "mixed unit sanitized",
    )?;

    let mut be = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut be).register_olang_dialects()?;
    let hloml_src = r"
module {
  func.func @id(%x: !hloml.int) -> !hloml.int {
    return %x : !hloml.int
  }
}
";
    for (pipeline, label, needle) in [
        (OptPassPipeline::RoundtripOnly, "<stdin>", "func.func @id"),
        (
            OptPassPipeline::HlomlCanonicalize,
            "demo-unit.mlir",
            "func.func @id",
        ),
        (
            OptPassPipeline::HlomlSroaRefs,
            "demo-unit.mlir",
            "func.func @id",
        ),
        (
            OptPassPipeline::HlomlOptimize,
            "demo-unit.mlir",
            "func.func @id",
        ),
        (
            OptPassPipeline::ConvertHlomlToOml,
            "demo-unit.mlir",
            "!oml.domain_state",
        ),
        (
            OptPassPipeline::FullO2Pipeline,
            "demo-unit.mlir",
            "@olang_frametable_",
        ),
    ] {
        let out = run_opt_pipeline(pipeline, label, hloml_src, &engine)?;
        check(out.as_str().contains(needle), "hloml pipeline output")?;
    }

    let oml_src = r#"
module {
  func.func @leaf(%ds: !oml.domain_state, %v: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    return %v : !oml.value
  }
}
"#;
    let oml_opt = run_opt_pipeline(OptPassPipeline::OmlOptimize, "leaf.mlir", oml_src, &engine)?;
    check(
        !oml_opt.as_str().contains("oml.poll_safepoint"),
        "leaf safepoint pruned",
    )?;
    let llvm_out = run_opt_pipeline(
        OptPassPipeline::ConvertOmlToLlvm,
        "<stdin>",
        oml_src,
        &engine,
    )?;
    check(
        llvm_out.as_str().contains("llvm.func @leaf"),
        "oml->llvm pipeline output",
    )?;

    let mb = MlirModuleBuilder::new();
    let empty_spec = mb.finish();
    let mut b1 = MeliorBackend::new();
    let v_oml = lower_hloml_spec_to_oml("empty", &empty_spec, &mut b1)?;
    check(v_oml.as_str().contains("module"), "empty spec to oml")?;
    let mut b2 = MeliorBackend::new();
    let v_llvm = lower_hloml_spec_to_llvm_dialect("empty", &empty_spec, &mut b2)?;
    check(
        v_llvm.as_str().contains("@olang_frametable_empty"),
        "empty spec to llvm",
    )?;
    check(
        MlirSourcePath::new("sample.mlir")?.as_path() == Path::new("sample.mlir"),
        "mlir path check",
    )?;
    Ok(())
}

/// Covers every valid MLIR type token and invalid type rejection in [`parse_mlir_type`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected type parse failure.
#[test]
fn mlir_parser_all_types_covered() -> OlangResult<()> {
    let valid_types = [
        "i1",
        "i8",
        "i32",
        "i64",
        "f64",
        "!llvm.ptr",
        "!oml.value",
        "!oml.header",
        "!oml.domain_state",
        "!oml.fiber",
        "!oml.c_ptr",
        "!hloml.unit",
        "!hloml.bool",
        "!hloml.char",
        "!hloml.int",
        "!hloml.int32",
        "!hloml.int64",
        "!hloml.nativeint",
        "!hloml.float",
        "!hloml.string",
        "!hloml.bytes",
        "!hloml.tuple",
        "!hloml.record",
        "!hloml.adt",
        "!hloml.poly_var",
        "!hloml.array",
        "!hloml.iarray",
        "!hloml.float_array",
        "!hloml.closure",
        "!hloml.module",
        "!hloml.object",
        "!hloml.lazy",
        "!hloml.effect",
        "!hloml.cont_deep",
        "!hloml.cont_shallow",
        "!hloml.domain",
        "!hloml.atomic",
        "!hloml.atomic_loc",
        "!hloml.dls_key",
        "!hloml.val",
    ];
    for raw in valid_types {
        let _ = parse_mlir_type("types.mlir", raw)?;
    }
    check(
        parse_mlir_type("types.mlir", "!unknown.ty").is_err(),
        "unknown type rejected",
    )?;
    Ok(())
}

/// Covers rich valid constructs in `parse_verified_mlir_to_spec`: attributes, escapes, blocks, calls, casts, and pretty ops.
///
/// # Errors
/// Returns [`OlangError`] if valid synthetic MLIR fails to parse.
#[test]
fn mlir_parser_valid_constructs_and_escapes_covered() -> OlangResult<()> {
    let bs = String::from_utf8_lossy(&[92_u8]);
    let qt = String::from_utf8_lossy(&[34_u8]);
    let esc_str = format!("{qt}a{bs}nb{bs}tc{bs}{qt}d{bs}{bs}:e,f{qt}");
    let rich_mlir = format!(
        r#"
// Top-level comment
module {{
  func.func private @"ext_decl"(i64, !hloml.int) -> !hloml.int
  func.func private @void_decl()

  func.func @"complex_fn"(%a: i64, %b: f64) -> (i64, f64) attributes {{sym_visibility = "public"}} {{
    // Entry comment
    %t = arith.constant true
    %f = arith.constant false
    %b0 = arith.constant 0 : i1
    %b1 = arith.constant 1 : i1
    %i8c = arith.constant 7 : i8
    %i32c = arith.constant 11 : i32
    %i64c = arith.constant 42 : i64
    %fdec = arith.constant 3.5 : f64
    %fhex = arith.constant 0x3ff0000000000000 : f64
    %pair:2 = "test.multi"(%a, %b) <{{p1 = @"quoted_sym", p2 = array<i64: 1, 2>, p3 = array<i64:>}}> {{s1 = {esc_str}, s2 = dense<[3, 4]> : tensor<2xi64>, s3 = dense<5> : tensor<1xi64>}} : (i64, f64) -> (i64, f64)
    %m1, %m2 = "test.two"(%pair#0, %pair#1) {{bare = @plain_sym}} : (i64, f64) -> (i64, f64)
    "test.void_op"() : () -> ()
    call @"void_decl"() : () -> ()
    %cres = func.call @ext_decl(%m1, %i64c) : (i64, i64) -> !hloml.int
    %cast1 = builtin.unrealized_conversion_cast %m1 : i64 to !hloml.int
    %cast2 = llvm.bitcast %m2 : f64 to i64
    %fsum = llvm.fadd %b, %fdec : f64
    %cmp_pretty = llvm.icmp "eq" %a, %cast2 : i64
    cf.cond_br %t, ^bb2(%m1, %fsum : i64, f64), ^bb1
  ^bb1:  // pred
    cf.br ^bb2(%a, %b : i64, f64)
  ^bb2(%x: i64, %y: f64):
    func.return %x, %y : i64, f64
  }}

  func.func @void_ret_a() {{
    return
  }}

  func.func @void_ret_b() {{
    func.return
  }}

  func.func @untyped_ret(%v: i64) -> i64 {{
    return %v
  }}
}}
"#
    );
    let spec = parse_verified_mlir_to_spec("rich.mlir", &VerifiedMlirText::new(rich_mlir))?;
    check(spec.functions.len() == 6, "6 functions parsed")?;
    check(
        spec.functions
            .first()
            .is_some_and(|f| f.visibility == SymbolVisibility::Private && f.blocks.is_empty()),
        "declaration parsed",
    )?;
    Ok(())
}

/// Covers all error and edge branches in `mlir_parser`.
///
/// # Errors
/// Returns [`OlangError`] if an expected parse error unexpectedly succeeds.
#[test]
fn mlir_parser_error_branches_covered() -> OlangResult<()> {
    let invalid_cases: &[&str] = &[
        "not_a_func @f() {}",
        "func.func no_at() {}",
        "func.func @no_lparen {}",
        "func.func @no_rparen(%a: i64 {}",
        "func.func @bad_param(%a: !bad.ty) {}",
        "func.func @bad_bare_param(!bad.ty) {}",
        "func.func @bad_ret() -> !bad.ty {}",
        "module {
  func.func @f() {
    return %undef : i64
  }
}",
        "module {
  func.func @f() {
    cf.br ^bb1(%undef : i64)
  }
}",
        "module {
  func.func @f() {
    cf.cond_br 
  }
}",
        "module {
  func.func @f(%c: i1) {
    cf.cond_br %c
  }
}",
        "module {
  func.func @f(%c: i1) {
    cf.cond_br %c, ^bb1
  }
}",
        r#"module {
  func.func @f() {
    %x = arith.constant "str"
  }
}"#,
        "module {
  func.func @f() {
    %x = arith.constant @sym
  }
}",
        "module {
  func.func @f() {
    %x = arith.constant array<i64: 1>
  }
}",
        "module {
  func.func @f() {
    %x = arith.constant 999 : i8
  }
}",
        "module {
  func.func @f() {
    %x = arith.constant 999999999999 : i32
  }
}",
        "module {
  func.func @f() {
    %x = arith.constant nope : i64
  }
}",
        "module {
  func.func @f() {
    %x = arith.constant 0xZZZ : f64
  }
}",
        "module {
  func.func @f() {
    %x = arith.constant nope : f64
  }
}",
        "module {
  func.func @f() {
    %x = arith.constant 1 : i128
  }
}",
        "module {
  func.func @f() {
    %x = arith.constant bare_word
  }
}",
    ];
    for &snippet in invalid_cases {
        check(
            parse_verified_mlir_to_spec("bad.mlir", &VerifiedMlirText::new(snippet.to_owned()))
                .is_err(),
            snippet,
        )?;
    }
    Ok(())
}

/// Covers remaining operation, call, cast, and block-header error branches in `mlir_parser`.
///
/// # Errors
/// Returns [`OlangError`] if an expected parse error unexpectedly succeeds.
#[test]
fn mlir_parser_op_and_attr_error_branches_covered() -> OlangResult<()> {
    let invalid_cases: &[&str] = &[
        r#"module {
  func.func @f() {
    "op"() {a = array<i64: bad>} : () -> ()
  }
}"#,
        r#"module {
  func.func @f() {
    "op"() {no_eq_attr} : () -> ()
  }
}"#,
        "module {
  func.func @f() {
    call @no_paren
  }
}",
        "module {
  func.func @f() {
    call @no_sig()
  }
}",
        r#"module {
  func.func @f() {
    "unterminated
  }
}"#,
        r#"module {
  func.func @f() {
    "op" no_lparen : () -> ()
  }
}"#,
        r#"module {
  func.func @f() {
    "op"(no_rparen : () -> ()
  }
}"#,
        r#"module {
  func.func @f() {
    "op"() no_colon
  }
}"#,
        r#"module {
  func.func @f() {
    "op"() : ()
  }
}"#,
        "module {
  func.func @f(%x: i64) {
    %y = builtin.unrealized_conversion_cast %x
  }
}",
        "module {
  func.func @f() {
    single_token_op
  }
}",
        "module {
  func.func @f(%x: i64) {
    %y = llvm.add %x
  }
}",
        "module {
  func.func @f() {
  ^bb1(%x: !bad.ty):
    return
  }
}",
    ];
    for &snippet in invalid_cases {
        check(
            parse_verified_mlir_to_spec("bad.mlir", &VerifiedMlirText::new(snippet.to_owned()))
                .is_err(),
            snippet,
        )?;
    }
    Ok(())
}

/// Covers unclosed `<{`, trailing backslash, empty return list, and malformed `cf.cond_br` / cast / function cases.
///
/// # Errors
/// Returns [`OlangError`] if expected parse errors unexpectedly succeed.
#[test]
fn mlir_parser_unclosed_mid_attr_cases_covered() -> OlangResult<()> {
    let trailing_bs_ir = "module {\n  func.func @f() {\n    %b = arith.constant false : i1\n    %p:0 = \"op\"() {s = \"ok\"} : () -> \n    return\n  }\n}";
    let _ = parse_verified_mlir_to_spec(
        "tbs.mlir",
        &VerifiedMlirText::new(trailing_bs_ir.to_owned()),
    )?;

    for bad in [
        "module {\n  func.func @f() {\n    cf.cond_br ,\n  }\n}",
        "module {\n  func.func @f(%a: i64) {\n    \"op\"(%a\n  }\n}",
        "module {\n  func.func @f() {\n    \"op\"() {a = array<i64: 1]} : () -> ()\n  }\n}",
        "module {\n  func.func @f() {\n    \"op\"() {a = dense<1]} : () -> ()\n  }\n}",
        "module {\n  func.func @f(%x: i8) {\n    %y = llvm.zext %x to i64\n  }\n}",
    ] {
        check(
            parse_verified_mlir_to_spec("bad2.mlir", &VerifiedMlirText::new(bad.to_owned()))
                .is_err(),
            bad,
        )?;
    }

    let odd_cases: &[&str] = &[
        r#"module {
  func.func @f() {
    "op"() <{unclosed>] : () -> ()
    return
  }
}"#,
        r#"module {
  func.func @f() {
    "op"() stray_tok : () -> ()
    return
  }
}"#,
        "module {\n  func.func @f() {\n  ^bb1(bare_no_colon):\n    return\n  }\n}",
        "module {\n  func.func @unclosed() {\n    return",
    ];
    for &odd_mid in odd_cases {
        let _ =
            parse_verified_mlir_to_spec("odd.mlir", &VerifiedMlirText::new(odd_mid.to_owned()))?;
    }
    Ok(())
}

/// Comprehensive `oml` parity, coalescing-window, and CFG backedge fixture.
const OML_PARITY_IR: &str = r#"
module {
  func.func @parity_and_windows(%ds: !oml.domain_state, %ds2: !oml.domain_state, %unk: i64, %dyn_hdr: !oml.header, %rec: !oml.value, %cond: i1) -> !oml.value {
    %c0 = arith.constant 0 : i64
    %c1 = arith.constant 1 : i64
    %c2 = arith.constant 2 : i64
    %c3 = arith.constant 3 : i64
    %cm1 = arith.constant -1 : i64
    %c200 = arith.constant 200 : i64
    %c255 = arith.constant 255 : i64

    %imm = "oml.tag_int"(%unk) : (i64) -> !oml.value
    %imm_i64 = builtin.unrealized_conversion_cast %imm : !oml.value to i64
    %unk_val = builtin.unrealized_conversion_cast %unk : i64 to !oml.value

    %ee = llvm.add %c2, %c2 : i64
    %oo = llvm.add %c1, %c3 : i64
    %eo = llvm.add %c2, %c1 : i64
    %oe = llvm.sub %c3, %c2 : i64
    %uu = llvm.add %unk, %c2 : i64
    %eu = llvm.add %c2, %unk : i64

    %me1 = llvm.mul %c2, %unk : i64
    %me2 = llvm.mul %unk, %c2 : i64
    %moo = llvm.mul %c1, %c3 : i64
    %muo = llvm.mul %unk, %c1 : i64
    %mou = llvm.mul %c1, %unk : i64

    %or1 = llvm.or %c2, %c1 : i64
    %or2 = llvm.or %c1, %c2 : i64
    %or_ee = llvm.or %c2, %c2 : i64
    %and_oo = llvm.and %c1, %imm_i64 : i64
    %and_oe = llvm.and %c1, %c2 : i64

    %odd_val = builtin.unrealized_conversion_cast %or1 : i64 to !oml.value
    %odd_val2 = builtin.unrealized_conversion_cast %and_oo : i64 to !oml.value
    "oml.caml_modify"(%ds, %rec, %c0, %odd_val) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()
    "oml.caml_modify"(%ds, %rec, %c0, %odd_val2) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()
    "oml.caml_modify"(%ds, %rec, %c0, %unk_val) : (!oml.domain_state, !oml.value, i64, !oml.value) -> ()

    // Coalesce window >= 2 terminated by dynamic alloc_small, then len==1 terminated by diff-domain alloc_small:
    %h_sm = "oml.make_header"(%c2, %c0) : (i64, i64) -> !oml.header
    %h_neg = "oml.make_header"(%cm1, %c0) : (i64, i64) -> !oml.header
    %h_big = "oml.make_header"(%c200, %c0) : (i64, i64) -> !oml.header
    %h_noscan = "oml.make_header"(%c2, %c255) : (i64, i64) -> !oml.header
    %a1 = "oml.alloc_small"(%ds, %h_sm) : (!oml.domain_state, !oml.header) -> !oml.value
    %a2 = "oml.alloc_small"(%ds, %h_sm) : (!oml.domain_state, !oml.header) -> !oml.value
    %a3 = "oml.alloc_small"(%ds, %dyn_hdr) : (!oml.domain_state, !oml.header) -> !oml.value
    %a4 = "oml.alloc_small"(%ds, %h_big) : (!oml.domain_state, !oml.header) -> !oml.value
    %a5 = "oml.alloc_small"(%ds, %h_big) : (!oml.domain_state, !oml.header) -> !oml.value
    %a6a = "oml.alloc_small"(%ds, %h_sm) : (!oml.domain_state, !oml.header) -> !oml.value
    %a6b = "oml.alloc_small"(%ds2, %h_sm) : (!oml.domain_state, !oml.header) -> !oml.value
    %a7 = "oml.alloc_small"(%ds, %h_noscan) : (!oml.domain_state, !oml.header) -> !oml.value
    %a8 = "oml.alloc_small"(%ds, %h_neg) : (!oml.domain_state, !oml.header) -> !oml.value
    return %a8 : !oml.value
  }

  func.func @br_backedge(%ds: !oml.domain_state, %v: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.br ^bb1
  ^bb1:
    cf.br ^bb1
  }

  func.func @condbr_backedge_true(%ds: !oml.domain_state, %c: i1, %v: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.cond_br %c, ^bb0(%ds, %c, %v : !oml.domain_state, i1, !oml.value), ^bb1
  ^bb1:
    return %v : !oml.value
  }

  func.func @condbr_backedge_false(%ds: !oml.domain_state, %c: i1, %v: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.cond_br %c, ^bb1, ^bb0(%ds, %c, %v : !oml.domain_state, i1, !oml.value)
  ^bb1:
    return %v : !oml.value
  }

  func.func @condbr_forward(%ds: !oml.domain_state, %c: i1, %v: !oml.value) -> !oml.value {
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    cf.cond_br %c, ^bb1, ^bb2
  ^bb1:
    cf.br ^bb2
  ^bb2:
    return %v : !oml.value
  }
}
"#;

/// Covers all parity algebra, young-allocation window splits, and loop backedge safepoint retention in `oml_passes`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn oml_passes_all_branches_covered() -> OlangResult<()> {
    let spec = parse_verified_mlir_to_spec(
        "oml_p.mlir",
        &VerifiedMlirText::new(OML_PARITY_IR.to_owned()),
    )?;
    let opt = olang_lower_oml::oml_passes::optimize_oml(&spec);
    // Run coalesce_young_allocs a second time to also cover already-coalesced `coalesced_headers` skip!
    let opt_twice = olang_lower_oml::oml_passes::coalesce_young_allocs(&opt);
    check(opt_twice.functions.len() == 5, "5 functions preserved")?;

    let mut dc_mb = MlirModuleBuilder::new();
    let mut fb = olang_mlir::builder::FunctionBuilder::new(
        "dc_caller",
        SymbolVisibility::Public,
        &[olang_mlir::builder::MlirType::Hloml(
            olang_mlir::builder::HlomlType::Val,
        )],
        &[olang_mlir::builder::MlirType::Hloml(
            olang_mlir::builder::HlomlType::Val,
        )],
    );
    let a0 = fb
        .entry_args()
        .first()
        .copied()
        .unwrap_or(olang_mlir::builder::SsaVal {
            id: 0,
            ty: olang_mlir::builder::MlirType::Hloml(olang_mlir::builder::HlomlType::Val),
        });
    let r1 = fb.hloml().direct_call(
        "List__rev",
        &[a0],
        olang_mlir::builder::MlirType::Hloml(olang_mlir::builder::HlomlType::Val),
    );
    let r2 = fb.emit_op1(
        "hloml.direct_call",
        &[r1],
        Vec::new(),
        olang_mlir::builder::MlirType::Hloml(olang_mlir::builder::HlomlType::Val),
    );
    fb.func_return(&[r2]);
    dc_mb.add_function(fb.finish());
    let mut dc_be = MeliorBackend::new();
    let dc_oml_txt = lower_hloml_spec_to_oml("dc_oml", &dc_mb.finish(), &mut dc_be)?;
    check(
        dc_oml_txt.as_str().contains("@List__rev")
            && dc_oml_txt.as_str().contains("@olang_direct_callee"),
        "hloml.direct_call lowers both explicit SymRef and fallback callee",
    )?;
    Ok(())
}

/// Runs `olang-lower-oml` pipelines over all valid LIT `.mlir` fixtures in `tests/lit/HLOML` and `tests/lit/OML`.
///
/// # Errors
/// Returns [`OlangError`] if any valid `.mlir` fixture fails conversion or MLIR verification.
#[test]
fn all_lit_hloml_and_oml_fixtures_lower_cleanly() -> OlangResult<()> {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let lit_root = manifest_dir.join("../../tests/lit");
    let mut be = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut be).register_olang_dialects()?;

    for entry_res in fs::read_dir(lit_root.join("HLOML")).map_err(|source| OlangError::Io {
        path: lit_root.join("HLOML"),
        source,
    })? {
        let p = entry_res
            .map_err(|source| OlangError::Io {
                path: lit_root.clone(),
                source,
            })?
            .path();
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let is_mlir = p
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mlir"));
        if is_mlir && !fname.contains("invalid") {
            let src = fs::read_to_string(&p).map_err(|source| OlangError::Io {
                path: p.clone(),
                source,
            })?;
            let _ = run_opt_pipeline(OptPassPipeline::HlomlCanonicalize, fname, &src, &engine)?;
            let _ = run_opt_pipeline(OptPassPipeline::HlomlOptimize, fname, &src, &engine)?;
            let _ = run_opt_pipeline(OptPassPipeline::ConvertHlomlToOml, fname, &src, &engine)?;
            let _ = run_opt_pipeline(OptPassPipeline::FullO2Pipeline, fname, &src, &engine)?;
        }
    }

    for entry_res in fs::read_dir(lit_root.join("OML")).map_err(|source| OlangError::Io {
        path: lit_root.join("OML"),
        source,
    })? {
        let p = entry_res
            .map_err(|source| OlangError::Io {
                path: lit_root.clone(),
                source,
            })?
            .path();
        let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let is_mlir = p
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mlir"));
        if is_mlir && !fname.contains("invalid") {
            let src = fs::read_to_string(&p).map_err(|source| OlangError::Io {
                path: p.clone(),
                source,
            })?;
            let _ = run_opt_pipeline(OptPassPipeline::OmlOptimize, fname, &src, &engine)?;
            let _ = run_opt_pipeline(OptPassPipeline::ConvertOmlToLlvm, fname, &src, &engine)?;
            let _ = run_opt_pipeline(
                OptPassPipeline::ConvertOmlToLlvmStatepoints,
                fname,
                &src,
                &engine,
            )?;
            let _ = run_opt_pipeline(OptPassPipeline::ConvertOmlToLlvmWasm, fname, &src, &engine)?;
        }
    }
    Ok(())
}

/// Covers `run_hloml_stack_alloc`, `lower_hloml_spec_with_stack_alloc`, and
/// `lower_hloml_spec_to_llvm_in_memory` in `lib.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn wave_02a_lib_stack_alloc_and_in_memory_covered() -> OlangResult<()> {
    use melior::ir::operation::OperationLike;
    use olang_lower_oml::{
        lower_hloml_spec_to_llvm_in_memory, lower_hloml_spec_with_stack_alloc,
        run_hloml_stack_alloc,
    };
    use olang_mlir::{
        PersistentMlirSession,
        builder::{FunctionBuilder, HlomlType, MlirType},
    };

    let mut be = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut be).register_olang_dialects()?;
    let hloml_src = r#"
module {
  func.func @stack_me(%x: !hloml.int, %sel: !hloml.int) -> !hloml.int {
    %t = "hloml.construct_tuple"(%x, %x) : (!hloml.int, !hloml.int) -> !hloml.tuple
    %v = "hloml.project_field"(%t, %sel) : (!hloml.tuple, !hloml.int) -> !hloml.int
    return %v : !hloml.int
  }
}
"#;
    let from_stdin = run_hloml_stack_alloc("<stdin>", hloml_src, &engine)?;
    check(
        from_stdin.as_str().contains("hloml.stack_construct_tuple"),
        "stdin stack alloc promotes local tuple",
    )?;
    let from_file = run_hloml_stack_alloc("unit.mlir", hloml_src, &engine)?;
    check(
        from_file.as_str().contains("hloml.stack_construct_tuple"),
        "file stack alloc promotes local tuple",
    )?;
    check(
        run_hloml_stack_alloc("<stdin>", "not_valid_mlir {{{", &engine).is_err(),
        "stdin invalid mlir errors",
    )?;
    check(
        run_hloml_stack_alloc("", hloml_src, &engine).is_err(),
        "empty path errors",
    )?;
    check(
        run_hloml_stack_alloc("bad.mlir", "not_valid_mlir {{{", &engine).is_err(),
        "file invalid mlir errors",
    )?;

    let mut mb = MlirModuleBuilder::new();
    let mut fb = FunctionBuilder::new(
        "in_mem_fn",
        SymbolVisibility::Public,
        &[MlirType::Hloml(HlomlType::Int)],
        &[MlirType::Hloml(HlomlType::Int)],
    );
    let x = fb
        .entry_args()
        .first()
        .copied()
        .unwrap_or_else(|| fb.arith_const_i64(0));
    fb.func_return(&[x]);
    mb.add_function(fb.finish());
    let spec = mb.finish();

    let mut be2 = MeliorBackend::new();
    let promoted = lower_hloml_spec_with_stack_alloc("unit_sa", &spec, &mut be2)?;
    check(
        promoted.as_str().contains("@in_mem_fn"),
        "lower_hloml_spec_with_stack_alloc verifies",
    )?;

    let session = PersistentMlirSession::new();
    let in_mem_mod = lower_hloml_spec_to_llvm_in_memory("unit_mem", &spec, &session)?;
    check(
        in_mem_mod.as_operation().verify(),
        "lower_hloml_spec_to_llvm_in_memory produces verified llvm module",
    )
}

/// Covers all `parse_pretty_llvm_icmp` predicate and fallback/error branches in `mlir_parser.rs`.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn wave_02a_icmp_parser_branches_covered() -> OlangResult<()> {
    use olang_mlir::builder::{BuiltinScalarType, MlirType};

    let icmp_src = r#"
module {
  func.func @all_icmps(%a: i64, %b: i64) -> i1 {
    %c0 = llvm.icmp "eq" %a, %b : i64
    %c1 = llvm.icmp "ne" %a, %b : i64
    %c2 = llvm.icmp "slt" %a, %b : i64
    %c3 = llvm.icmp "sle" %a, %b : i64
    %c4 = llvm.icmp "sgt" %a, %b : i64
    %c5 = llvm.icmp "sge" %a, %b : i64
    %c6 = llvm.icmp "ult" %a, %b : i64
    %c7 = llvm.icmp "ule" %a, %b : i64
    %c8 = llvm.icmp "ugt" %a, %b : i64
    %c9 = llvm.icmp "uge" %a, %b : i64
    %fall_no_quote = llvm.icmp %a, %b : i64
    %fall_unknown = llvm.icmp "bogus" %a, %b : i64
    %fall_one_op = llvm.icmp "eq" %a : i64
    return %c9 : i1
  }
}
"#;
    let parsed_icmps =
        parse_verified_mlir_to_spec("icmps.mlir", &VerifiedMlirText::new(icmp_src.to_owned()))?;
    check(
        parsed_icmps
            .functions
            .first()
            .and_then(|f| f.blocks.first())
            .and_then(|b| b.ops.first())
            .is_some_and(|op| {
                matches!(
                    op,
                    olang_mlir::builder::OpKind::Generic { results, .. }
                        if results.first().map(|r| r.ty)
                            == Some(MlirType::Builtin(BuiltinScalarType::I1))
                )
            }),
        "all 10 llvm.icmp predicates and fallback forms parsed",
    )?;

    let bad_lhs = r#"
module {
  func.func @bad_l(%a: i64) -> i1 {
    %c = llvm.icmp "eq" %missing_lhs, %a : i64
    return %c : i1
  }
}
"#;
    check(
        parse_verified_mlir_to_spec("bad_l.mlir", &VerifiedMlirText::new(bad_lhs.to_owned()))
            .is_err(),
        "undefined lhs in llvm.icmp errors",
    )?;
    let bad_rhs = r#"
module {
  func.func @bad_r(%a: i64) -> i1 {
    %c = llvm.icmp "eq" %a, %missing_rhs : i64
    return %c : i1
  }
}
"#;
    check(
        parse_verified_mlir_to_spec("bad_r.mlir", &VerifiedMlirText::new(bad_rhs.to_owned()))
            .is_err(),
        "undefined rhs in llvm.icmp errors",
    )
}
