// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, and branch coverage for `olang-types`.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_types::{
    compiler::{
        AttrName, ClassExprId, ClassTypeId, DriverOutputKind, ExprId, ExternalTypeTag,
        GcRootLoweringMode, LabelIdent, LowerIdent, ModExprId, ModTypeId, OperatorIdent,
        OptPassPipeline, OptimizationLevel, PatId, PolyVarName, SigItemId, SkolemId, StampId,
        StructItemId, SymbolId, TargetTriple, TypeExprId, TypeLevel, TypeVarId, UpperIdent,
    },
    modes::{
        ConcurrencyOutputPolicy, DeterministicSeed, DiagnosticKind, ErrorCheckDriverMode,
        FrontendPhase, OracleRunMode, ProcessExitCode, TimeoutMillis,
    },
    ocaml_abi::{
        BlockTag, ClosureArity, GcColor, GcHeaderWord, OcamlInt63, PolyVariantTagHash, Wosize,
    },
    paths::{
        MlirSourcePath, NonEmptyText, OcamlInterfacePath, OcamlSourcePath, SandboxDirPath,
        SpecCitation, SpecDocPath,
    },
    provenance::{GitCommitRevision, Sha256Digest, SpdxLicenseId},
    span::{ByteOffset, ColumnNumber, LineNumber, SourceSpan},
};

/// Verifies a boolean predicate without panicking.
///
/// # Arguments
/// * `cond` - Condition expected to be `true`.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "types_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Exercises `Clone::clone` via a generic bound without triggering `clippy::clone_on_copy`.
///
/// # Arguments
/// * `value` - Reference to any [`Clone`] value.
///
/// # Returns
/// Cloned instance of `T`.
fn clone_val<T: Clone>(value: &T) -> T {
    value.clone()
}

/// Covers `paths.rs` newtypes across valid, invalid, equality, clone, and debug paths.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn paths_and_citations_cover_all_branches() -> OlangResult<()> {
    let text = NonEmptyText::new("  hello ")?;
    let text_other = NonEmptyText::new("world")?;
    check(text.as_str() == "  hello ", "NonEmptyText::as_str")?;
    check(
        text == clone_val(&text) && text != text_other,
        "NonEmptyText eq/clone",
    )?;
    check(
        NonEmptyText::new("   ").is_err(),
        "blank NonEmptyText rejected",
    )?;

    let ml = OcamlSourcePath::new("test.ml")?;
    let ml_other = OcamlSourcePath::new("other.ml")?;
    check(
        ml.as_path() == Path::new("test.ml"),
        "OcamlSourcePath::as_path",
    )?;
    check(
        ml == clone_val(&ml) && ml != ml_other,
        "OcamlSourcePath eq/clone",
    )?;
    check(
        OcamlSourcePath::new("test.mli").is_err(),
        "OcamlSourcePath wrong ext",
    )?;
    check(
        OcamlSourcePath::new("noext").is_err(),
        "OcamlSourcePath no ext",
    )?;

    let iface = OcamlInterfacePath::new("sig.mli")?;
    let iface_other = OcamlInterfacePath::new("sig2.mli")?;
    check(
        iface.as_path() == Path::new("sig.mli"),
        "OcamlInterfacePath::as_path",
    )?;
    check(
        iface == clone_val(&iface) && iface != iface_other,
        "OcamlInterfacePath eq",
    )?;
    check(
        OcamlInterfacePath::new("sig.ml").is_err(),
        "OcamlInterfacePath wrong ext",
    )?;

    let mlir = MlirSourcePath::new("dialects/hloml.irdl.mlir")?;
    let mlir_other = MlirSourcePath::new("dialects/oml.irdl.mlir")?;
    check(
        mlir.as_path() == Path::new("dialects/hloml.irdl.mlir"),
        "MlirSourcePath::as_path",
    )?;
    check(
        mlir == clone_val(&mlir) && mlir != mlir_other,
        "MlirSourcePath eq",
    )?;
    check(
        MlirSourcePath::new("bad.ll").is_err(),
        "MlirSourcePath wrong ext",
    )?;
    check(
        !format!("{text:?}{ml:?}{iface:?}{mlir:?}").is_empty(),
        "source paths debug",
    )?;
    Ok(())
}

/// Exercises `SpecDocPath`, `SpecCitation`, and `SandboxDirPath` validation across all branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn spec_citations_and_sandbox_paths_cover_all_branches() -> OlangResult<()> {
    let spec = SpecDocPath::parse("specs/01-lexical.md")?;
    let spec_other = SpecDocPath::parse("specs/02-core.md")?;
    check(
        spec.as_path() == Path::new("specs/01-lexical.md"),
        "SpecDocPath",
    )?;
    check(
        spec == clone_val(&spec) && spec != spec_other,
        "SpecDocPath eq",
    )?;
    check(
        SpecDocPath::parse("docs/01.md").is_err(),
        "SpecDocPath bad prefix",
    )?;
    check(
        SpecDocPath::parse("specs/01.txt").is_err(),
        "SpecDocPath bad suffix",
    )?;
    check(
        SpecDocPath::parse("specs/.md").is_err(),
        "SpecDocPath dotfile",
    )?;

    let cite = SpecCitation::parse("specs/06-effects.md#one-shot")?;
    let cite_same_doc_diff_anchor = SpecCitation::parse("specs/06-effects.md#shallow")?;
    let cite_diff_doc = SpecCitation::parse("specs/07-domains.md#one-shot")?;
    check(
        cite.doc_path().as_path() == Path::new("specs/06-effects.md")
            && cite.anchor() == "one-shot",
        "SpecCitation getters",
    )?;
    check(
        cite == clone_val(&cite) && cite != cite_same_doc_diff_anchor && cite != cite_diff_doc,
        "SpecCitation eq all fields",
    )?;
    check(
        SpecCitation::parse("specs/06-effects.md").is_err(),
        "missing #",
    )?;
    check(
        SpecCitation::parse("bad/06.md#one").is_err(),
        "invalid doc part",
    )?;
    check(
        SpecCitation::parse("specs/06.md#   ").is_err(),
        "empty anchor",
    )?;

    let sb = SandboxDirPath::new("olang-sb")?;
    let sb_temp = SandboxDirPath::from_temp_dir();
    let sb_other = SandboxDirPath::new("olang-sb2")?;
    check(
        sb.as_path() == Path::new("olang-sb") && !sb_temp.as_path().as_os_str().is_empty(),
        "SandboxDirPath",
    )?;
    check(
        sb.join_indexed_ml("fuzz", 3).as_path() == Path::new("olang-sb").join("fuzz_0003.ml")
            && sb.join_indexed_subdir("sb", 3).as_path() == Path::new("olang-sb").join("sb_0003"),
        "SandboxDirPath indexed child builders",
    )?;
    check(sb == clone_val(&sb) && sb != sb_other, "SandboxDirPath eq")?;
    check(SandboxDirPath::new("").is_err(), "empty SandboxDirPath")?;
    check(
        !format!("{spec:?}{cite:?}{sb:?}").is_empty(),
        "spec and sandbox debug",
    )?;
    Ok(())
}

/// Covers `span.rs` line, column, byte offset, and span validation branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn spans_and_coordinates_cover_all_branches() -> OlangResult<()> {
    check(LineNumber::new(0).is_err(), "line 0 rejected")?;
    let line2 = LineNumber::new(2)?;
    check(
        LineNumber::ONE.increment() == line2,
        "LineNumber::increment",
    )?;
    let line3 = line2.apply_relative_offset(1)?;
    let line1 = line2.apply_relative_offset(-1)?;
    check(
        line3.get() == 3 && line1.get() == 1,
        "relative offset valid",
    )?;
    check(
        line2 == clone_val(&line2) && line2 != line3,
        "LineNumber eq",
    )?;
    check(
        line1.apply_relative_offset(-1).is_err(),
        "line 0 via offset rejected",
    )?;
    check(
        LineNumber::new(usize::MAX)?
            .apply_relative_offset(1)
            .is_err(),
        "line overflow rejected",
    )?;

    check(ColumnNumber::new(0).is_err(), "col 0 rejected")?;
    let col = ColumnNumber::new(5)?;
    let col_other = ColumnNumber::ONE;
    check(
        col.get() == 5 && col == clone_val(&col) && col != col_other,
        "ColumnNumber",
    )?;

    let b0 = ByteOffset::new(4);
    let b1 = ByteOffset::new(10);
    check(
        b0.get() == 4 && b0 == clone_val(&b0) && b0 != b1,
        "ByteOffset",
    )?;

    let span = SourceSpan::new(b0, b1)?;
    let ordered_span = SourceSpan::from_ordered(b0, 6);
    check(ordered_span == span, "SourceSpan::from_ordered")?;
    let empty_span = SourceSpan::new(b0, b0)?;
    let span_diff_start = SourceSpan::new(ByteOffset::new(5), b1)?;
    check(
        span.start() == b0 && span.end() == b1 && span.len() == 6 && !span.is_empty(),
        "non-empty span",
    )?;
    check(empty_span.is_empty(), "empty span")?;
    check(
        span == clone_val(&span) && span != empty_span && span != span_diff_start,
        "SourceSpan eq all fields",
    )?;
    check(SourceSpan::new(b1, b0).is_err(), "inverted span rejected")?;
    check(
        !format!("{line2:?}{col:?}{b0:?}{span:?}").is_empty(),
        "span debug",
    )?;
    Ok(())
}

/// Covers `provenance.rs` SHA-256, Git SHA-1, and SPDX license parsing branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn provenance_digests_and_spdx_cover_all_branches() -> OlangResult<()> {
    let valid_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let digest = Sha256Digest::parse_hex(valid_sha)?;
    let digest_zero = Sha256Digest::from_bytes([0_u8; 32]);
    check(digest.to_hex_string() == valid_sha, "sha256 roundtrip")?;
    check(digest.as_bytes().len() == 32, "sha256 bytes")?;
    check(
        digest == clone_val(&digest) && digest != digest_zero,
        "sha256 eq",
    )?;
    check(Sha256Digest::parse_hex("abcd").is_err(), "sha256 short")?;
    check(
        Sha256Digest::parse_hex("G123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
            .is_err(),
        "sha256 bad hi nibble",
    )?;
    check(
        Sha256Digest::parse_hex("0G23456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef")
            .is_err(),
        "sha256 bad lo nibble",
    )?;

    let valid_rev = "fedcba9876543210fedcba9876543210fedcba98";
    let rev = GitCommitRevision::parse_hex(valid_rev)?;
    let rev_other = GitCommitRevision::parse_hex("0000000000000000000000000000000000000000")?;
    check(rev.to_hex_string() == valid_rev, "git rev roundtrip")?;
    check(rev == clone_val(&rev) && rev != rev_other, "git rev eq")?;
    check(
        GitCommitRevision::parse_hex("1234").is_err(),
        "git rev short",
    )?;
    check(
        GitCommitRevision::parse_hex("Z000000000000000000000000000000000000000").is_err(),
        "git rev bad hi",
    )?;
    check(
        GitCommitRevision::parse_hex("0Z00000000000000000000000000000000000000").is_err(),
        "git rev bad lo",
    )?;

    let all_spdx = [
        (
            "Apache-2.0 WITH LLVM-exception",
            SpdxLicenseId::Apache2WithLlvmException,
        ),
        ("Apache-2.0", SpdxLicenseId::Apache2),
        ("MIT", SpdxLicenseId::Mit),
        ("BSD-2-Clause", SpdxLicenseId::Bsd2Clause),
        ("BSD-3-Clause", SpdxLicenseId::Bsd3Clause),
        ("ISC", SpdxLicenseId::Isc),
        ("Unlicense", SpdxLicenseId::Unlicense),
        ("0BSD", SpdxLicenseId::ZeroBsd),
        ("CC0-1.0", SpdxLicenseId::Cc0_1_0),
    ];
    for &(label, expected) in &all_spdx {
        let parsed = SpdxLicenseId::parse_spdx(label)?;
        check(
            parsed == expected && parsed.as_spdx_str() == label,
            "spdx roundtrip",
        )?;
        check(!format!("{parsed:?}").is_empty(), "spdx debug")?;
    }
    check(
        clone_val(&SpdxLicenseId::Mit) != SpdxLicenseId::Isc,
        "spdx inequality",
    )?;
    check(
        SpdxLicenseId::parse_spdx("LGPL-2.1-only").is_err(),
        "lgpl rejected",
    )?;
    check(!format!("{digest:?}{rev:?}").is_empty(), "digest debug")?;
    Ok(())
}

/// Covers `ocaml_abi.rs` 63-bit immediates, block tags, GC headers, and variant hashes.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn ocaml_abi_primitives_cover_all_branches() -> OlangResult<()> {
    let min = OcamlInt63::new(OcamlInt63::MIN)?;
    let max = OcamlInt63::new(OcamlInt63::MAX)?;
    let one = OcamlInt63::new(1)?;
    check(OcamlInt63::new(OcamlInt63::MIN - 1).is_err(), "below min")?;
    check(OcamlInt63::new(OcamlInt63::MAX + 1).is_err(), "above max")?;
    check(max.wrapping_add(one) == min, "max + 1 wraps to min")?;
    check(min.wrapping_sub(one) == max, "min - 1 wraps to max")?;
    check(
        OcamlInt63::new(6)?.wrapping_mul(OcamlInt63::new(7)?).raw() == 42,
        "6 * 7 == 42",
    )?;
    check(
        OcamlInt63::decode_tagged_word(min.encode_tagged_word())? == min
            && OcamlInt63::decode_tagged_word(max.encode_tagged_word())? == max,
        "tagged word roundtrip",
    )?;
    check(min == clone_val(&min) && min != max, "OcamlInt63 eq")?;
    check(
        OcamlInt63::decode_tagged_word(0x1000).is_err(),
        "even word rejected",
    )?;

    let tag_bytes: [u8; 11] = [0, 246, 247, 248, 249, 250, 251, 252, 253, 254, 255];
    for &byte in &tag_bytes {
        let tag = BlockTag::from_byte(byte);
        check(
            tag.to_byte() == byte && !format!("{tag:?}").is_empty(),
            "tag roundtrip",
        )?;
    }
    check(
        BlockTag::Structured(0) == clone_val(&BlockTag::Structured(0))
            && BlockTag::Structured(0) != BlockTag::Structured(1)
            && BlockTag::Lazy != BlockTag::Custom,
        "BlockTag eq",
    )?;

    let wosize = Wosize::new(3)?;
    let wosize_max = Wosize::new(Wosize::MAX)?;
    check(
        wosize.words() == 3 && wosize == clone_val(&wosize) && wosize != wosize_max,
        "Wosize",
    )?;
    check(Wosize::new(Wosize::MAX + 1).is_err(), "Wosize overflow")?;

    for bits in 0_u8..=3_u8 {
        let color = GcColor::from_low_two_bits(bits);
        let hdr = GcHeaderWord::encode(wosize, color, BlockTag::DoubleArray);
        let (dec_wo, dec_col, dec_tag) = hdr.decode();
        check(
            dec_wo == wosize
                && dec_col == color
                && dec_tag == BlockTag::DoubleArray
                && hdr.raw() != 0,
            "GcHeaderWord roundtrip",
        )?;
    }
    check(
        GcColor::Zero == clone_val(&GcColor::Zero) && GcColor::Zero != GcColor::Three,
        "GcColor eq",
    )?;
    let h1 = GcHeaderWord::encode(wosize, GcColor::Zero, BlockTag::Lazy);
    let h2 = GcHeaderWord::encode(wosize, GcColor::One, BlockTag::Lazy);
    check(h1 == clone_val(&h1) && h1 != h2, "GcHeaderWord eq")?;

    let var_a = PolyVariantTagHash::from_tag_name(&NonEmptyText::new("Alpha")?);
    let var_b = PolyVariantTagHash::from_tag_name(&NonEmptyText::new("Beta")?);
    check(
        var_a.raw_u31() <= 0x7FFF_FFFF
            && (var_a.to_tagged_word() & 1) == 1
            && var_a == clone_val(&var_a)
            && var_a != var_b,
        "PolyVariantTagHash",
    )?;

    check(ClosureArity::new(0).is_err(), "arity 0 rejected")?;
    let ar1 = ClosureArity::new(2)?;
    let ar2 = ClosureArity::new(3)?;
    check(
        ar1.get() == 2 && ar1 == clone_val(&ar1) && ar1 != ar2,
        "ClosureArity",
    )?;
    check(
        !format!("{min:?}{wosize:?}{h1:?}{var_a:?}{ar1:?}").is_empty(),
        "abi debug",
    )?;
    Ok(())
}

/// Covers `modes.rs` phase flags, driver modes, exit codes, timeouts, and seeds.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn modes_and_execution_types_cover_all_branches() -> OlangResult<()> {
    let phase_flags = [
        ("-E", "preprocess", FrontendPhase::Preprocess),
        ("-dump-tokens", "dump-tokens", FrontendPhase::DumpTokens),
        (
            "-fdebug-unparse",
            "debug-unparse",
            FrontendPhase::DebugUnparse,
        ),
        ("-fsyntax-only", "syntax-only", FrontendPhase::SyntaxOnly),
        (
            "-fdebug-dump-symbols",
            "dump-symbols",
            FrontendPhase::DumpSymbols,
        ),
        ("-emit-cmi", "emit-cmi", FrontendPhase::EmitCmi),
        ("-emit-hloml", "emit-hloml", FrontendPhase::EmitHloml),
        ("-emit-oml", "emit-oml", FrontendPhase::EmitOml),
        (
            "-emit-llvm-dialect",
            "emit-llvm-dialect",
            FrontendPhase::EmitLlvmDialect,
        ),
    ];
    for &(flag, name, expected) in &phase_flags {
        let parsed = FrontendPhase::from_cli_flag(flag)?;
        check(
            parsed == expected && parsed.cli_flag() == flag && parsed.canonical_name() == name,
            "FrontendPhase roundtrip",
        )?;
    }
    check(
        FrontendPhase::Preprocess == clone_val(&FrontendPhase::Preprocess)
            && FrontendPhase::Preprocess != FrontendPhase::EmitOml,
        "FrontendPhase eq",
    )?;
    check(
        FrontendPhase::from_cli_flag("-unknown").is_err(),
        "unknown phase",
    )?;
    check(
        !format!("{:?}", FrontendPhase::Preprocess).is_empty(),
        "FrontendPhase debug",
    )?;
    Ok(())
}

/// Exercises oracle/driver modes, concurrency policies, exit codes, timeouts, and seeds across all branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn driver_modes_and_execution_primitives_cover_all_branches() -> OlangResult<()> {
    let drv_o = ErrorCheckDriverMode::parse_mode("oracle")?;
    let drv_f = ErrorCheckDriverMode::parse_mode("olang")?;
    check(
        drv_o == clone_val(&drv_o) && drv_o != drv_f,
        "ErrorCheckDriverMode",
    )?;
    check(
        ErrorCheckDriverMode::parse_mode("bad").is_err(),
        "bad driver mode",
    )?;

    let cal = OracleRunMode::parse_mode("calibrate")?;
    let cmp = OracleRunMode::parse_mode("compare")?;
    check(cal == clone_val(&cal) && cal != cmp, "OracleRunMode")?;
    check(OracleRunMode::parse_mode("bad").is_err(), "bad oracle mode")?;

    let pol_d = ConcurrencyOutputPolicy::parse_policy("deterministic")?;
    let pol_u = ConcurrencyOutputPolicy::parse_policy("unordered-lines")?;
    let pol_e = ConcurrencyOutputPolicy::parse_policy("exit-only")?;
    check(
        pol_d == clone_val(&pol_d) && pol_d != pol_u && pol_u != pol_e,
        "ConcurrencyOutputPolicy",
    )?;
    check(
        ConcurrencyOutputPolicy::parse_policy("bad").is_err(),
        "bad policy",
    )?;

    let err_k = DiagnosticKind::Error;
    let warn_k = DiagnosticKind::Warning;
    check(
        err_k == clone_val(&err_k) && err_k != warn_k,
        "DiagnosticKind",
    )?;

    let ok_code = ProcessExitCode::new(0);
    let fail_code = ProcessExitCode::new(1);
    check(
        ok_code.is_success()
            && !fail_code.is_success()
            && fail_code.raw_code() == 1
            && ok_code == clone_val(&ok_code)
            && ok_code != fail_code,
        "ProcessExitCode",
    )?;

    check(TimeoutMillis::new(0).is_err(), "0ms timeout rejected")?;
    let t1 = TimeoutMillis::new(1000)?;
    let t2 = TimeoutMillis::new(2000)?;
    check(
        t1.millis() == 1000 && t1 == clone_val(&t1) && t1 != t2,
        "TimeoutMillis",
    )?;

    let s1 = DeterministicSeed::new(42);
    let s2 = DeterministicSeed::new(99);
    check(
        s1.raw() == 42 && s1 == clone_val(&s1) && s1 != s2,
        "DeterministicSeed",
    )?;
    check(
        !format!("{drv_o:?}{cal:?}{pol_d:?}{err_k:?}{ok_code:?}{t1:?}{s1:?}").is_empty(),
        "modes debug",
    )?;
    Ok(())
}

/// Computes a deterministic hash and exercises `Ord`/`PartialOrd`/`Clone`/`Debug` on `T`.
///
/// # Arguments
/// * `lo` - Smaller value.
/// * `hi` - Larger value.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if ordering, equality, or hashing invariants fail.
fn check_ord_hash<T: Clone + std::fmt::Debug + Eq + Ord + std::hash::Hash>(
    lo: &T,
    hi: &T,
) -> OlangResult<()> {
    use std::hash::Hasher as _;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    lo.hash(&mut h);
    let _ = h.finish();
    check(
        lo == &clone_val(lo)
            && lo != hi
            && lo < hi
            && lo.cmp(hi).is_lt()
            && !format!("{lo:?}").is_empty(),
        "ord/eq/clone/hash/debug",
    )
}

/// Exercises `compiler.rs` optimization levels, pass pipelines, target triples, and arena IDs.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn compiler_modes_pipelines_triples_and_arena_ids_cover_all_branches() -> OlangResult<()> {
    for (flag, lvl) in [
        ("-O0", OptimizationLevel::O0),
        ("-O1", OptimizationLevel::O1),
        ("-O2", OptimizationLevel::O2),
        ("-O3", OptimizationLevel::O3),
    ] {
        let parsed = OptimizationLevel::from_cli_flag(flag)?;
        check(
            parsed == lvl
                && parsed == clone_val(&parsed)
                && parsed.as_cli_flag() == flag
                && !format!("{parsed:?}").is_empty(),
            "OptimizationLevel roundtrip",
        )?;
    }
    check(
        OptimizationLevel::O0 != OptimizationLevel::O3
            && OptimizationLevel::from_cli_flag("-O9").is_err(),
        "OptimizationLevel inequality and invalid flag",
    )?;

    let all_outputs = [
        DriverOutputKind::PreprocessedSource,
        DriverOutputKind::TokenDump,
        DriverOutputKind::UnparsedSource,
        DriverOutputKind::CompiledInterface,
        DriverOutputKind::HlomlMlir,
        DriverOutputKind::OmlMlir,
        DriverOutputKind::LlvmDialectMlir,
        DriverOutputKind::LlvmIrText,
        DriverOutputKind::NativeAssembly,
        DriverOutputKind::NativeObject,
        DriverOutputKind::NativeExecutable,
    ];
    for kind in &all_outputs {
        check(
            kind == &clone_val(kind) && !format!("{kind:?}").is_empty(),
            "DriverOutputKind clone/debug",
        )?;
    }
    check(
        DriverOutputKind::TokenDump != DriverOutputKind::NativeExecutable,
        "DriverOutputKind ne",
    )?;

    for (flag, pipe) in [
        ("--roundtrip", OptPassPipeline::RoundtripOnly),
        ("--hloml-canonicalize", OptPassPipeline::HlomlCanonicalize),
        ("--hloml-sroa-refs", OptPassPipeline::HlomlSroaRefs),
        ("--hloml-opt", OptPassPipeline::HlomlOptimize),
        ("--convert-hloml-to-oml", OptPassPipeline::ConvertHlomlToOml),
        ("--oml-opt", OptPassPipeline::OmlOptimize),
        ("--convert-oml-to-llvm", OptPassPipeline::ConvertOmlToLlvm),
        (
            "--convert-oml-to-llvm-statepoints",
            OptPassPipeline::ConvertOmlToLlvmStatepoints,
        ),
        ("--O2", OptPassPipeline::FullO2Pipeline),
    ] {
        let parsed = OptPassPipeline::from_cli_flag(flag)?;
        check(
            parsed == pipe && parsed == clone_val(&parsed) && !format!("{parsed:?}").is_empty(),
            "OptPassPipeline roundtrip",
        )?;
    }
    check(
        OptPassPipeline::RoundtripOnly != OptPassPipeline::FullO2Pipeline
            && OptPassPipeline::from_cli_flag("--bad").is_err(),
        "OptPassPipeline ne and err",
    )?;
    Ok(())
}

/// Exercises `GcRootLoweringMode` and `TargetTriple` validation across all valid and invalid branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn compiler_gc_mode_and_target_triples_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    let gc_def = GcRootLoweringMode::default();
    let gc_fb = GcRootLoweringMode::ShadowStackFallback;
    let mut gc_hasher = std::collections::hash_map::DefaultHasher::new();
    gc_def.hash(&mut gc_hasher);
    gc_fb.hash(&mut gc_hasher);
    let _ = gc_hasher.finish();
    check(
        gc_def == GcRootLoweringMode::StatepointStackmaps
            && gc_def == clone_val(&gc_def)
            && gc_def != gc_fb
            && !format!("{gc_def:?}{gc_fb:?}").is_empty(),
        "GcRootLoweringMode traits",
    )?;

    let t_mac = TargetTriple::new("aarch64-apple-darwin")?;
    let t_lin = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let mut triple_hasher = std::collections::hash_map::DefaultHasher::new();
    t_mac.hash(&mut triple_hasher);
    let _ = triple_hasher.finish();
    check(
        t_mac.as_str() == "aarch64-apple-darwin"
            && t_mac == clone_val(&t_mac)
            && t_mac != t_lin
            && !format!("{t_mac:?}").is_empty(),
        "TargetTriple ok",
    )?;
    for bad_triple in [
        "",
        "aarch64",
        "-apple",
        "aarch64-",
        "aarch64--darwin",
        "aarch64 -darwin",
    ] {
        check(TargetTriple::new(bad_triple).is_err(), "bad TargetTriple")?;
    }
    Ok(())
}

/// Exercises `compiler.rs` typed arena index handles across ordering, hashing, equality, and `raw()`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn compiler_arena_id_handles_cover_all_branches() -> OlangResult<()> {
    check_ord_hash(&ExprId::new(0), &ExprId::new(1))?;
    check_ord_hash(&PatId::new(0), &PatId::new(1))?;
    check_ord_hash(&TypeExprId::new(0), &TypeExprId::new(1))?;
    check_ord_hash(&ModExprId::new(0), &ModExprId::new(1))?;
    check_ord_hash(&ModTypeId::new(0), &ModTypeId::new(1))?;
    check_ord_hash(&ClassExprId::new(0), &ClassExprId::new(1))?;
    check_ord_hash(&ClassTypeId::new(0), &ClassTypeId::new(1))?;
    check_ord_hash(&StructItemId::new(0), &StructItemId::new(1))?;
    check_ord_hash(&SigItemId::new(0), &SigItemId::new(1))?;
    check_ord_hash(&SymbolId::new(0), &SymbolId::new(1))?;
    check_ord_hash(&TypeVarId::new(0), &TypeVarId::new(1))?;
    check_ord_hash(&TypeLevel::ROOT, &TypeLevel::new(0).next_nested())?;
    check_ord_hash(&SkolemId::new(0), &SkolemId::new(1))?;
    check_ord_hash(&StampId::new(0), &StampId::new(1))?;
    check(
        ExprId::new(7).raw() == 7
            && PatId::new(7).raw() == 7
            && TypeExprId::new(7).raw() == 7
            && ModExprId::new(7).raw() == 7
            && ModTypeId::new(7).raw() == 7
            && ClassExprId::new(7).raw() == 7
            && ClassTypeId::new(7).raw() == 7
            && StructItemId::new(7).raw() == 7
            && SigItemId::new(7).raw() == 7
            && SymbolId::new(7).raw() == 7
            && TypeVarId::new(7).raw() == 7
            && TypeLevel::new(7).raw() == 7
            && SkolemId::new(7).raw() == 7
            && StampId::new(7).raw() == 7,
        "arena id raw() getters",
    )
}

/// Exercises `compiler.rs` OCaml 5.5.2 identifier, operator, external-type, and attribute newtypes.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn compiler_ocaml55_identifiers_cover_all_branches() -> OlangResult<()> {
    let li_a = LowerIdent::new("alpha_1'")?;
    let li_u = LowerIdent::new("λ_step")?;
    let li_us = LowerIdent::new("_hidden")?;
    check(
        li_a.as_str() == "alpha_1'" && li_u.as_str() == "λ_step" && li_us.as_str() == "_hidden",
        "LowerIdent getters",
    )?;
    check_ord_hash(&li_a, &li_u)?;
    for bad_lo in ["", "_", "Upper", "9bad", "bad-char"] {
        check(LowerIdent::new(bad_lo).is_err(), "bad LowerIdent")?;
    }

    let up_a = UpperIdent::new("Alpha_1'")?;
    let up_b = UpperIdent::new("Beta")?;
    check(up_a.as_str() == "Alpha_1'", "UpperIdent as_str")?;
    check_ord_hash(&up_a, &up_b)?;
    for bad_up in ["", "lower", "Λreek", "A-bad"] {
        check(UpperIdent::new(bad_up).is_err(), "bad UpperIdent")?;
    }

    let lbl_a = LabelIdent::new("count")?;
    let lbl_b = LabelIdent::new("step")?;
    let round_lo = LowerIdent::from(lbl_a.clone());
    let round_lbl = LabelIdent::from(round_lo.clone());
    check(
        lbl_a.as_str() == "count" && round_lo.as_str() == "count" && round_lbl == lbl_a,
        "LabelIdent as_str and From roundtrip",
    )?;
    check_ord_hash(&lbl_a, &lbl_b)?;
    check(LabelIdent::new("_").is_err(), "bad LabelIdent")?;

    let pv_a = PolyVarName::new("Alpha_1'")?;
    let pv_b = PolyVarName::new("_low")?;
    check(pv_a.as_str() == "Alpha_1'", "PolyVarName as_str")?;
    check_ord_hash(&pv_a, &pv_b)?;
    for bad_pv in ["", "9tag", "Tag-bad"] {
        check(PolyVarName::new(bad_pv).is_err(), "bad PolyVarName")?;
    }

    let op_a = OperatorIdent::new("!+")?;
    let op_b = OperatorIdent::new("|+>")?;
    let op_let = OperatorIdent::new("let*")?;
    let op_and = OperatorIdent::new("and+")?;
    check(
        op_a.as_str() == "!+" && op_let.as_str() == "let*" && op_and.as_str() == "and+",
        "OperatorIdent as_str and let-ops",
    )?;
    check_ord_hash(&op_a, &op_b)?;
    for bad_op in ["", "x", "+a", "let", "and", "letbad", "andbad"] {
        check(OperatorIdent::new(bad_op).is_err(), "bad OperatorIdent")?;
    }

    let ext_a = ExternalTypeTag::new("c_gmp_mpz")?;
    let ext_b = ExternalTypeTag::new("c_sqlite_db")?;
    check(ext_a.as_str() == "c_gmp_mpz", "ExternalTypeTag as_str")?;
    check_ord_hash(&ext_a, &ext_b)?;
    check(ExternalTypeTag::new("   ").is_err(), "bad ExternalTypeTag")?;

    let at_a = AttrName::new("atomic.loc")?;
    let at_b = AttrName::new("unboxed")?;
    check(at_a.as_str() == "atomic.loc", "AttrName as_str")?;
    check_ord_hash(&at_a, &at_b)?;
    for bad_at in ["", ".lead", "trail.", "bad-seg"] {
        check(AttrName::new(bad_at).is_err(), "bad AttrName")?;
    }
    Ok(())
}

/// Verifies `Copy`, `Clone`, `Debug`, `PartialEq`, `Eq`, and `Hash` across a slice of domain enum variants.
///
/// # Arguments
/// * `variants` - Slice of distinct `(variant, expected_attr)` pairs.
/// * `to_attr` - `as_attr_str` projector.
/// * `from_attr` - `from_attr_str` parser.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if any roundtrip, inequality, hash, or invalid-token check fails.
fn check_attr_enum_domain<T: Copy + Clone + std::fmt::Debug + Eq + std::hash::Hash>(
    variants: &[(T, &'static str)],
    to_attr: fn(T) -> &'static str,
    from_attr: fn(&str) -> Option<T>,
) -> OlangResult<()> {
    use std::hash::Hasher as _;
    let mut seen = std::collections::HashSet::new();
    for (idx, &(val, expected_str)) in variants.iter().enumerate() {
        let copied = val;
        let cloned = clone_val(&val);
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        val.hash(&mut hasher);
        let _ = hasher.finish();
        let _ = seen.insert(val);
        check(
            copied == val
                && cloned == val
                && to_attr(val) == expected_str
                && from_attr(expected_str) == Some(val)
                && !format!("{val:?}").is_empty(),
            "attr enum variant roundtrip and traits",
        )?;
        for (other_idx, &(other_val, _)) in variants.iter().enumerate() {
            if idx != other_idx {
                check(val != other_val, "attr enum distinct variants ne")?;
            }
        }
    }
    check(
        seen.len() == variants.len() && from_attr("unknown").is_none() && from_attr("").is_none(),
        "attr enum set cardinality and unknown rejection",
    )
}

/// Exercises all six optimization and representation domain enums in `olang-types`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn optimization_and_representation_domain_enums_cover_all_branches() -> OlangResult<()> {
    use olang_types::{
        AllocPlacement, ArrayStorageKind, BoundsCheckMode, EffectFusionKind, GcLeafStatus,
        ScalarEqHint,
    };

    check_attr_enum_domain(
        &[
            (ArrayStorageKind::GenericValue, "generic_value"),
            (ArrayStorageKind::UniformFloat64, "uniform_float64"),
        ],
        ArrayStorageKind::as_attr_str,
        ArrayStorageKind::from_attr_str,
    )?;

    check_attr_enum_domain(
        &[
            (BoundsCheckMode::Checked, "checked"),
            (BoundsCheckMode::ProvablyInBounds, "provably_in_bounds"),
            (BoundsCheckMode::ExplicitUnsafe, "explicit_unsafe"),
        ],
        BoundsCheckMode::as_attr_str,
        BoundsCheckMode::from_attr_str,
    )?;

    check_attr_enum_domain(
        &[
            (AllocPlacement::MinorHeap, "minor_heap"),
            (AllocPlacement::StackFrame, "stack_frame"),
        ],
        AllocPlacement::as_attr_str,
        AllocPlacement::from_attr_str,
    )?;

    check_attr_enum_domain(
        &[
            (EffectFusionKind::EffectFreeBody, "effect_free_body"),
            (
                EffectFusionKind::OneShotTailResumptive,
                "one_shot_tail_resumptive",
            ),
            (EffectFusionKind::GeneralFiber, "general_fiber"),
        ],
        EffectFusionKind::as_attr_str,
        EffectFusionKind::from_attr_str,
    )?;

    check_attr_enum_domain(
        &[
            (GcLeafStatus::GcLeaf, "gc_leaf"),
            (GcLeafStatus::MayTriggerGc, "may_trigger_gc"),
        ],
        GcLeafStatus::as_attr_str,
        GcLeafStatus::from_attr_str,
    )?;

    check_attr_enum_domain(
        &[
            (ScalarEqHint::GenericVal, "generic_val"),
            (ScalarEqHint::ImmediateScalar, "immediate_scalar"),
        ],
        ScalarEqHint::as_attr_str,
        ScalarEqHint::from_attr_str,
    )?;

    Ok(())
}

/// Exercises `TargetArchFamily`, `ObjectContainerFormat`, `TargetAbiEnv`, `LlvmCallingConv`,
/// `MsvcCrtLinkage`, `CCompilerFlavor`, `StaticArchiverFlavor`, `NativeLinkerFlavor`, and
/// `ArtifactNamingConvention` attribute roundtrips.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn msvc_and_coff_attr_enums_cover_all_branches() -> OlangResult<()> {
    use olang_types::{
        ArtifactNamingConvention, CCompilerFlavor, LlvmCallingConv, MsvcCrtLinkage,
        NativeLinkerFlavor, ObjectContainerFormat, StaticArchiverFlavor, TargetAbiEnv,
        TargetArchFamily,
    };

    check_attr_enum_domain(
        &[
            (TargetArchFamily::X86_64, "x86_64"),
            (TargetArchFamily::Aarch64, "aarch64"),
            (TargetArchFamily::Riscv64, "riscv64"),
            (TargetArchFamily::Other, "other"),
        ],
        TargetArchFamily::as_attr_str,
        TargetArchFamily::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (ObjectContainerFormat::MachO, "macho"),
            (ObjectContainerFormat::Elf, "elf"),
            (ObjectContainerFormat::CoffPe, "coff_pe"),
        ],
        ObjectContainerFormat::as_attr_str,
        ObjectContainerFormat::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (TargetAbiEnv::PosixSysV, "posix_sysv"),
            (TargetAbiEnv::AppleDarwin, "apple_darwin"),
            (TargetAbiEnv::WindowsMsvc, "windows_msvc"),
            (TargetAbiEnv::WindowsGnu, "windows_gnu"),
        ],
        TargetAbiEnv::as_attr_str,
        TargetAbiEnv::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (LlvmCallingConv::Ccc, "ccc"),
            (LlvmCallingConv::TailCc, "tailcc"),
            (LlvmCallingConv::FastCc, "fastcc"),
            (LlvmCallingConv::Win64Cc, "win64cc"),
        ],
        LlvmCallingConv::as_attr_str,
        LlvmCallingConv::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (MsvcCrtLinkage::DynamicMd, "md"),
            (MsvcCrtLinkage::StaticMt, "mt"),
        ],
        MsvcCrtLinkage::as_attr_str,
        MsvcCrtLinkage::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (CCompilerFlavor::PosixCc, "posix_cc"),
            (CCompilerFlavor::MsvcCl, "msvc_cl"),
            (CCompilerFlavor::ClangCl, "clang_cl"),
        ],
        CCompilerFlavor::as_attr_str,
        CCompilerFlavor::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (StaticArchiverFlavor::PosixAr, "posix_ar"),
            (StaticArchiverFlavor::LlvmLib, "llvm_lib"),
            (StaticArchiverFlavor::MsvcLibExe, "msvc_lib_exe"),
        ],
        StaticArchiverFlavor::as_attr_str,
        StaticArchiverFlavor::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (NativeLinkerFlavor::MachODirectLd, "macho_direct_ld"),
            (NativeLinkerFlavor::PosixCcDriver, "posix_cc_driver"),
            (NativeLinkerFlavor::LldLinkCoff, "lld_link_coff"),
            (NativeLinkerFlavor::MsvcLinkExe, "msvc_link_exe"),
        ],
        NativeLinkerFlavor::as_attr_str,
        NativeLinkerFlavor::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (ArtifactNamingConvention::Posix, "posix"),
            (ArtifactNamingConvention::WindowsMsvc, "windows_msvc"),
        ],
        ArtifactNamingConvention::as_attr_str,
        ArtifactNamingConvention::from_attr_str,
    )
}

/// Exercises `TargetTriple` classification, `LlvmCallingConv` syntax, `MsvcCrtLinkage`, and `ArtifactNamingConvention`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn target_triple_classification_and_artifact_naming_cover_all_branches() -> OlangResult<()> {
    use olang_types::{
        ArtifactNamingConvention, LlvmCallingConv, MsvcCrtLinkage, ObjectContainerFormat,
        TargetAbiEnv, TargetArchFamily,
    };

    check(
        LlvmCallingConv::default() == LlvmCallingConv::Ccc
            && LlvmCallingConv::Ccc.mlir_attr_syntax() == "#llvm.cconv<ccc>"
            && LlvmCallingConv::TailCc.mlir_attr_syntax() == "#llvm.cconv<tailcc>"
            && LlvmCallingConv::FastCc.mlir_attr_syntax() == "#llvm.cconv<fastcc>"
            && LlvmCallingConv::Win64Cc.mlir_attr_syntax() == "#llvm.cconv<win64cc>",
        "LlvmCallingConv default and mlir_attr_syntax",
    )?;

    check(
        MsvcCrtLinkage::default() == MsvcCrtLinkage::DynamicMd
            && MsvcCrtLinkage::DynamicMd.cl_flag() == "/MD"
            && MsvcCrtLinkage::StaticMt.cl_flag() == "/MT"
            && MsvcCrtLinkage::from_cli_value("md")? == MsvcCrtLinkage::DynamicMd
            && MsvcCrtLinkage::from_cli_value("/MD")? == MsvcCrtLinkage::DynamicMd
            && MsvcCrtLinkage::from_cli_value("mt")? == MsvcCrtLinkage::StaticMt
            && MsvcCrtLinkage::from_cli_value("/MT")? == MsvcCrtLinkage::StaticMt
            && MsvcCrtLinkage::from_cli_value("bad").is_err(),
        "MsvcCrtLinkage flags and CLI parser",
    )?;

    let triple_cases = [
        (
            "x86_64-pc-windows-msvc",
            TargetArchFamily::X86_64,
            TargetAbiEnv::WindowsMsvc,
            ObjectContainerFormat::CoffPe,
            ArtifactNamingConvention::WindowsMsvc,
        ),
        (
            "amd64-pc-windows-gnu",
            TargetArchFamily::X86_64,
            TargetAbiEnv::WindowsGnu,
            ObjectContainerFormat::CoffPe,
            ArtifactNamingConvention::WindowsMsvc,
        ),
        (
            "aarch64-pc-windows-msvc",
            TargetArchFamily::Aarch64,
            TargetAbiEnv::WindowsMsvc,
            ObjectContainerFormat::CoffPe,
            ArtifactNamingConvention::WindowsMsvc,
        ),
        (
            "arm64-apple-ios",
            TargetArchFamily::Aarch64,
            TargetAbiEnv::AppleDarwin,
            ObjectContainerFormat::MachO,
            ArtifactNamingConvention::Posix,
        ),
        (
            "arm64e-pc-darwin",
            TargetArchFamily::Aarch64,
            TargetAbiEnv::AppleDarwin,
            ObjectContainerFormat::MachO,
            ArtifactNamingConvention::Posix,
        ),
        (
            "riscv64gc-unknown-linux-gnu",
            TargetArchFamily::Riscv64,
            TargetAbiEnv::PosixSysV,
            ObjectContainerFormat::Elf,
            ArtifactNamingConvention::Posix,
        ),
        (
            "wasm32-unknown-wasi",
            TargetArchFamily::Other,
            TargetAbiEnv::PosixSysV,
            ObjectContainerFormat::Elf,
            ArtifactNamingConvention::Posix,
        ),
    ];
    for &(raw, exp_arch, exp_abi, exp_fmt, exp_naming) in &triple_cases {
        let t = TargetTriple::new(raw)?;
        check(
            t.arch_family() == exp_arch
                && t.abi_env() == exp_abi
                && t.object_format() == exp_fmt
                && t.artifact_naming() == exp_naming,
            "TargetTriple classification",
        )?;
    }
    Ok(())
}

/// Exercises `ArtifactNamingConvention`, `TargetCpuPolicy`, and `PgoMode` traits and helpers.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn target_cpu_policy_and_pgo_mode_cover_all_branches() -> OlangResult<()> {
    use olang_types::{ArtifactNamingConvention, PgoMode, TargetCpuPolicy};
    use std::hash::{Hash as _, Hasher as _};
    use std::path::PathBuf;

    let posix_nm = ArtifactNamingConvention::Posix;
    let msvc_nm = ArtifactNamingConvention::WindowsMsvc;
    check(
        posix_nm.object_extension() == "o"
            && posix_nm.assembly_extension() == "s"
            && posix_nm.static_lib_prefix() == "lib"
            && posix_nm.static_lib_extension() == "a"
            && posix_nm.executable_extension().is_empty()
            && posix_nm.default_executable_name() == "a.out"
            && posix_nm.runtime_static_lib_filename() == "libolang_rt.a"
            && posix_nm.format_static_lib_filename("olang_stdlib_ff") == "libolang_stdlib_ff.a"
            && msvc_nm.object_extension() == "obj"
            && msvc_nm.assembly_extension() == "asm"
            && msvc_nm.static_lib_prefix().is_empty()
            && msvc_nm.static_lib_extension() == "lib"
            && msvc_nm.executable_extension() == "exe"
            && msvc_nm.default_executable_name() == "a.exe"
            && msvc_nm.runtime_static_lib_filename() == "olang_rt.lib"
            && msvc_nm.format_static_lib_filename("olang_stdlib_ff") == "olang_stdlib_ff.lib",
        "ArtifactNamingConvention extensions and filenames",
    )?;

    let cpu_policies = [
        (TargetCpuPolicy::default(), "generic"),
        (TargetCpuPolicy::X86_64V3Avx2Fma, "x86-64-v3"),
        (TargetCpuPolicy::Arm64NeonLse, "arm64-neon-lse"),
        (TargetCpuPolicy::HostNative, "host-native"),
        (
            TargetCpuPolicy::ExplicitCpu(NonEmptyText::new("znver5")?),
            "znver5",
        ),
    ];
    for (idx, (pol, expected_tok)) in cpu_policies.iter().enumerate() {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        pol.hash(&mut h);
        let _ = h.finish();
        check(
            pol.cache_key_token() == *expected_tok
                && pol == &clone_val(pol)
                && !format!("{pol:?}").is_empty(),
            "TargetCpuPolicy traits and cache_key_token",
        )?;
        for (other_idx, (other_pol, _)) in cpu_policies.iter().enumerate() {
            if idx != other_idx {
                check(pol != other_pol, "TargetCpuPolicy distinct variants ne")?;
            }
        }
    }

    let pgo_modes = [
        PgoMode::default(),
        PgoMode::InstrumentGenerate(None),
        PgoMode::InstrumentGenerate(Some(PathBuf::from("pgo-dir"))),
        PgoMode::ProfileUse(PathBuf::from("merged.profdata")),
    ];
    for (idx, mode) in pgo_modes.iter().enumerate() {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        mode.hash(&mut h);
        let _ = h.finish();
        check(
            mode == &clone_val(mode) && !format!("{mode:?}").is_empty(),
            "PgoMode traits",
        )?;
        for (other_idx, other_mode) in pgo_modes.iter().enumerate() {
            if idx != other_idx {
                check(mode != other_mode, "PgoMode distinct variants ne")?;
            }
        }
    }
    Ok(())
}
