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
        (
            "--convert-oml-to-llvm-wasm",
            OptPassPipeline::ConvertOmlToLlvmWasm,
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
    let gc_wasm = GcRootLoweringMode::WasmLinearShadowStack;
    let mut gc_hasher = std::collections::hash_map::DefaultHasher::new();
    gc_def.hash(&mut gc_hasher);
    gc_fb.hash(&mut gc_hasher);
    gc_wasm.hash(&mut gc_hasher);
    let _ = gc_hasher.finish();
    let t_wasm_gc = TargetTriple::new("wasm32-wasip1")?;
    let t_wasm64_elf = TargetTriple::new("wasm64-unknown-linux-gnu")?;
    let t_nat_gc = TargetTriple::new("x86_64-unknown-linux-gnu")?;
    let t_rv64_gc = TargetTriple::new("riscv64gc-unknown-linux-gnu")?;
    let t_s390x_gc = TargetTriple::new("s390x-unknown-linux-gnu")?;
    check(
        gc_def == GcRootLoweringMode::StatepointStackmaps
            && gc_def.uses_statepoints()
            && !gc_fb.uses_statepoints()
            && !gc_wasm.uses_statepoints()
            && GcRootLoweringMode::default_for_target(&t_wasm_gc) == gc_wasm
            && GcRootLoweringMode::default_for_target(&t_wasm64_elf) == gc_wasm
            && GcRootLoweringMode::default_for_target(&t_nat_gc) == gc_def
            && GcRootLoweringMode::default_for_target(&t_rv64_gc) == gc_def
            && GcRootLoweringMode::default_for_target(&t_s390x_gc) == gc_fb
            && gc_def == clone_val(&gc_def)
            && gc_def != gc_fb
            && gc_fb != gc_wasm
            && !format!("{gc_def:?}{gc_fb:?}{gc_wasm:?}").is_empty(),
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
    let up_unit = UpperIdent::unit_ctor();
    let up_nil = UpperIdent::nil_ctor();
    let up_cons = UpperIdent::cons_ctor();
    check(
        up_a.as_str() == "Alpha_1'"
            && up_unit.as_str() == "()"
            && up_nil.as_str() == "[]"
            && up_cons.as_str() == "( :: )",
        "UpperIdent as_str and special ctors",
    )?;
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
/// and `MsvcCrtLinkage` attribute roundtrips.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn target_arch_format_and_abi_attr_enums_cover_all_branches() -> OlangResult<()> {
    use olang_types::{
        LlvmCallingConv, MsvcCrtLinkage, ObjectContainerFormat, TargetAbiEnv, TargetArchFamily,
    };

    check_attr_enum_domain(
        &[
            (TargetArchFamily::X86_64, "x86_64"),
            (TargetArchFamily::Aarch64, "aarch64"),
            (TargetArchFamily::Riscv64, "riscv64"),
            (TargetArchFamily::Wasm32, "wasm32"),
            (TargetArchFamily::Wasm64, "wasm64"),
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
            (ObjectContainerFormat::Wasm, "wasm"),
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
            (TargetAbiEnv::WasiPreview1, "wasi_p1"),
            (TargetAbiEnv::WasiPreview1Threads, "wasi_p1_threads"),
            (TargetAbiEnv::WasiPreview2, "wasi_p2"),
            (TargetAbiEnv::WasmFreestanding, "wasm_freestanding"),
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
    )
}

/// Exercises `CCompilerFlavor`, `StaticArchiverFlavor`, `NativeLinkerFlavor`, and
/// `ArtifactNamingConvention` attribute roundtrips.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn toolchain_flavor_and_naming_attr_enums_cover_all_branches() -> OlangResult<()> {
    use olang_types::{
        ArtifactNamingConvention, CCompilerFlavor, NativeLinkerFlavor, StaticArchiverFlavor,
    };

    check_attr_enum_domain(
        &[
            (CCompilerFlavor::PosixCc, "posix_cc"),
            (CCompilerFlavor::MsvcCl, "msvc_cl"),
            (CCompilerFlavor::ClangCl, "clang_cl"),
            (CCompilerFlavor::WasiClang, "wasi_clang"),
            (
                CCompilerFlavor::FreestandingWasmClang,
                "freestanding_wasm_clang",
            ),
        ],
        CCompilerFlavor::as_attr_str,
        CCompilerFlavor::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (StaticArchiverFlavor::PosixAr, "posix_ar"),
            (StaticArchiverFlavor::LlvmAr, "llvm_ar"),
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
            (NativeLinkerFlavor::WasmLd, "wasm_ld"),
            (NativeLinkerFlavor::WasmComponentLd, "wasm_component_ld"),
        ],
        NativeLinkerFlavor::as_attr_str,
        NativeLinkerFlavor::from_attr_str,
    )?;
    check_attr_enum_domain(
        &[
            (ArtifactNamingConvention::Posix, "posix"),
            (ArtifactNamingConvention::WindowsMsvc, "windows_msvc"),
            (ArtifactNamingConvention::Wasm, "wasm"),
        ],
        ArtifactNamingConvention::as_attr_str,
        ArtifactNamingConvention::from_attr_str,
    )
}

/// Exercises native `TargetTriple` classification, `LlvmCallingConv` syntax, and `MsvcCrtLinkage`.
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

    let native_cases = [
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
            "sparc64-unknown-linux-gnu",
            TargetArchFamily::Other,
            TargetAbiEnv::PosixSysV,
            ObjectContainerFormat::Elf,
            ArtifactNamingConvention::Posix,
        ),
    ];
    for &(raw, exp_arch, exp_abi, exp_fmt, exp_naming) in &native_cases {
        let t = TargetTriple::new(raw)?;
        check(
            !t.is_wasm()
                && t.arch_family() == exp_arch
                && t.abi_env() == exp_abi
                && t.object_format() == exp_fmt
                && t.artifact_naming() == exp_naming,
            "Native TargetTriple classification",
        )?;
    }
    Ok(())
}

/// Exercises WebAssembly `TargetTriple` classification across WASI Preview 1/2, threads, freestanding, and Memory64.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn wasm_target_triple_classification_covers_all_branches() -> OlangResult<()> {
    use olang_types::{
        ArtifactNamingConvention, ObjectContainerFormat, TargetAbiEnv, TargetArchFamily,
    };

    let wasm_cases = [
        (
            "wasm32-unknown-wasi",
            TargetArchFamily::Wasm32,
            TargetAbiEnv::WasiPreview1,
        ),
        (
            "wasm32-wasip1",
            TargetArchFamily::Wasm32,
            TargetAbiEnv::WasiPreview1,
        ),
        (
            "wasm32-wasip1-threads",
            TargetArchFamily::Wasm32,
            TargetAbiEnv::WasiPreview1Threads,
        ),
        (
            "wasm32-wasip2",
            TargetArchFamily::Wasm32,
            TargetAbiEnv::WasiPreview2,
        ),
        (
            "wasm32-unknown-unknown",
            TargetArchFamily::Wasm32,
            TargetAbiEnv::WasmFreestanding,
        ),
        (
            "wasm32-custom-threads",
            TargetArchFamily::Wasm32,
            TargetAbiEnv::WasmFreestanding,
        ),
        (
            "wasm64-unknown-unknown",
            TargetArchFamily::Wasm64,
            TargetAbiEnv::WasmFreestanding,
        ),
    ];
    for &(raw, exp_arch, exp_abi) in &wasm_cases {
        let t = TargetTriple::new(raw)?;
        check(
            t.is_wasm()
                && t.arch_family() == exp_arch
                && t.abi_env() == exp_abi
                && t.object_format() == ObjectContainerFormat::Wasm
                && t.artifact_naming() == ArtifactNamingConvention::Wasm,
            "WASM TargetTriple classification",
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
    let wasm_nm = ArtifactNamingConvention::Wasm;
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
            && msvc_nm.format_static_lib_filename("olang_stdlib_ff") == "olang_stdlib_ff.lib"
            && wasm_nm.object_extension() == "o"
            && wasm_nm.assembly_extension() == "s"
            && wasm_nm.static_lib_prefix() == "lib"
            && wasm_nm.static_lib_extension() == "a"
            && wasm_nm.executable_extension() == "wasm"
            && wasm_nm.default_executable_name() == "a.wasm"
            && wasm_nm.runtime_static_lib_filename() == "libolang_rt.a"
            && wasm_nm.format_static_lib_filename("olang_stdlib_ff") == "libolang_stdlib_ff.a",
        "ArtifactNamingConvention extensions and filenames",
    )?;

    let cpu_policies = [
        (TargetCpuPolicy::default(), "generic"),
        (TargetCpuPolicy::X86_64V3Avx2Fma, "x86-64-v3"),
        (TargetCpuPolicy::Arm64NeonLse, "arm64-neon-lse"),
        (
            TargetCpuPolicy::WasmSimd128TailCall,
            "wasm-simd128-tailcall",
        ),
        (TargetCpuPolicy::WasmRelaxedSimd, "wasm-relaxed-simd"),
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

/// Exercises `PointerBitWidth`, `WasmExecModel`, and `WasmPageCount` validation and bounds.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn wasm_pointer_exec_model_and_page_count_cover_all_branches() -> OlangResult<()> {
    use olang_types::{
        PointerBitWidth, TargetAbiEnv, TargetArchFamily, WASM_PAGE_SIZE_BYTES, WASM32_MAX_PAGES,
        WASM64_MAX_PAGES, WasmExecModel, WasmPageCount,
    };
    use std::hash::{Hash as _, Hasher as _};

    let b32 = TargetArchFamily::Wasm32.pointer_bit_width();
    let b64 = TargetArchFamily::Wasm64.pointer_bit_width();
    let mut ptr_hasher = std::collections::hash_map::DefaultHasher::new();
    b32.hash(&mut ptr_hasher);
    b64.hash(&mut ptr_hasher);
    let _ = ptr_hasher.finish();
    check(
        b32 == PointerBitWidth::Bits32
            && b32 == clone_val(&b32)
            && b32 != b64
            && b32.bit_width() == 32
            && b32.byte_width() == 4
            && b64.bit_width() == 64
            && b64.byte_width() == 8
            && TargetArchFamily::X86_64.pointer_bit_width() == PointerBitWidth::Bits64
            && !format!("{b32:?}{b64:?}").is_empty(),
        "PointerBitWidth traits and sizes",
    )?;

    check_attr_enum_domain(
        &[
            (WasmExecModel::Command, "command"),
            (WasmExecModel::Reactor, "reactor"),
        ],
        WasmExecModel::as_attr_str,
        WasmExecModel::from_attr_str,
    )?;
    check(
        WasmExecModel::default_for_abi(TargetAbiEnv::WasmFreestanding) == WasmExecModel::Reactor
            && WasmExecModel::default_for_abi(TargetAbiEnv::WasiPreview1) == WasmExecModel::Command
            && WasmExecModel::default_for_abi(TargetAbiEnv::WasiPreview2) == WasmExecModel::Command
            && WasmExecModel::from_cli_value("command")? == WasmExecModel::Command
            && WasmExecModel::from_cli_value("reactor")? == WasmExecModel::Reactor
            && WasmExecModel::from_cli_value("invalid").is_err(),
        "WasmExecModel CLI and ABI defaults",
    )?;

    let p1 = WasmPageCount::new_for_arch(1, TargetArchFamily::Wasm32)?;
    let p_max32 = WasmPageCount::from_exact_bytes(
        u64::from(WASM32_MAX_PAGES) * WASM_PAGE_SIZE_BYTES,
        TargetArchFamily::Wasm32,
    )?;
    let p_w64 = WasmPageCount::new_for_arch(WASM32_MAX_PAGES + 1, TargetArchFamily::Wasm64)?;
    let mut page_hasher = std::collections::hash_map::DefaultHasher::new();
    p1.hash(&mut page_hasher);
    let _ = page_hasher.finish();
    check(
        p1.pages() == 1
            && p1.byte_len() == WASM_PAGE_SIZE_BYTES
            && p1 < p_max32
            && p1 <= p_max32
            && p1 == clone_val(&p1)
            && !format!("{p1:?}{p_w64:?}").is_empty()
            && WasmPageCount::new_for_arch(0, TargetArchFamily::Wasm32).is_err()
            && WasmPageCount::new_for_arch(WASM32_MAX_PAGES + 1, TargetArchFamily::Wasm32).is_err()
            && WasmPageCount::new_for_arch(WASM64_MAX_PAGES + 1, TargetArchFamily::Wasm64).is_err()
            && WasmPageCount::from_exact_bytes(0, TargetArchFamily::Wasm32).is_err()
            && WasmPageCount::from_exact_bytes(1024, TargetArchFamily::Wasm32).is_err()
            && WasmPageCount::from_exact_bytes(
                (u64::from(u32::MAX) + 2) * WASM_PAGE_SIZE_BYTES,
                TargetArchFamily::Wasm64,
            )
            .is_err(),
        "WasmPageCount validation and bounds",
    )
}

/// Exercises `WasmStackBytes`, `WasmMemorySharing`, and `WasmMemoryBounds` invariants.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn wasm_stack_bytes_and_memory_bounds_cover_all_branches() -> OlangResult<()> {
    use olang_types::{
        TargetArchFamily, WASM_PAGE_SIZE_BYTES, WASM32_MAX_PAGES, WasmMemoryBounds,
        WasmMemorySharing, WasmPageCount, WasmStackBytes,
    };
    use std::hash::{Hash as _, Hasher as _};

    let p1 = WasmPageCount::new_for_arch(1, TargetArchFamily::Wasm32)?;
    let p_max32 = WasmPageCount::new_for_arch(WASM32_MAX_PAGES, TargetArchFamily::Wasm32)?;
    let stk_def = WasmStackBytes::default();
    let stk_min = WasmStackBytes::new(WasmStackBytes::MIN_BYTES)?;
    let mut stack_hasher = std::collections::hash_map::DefaultHasher::new();
    stk_def.hash(&mut stack_hasher);
    let _ = stack_hasher.finish();
    check(
        stk_def.bytes() == WasmStackBytes::DEFAULT_BYTES
            && stk_min < stk_def
            && stk_def == clone_val(&stk_def)
            && !format!("{stk_def:?}").is_empty()
            && WasmStackBytes::new(0).is_err()
            && WasmStackBytes::new(WasmStackBytes::MIN_BYTES + 16).is_err()
            && WasmStackBytes::new(WasmStackBytes::MAX_BYTES + WASM_PAGE_SIZE_BYTES).is_err(),
        "WasmStackBytes validation",
    )?;

    let mb_def = WasmMemoryBounds::default();
    let mb_unshared = WasmMemoryBounds::new(Some(p1), Some(p_max32), WasmMemorySharing::Unshared)?;
    let mb_shared =
        WasmMemoryBounds::new(Some(p1), Some(p_max32), WasmMemorySharing::SharedThreads)?;
    let mut bounds_hasher = std::collections::hash_map::DefaultHasher::new();
    mb_def.hash(&mut bounds_hasher);
    mb_shared.hash(&mut bounds_hasher);
    let _ = bounds_hasher.finish();
    check(
        mb_def.initial().is_none()
            && mb_def.maximum().is_none()
            && mb_def.sharing() == WasmMemorySharing::default()
            && mb_unshared.initial() == Some(p1)
            && mb_unshared.maximum() == Some(p_max32)
            && mb_shared.sharing() == WasmMemorySharing::SharedThreads
            && mb_unshared != mb_shared
            && mb_shared == clone_val(&mb_shared)
            && !format!("{mb_def:?}{mb_shared:?}").is_empty()
            && WasmMemoryBounds::new(Some(p_max32), Some(p1), WasmMemorySharing::Unshared).is_err()
            && WasmMemoryBounds::new(Some(p1), None, WasmMemorySharing::SharedThreads).is_err(),
        "WasmMemoryBounds invariants",
    )
}

/// Exercises `WasmFeatureFlag` LLVM/Binaryen tokens, aliases, and ordering.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn wasm_feature_flags_cover_all_branches() -> OlangResult<()> {
    use olang_types::WasmFeatureFlag;
    use std::hash::{Hash as _, Hasher as _};

    let all_flags = [
        (WasmFeatureFlag::Simd128, "simd128", "--enable-simd"),
        (
            WasmFeatureFlag::RelaxedSimd,
            "relaxed-simd",
            "--enable-relaxed-simd",
        ),
        (WasmFeatureFlag::TailCall, "tail-call", "--enable-tail-call"),
        (
            WasmFeatureFlag::BulkMemory,
            "bulk-memory",
            "--enable-bulk-memory",
        ),
        (
            WasmFeatureFlag::MutableGlobals,
            "mutable-globals",
            "--enable-mutable-globals",
        ),
        (WasmFeatureFlag::SignExt, "sign-ext", "--enable-sign-ext"),
        (
            WasmFeatureFlag::NonTrappingFpToInt,
            "nontrapping-fptoint",
            "--enable-nontrapping-float-to-int",
        ),
        (
            WasmFeatureFlag::ReferenceTypes,
            "reference-types",
            "--enable-reference-types",
        ),
        (
            WasmFeatureFlag::MultiValue,
            "multivalue",
            "--enable-multivalue",
        ),
        (
            WasmFeatureFlag::ExtendedConst,
            "extended-const",
            "--enable-extended-const",
        ),
        (
            WasmFeatureFlag::ExceptionHandling,
            "exception-handling",
            "--enable-exception-handling",
        ),
        (WasmFeatureFlag::Atomics, "atomics", "--enable-threads"),
        (WasmFeatureFlag::Memory64, "memory64", "--enable-memory64"),
        (
            WasmFeatureFlag::WideArithmetic,
            "wide-arithmetic",
            "--enable-wide-arithmetic",
        ),
    ];
    for &(flag, llvm_tok, bin_tok) in &all_flags {
        let mut flag_hasher = std::collections::hash_map::DefaultHasher::new();
        flag.hash(&mut flag_hasher);
        let _ = flag_hasher.finish();
        check(
            flag.llvm_feature_name() == llvm_tok
                && flag.binaryen_enable_flag() == bin_tok
                && WasmFeatureFlag::from_name(llvm_tok) == Some(flag)
                && flag == clone_val(&flag)
                && !format!("{flag:?}").is_empty(),
            "WasmFeatureFlag roundtrip",
        )?;
    }
    check(
        WasmFeatureFlag::from_name("simd") == Some(WasmFeatureFlag::Simd128)
            && WasmFeatureFlag::from_name("threads") == Some(WasmFeatureFlag::Atomics)
            && WasmFeatureFlag::from_name("unknown-prop").is_none()
            && WasmFeatureFlag::Simd128 < WasmFeatureFlag::WideArithmetic,
        "WasmFeatureFlag aliases and Ord",
    )
}

/// Exercises `WasmFeatureSet` presets, modifiers, target selection, and cache keys.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn wasm_feature_sets_cover_all_branches() -> OlangResult<()> {
    use olang_types::{TargetCpuPolicy, WasmFeatureFlag, WasmFeatureSet};
    use std::hash::{Hash as _, Hasher as _};

    let fs_mvp = WasmFeatureSet::empty_mvp();
    let fs_def = WasmFeatureSet::default();
    let fs_rel = WasmFeatureSet::max_performance_relaxed_simd();
    let fs_thr = WasmFeatureSet::multicore_shared_threads();
    let fs_m64 = WasmFeatureSet::memory64_modern();
    let fs_mod = fs_def
        .clone()
        .with_enabled(WasmFeatureFlag::WideArithmetic)
        .with_disabled(WasmFeatureFlag::TailCall);
    let t_thr = TargetTriple::new("wasm32-wasip1-threads")?;
    let t_w64 = TargetTriple::new("wasm64-unknown-unknown")?;
    let t_p1 = TargetTriple::new("wasm32-wasip1")?;
    let fs_for_thr = WasmFeatureSet::for_target_and_cpu(&t_thr, &TargetCpuPolicy::GenericBaseline);
    let fs_for_w64 = WasmFeatureSet::for_target_and_cpu(&t_w64, &TargetCpuPolicy::WasmRelaxedSimd);
    let fs_for_p1 =
        WasmFeatureSet::for_target_and_cpu(&t_p1, &TargetCpuPolicy::WasmSimd128TailCall);
    let mut set_hasher = std::collections::hash_map::DefaultHasher::new();
    fs_def.hash(&mut set_hasher);
    let _ = set_hasher.finish();
    check(
        fs_mvp.to_llvm_features_string().is_empty()
            && fs_mvp.cache_key_token() == "mvp"
            && fs_mvp.to_binaryen_flags().is_empty()
            && fs_def.contains(WasmFeatureFlag::Simd128)
            && !fs_def.contains(WasmFeatureFlag::RelaxedSimd)
            && fs_rel.contains(WasmFeatureFlag::RelaxedSimd)
            && fs_thr.contains(WasmFeatureFlag::Atomics)
            && fs_m64.contains(WasmFeatureFlag::Memory64)
            && fs_mod.contains(WasmFeatureFlag::WideArithmetic)
            && !fs_mod.contains(WasmFeatureFlag::TailCall)
            && fs_for_thr.contains(WasmFeatureFlag::Atomics)
            && fs_for_w64.contains(WasmFeatureFlag::Memory64)
            && fs_for_w64.contains(WasmFeatureFlag::RelaxedSimd)
            && !fs_for_p1.contains(WasmFeatureFlag::Atomics)
            && fs_def.to_llvm_features_string().contains("+simd128")
            && fs_def.to_binaryen_flags().contains(&"--enable-tail-call")
            && !fs_def.cache_key_token().is_empty()
            && fs_def != fs_mvp
            && !format!("{fs_def:?}").is_empty(),
        "WasmFeatureSet builders and formatting",
    )
}

/// Exercises `WasmEhMode` and `WasmFiberMode` CLI parsers and derived traits.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn wasm_eh_and_fiber_modes_cover_all_branches() -> OlangResult<()> {
    use olang_types::{WasmEhMode, WasmFiberMode};
    use std::hash::{Hash as _, Hasher as _};

    let eh_def = WasmEhMode::default();
    let eh_async = WasmEhMode::AsyncifyUnwind;
    let mut eh_hasher = std::collections::hash_map::DefaultHasher::new();
    eh_def.hash(&mut eh_hasher);
    let _ = eh_hasher.finish();
    check(
        eh_def == WasmEhMode::NativeWasmTag
            && eh_def.as_attr_str() == "native"
            && eh_async.as_attr_str() == "asyncify"
            && WasmEhMode::from_cli_value("native")? == eh_def
            && WasmEhMode::from_cli_value("asyncify")? == eh_async
            && WasmEhMode::from_cli_value("bad").is_err()
            && eh_def == clone_val(&eh_def)
            && eh_def != eh_async
            && !format!("{eh_def:?}{eh_async:?}").is_empty(),
        "WasmEhMode coverage",
    )?;

    let fib_modes = [
        (WasmFiberMode::default(), "auto"),
        (WasmFiberMode::AlwaysAsyncify, "asyncify"),
        (WasmFiberMode::WasmFxCont, "wasmfx"),
        (WasmFiberMode::DisabledTrap, "trap"),
    ];
    for &(fm, tok) in &fib_modes {
        let mut fiber_hasher = std::collections::hash_map::DefaultHasher::new();
        fm.hash(&mut fiber_hasher);
        let _ = fiber_hasher.finish();
        check(
            fm.as_attr_str() == tok
                && WasmFiberMode::from_cli_value(tok)? == fm
                && fm == clone_val(&fm)
                && !format!("{fm:?}").is_empty(),
            "WasmFiberMode roundtrip",
        )?;
    }
    check(
        WasmFiberMode::from_cli_value("bad").is_err()
            && WasmFiberMode::AutoDemandAsyncify != WasmFiberMode::WasmFxCont,
        "WasmFiberMode error and ne",
    )
}

/// Exercises `WasmOptMode` and `WasmBindingsMode` CLI parsing, level resolution, and state transitions.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn wasm_opt_and_bindings_modes_cover_all_branches() -> OlangResult<()> {
    use olang_types::{WasmBindingsMode, WasmOptMode, compiler::OptimizationLevel};
    use std::hash::{Hash as _, Hasher as _};

    let opt_pairs = [
        ("O2", WasmOptMode::O2, Some("-O2")),
        ("-O2", WasmOptMode::O2, Some("-O2")),
        ("O3", WasmOptMode::O3, Some("-O3")),
        ("-O3", WasmOptMode::O3, Some("-O3")),
        ("O4", WasmOptMode::O4, Some("-O4")),
        ("-O4", WasmOptMode::O4, Some("-O4")),
        ("Os", WasmOptMode::Os, Some("-Os")),
        ("-Os", WasmOptMode::Os, Some("-Os")),
        ("Oz", WasmOptMode::Oz, Some("-Oz")),
        ("-Oz", WasmOptMode::Oz, Some("-Oz")),
        ("off", WasmOptMode::Disabled, None),
        ("none", WasmOptMode::Disabled, None),
        ("disabled", WasmOptMode::Disabled, None),
    ];
    for &(raw, exp, exp_flag) in &opt_pairs {
        let parsed = WasmOptMode::from_cli_value(raw)?;
        let mut opt_hasher = std::collections::hash_map::DefaultHasher::new();
        parsed.hash(&mut opt_hasher);
        let _ = opt_hasher.finish();
        check(
            parsed == exp
                && parsed.resolve_binaryen_level_flag(OptimizationLevel::O3) == exp_flag
                && parsed == clone_val(&parsed)
                && !format!("{parsed:?}").is_empty(),
            "WasmOptMode parse and resolve",
        )?;
    }
    let auto_opt = WasmOptMode::default();
    check(
        auto_opt == WasmOptMode::AutoByOptLevel
            && auto_opt
                .resolve_binaryen_level_flag(OptimizationLevel::O0)
                .is_none()
            && auto_opt
                .resolve_binaryen_level_flag(OptimizationLevel::O1)
                .is_none()
            && auto_opt
                .resolve_binaryen_level_flag(OptimizationLevel::O2)
                .is_none()
            && auto_opt.resolve_binaryen_level_flag(OptimizationLevel::O3) == Some("-O2")
            && auto_opt != WasmOptMode::Oz
            && WasmOptMode::from_cli_value("O9").is_err(),
        "WasmOptMode auto and error",
    )?;

    let bm_dis = WasmBindingsMode::default();
    let bm_js = bm_dis.with_esm_ts();
    let bm_wit = bm_dis.with_wit();
    let bm_both1 = bm_js.with_wit();
    let bm_both2 = bm_wit.with_esm_ts();
    let mut bind_hasher = std::collections::hash_map::DefaultHasher::new();
    bm_both1.hash(&mut bind_hasher);
    let _ = bind_hasher.finish();
    check(
        bm_dis == WasmBindingsMode::Disabled
            && !bm_dis.emits_esm_ts()
            && !bm_dis.emits_wit()
            && bm_js == WasmBindingsMode::EsmAndTypeScript
            && bm_js.with_esm_ts() == bm_js
            && bm_js.emits_esm_ts()
            && !bm_js.emits_wit()
            && bm_wit == WasmBindingsMode::WitOnly
            && bm_wit.with_wit() == bm_wit
            && !bm_wit.emits_esm_ts()
            && bm_wit.emits_wit()
            && bm_both1 == WasmBindingsMode::EsmTypeScriptAndWit
            && bm_both1 == bm_both2
            && bm_both1.with_esm_ts() == bm_both1
            && bm_both1.with_wit() == bm_both1
            && bm_both1.emits_esm_ts()
            && bm_both1.emits_wit()
            && bm_dis != bm_both1
            && bm_both1 == clone_val(&bm_both1)
            && !format!("{bm_dis:?}{bm_both1:?}").is_empty(),
        "WasmBindingsMode transitions",
    )
}

/// Exercises `ArtifactExtensionPolicy`, `PackModulePrefix`, and `CAbiBlockTag`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn phase1a_artifact_pack_and_cabi_cover_all_branches() -> OlangResult<()> {
    use olang_types::{ArtifactExtensionPolicy, CAbiBlockTag, PackModulePrefix};
    use std::hash::{Hash as _, Hasher as _};

    let std_pol = ArtifactExtensionPolicy::default();
    let ol_pol = ArtifactExtensionPolicy::ExplicitOlangExtensions;
    let mut pol_hasher = std::collections::hash_map::DefaultHasher::new();
    std_pol.hash(&mut pol_hasher);
    ol_pol.hash(&mut pol_hasher);
    let _ = pol_hasher.finish();
    check(
        std_pol == ArtifactExtensionPolicy::StandardOcamlExtensions
            && std_pol.cmi_extension() == "cmi"
            && std_pol.cmx_extension() == "cmx"
            && std_pol.cmxa_extension() == "cmxa"
            && std_pol.cmxs_extension() == "cmxs"
            && std_pol.cmt_extension() == "cmt"
            && std_pol.cmti_extension() == "cmti"
            && std_pol.cmo_extension() == "cmo"
            && std_pol.cma_extension() == "cma"
            && std_pol.cmi_lookup_order() == ["cmi", "ocmi"]
            && std_pol.cmx_lookup_order() == ["cmx", "ocmx"]
            && ol_pol.cmi_extension() == "ocmi"
            && ol_pol.cmx_extension() == "ocmx"
            && ol_pol.cmxa_extension() == "ocmxa"
            && ol_pol.cmxs_extension() == "cmxs"
            && ol_pol.cmt_extension() == "ocmt"
            && ol_pol.cmti_extension() == "ocmti"
            && ol_pol.cmo_extension() == "ocmo"
            && ol_pol.cma_extension() == "ocma"
            && ol_pol.cmi_lookup_order() == ["ocmi", "cmi"]
            && ol_pol.cmx_lookup_order() == ["ocmx", "cmx"]
            && clone_val(&std_pol) != ol_pol
            && !format!("{std_pol:?}{ol_pol:?}").is_empty(),
        "ArtifactExtensionPolicy",
    )?;

    let pack_single = PackModulePrefix::new("Mylib")?;
    let pack_nested = PackModulePrefix::new("Outer.Inner")?;
    let helper = UpperIdent::new("Helper")?;
    check_ord_hash(&pack_single, &pack_nested)?;
    check(
        pack_single.as_dotted_str() == "Mylib"
            && pack_single.as_mangled_prefix() == "Mylib"
            && pack_nested.as_dotted_str() == "Outer.Inner"
            && pack_nested.as_mangled_prefix() == "Outer__Inner"
            && pack_nested.qualify_unit(&helper) == "Outer__Inner__Helper",
        "PackModulePrefix",
    )?;
    for bad_pack in ["", "lower", "Outer..Inner", "Outer.lower", ".Top", "Top."] {
        check(PackModulePrefix::new(bad_pack).is_err(), bad_pack)?;
    }

    check(CAbiBlockTag::new(256).is_err(), "tag_t > 255 rejected")?;
    let c_tag0 = CAbiBlockTag::new(0)?;
    let c_tag_dbl = CAbiBlockTag::from_block_tag(BlockTag::Double);
    check_ord_hash(&c_tag0, &c_tag_dbl)?;
    check(
        c_tag0.as_c_uint() == 0
            && c_tag0.to_byte() == 0
            && c_tag0.to_block_tag() == BlockTag::Structured(0)
            && c_tag_dbl.as_c_uint() == 253
            && c_tag_dbl.to_block_tag() == BlockTag::Double,
        "CAbiBlockTag",
    )
}

/// Exercises `ArbitraryRootBitmap` inline (`< 64`) and spilled (`>= 64`) root slot operations.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn phase1a_arbitrary_root_bitmap_covers_all_branches() -> OlangResult<()> {
    use olang_types::ArbitraryRootBitmap;
    use std::hash::{Hash as _, Hasher as _};

    let mut bm = ArbitraryRootBitmap::new();
    check(
        bm.is_empty()
            && bm.count_ones() == 0
            && bm.to_words_le() == vec![0]
            && ArbitraryRootBitmap::from_words_le(&[]).is_empty(),
        "empty ArbitraryRootBitmap",
    )?;
    bm.clear_slot(500);
    bm.set_slot(0);
    bm.set_slot(63);
    check(
        !bm.is_empty()
            && bm.contains_slot(0)
            && bm.contains_slot(63)
            && !bm.contains_slot(1)
            && !bm.contains_slot(64),
        "inline ArbitraryRootBitmap",
    )?;
    bm.set_slot(130);
    bm.set_slot(65);
    let mut bm_hasher = std::collections::hash_map::DefaultHasher::new();
    bm.hash(&mut bm_hasher);
    let _ = bm_hasher.finish();
    check(
        bm.count_ones() == 4
            && bm.contains_slot(65)
            && bm.contains_slot(130)
            && !bm.contains_slot(66)
            && !bm.contains_slot(300)
            && bm.set_slots() == vec![0, 63, 65, 130],
        "spilled ArbitraryRootBitmap >= 64 slots",
    )?;
    let words = bm.to_words_le();
    let roundtrip = ArbitraryRootBitmap::from_words_le(&words);
    check(
        roundtrip == bm && clone_val(&bm) == roundtrip && !format!("{bm:?}").is_empty(),
        "ArbitraryRootBitmap words roundtrip",
    )?;
    bm.clear_slot(63);
    bm.clear_slot(130);
    bm.clear_slot(65);
    bm.clear_slot(0);
    let trimmed_from_trailing = ArbitraryRootBitmap::from_words_le(&[0, 0, 0]);
    check(
        bm.is_empty() && bm == trimmed_from_trailing && bm != roundtrip,
        "ArbitraryRootBitmap canonical trim",
    )
}

/// Exercises `Utf16LineCol` and `Utf16Span` UTF-8 <-> UTF-16 conversions across BMP and astral codepoints.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn phase1a_utf16_spans_cover_all_branches() -> OlangResult<()> {
    use olang_types::{Utf16LineCol, Utf16Span};
    use std::hash::{Hash as _, Hasher as _};

    let doc = "aλ🦀\r\nz";
    let p0 = Utf16LineCol::default();
    let p_crab_after = Utf16LineCol::from_utf8_offset(doc, ByteOffset::new(7))?;
    let p_line2_end = Utf16LineCol::from_utf8_offset(doc, ByteOffset::new(doc.len()))?;
    check_ord_hash(&p0, &p_crab_after)?;
    check(
        p0 == Utf16LineCol::new(0, 0)
            && p_crab_after == Utf16LineCol::new(0, 4)
            && p_crab_after.line() == 0
            && p_crab_after.character_utf16() == 4
            && p_line2_end == Utf16LineCol::new(1, 1)
            && p0.to_utf8_offset(doc)? == ByteOffset::new(0)
            && p_crab_after.to_utf8_offset(doc)? == ByteOffset::new(7)
            && p_line2_end.to_utf8_offset(doc)? == ByteOffset::new(doc.len()),
        "Utf16LineCol <-> ByteOffset with BMP, astral surrogate, and CRLF",
    )?;
    check(
        Utf16LineCol::from_utf8_offset(doc, ByteOffset::new(2)).is_err()
            && Utf16LineCol::from_utf8_offset(doc, ByteOffset::new(99)).is_err()
            && Utf16LineCol::new(0, 3).to_utf8_offset(doc).is_err()
            && Utf16LineCol::new(0, 9).to_utf8_offset(doc).is_err()
            && Utf16LineCol::new(1, 9).to_utf8_offset(doc).is_err()
            && Utf16LineCol::new(5, 0).to_utf8_offset(doc).is_err(),
        "Utf16LineCol invalid boundary errors",
    )?;

    let empty_u16 = Utf16Span::default();
    let u16_span = Utf16Span::from_utf8_span(
        doc,
        SourceSpan::new(ByteOffset::new(1), ByteOffset::new(10))?,
    )?;
    let mut u16_hasher = std::collections::hash_map::DefaultHasher::new();
    u16_span.hash(&mut u16_hasher);
    let _ = u16_hasher.finish();
    check(
        empty_u16.is_empty()
            && Utf16Span::new(Utf16LineCol::new(0, 2), Utf16LineCol::new(0, 4))?.start()
                == Utf16LineCol::new(0, 2)
            && !Utf16Span::new(Utf16LineCol::new(0, 2), Utf16LineCol::new(0, 4))?.is_empty()
            && !u16_span.is_empty()
            && u16_span.end() == Utf16LineCol::new(1, 1)
            && u16_span.to_utf8_span(doc)?
                == SourceSpan::new(ByteOffset::new(1), ByteOffset::new(10))?
            && clone_val(&u16_span) != empty_u16
            && Utf16Span::new(p_line2_end, p0).is_err()
            && Utf16Span::from_utf8_span(
                doc,
                SourceSpan::new(ByteOffset::new(2), ByteOffset::new(7))?,
            )
            .is_err()
            && Utf16Span::from_utf8_span(
                doc,
                SourceSpan::new(ByteOffset::new(0), ByteOffset::new(99))?,
            )
            .is_err()
            && Utf16Span::new(Utf16LineCol::new(0, 3), Utf16LineCol::new(0, 4))?
                .to_utf8_span(doc)
                .is_err()
            && Utf16Span::new(Utf16LineCol::new(0, 0), Utf16LineCol::new(0, 9))?
                .to_utf8_span(doc)
                .is_err()
            && !format!("{u16_span:?}").is_empty(),
        "Utf16Span conversions and error branches",
    )
}

/// Exercises `VmStepFuel`, `VmFuelTracker`, and zero-sized phantom typestate markers.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn phase1a_vm_fuel_and_typestates_cover_all_branches() -> OlangResult<()> {
    use olang_types::{
        VmFuelTracker, VmStepFuel,
        typestates::{
            AssumptionsVerifiedCmiState, ChecksumVerifiedCmiState, FiberClaimedByTargetDomainState,
            FiberDomainPtrRefreshedState, FiberUnclaimedState, HydratedCmiState,
            MajorGcConcurrentMarkSatbState, MajorGcConcurrentSweepState,
            MajorGcEphemeronRemarkStwState, MajorGcEvacuatingCompactionState, MajorGcIdleState,
            MajorGcRootSnapshotStwState, PluginDigestsVerifiedState, PluginInitializedState,
            PluginRawPathState, PluginSectionsRegisteredState, RawCmiState,
        },
    };
    use std::hash::{Hash as _, Hasher as _};

    check(VmStepFuel::bounded(0).is_err(), "0 fuel rejected")?;
    let unb = VmStepFuel::default();
    let bnd = VmStepFuel::bounded(2)?;
    let mut fuel_hasher = std::collections::hash_map::DefaultHasher::new();
    unb.hash(&mut fuel_hasher);
    bnd.hash(&mut fuel_hasher);
    let _ = fuel_hasher.finish();
    check(
        unb == VmStepFuel::Unbounded
            && unb.max_steps().is_none()
            && bnd.max_steps() == Some(2)
            && clone_val(&unb) != bnd
            && !format!("{unb:?}{bnd:?}").is_empty(),
        "VmStepFuel",
    )?;
    let mut tr_unb = VmFuelTracker::from_policy(unb);
    tr_unb.consume_step("repl")?;
    let mut tr_bnd = VmFuelTracker::from_policy(bnd);
    tr_bnd.consume_step("prog.cmo")?;
    tr_bnd.consume_step("prog.cmo")?;
    check(
        tr_unb.steps_executed() == 1
            && tr_bnd.steps_executed() == 2
            && clone_val(&tr_unb) != tr_bnd
            && tr_bnd.consume_step("prog.cmo").is_err()
            && !format!("{tr_bnd:?}").is_empty(),
        "VmFuelTracker bounded exhaustion",
    )?;

    macro_rules! verify_zst_marker {
        ($t:ty) => {{
            let m = <$t>::default();
            let mut h = std::collections::hash_map::DefaultHasher::new();
            m.hash(&mut h);
            let _ = h.finish();
            check(
                m == clone_val(&m) && !format!("{m:?}").is_empty(),
                stringify!($t),
            )?;
        }};
    }
    verify_zst_marker!(RawCmiState);
    verify_zst_marker!(ChecksumVerifiedCmiState);
    verify_zst_marker!(AssumptionsVerifiedCmiState);
    verify_zst_marker!(HydratedCmiState);
    verify_zst_marker!(MajorGcIdleState);
    verify_zst_marker!(MajorGcRootSnapshotStwState);
    verify_zst_marker!(MajorGcConcurrentMarkSatbState);
    verify_zst_marker!(MajorGcEphemeronRemarkStwState);
    verify_zst_marker!(MajorGcConcurrentSweepState);
    verify_zst_marker!(MajorGcEvacuatingCompactionState);
    verify_zst_marker!(FiberUnclaimedState);
    verify_zst_marker!(FiberClaimedByTargetDomainState);
    verify_zst_marker!(FiberDomainPtrRefreshedState);
    verify_zst_marker!(PluginRawPathState);
    verify_zst_marker!(PluginDigestsVerifiedState);
    verify_zst_marker!(PluginSectionsRegisteredState);
    verify_zst_marker!(PluginInitializedState);
    Ok(())
}

/// Covers all 6 [`olang_types::OcamlStandard`] variants, tokens, version helpers, and stdlib era mappings.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn ocaml_standard_tokens_ordering_and_stdlib_eras_cover_all_branches() -> OlangResult<()> {
    use olang_types::OcamlStandard;
    use std::hash::{Hash as _, Hasher as _};

    check(
        OcamlStandard::default() == OcamlStandard::V5_5,
        "OcamlStandard::default is V5_5",
    )?;

    let expected = [
        (OcamlStandard::V5_0, "ocaml5.0", "5.0", "OCaml 5.0", 0_u8),
        (OcamlStandard::V5_1, "ocaml5.1", "5.1", "OCaml 5.1", 1_u8),
        (OcamlStandard::V5_2, "ocaml5.2", "5.2", "OCaml 5.2", 2_u8),
        (OcamlStandard::V5_3, "ocaml5.3", "5.3", "OCaml 5.3", 3_u8),
        (OcamlStandard::V5_4, "ocaml5.4", "5.4", "OCaml 5.4", 4_u8),
        (OcamlStandard::V5_5, "ocaml5.5", "5.5", "OCaml 5.5", 5_u8),
    ];
    for (idx, (std_ver, tok, short_tok, disp, minor)) in expected.into_iter().enumerate() {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std_ver.hash(&mut hasher);
        let _ = hasher.finish();
        check(
            OcamlStandard::ALL.get(idx) == Some(&std_ver)
                && OcamlStandard::parse_token(tok)? == std_ver
                && OcamlStandard::parse_token(short_tok)? == std_ver
                && std_ver.as_token() == tok
                && std_ver.to_string() == tok
                && std_ver.display_version() == disp
                && std_ver.minor_version() == minor
                && std_ver == clone_val(&std_ver)
                && !format!("{std_ver:?}").is_empty()
                && std_ver.supports(std_ver)
                && std_ver.supports(OcamlStandard::V5_0),
            "OcamlStandard per-variant roundtrip",
        )?;
    }
    check(
        OcamlStandard::parse_token(" 5.5.2 ")? == OcamlStandard::V5_5
            && OcamlStandard::parse_token("OCAML5.5.2")? == OcamlStandard::V5_5
            && OcamlStandard::parse_token("ocaml4.14").is_err()
            && !OcamlStandard::V5_0.supports(OcamlStandard::V5_1)
            && OcamlStandard::V5_0 < OcamlStandard::V5_5
            && OcamlStandard::stdlib_module_min_standard("List") == OcamlStandard::V5_0
            && OcamlStandard::stdlib_module_min_standard("Type") == OcamlStandard::V5_1
            && OcamlStandard::stdlib_module_min_standard("Dynarray") == OcamlStandard::V5_2
            && OcamlStandard::stdlib_module_min_standard("Iarray") == OcamlStandard::V5_4
            && OcamlStandard::stdlib_module_min_standard("Pair") == OcamlStandard::V5_4
            && OcamlStandard::stdlib_module_min_standard("Pqueue") == OcamlStandard::V5_4
            && OcamlStandard::stdlib_module_min_standard("Repr") == OcamlStandard::V5_5,
        "OcamlStandard aliases, rejection, ordering, and stdlib eras",
    )
}
