// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage tests for `paths.rs`, `span.rs`, `provenance.rs`, `ocaml_abi.rs`, and `modes.rs`.

use std::path::Path;

use olang_error::OlangResult;
use olang_types::{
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

use crate::common::{clone_val, from_bool_check as check};

/// Covers `paths.rs` newtypes across valid, invalid, equality, clone, and debug paths.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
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
/// Returns an [`olang_error::OlangError`] on unexpected test results.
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
/// Returns an [`olang_error::OlangError`] on unexpected test results.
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
/// Returns an [`olang_error::OlangError`] on unexpected test results.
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
/// Returns an [`olang_error::OlangError`] on unexpected test results.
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
/// Returns an [`olang_error::OlangError`] on unexpected test results.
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
/// Returns an [`olang_error::OlangError`] on unexpected test results.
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
