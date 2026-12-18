// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/02-core-types-and-patterns.md#format6-gadt-synthesis
//! 100% function, line, and branch coverage suite for `olang_lower_hloml::format_lower`.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::{
    format_lower::{is_nominal_format6_type, lower_format_gadt_node},
    lower_implementation_to_hloml,
};
use olang_mlir::{
    MeliorBackend,
    builder::{FunctionBuilder, HlomlType, MlirType, SymbolVisibility},
};
use olang_sema::{
    SemaConfig,
    format_gadt::{
        FmttyRelNode, FormatBlockType, FormatFloatConv, FormatFloatFlag, FormatFloatKind,
        FormatFmtNode, FormatGadtNode, FormatIgnoredNode, FormatIntConv, FormatPadTy,
        FormatPadding, FormatPrecision, FormattingGen, FormattingLit, ScanCounterKind,
    },
    types::{
        CtorInfo, CtorPayload, GadtFlag, PrimTy, SemTypeKind, Ty, TypeArena, TypeDeclInfo, TypeId,
        UnboxedFlag,
    },
};
use olang_syntax::ast::{InjectivityFlag, PrivateFlag, Variance};
use olang_types::compiler::{StampId, TypeVarId};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` predicate.
/// * `msg` - Diagnostic label on failure.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "format_lower_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Registers a synthetic [`TypeDeclInfo`] inside `arena`.
///
/// # Arguments
/// * `arena` - Target [`TypeArena`].
/// * `stamp` - Nominal [`StampId`].
/// * `display_name` - Qualified or unqualified type name.
/// * `manifest` - Optional type-equation target [`TypeId`].
fn reg_decl(arena: &mut TypeArena, stamp: StampId, display_name: &str, manifest: Option<TypeId>) {
    arena.register_type_decl(TypeDeclInfo {
        stamp,
        display_name: display_name.to_owned(),
        param_vars: vec![
            TypeVarId::new(0),
            TypeVarId::new(1),
            TypeVarId::new(2),
            TypeVarId::new(3),
            TypeVarId::new(4),
            TypeVarId::new(5),
        ],
        variances: vec![Variance::Invariant; 6],
        injectivities: vec![InjectivityFlag::NonInjective; 6],
        manifest,
        kind: manifest.map_or_else(
            || {
                SemTypeKind::Variant(vec![CtorInfo {
                    name: String::from("Format"),
                    owner_stamp: stamp,
                    owner_name: display_name.to_owned(),
                    universal_vars: Vec::new(),
                    existential_vars: Vec::new(),
                    payload: CtorPayload::Nullary,
                    ret_args: Vec::new(),
                    gadt_flag: GadtFlag::StandardAdt,
                    runtime_tag: 0,
                }])
            },
            SemTypeKind::Alias,
        ),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
}

/// Verifies every branch of [`is_nominal_format6_type`] including invalid IDs, aliases, and cycles.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn is_nominal_format6_type_covers_all_branches() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let unit_ty = arena.alloc(Ty::Prim(PrimTy::Unit));
    let six = vec![unit_ty; 6];
    let two = vec![unit_ty; 2];

    check(!is_nominal_format6_type(&arena, None), "None is false")?;
    check(
        !is_nominal_format6_type(&arena, Some(TypeId::new(999_999))),
        "out-of-bounds TypeId is false",
    )?;
    check(
        !is_nominal_format6_type(&arena, Some(unit_ty)),
        "non-Constr PrimTy is false",
    )?;

    // Unregistered 6-arg `format6` and `.format6` stamps return `true` via `is_none_or`.
    let unreg_fmt6 = arena.alloc(Ty::Constr {
        stamp: StampId::new(5000),
        display_name: String::from("format6"),
        args: six.clone(),
    });
    let qual_fmt6 = arena.alloc(Ty::Constr {
        stamp: StampId::new(5001),
        display_name: String::from("CamlinternalFormatBasics.format6"),
        args: six.clone(),
    });
    reg_decl(
        &mut arena,
        StampId::new(5001),
        "CamlinternalFormatBasics.format6",
        None,
    );
    check(
        is_nominal_format6_type(&arena, Some(unreg_fmt6))
            && is_nominal_format6_type(&arena, Some(qual_fmt6)),
        "unregistered and registered nominal format6 return true",
    )?;

    // Registered `format6` with a manifest (legacy tuple alias) returns `false`.
    reg_decl(&mut arena, StampId::new(5002), "format6", Some(unit_ty));
    let legacy_fmt6 = arena.alloc(Ty::Constr {
        stamp: StampId::new(5002),
        display_name: String::from("format6"),
        args: six,
    });
    check(
        !is_nominal_format6_type(&arena, Some(legacy_fmt6)),
        "legacy manifest format6 returns false",
    )?;

    // Wrong arity, unregistered non-format6, abstract non-format6, alias-to-format6, and 9-step cycle.
    let wrong_arity = arena.alloc(Ty::Constr {
        stamp: StampId::new(5001),
        display_name: String::from("format6"),
        args: two.clone(),
    });
    let unreg_other6 = arena.alloc(Ty::Constr {
        stamp: StampId::new(5007),
        display_name: String::from("other6_t"),
        args: vec![unit_ty; 6],
    });
    let unreg_other = arena.alloc(Ty::Constr {
        stamp: StampId::new(5003),
        display_name: String::from("other_t"),
        args: two.clone(),
    });
    reg_decl(&mut arena, StampId::new(5004), "abs_t", None);
    let abs_other = arena.alloc(Ty::Constr {
        stamp: StampId::new(5004),
        display_name: String::from("abs_t"),
        args: two.clone(),
    });
    reg_decl(
        &mut arena,
        StampId::new(5005),
        "Stdlib.format",
        Some(qual_fmt6),
    );
    let alias_to_fmt6 = arena.alloc(Ty::Constr {
        stamp: StampId::new(5005),
        display_name: String::from("Stdlib.format"),
        args: two.clone(),
    });
    let cyc_a = arena.alloc(Ty::Constr {
        stamp: StampId::new(5006),
        display_name: String::from("cyc_a"),
        args: two,
    });
    reg_decl(&mut arena, StampId::new(5006), "cyc_a", Some(cyc_a));

    check(
        !is_nominal_format6_type(&arena, Some(wrong_arity))
            && !is_nominal_format6_type(&arena, Some(unreg_other6))
            && !is_nominal_format6_type(&arena, Some(unreg_other))
            && !is_nominal_format6_type(&arena, Some(abs_other))
            && is_nominal_format6_type(&arena, Some(alias_to_fmt6))
            && !is_nominal_format6_type(&arena, Some(cyc_a)),
        "arity mismatch, 6-arg non-format6, unregistered, abstract, alias chain, and cycle exhaustion covered",
    )
}

/// Builds a [`FmttyRelNode`] chain containing all 15 relational constructor variants.
///
/// # Returns
/// Exhaustive [`FmttyRelNode`] chain.
fn build_all_fmtty_rel_variants() -> FmttyRelNode {
    let leaf = Box::new(FmttyRelNode::EndOfFmtty);
    let sub = Box::new(FmttyRelNode::IntTy(Box::new(FmttyRelNode::EndOfFmtty)));
    let c1 = FmttyRelNode::IgnoredReaderTy(leaf);
    let c2 = FmttyRelNode::ReaderTy(Box::new(c1));
    let c3 = FmttyRelNode::ThetaTy(Box::new(c2));
    let c4 = FmttyRelNode::AlphaTy(Box::new(c3));
    let c5 = FmttyRelNode::FormatSubstTy {
        sub_ty: sub.clone(),
        rest: Box::new(c4),
    };
    let c6 = FmttyRelNode::FormatArgTy {
        sub_ty: sub,
        rest: Box::new(c5),
    };
    let c7 = FmttyRelNode::BoolTy(Box::new(c6));
    let c8 = FmttyRelNode::FloatTy(Box::new(c7));
    let c9 = FmttyRelNode::Int64Ty(Box::new(c8));
    let c10 = FmttyRelNode::NativeintTy(Box::new(c9));
    let c11 = FmttyRelNode::Int32Ty(Box::new(c10));
    let c12 = FmttyRelNode::IntTy(Box::new(c11));
    let c13 = FmttyRelNode::StringTy(Box::new(c12));
    FmttyRelNode::CharTy(Box::new(c13))
}

/// Prepends all 15 [`FormatIgnoredNode`] variants and all 15 [`FormatIntConv`] variants onto `tail`.
///
/// # Arguments
/// * `tail` - Continuation [`FormatFmtNode`].
///
/// # Returns
/// Extended [`FormatFmtNode`] chain.
fn prepend_ignored_and_int_variants(mut tail: FormatFmtNode) -> FormatFmtNode {
    let mut bmap = [0_u8; 32];
    if let Some(slot) = bmap.first_mut() {
        *slot = 0x55;
    }
    if let Some(slot) = bmap.last_mut() {
        *slot = 0xAA;
    }
    let rel = Box::new(build_all_fmtty_rel_variants());
    let ignored_list = [
        FormatIgnoredNode::Char,
        FormatIgnoredNode::CamlChar,
        FormatIgnoredNode::Reader,
        FormatIgnoredNode::String(None),
        FormatIgnoredNode::CamlString(Some(4)),
        FormatIgnoredNode::Int(FormatIntConv::IntD, None),
        FormatIgnoredNode::Int32(FormatIntConv::IntPd, Some(6)),
        FormatIgnoredNode::Nativeint(FormatIntConv::IntSd, None),
        FormatIgnoredNode::Int64(FormatIntConv::IntI, Some(8)),
        FormatIgnoredNode::Float(Some(10), Some(3)),
        FormatIgnoredNode::Bool(None),
        FormatIgnoredNode::FormatArg(Some(5), rel.clone()),
        FormatIgnoredNode::FormatSubst(None, rel),
        FormatIgnoredNode::ScanCharSet {
            width: Some(12),
            char_set: bmap,
        },
        FormatIgnoredNode::ScanGetCounter(ScanCounterKind::LineCounter),
    ];
    for spec in ignored_list {
        tail = FormatFmtNode::IgnoredParam {
            spec,
            rest: Box::new(tail),
        };
    }
    let paddings = [
        FormatPadding::NoPadding,
        FormatPadding::LitPadding(FormatPadTy::Left, 4),
        FormatPadding::LitPadding(FormatPadTy::Right, 6),
        FormatPadding::LitPadding(FormatPadTy::Zeros, 8),
        FormatPadding::ArgPadding(FormatPadTy::Left, None),
    ];
    let precs = [
        FormatPrecision::NoPrecision,
        FormatPrecision::LitPrecision(3),
        FormatPrecision::ArgPrecision(None),
    ];
    let all_int_convs = [
        FormatIntConv::IntD,
        FormatIntConv::IntPd,
        FormatIntConv::IntSd,
        FormatIntConv::IntI,
        FormatIntConv::IntPi,
        FormatIntConv::IntSi,
        FormatIntConv::IntX,
        FormatIntConv::IntCx,
        FormatIntConv::IntUpperX,
        FormatIntConv::IntUpperCx,
        FormatIntConv::IntO,
        FormatIntConv::IntCo,
        FormatIntConv::IntU,
        FormatIntConv::IntB,
        FormatIntConv::IntCb,
    ];
    for ((conv, pad), prec) in all_int_convs
        .into_iter()
        .zip(paddings.into_iter().cycle())
        .zip(precs.into_iter().cycle())
    {
        tail = FormatFmtNode::Int {
            pos: None,
            conv,
            pad,
            prec,
            rest: Box::new(tail),
        };
    }
    tail
}

/// Prepends all float, formatting-lit, formatting-gen, scanner, and subformat [`FormatFmtNode`] variants.
///
/// # Arguments
/// * `tail` - Continuation [`FormatFmtNode`].
///
/// # Returns
/// Complete [`FormatFmtNode`] covering every variant.
fn prepend_float_lit_gen_and_core_variants(mut tail: FormatFmtNode) -> FormatFmtNode {
    let flags = [
        FormatFloatFlag::Plain,
        FormatFloatFlag::Plus,
        FormatFloatFlag::Space,
    ];
    let kinds = [
        FormatFloatKind::FloatF,
        FormatFloatKind::FloatE,
        FormatFloatKind::FloatUpperE,
        FormatFloatKind::FloatG,
        FormatFloatKind::FloatUpperG,
        FormatFloatKind::FloatUpperF,
        FormatFloatKind::FloatH,
        FormatFloatKind::FloatUpperH,
    ];
    for (kind, flag) in kinds.into_iter().zip(flags.into_iter().cycle()) {
        tail = FormatFmtNode::Float {
            pos: None,
            conv: FormatFloatConv { flag, kind },
            pad: FormatPadding::NoPadding,
            prec: FormatPrecision::LitPrecision(2),
            rest: Box::new(tail),
        };
    }
    for lit in [
        FormattingLit::CloseBox,
        FormattingLit::CloseTag,
        FormattingLit::FFlush,
        FormattingLit::ForceNewline,
        FormattingLit::FlushNewline,
        FormattingLit::EscapedAt,
        FormattingLit::EscapedPercent,
        FormattingLit::Break {
            text: String::from("@ "),
            width: 1,
            offset: 2,
        },
        FormattingLit::MagicSize {
            text: String::from("@<3>"),
            size: 3,
        },
        FormattingLit::ScanIndic('x'),
        FormattingLit::ScanIndic('\u{1F600}'),
    ] {
        tail = FormatFmtNode::FormattingLit {
            lit,
            rest: Box::new(tail),
        };
    }
    let hdr = Box::new(FormatGadtNode {
        fmt: FormatFmtNode::EndOfFormat,
        original_string: String::from("<h>"),
    });
    for directive in [
        FormattingGen::OpenTag {
            tag_name: String::from("<bold>"),
            header: hdr.clone(),
        },
        FormattingGen::OpenBox {
            block_type: FormatBlockType::PpHbox,
            indent: 2,
            header: hdr,
        },
    ] {
        tail = FormatFmtNode::FormattingGen {
            directive,
            rest: Box::new(tail),
        };
    }
    for cnt in [
        ScanCounterKind::LineCounter,
        ScanCounterKind::CharCounter,
        ScanCounterKind::TokenCounter,
    ] {
        tail = FormatFmtNode::ScanGetCounter {
            pos: None,
            counter: cnt,
            rest: Box::new(tail),
        };
    }
    tail
}

/// Wraps `tail` in the remaining [`FormatFmtNode`] constructors (`Char`..`ScanCharSet`).
///
/// # Arguments
/// * `tail` - Continuation [`FormatFmtNode`].
///
/// # Returns
/// Outer [`FormatFmtNode`] tree.
fn prepend_remaining_fmt_constructors(tail: FormatFmtNode) -> FormatFmtNode {
    let mut cs = [0_u8; 32];
    if let Some(slot) = cs.get_mut(8) {
        *slot = 0xFE;
    }
    let rel = Box::new(FmttyRelNode::EndOfFmtty);
    let n1 = FormatFmtNode::ScanCharSet {
        pos: None,
        width: None,
        char_set: cs,
        rest: Box::new(tail),
    };
    let n2 = FormatFmtNode::Reader {
        pos: None,
        rest: Box::new(n1),
    };
    let n3 = FormatFmtNode::Theta {
        pos: None,
        rest: Box::new(n2),
    };
    let n4 = FormatFmtNode::Alpha {
        pos: None,
        rest: Box::new(n3),
    };
    let n5 = FormatFmtNode::FormatSubst {
        pos: None,
        pad: Some(3),
        fmtty: rel.clone(),
        rest: Box::new(n4),
    };
    let n6 = FormatFmtNode::FormatArg {
        pos: None,
        pad: None,
        fmtty: rel,
        rest: Box::new(n5),
    };
    let n7 = FormatFmtNode::CharLiteral {
        ch: b'!',
        rest: Box::new(n6),
    };
    let n8 = FormatFmtNode::StringLiteral {
        lit: String::from("ok"),
        rest: Box::new(n7),
    };
    let n9 = FormatFmtNode::Flush(Box::new(n8));
    let n10 = FormatFmtNode::Bool {
        pos: None,
        pad: FormatPadding::NoPadding,
        rest: Box::new(n9),
    };
    let n11 = FormatFmtNode::Int64 {
        pos: None,
        conv: FormatIntConv::IntD,
        pad: FormatPadding::NoPadding,
        prec: FormatPrecision::NoPrecision,
        rest: Box::new(n10),
    };
    let n12 = FormatFmtNode::Nativeint {
        pos: None,
        conv: FormatIntConv::IntX,
        pad: FormatPadding::NoPadding,
        prec: FormatPrecision::NoPrecision,
        rest: Box::new(n11),
    };
    let n13 = FormatFmtNode::Int32 {
        pos: None,
        conv: FormatIntConv::IntO,
        pad: FormatPadding::NoPadding,
        prec: FormatPrecision::NoPrecision,
        rest: Box::new(n12),
    };
    let n14 = FormatFmtNode::CamlString {
        pos: None,
        pad: FormatPadding::NoPadding,
        rest: Box::new(n13),
    };
    let n15 = FormatFmtNode::String {
        pos: None,
        pad: FormatPadding::NoPadding,
        rest: Box::new(n14),
    };
    let n16 = FormatFmtNode::CamlChar {
        pos: None,
        rest: Box::new(n15),
    };
    FormatFmtNode::Char {
        pos: None,
        rest: Box::new(n16),
    }
}

/// Exercises every constructor of [`lower_format_gadt_node`] plus nominal vs legacy `format6` AST lowering.
///
/// # Errors
/// Returns [`OlangError`] on MLIR verification or assertion failure.
#[test]
fn lower_format_gadt_node_and_module_lowering_cover_all_branches() -> OlangResult<()> {
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let mut fb = FunctionBuilder::new("FmtCov__all", SymbolVisibility::Private, &[], &[val_ty]);
    let full_fmt = prepend_remaining_fmt_constructors(prepend_float_lit_gen_and_core_variants(
        prepend_ignored_and_int_variants(FormatFmtNode::EndOfFormat),
    ));
    let root_node = FormatGadtNode {
        fmt: full_fmt,
        original_string: String::from("%c%C%s%S%ld%nd%Ld%B%!ok!"),
    };
    let adt_val = lower_format_gadt_node(&mut fb, &root_node);
    fb.func_return(&[adt_val]);
    let func_spec = fb.finish();
    check(
        !func_spec.blocks.is_empty(),
        "lower_format_gadt_node emitted valid blocks",
    )?;

    let mut backend = MeliorBackend::new();

    // 1. Legacy manifest `format6` (`is_nominal_format6_type == false` inside `lower_constant_or_format_expr`).
    let legacy_src = r#"
module CamlinternalFormatBasics = struct
  type ('a, 'b, 'c, 'd, 'e, 'f) format6 =
    (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) * string
end
let f_legacy : (int -> unit, unit, string, string, string, unit) CamlinternalFormatBasics.format6 = "%d"
"#;
    let (legacy_ir, _) = lower_implementation_to_hloml(
        Path::new("legacy_fmt.ml"),
        legacy_src,
        &SemaConfig::default(),
        None,
        &mut backend,
    )?;

    // 2. Nominal GADT `format6` (`is_nominal_format6_type == true` inside `lower_constant_or_format_expr`).
    let nominal_src = r#"
module CamlinternalFormatBasics = struct
  type ('a, 'b, 'c, 'd, 'e, 'f) fmt =
    | Char : ('a, 'b, 'c, 'd, 'e, 'f) fmt -> (char -> 'a, 'b, 'c, 'd, 'e, 'f) fmt
    | End_of_format : ('f, 'b, 'c, 'e, 'e, 'f) fmt
  type ('a, 'b, 'c, 'd, 'e, 'f) format6 =
    Format of ('a, 'b, 'c, 'd, 'e, 'f) fmt * string
end
let f_nom : (char -> unit, unit, string, string, string, unit) CamlinternalFormatBasics.format6 = "%c"
"#;
    let (nominal_ir, _) = lower_implementation_to_hloml(
        Path::new("nominal_fmt.ml"),
        nominal_src,
        &SemaConfig::default(),
        None,
        &mut backend,
    )?;

    check(
        legacy_ir.as_str().contains("hloml.const_string")
            && nominal_ir.as_str().contains("hloml.construct_adt"),
        "legacy and nominal format6 lowering paths both verified",
    )?;

    let mut arena = TypeArena::new();
    let unit_ty = arena.alloc(Ty::Prim(PrimTy::Unit));
    let args4 = vec![unit_ty, unit_ty, unit_ty, unit_ty];
    let args3 = vec![unit_ty, unit_ty, unit_ty];
    for (name, args, expected) in [
        ("format4", args4.clone(), true),
        ("CamlinternalFormatBasics.format4", args4.clone(), true),
        ("not_fmt4", args4, false),
        ("format", args3.clone(), true),
        ("Stdlib.format", args3.clone(), true),
        ("not_fmt3", args3, false),
    ] {
        let cid = arena.alloc(Ty::Constr {
            stamp: StampId::new(88_888),
            display_name: String::from(name),
            args,
        });
        check(
            is_nominal_format6_type(&arena, Some(cid)) == expected,
            "is_nominal_format6_type 4-arg format4 and 3-arg format name branches verified",
        )?;
    }
    Ok(())
}
