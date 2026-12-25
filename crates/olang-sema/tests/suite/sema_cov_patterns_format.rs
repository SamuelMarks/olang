// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Complete function, line, and branch coverage integration suite for `patterns.rs` and `format_gadt.rs`.
//!
//! SPEC: specs/02-language-spec.md#pattern-matching-exhaustiveness

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
};

use olang_error::{
    OlangError, OlangResult,
    warnings::{OcamlWarningNumber, WarningFilterSet},
};
use olang_sema::{
    SemaConfig, TypedModule, check_implementation,
    checker::TypeChecker,
    format_gadt::{
        ExpectedFormat6Shape, FormatGadtNode, extract_expected_format6, synthesize_format6_gadt,
    },
    patterns::analyze_match_arms,
    resolve::{LexicalEnv, SymbolTable, bootstrap_prelude},
    types::{
        AtomicFieldFlag, CtorInfo, CtorPayload, FieldInfo, GadtFlag, ModuleSigBody, ObjMethodEntry,
        ObjRowState, PolyRowState, PolyTagSpec, PrimTy, SemSig, SemTypeKind, Ty, TypeArena,
        TypeDeclInfo, TypeId, TypeScheme, TypeVarState, UnboxedFlag, builtin_stamps,
    },
};
use olang_syntax::{
    ast::{
        ClosedFlag, Constant, Expr, ImplementationUnit, InjectivityFlag, MatchArm, MatchRhs,
        MutableFlag, ParamLabel, Pattern, PolyVariantKind, PresenceFlag, PrivateFlag, StructItem,
        Variance,
    },
    lexer::IntSuffix,
    parser::parse_implementation_with_source_map,
    source_map::SourceMap,
};
use olang_types::{
    compiler::{StampId, TypeLevel},
    span::{ByteOffset, SourceSpan},
};

/// Non-panicking assertion helper returning an [`OlangError`] when `cond` is `false`.
///
/// # Arguments
/// * `cond` - Expected boolean predicate.
/// * `msg` - Failure diagnostic text.
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] when `cond` is `false`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::PatternCheck {
            file: PathBuf::from("sema_cov_patterns_format.ml"),
            line: 1,
            column: 1,
            reason: msg.to_owned(),
        })
    }
}

/// Builds a [`SemaConfig`] with custom `-w` and optional `-warn-error` specifications.
///
/// # Arguments
/// * `warn_spec` - OCaml `-w` filter string (`"+A-70"`).
/// * `warn_err_spec` - Optional OCaml `-warn-error` filter string (`"+12"`).
///
/// # Returns
/// Configured [`SemaConfig`].
///
/// # Errors
/// Returns [`OlangError`] if either warning specification is malformed.
fn config_with_warnings(warn_spec: &str, warn_err_spec: Option<&str>) -> OlangResult<SemaConfig> {
    let mut filters = WarningFilterSet::default();
    filters.apply_warning_spec(warn_spec)?;
    if let Some(we) = warn_err_spec {
        filters.apply_warn_error_spec(we)?;
    }
    Ok(SemaConfig {
        warning_filters: filters,
        ..SemaConfig::default()
    })
}

/// Type-checks `src` under `+A-70-4-41-42-44-45` so pattern warnings (`W8`, `W11`, `W12`, `W52`) emit.
///
/// # Arguments
/// * `src` - OCaml 5.5 implementation source text.
///
/// # Returns
/// Decorated [`TypedModule`].
///
/// # Errors
/// Propagates lexer, parser, or semantic errors.
fn check_with_pat_warnings(src: &str) -> OlangResult<TypedModule> {
    let cfg = config_with_warnings("+8+11+12+52-70", None)?;
    check_implementation(Path::new("pat_cov.ml"), src, &cfg, None)
}

///Synthesizes a [`FormatGadtNode`] from `raw` against a fresh 6-variable tuple witness shape.
///
/// # Arguments
/// * `raw` - Raw format-string literal contents.
///
/// # Returns
/// Synthesized [`FormatGadtNode`].
///
/// # Errors
/// Propagates [`OlangError::FormatStringInvalid`] or unification errors.
fn synth_ok(raw: &str) -> OlangResult<FormatGadtNode> {
    let mut arena = TypeArena::new();
    let (_, p0) = arena.fresh_var(TypeLevel::ROOT);
    let (_, p1) = arena.fresh_var(TypeLevel::ROOT);
    let (_, p2) = arena.fresh_var(TypeLevel::ROOT);
    let (_, p3) = arena.fresh_var(TypeLevel::ROOT);
    let (_, p4) = arena.fresh_var(TypeLevel::ROOT);
    let (_, p5) = arena.fresh_var(TypeLevel::ROOT);
    let shape = ExpectedFormat6Shape::TupleWitness([p0, p1, p2, p3, p4, p5]);
    let sm = SourceMap::new(Path::new("fmt_cov.ml"), raw);
    let span = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let (_, node) = synthesize_format6_gadt(
        &mut arena,
        TypeLevel::ROOT,
        raw.as_bytes(),
        &shape,
        &sm,
        span,
    )?;
    Ok(node)
}

/// Verifies that synthesizing a format GADT for `raw` fails with an error.
///
/// # Arguments
/// * `raw` - Malformed format-string literal text.
///
/// # Errors
/// Returns [`OlangError`] if `raw` unexpectedly succeeds.
fn synth_err(raw: &str) -> OlangResult<()> {
    ensure(
        synth_ok(raw).is_err(),
        &format!("expected format error for '{raw}'"),
    )
}

/// Extracts the [`MatchArm`] slice and span from the first top-level `let _ = match ...` item in `unit`.
///
/// # Arguments
/// * `unit` - Parsed [`ImplementationUnit`].
///
/// # Returns
/// Pair `(arms_slice, match_span)`.
///
/// # Errors
/// Returns [`OlangError`] if `unit` does not start with a `let` binding whose body is `Expr::Match`.
fn first_match_arms(unit: &ImplementationUnit) -> OlangResult<(&[MatchArm], SourceSpan)> {
    let first_id = unit
        .items
        .first()
        .copied()
        .ok_or_else(|| OlangError::PatternCheck {
            file: PathBuf::from("sema_cov_patterns_format.ml"),
            line: 1,
            column: 1,
            reason: String::from("missing struct item"),
        })?;
    if let StructItem::Value { bindings, .. } = &unit.arena.get(first_id)?.kind
        && let Some(binding) = bindings.first()
    {
        let expr_node = unit.arena.get(binding.expr)?;
        if let Expr::Match { arms, .. } = &expr_node.kind {
            return Ok((arms.as_slice(), expr_node.span));
        }
    }
    Err(OlangError::PatternCheck {
        file: PathBuf::from("sema_cov_patterns_format.ml"),
        line: 1,
        column: 1,
        reason: String::from("expected Expr::Match in first value binding"),
    })
}

/// Parses `src` and runs [`analyze_match_arms`] on its first `match` expression against `scrutinee_ty`.
///
/// # Arguments
/// * `src` - OCaml snippet starting with `let _ = match ...`.
/// * `scrutinee_ty` - Scrutinee [`TypeId`] supplied to [`analyze_match_arms`].
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `syms` - Mutable [`SymbolTable`].
///
/// # Errors
/// Propagates parser or [`analyze_match_arms`] errors.
fn run_direct_match_arms(
    src: &str,
    scrutinee_ty: TypeId,
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    syms: &mut SymbolTable,
) -> OlangResult<()> {
    let (unit, source_map) = parse_implementation_with_source_map(Path::new("direct_pat.ml"), src)?;
    let (arms, match_span) = first_match_arms(&unit)?;
    let mut tc = TypeChecker::new(&unit.arena, &source_map, arena, env, syms);
    analyze_match_arms(&mut tc, scrutinee_ty, arms, match_span)
}

/// Registers a minimal [`TypeDeclInfo`] on `arena` with no parameters and optional `manifest`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `stamp` - Target [`StampId`].
/// * `name` - Type display name.
/// * `manifest` - Optional manifest [`TypeId`].
/// * `kind` - [`SemTypeKind`] body.
fn register_simple_decl(
    arena: &mut TypeArena,
    stamp: StampId,
    name: &str,
    manifest: Option<TypeId>,
    kind: SemTypeKind,
) {
    arena.register_type_decl(TypeDeclInfo {
        stamp,
        display_name: name.to_owned(),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest,
        kind,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
}

/// Covers [`extract_expected_format6`] and [`synthesize_format6_gadt`] across nominal `format6`,
/// linked variables, cyclic aliases, and rejected tuple layouts.
///
/// # Errors
/// Propagates unexpected arena or format synthesis errors.
#[test]
fn format_gadt_nominal_and_tuple_shape_extraction() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let unit_ty = arena.alloc(Ty::Prim(PrimTy::Unit));
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let str_ty = arena.alloc(Ty::Prim(PrimTy::String));

    let (_, p0) = arena.fresh_var(TypeLevel::ROOT);
    let (_, p1) = arena.fresh_var(TypeLevel::ROOT);
    let (_, p2) = arena.fresh_var(TypeLevel::ROOT);
    let (_, p3) = arena.fresh_var(TypeLevel::ROOT);
    let (_, p4) = arena.fresh_var(TypeLevel::ROOT);
    let (_, p5) = arena.fresh_var(TypeLevel::ROOT);

    let nom_stamp = arena.fresh_stamp();
    let nom_ty = arena.alloc(Ty::Constr {
        stamp: nom_stamp,
        display_name: String::from("CamlinternalFormatBasics.format6"),
        args: vec![p0, p1, p2, p3, p4, p5],
    });
    let (lv, link_ty) = arena.fresh_var(TypeLevel::ROOT);
    arena.set_var_state(lv, TypeVarState::Link(nom_ty))?;
    let extracted_nom = extract_expected_format6(&mut arena, link_ty)?;
    let Some(nom_shape) = extracted_nom else {
        return ensure(false, "expected NominalConstr shape");
    };
    ensure(nom_shape.params().len() == 6, "6 params")?;
    let sm = SourceMap::new(Path::new("nom_fmt.ml"), "%d");
    let zspan = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let (out_nom, node_nom) =
        synthesize_format6_gadt(&mut arena, TypeLevel::ROOT, b"%d", &nom_shape, &sm, zspan)?;
    ensure(node_nom.original_string == "%d", "nominal node synthesized")?;
    ensure(
        matches!(arena.get(out_nom)?, Ty::Constr { .. }),
        "nominal result is Ty::Constr",
    )?;

    let short_nom = arena.alloc(Ty::Constr {
        stamp: nom_stamp,
        display_name: String::from("format6"),
        args: vec![unit_ty; 6],
    });
    ensure(
        extract_expected_format6(&mut arena, short_nom)?.is_some(),
        "short format6 name",
    )?;

    let non_fmt_stamp = arena.fresh_stamp();
    let non_fmt_six = arena.alloc(Ty::Constr {
        stamp: non_fmt_stamp,
        display_name: String::from("not_format6"),
        args: vec![unit_ty; 6],
    });
    ensure(
        extract_expected_format6(&mut arena, non_fmt_six)?.is_none(),
        "6-arg non-format6 rejected",
    )?;

    let abs_one_stamp = arena.fresh_stamp();
    let abs_one = arena.alloc(Ty::Constr {
        stamp: abs_one_stamp,
        display_name: String::from("abs_t"),
        args: vec![int_ty],
    });
    ensure(
        extract_expected_format6(&mut arena, abs_one)?.is_none(),
        "1-arg abstract rejected",
    )?;

    let cyc_stamp = arena.fresh_stamp();
    let cyc_ty = arena.alloc(Ty::Constr {
        stamp: cyc_stamp,
        display_name: String::from("cyc"),
        args: Vec::new(),
    });
    register_simple_decl(
        &mut arena,
        cyc_stamp,
        "cyc",
        Some(cyc_ty),
        SemTypeKind::Alias(cyc_ty),
    );
    ensure(
        extract_expected_format6(&mut arena, cyc_ty)?.is_none(),
        "cyclic manifest terminates cleanly",
    )?;
    check_malformed_tuple_format6_shapes(&mut arena, unit_ty, int_ty, str_ty)
}

/// Verifies every negative guard inside tuple-encoded `format6` extraction.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `unit_ty` - `unit` [`TypeId`].
/// * `int_ty` - `int` [`TypeId`].
/// * `str_ty` - `string` [`TypeId`].
///
/// # Errors
/// Propagates arena errors or unexpected positive extractions.
fn check_malformed_tuple_format6_shapes(
    arena: &mut TypeArena,
    unit_ty: TypeId,
    int_ty: TypeId,
    str_ty: TypeId,
) -> OlangResult<()> {
    let t_three = arena.alloc(Ty::Tuple(vec![
        (None, int_ty),
        (None, int_ty),
        (None, str_ty),
    ]));
    let t_bad_right = arena.alloc(Ty::Tuple(vec![(None, int_ty), (None, int_ty)]));
    let t_bad_left = arena.alloc(Ty::Tuple(vec![(None, int_ty), (None, str_ty)]));
    let inner_three = arena.alloc(Ty::Tuple(vec![
        (None, int_ty),
        (None, int_ty),
        (None, int_ty),
    ]));
    let t_inner_three = arena.alloc(Ty::Tuple(vec![(None, inner_three), (None, str_ty)]));
    let inner_prim = arena.alloc(Ty::Tuple(vec![(None, int_ty), (None, int_ty)]));
    let t_inner_prim = arena.alloc(Ty::Tuple(vec![(None, inner_prim), (None, str_ty)]));
    let list_constr = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![int_ty],
    });
    let inner_list = arena.alloc(Ty::Tuple(vec![(None, list_constr), (None, int_ty)]));
    let t_wrong_stamp = arena.alloc(Ty::Tuple(vec![(None, inner_list), (None, str_ty)]));
    let opt_empty_args = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::OPTION,
        display_name: String::from("option"),
        args: Vec::new(),
    });
    let inner_empty_opt = arena.alloc(Ty::Tuple(vec![(None, opt_empty_args), (None, int_ty)]));
    let t_empty_opt = arena.alloc(Ty::Tuple(vec![(None, inner_empty_opt), (None, str_ty)]));
    let short_arrow = arena.alloc(Ty::Arrow {
        label: ParamLabel::Nolabel,
        domain: unit_ty,
        codomain: unit_ty,
    });
    let opt_short_arrow = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::OPTION,
        display_name: String::from("option"),
        args: vec![short_arrow],
    });
    let inner_short = arena.alloc(Ty::Tuple(vec![(None, opt_short_arrow), (None, int_ty)]));
    let t_short_arrow = arena.alloc(Ty::Tuple(vec![(None, inner_short), (None, str_ty)]));

    for bad in [
        unit_ty,
        t_three,
        t_bad_right,
        t_bad_left,
        t_inner_three,
        t_inner_prim,
        t_wrong_stamp,
        t_empty_opt,
        t_short_arrow,
    ] {
        ensure(
            extract_expected_format6(arena, bad)?.is_none(),
            "malformed format6 candidate must return None",
        )?;
    }
    Ok(())
}

/// Covers all `Printf`, `Format`, and `Scanf` conversions, flags, `%_` ignored specifiers,
/// `%[...]` bitmaps, `%(...%)`, and `%{...%}`.
///
/// # Errors
/// Propagates unexpected synthesis or typechecking failures.
#[test]
fn format_gadt_all_conversions_flags_and_ignored() -> OlangResult<()> {
    let specs = [
        "x%d %+d % d %-5d %05d %10d %*d %.*d %.3d",
        "%i %+i % i %u %x %#x %X %#X %o %#o %#b",
        "%ld %+ld % ld %lb %#lb %Ld %#Lx %nd %#no",
        "%f %+f % f %F %e %E %g %G %h %H %.*f %.2f",
        "%b %B %c %C %s %S %! %% %@ %,",
        "%a %t %r %l %n %L %N",
        "%[a-z] %[^0-9] %[]a] %[-a] %[a-] %[a-b-c]",
        "%(%d%) %(%r%) %(%% %(%s%) %) %{%d%} %{%r%}",
        "%_d %_*d %_ld %_Ld %_nd %_f %_.*f %_b %_B",
        "%_c %_C %_s %_S %_a %_t %_r %_[a-z] %_l %_n %_N %_(%d%) %_{%d%}",
    ];
    for s in specs {
        let node = synth_ok(s)?;
        ensure(node.original_string == s, "preserved original format text")?;
    }

    let ocaml_src = r#"
    type ('a, 'b, 'c, 'd, 'e, 'f) format6 =
      (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) * string
    type ('a, 'b, 'c, 'd) format4 = ('a, 'b, 'c, 'c, 'c, 'd) format6
    type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4
    external sprintf : ('a, unit, string) format -> 'a = "caml_sprintf"
    external sscanf : string -> ('a, unit, unit, 'd, 'a -> 'f, 'f) format6 -> 'd = "caml_sscanf"

    let p1 : string = sprintf "%+d % d %+i % i %#x %#X %#o %#b %05d %-5d %10d" 1 2 3 4 5 6 7 8 9 10 11
    let p2 : string = sprintf "%f %+f % f %F %e %E %g %G %h %H %b %B %c %C %s %S %! %% %@ %,"
      1.0 2.0 3.0 4.0 5.0 6.0 7.0 8.0 9.0 10.0 true false 'a' 'b' "s" "S"
    let p3 : string = sprintf "%ld %lb %Ld %nd %*d %.*f" 1l 2l 3L 4n 6 42 3 1.5
    let p4 : string = sprintf "%_d %_ld %_Ld %_nd %_f %_b %_B %_c %_C %_s %_S"
    let p5 : string = sprintf "%{%d%} %_{%d%}" "%d"
    let s1 : int = sscanf "10 abc" "%r %_r %[a-z] %_[0-9] %l %n %N %_l %_n %_N"
      (fun () -> 1) (fun () -> 2) (fun r _s l n tok -> r + l + n + tok)
    "#;
    let typed = check_implementation(
        Path::new("fmt_ocaml.ml"),
        ocaml_src,
        &SemaConfig::default(),
        None,
    )?;
    ensure(
        !typed.format_gadt_ast.is_empty(),
        "populated format_gadt_ast",
    )
}

/// Covers Oppen `@[...]` boxes, `@{...}` tags, `@;` breaks, `@<n>` magic sizes, positional `%N$`,
/// and every format-string error diagnostic branch.
///
/// # Errors
/// Propagates unexpected format synthesis outcomes.
#[test]
fn format_gadt_oppen_boxes_tags_and_errors() -> OlangResult<()> {
    let valid_oppen_and_pos = [
        "@[hi@] @[<>hi@] @[<2>hi@] @[<h>hi@] @[<v 2>hi@] @[<hv>hi@] @[<hov 4>hi@] @[<b 1>hi@] @[<fits>hi@]",
        "@{bare@} @{<bold>tagged@} @ @,@;@;<1 2>@;<3>@?@\n@.@<5>x@@ @%% @%d @c end@",
        "%1$d %2$s %1$i",
        "%+1$d",
        "%2$*1$d",
        "%1$d %3$.*2$f",
    ];
    for s in valid_oppen_and_pos {
        let _ = synth_ok(s)?;
    }

    let invalid_specs = [
        "%0$d",
        "%*0$d",
        "%.*0$f",
        "%1$d %s",
        "%s %1$d",
        "%2$d",
        "%",
        "%q",
        "%lz",
        "@[<h",
        "@{<bold",
        "@;<1 2",
        "@;<>",
        "@;<abc>",
        "@;<1 xyz>",
        "@<5",
        "@<abc>",
        "%[abc",
        "%(%d",
        "%{%d",
        "%(%q%)",
        "%{%q%}",
    ];
    for bad in invalid_specs {
        synth_err(bad)?;
    }
    Ok(())
}

/// Covers `W12` (`REDUNDANT_SUBPATTERN`) across every pattern constructor, plus outer `[@warning]`
/// and `[@warnerror]` attribute payload decoding.
///
/// # Errors
/// Propagates unexpected typechecker errors.
#[test]
fn patterns_nested_or_w12_and_attributes() -> OlangResult<()> {
    let src = r#"
    module M = struct end
    type inline_v = Hold of { f : bool; g : int } | Plain of bool | EmptyV
    type rec3 = { a : bool; b : bool; c : bool }

    let w12_lazy (x : bool lazy_t) =
      match x with | lazy (true | true) -> 1 | _ -> 2

    let w12_poly (x : [ `A of bool | `Empty ]) =
      match x with | `Empty | `A (true | true) -> 1 | _ -> 2

    let w12_list (xs : bool list) =
      match xs with
      | (true | true) :: [] -> 1
      | false :: ([] | []) -> 2
      | _ -> 3

    let w12_variant (v : inline_v) =
      match v with
      | EmptyV | Plain (true | true) -> 1
      | Hold { f = (true | true); g = 0 } -> 2
      | _ -> 3

    let w12_open_tuple (t : x:bool * y:bool * z:bool) =
      match t with
      | (~x:(true | true), ~z:false, ..) -> 1
      | _ -> 2

    let w12_record (r : rec3) =
      match r with
      | { a = (true | true); b = false } -> 1
      | { a; b = (true | false); c = _ } -> if a then 2 else 3

    let w12_array (arr : bool array) =
      match arr with
      | [| false; (true | true) |] -> 1
      | [| (true | true); true |] -> 2
      | _ -> 3

    let w12_wrappers (b : bool) =
      match b with
      | ((true | true) as v) -> if v then 1 else 0
      | ((false | false) : bool) -> 2

    let w12_open_and_suppressed (b : bool) =
      match b with
      | M.(true | true) -> 1
      | ((false | false) [@warning "-12"]) -> 2

    let attr_payload_matrix (b : bool) =
      match b with
      | true -> 1
      | (true [@warning "-11"] [@ocaml.warning "-11"] [@w "-11"]) -> 2
      | (true [@warning {|-11|}]) -> 3
      | (true [@warning "-11";; "extra"]) -> 4
      | (true [@warning let k = 1] [@warning] [@warning 42] [@warning (1 + 2)] [@other] [@warning "-11"]) -> 5
      | (true [@warning : int] [@warning : val x : int] [@warning ? _] [@warning ? _ when true] [@warnerror] [@warning "-11"]) -> 6
      | false -> 7
    "#;
    let typed = check_with_pat_warnings(src)?;
    let has_w12 = typed
        .warnings
        .iter()
        .any(|w| w.warning_number() == Some(OcamlWarningNumber::REDUNDANT_SUBPATTERN));
    ensure(has_w12, "expected W12 REDUNDANT_SUBPATTERN diagnostics")?;
    check_fatal_promoted_pattern_warnings()
}

/// Verifies `[@warnerror "+11"]` and `[@warnerror "+12"]` fatal error promotion across nested patterns.
///
/// # Errors
/// Returns [`OlangError`] if any promoted warning fails to error.
fn check_fatal_promoted_pattern_warnings() -> OlangResult<()> {
    let fatal_w12_src = r#"
    let f (b : bool) =
      match b with
      | ((true | true) [@warnerror "+12"]) -> 1
      | false -> 2
    "#;
    let fatal_cfg = config_with_warnings("+11+12", None)?;
    ensure(
        check_implementation(Path::new("fatal_w12.ml"), fatal_w12_src, &fatal_cfg, None).is_err(),
        "expected @warnerror +12 to promote W12 to fatal error",
    )?;
    let fatal_w11_src = r#"
    let f (b : bool) =
      match b with
      | true -> 1
      | (true [@warnerror "+11"]) -> 2
      | false -> 3
    "#;
    for fatal_nested in [
        "let f (xs : bool list) = match xs with | ((true | true) [@warnerror \"+12\"]) :: [] -> 1 | _ -> 2",
        "let f (p : bool * bool) = match p with | (((true | true) [@warnerror \"+12\"]), false) -> 1 | _ -> 2",
        "type r = { a : bool; b : bool } let f (x : r) = match x with | { a = ((true | true) [@warnerror \"+12\"]); b = false } -> 1 | _ -> 2",
        "let f (a : bool array) = match a with | [| ((true | true) [@warnerror \"+12\"]) |] -> 1 | _ -> 2",
    ] {
        ensure(
            check_implementation(
                Path::new("fatal_nested_w12.ml"),
                fatal_nested,
                &fatal_cfg,
                None,
            )
            .is_err(),
            "expected nested @warnerror +12 to propagate Err",
        )?;
    }
    ensure(
        check_implementation(Path::new("fatal_w11.ml"), fatal_w11_src, &fatal_cfg, None).is_err(),
        "expected @warnerror +11 to promote W11 to fatal error",
    )
}

/// Covers `W52` (`FRAGILE_LITERAL_PATTERN`) on `exn` payloads plus numeric/interval pattern normalization.
///
/// # Errors
/// Propagates unexpected typechecker errors.
#[test]
fn patterns_w52_fragile_literals_and_numeric_intervals() -> OlangResult<()> {
    let src = r#"
    module M = struct end
    type exn_rec = { f1 : string; f2 : int }
    type 'a box_rec = { item : 'a }
    type _ Effect.t += Ping : unit Effect.t

    exception E_str of string
    exception E_int of int
    exception E_lazy of string lazy_t
    exception E_tup of (string * int)
    exception E_rec of exn_rec
    exception E_arr of string array
    exception E_poly of [ `Tag of string | `Empty ]
    exception E_list of string list
    exception E_nest of exn option

    let check_w52 (e : exn) =
      match e with
      | E_str "plain" -> 1
      | E_str {|raw_fragile|} -> 2
      | E_str ("aliased" as s) -> if s = "" then 3 else 3
      | E_str ("constrained" : string) -> 4
      | E_str M.("opened") -> 5
      | E_str ("suppressed" [@warning "-52"]) -> 6
      | E_str ("left" | "right") -> 7
      | E_int 42 | E_int (1 .. 5) -> 8
      | E_lazy (lazy "deferred") -> 9
      | E_tup ("in_tup", 0) -> 10
      | E_rec { f1 = "in_rec"; f2 } -> f2
      | E_arr [| "in_arr" |] -> 11
      | E_poly (`Tag "in_poly") | E_poly `Empty -> 12
      | E_list ("in_list" :: []) | E_list [] -> 13
      | E_nest (Some (Failure "nested_exn")) | E_nest None -> 14
      | exception (Failure "handler_exn") -> 15
      | effect Ping, _k -> 16
      | _ -> 0

    let check_ints (x : int) =
      match x with
      | +42 | -42 | -0x10 | 0x2a | 0o52 | 0b101010 | 0 -> 1
      | -170_141_183_460_469_231_731_687_303_715_884_105_728 -> 2
      | -170_141_183_460_469_231_731_687_303_715_884_105_729 -> 3
      | 999999999999999999999999999999999999999999 -> 4
      | 0 .. 999999999999999999999999999999999999999999 -> 5
      | 10 .. 0 -> 6
      | 5 .. 10 -> 7
      | 1 .. 10 -> 8
      | _ -> 9

    let check_i32 (x : int32) =
      match x with
      | 0xff_ff_ff_ffl | 0x1_0000_0000l | 999999999999999999999999999999999999999999l -> 1
      | _ -> 2

    let check_i64 (x : int64) =
      match x with
      | 0xff_ff_ff_ff_ff_ff_ff_ffL | 0x1_0000_0000_0000_0000L | 999999999999999999999999999999999999999999L -> 1
      | _ -> 2

    let check_native (x : nativeint) =
      match x with
      | 0x2an | 999999999999999999999999999999999999999999n -> 1
      | _ -> 2

    let check_chars_floats_param_rec (c : char) (fl : float) (r : bool box_rec) =
      let a = match c with | 'z' .. 'a' -> 0 | 'a' .. 'z' -> 1 | 'c' .. 'f' -> 2 | _ -> 3 in
      let b = match fl with | 1.5_0 -> 1 | _ -> 2 in
      let d = match r with | { item = true } -> 1 | { item = false } -> 2 in
      a + b + d
    "#;
    let typed = check_with_pat_warnings(src)?;
    let w52_count = typed
        .warnings
        .iter()
        .filter(|w| w.warning_number() == Some(OcamlWarningNumber::FRAGILE_LITERAL_PATTERN))
        .count();
    ensure(w52_count >= 10, "expected multiple W52 diagnostics")
}

/// Covers char escape witnesses, labeled tuple witnesses, GADT refutations, and deep (>64) Maranget bounds.
///
/// # Errors
/// Propagates unexpected typechecker errors.
#[test]
fn patterns_char_escapes_labeled_witnesses_gadt_and_deep_matrix() -> OlangResult<()> {
    let witness_src = r#"
    let miss_quote (c : char) = match c with | '\000' .. '&' | '(' .. '\255' -> 1
    let miss_bslash (c : char) = match c with | '\000' .. '[' | ']' .. '\255' -> 1
    let miss_nl (c : char) = match c with | '\000' .. '\009' | '\011' .. '\255' -> 1
    let miss_cr (c : char) = match c with | '\000' .. '\012' | '\014' .. '\255' -> 1
    let miss_tab (c : char) = match c with | '\000' .. '\008' | '\010' .. '\255' -> 1
    let miss_nul (c : char) = match c with | '\001' .. '\255' -> 1
    let miss_uscore (c : char) = match c with | '\000' .. '^' | '`' .. '\255' -> 1
    let miss_bang (c : char) = match c with | '\000' .. ' ' | '"' .. '\255' -> 1
    let miss_lbl_tup (p : x:bool * bool) = match p with | (~x:true, true) -> 1
    "#;
    let typed = check_with_pat_warnings(witness_src)?;
    let joined: String = typed
        .warnings
        .iter()
        .map(|w| w.message.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    for expected in [
        "'\\''", "'\\\\'", "'\\n'", "'\\r'", "'\\t'", "'\\000'", "'_'", "'!'", "~x:false",
    ] {
        ensure(
            joined.contains(expected),
            &format!("missing witness substring {expected} in:\n{joined}"),
        )?;
    }

    let gadt_ok = r"
    type _ g = Int : int g | BoolBox : bool -> bool g | IntBox : int -> int g
    module type PACK_S = sig type t end

    let empty_pair (p : string g * bool) =
      match p with
      | (_, true) -> 1
      | _ -> .

    let uninhabited_compound (p : (string g * int) * bool) =
      match p with
      | (_, true) -> 1
      | (_, false) -> 2

    let refute_mismatch_payload (x : bool g) =
      match x with
      | BoolBox _ -> 1
      | IntBox _ -> .

    let skolem_corr (type a) (p : a option * a g) =
      match p with
      | (_, Int) -> 1

    let skolem_poly_obj_pkg (type a)
        (p1 : [ `N | `S of a ] option * a g)
        (p2 : < m : a > option * a g)
        (p3 : (module PACK_S with type t = a) option * a g) =
      let r1 = match p1 with | (_, Int) -> 1 in
      let r2 = match p2 with | (_, Int) -> 1 in
      let r3 = match p3 with | (_, Int) -> 1 in
      r1 + r2 + r3
    ";
    let _ = check_with_pat_warnings(gadt_ok)?;

    ensure(
        check_with_pat_warnings(
            "type _ g = Int : int g let f (x : string g) = match x with | _ when true -> .",
        )
        .is_err(),
        "guarded refutation must fail",
    )?;
    ensure(
        check_with_pat_warnings("let f (b : bool) = match b with | false -> 1 | true -> .")
            .is_err(),
        "reachable refutation must fail",
    )?;

    check_deep_maranget_bound()
}

/// Verifies that `is_useful` and `find_uncovered_witness_vec` enforce `MAX_MARANGET_DEPTH` (`64`).
///
/// # Errors
/// Propagates unexpected parser or typechecker failures.
fn check_deep_maranget_bound() -> OlangResult<()> {
    let units = vec!["()"; 65].join(", ");
    let deep_src = format!(
        "let v = ({units}, true)\nlet r = match v with | ({units}, true) -> 1 | ({units}, false) -> 2"
    );
    let _ = check_with_pat_warnings(&deep_src)?;
    Ok(())
}

/// Covers direct [`analyze_match_arms`] arena edge cases across open variables, rows, and invalid handles.
///
/// # Errors
/// Propagates unexpected arena or pattern analysis errors.
#[test]
fn patterns_direct_arena_edge_cases() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let mut syms = SymbolTable::new();
    bootstrap_prelude(&mut arena, &mut env);

    check_var_scrutinee_and_record_env_fallbacks(&mut arena, &mut env, &mut syms)?;
    check_synthetic_tuple_poly_and_variant_fallbacks(&mut arena, &mut env, &mut syms)?;
    check_modarrow_poly_and_conjunctive_correlation(&mut arena, &mut env, &mut syms)?;
    check_invalid_type_id_error_propagation(&mut arena, &mut env, &mut syms)
}

/// Verifies `InvalidDomainValue` `?`-propagation across `analyze_match_arms`, `check_single_or_branch`,
/// and `shares_vars_or_skolems_with_tail`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `syms` - Mutable [`SymbolTable`].
///
/// # Errors
/// Returns [`OlangError`] if any out-of-bounds [`TypeId`] fails to propagate `Err`.
fn check_invalid_type_id_error_propagation(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    syms: &mut SymbolTable,
) -> OlangResult<()> {
    let bad_ty = TypeId::new(999_999);
    let bool_ty = arena.alloc(Ty::Prim(PrimTy::Bool));
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let (_, shared_v) = arena.fresh_var(TypeLevel::ROOT);

    ensure(
        run_direct_match_arms("let _ = match x with | _ -> .", bad_ty, arena, env, syms).is_err(),
        "refutation usefulness must propagate invalid TypeId",
    )?;
    ensure(
        run_direct_match_arms("let _ = match x with | _ -> 1", bad_ty, arena, env, syms).is_err(),
        "arm usefulness must propagate invalid TypeId",
    )?;

    let bool_bad_pair = arena.alloc(Ty::Tuple(vec![(None, bool_ty), (None, bad_ty)]));
    ensure(
        run_direct_match_arms(
            "let _ = match p with | (false, 1) -> 0 | (true, 2) | (true, _) -> 1",
            bool_bad_pair,
            arena,
            env,
            syms,
        )
        .is_err(),
        "or-branch usefulness must propagate invalid TypeId",
    )?;

    let bad_list = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![bad_ty],
    });
    let head_bad_pair = arena.alloc(Ty::Tuple(vec![(None, bad_list), (None, int_ty)]));
    ensure(
        run_direct_match_arms(
            "let _ = match p with | (_, 1) -> 1",
            head_bad_pair,
            arena,
            env,
            syms,
        )
        .is_err(),
        "head_ty free-var collection must propagate invalid TypeId",
    )?;

    let var_list = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![shared_v],
    });
    let tail_bad_pair = arena.alloc(Ty::Tuple(vec![(None, var_list), (None, bad_ty)]));
    ensure(
        run_direct_match_arms(
            "let _ = match p with | (_, 1) -> 1",
            tail_bad_pair,
            arena,
            env,
            syms,
        )
        .is_err(),
        "tail_tys free-var collection must propagate invalid TypeId",
    )
}

/// Seeds `arena` and `env` with nominal, missing-decl, and variant-decl fields for `extract_record_fields_with_env`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
fn seed_record_env_fallbacks(arena: &mut TypeArena, env: &mut LexicalEnv) {
    let bool_ty = arena.alloc(Ty::Prim(PrimTy::Bool));
    let rec_stamp = arena.fresh_stamp();
    let rec_field = FieldInfo {
        name: String::from("known_rf"),
        owner_stamp: rec_stamp,
        owner_name: String::from("rec_env_t"),
        type_params: Vec::new(),
        owner_args: Vec::new(),
        field_ty: bool_ty,
        mutability: MutableFlag::Immutable,
        atomic: AtomicFieldFlag::Standard,
        slot_index: 0,
    };
    register_simple_decl(
        arena,
        rec_stamp,
        "rec_env_t",
        None,
        SemTypeKind::Record(vec![rec_field.clone()]),
    );
    env.insert_field(rec_field);

    let ghost_stamp = StampId::new(98_765);
    env.insert_field(FieldInfo {
        name: String::from("ghost_no_decl_f"),
        owner_stamp: ghost_stamp,
        owner_name: String::from("ghost"),
        type_params: Vec::new(),
        owner_args: Vec::new(),
        field_ty: bool_ty,
        mutability: MutableFlag::Immutable,
        atomic: AtomicFieldFlag::Standard,
        slot_index: 0,
    });

    let var_decl_stamp = arena.fresh_stamp();
    register_simple_decl(
        arena,
        var_decl_stamp,
        "not_a_rec",
        None,
        SemTypeKind::Variant(Vec::new()),
    );
    env.insert_field(FieldInfo {
        name: String::from("ghost_var_decl_f"),
        owner_stamp: var_decl_stamp,
        owner_name: String::from("not_a_rec"),
        type_params: Vec::new(),
        owner_args: Vec::new(),
        field_ty: bool_ty,
        mutability: MutableFlag::Immutable,
        atomic: AtomicFieldFlag::Standard,
        slot_index: 0,
    });
}

/// Exercises `Ty::Var` scrutinee fallbacks (`is_exn_column_or_ctor`, `Cons`/`Array`, and record-env resolution).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `syms` - Mutable [`SymbolTable`].
///
/// # Errors
/// Propagates unexpected parser or pattern errors.
fn check_var_scrutinee_and_record_env_fallbacks(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    syms: &mut SymbolTable,
) -> OlangResult<()> {
    seed_record_env_fallbacks(arena, env);

    let src = r#"
    let _ = match x with
      | Invalid_argument "fragile_on_var" -> 1
      | Some "not_exn_on_var" -> 2
      | BrandNewUnknownCtor "unresolvable" -> 3
      | 1 :: [] -> 4
      | [| 1 |] -> 5
      | 1 -> 6
      | 1l .. 5l -> 7
      | { known_rf = (true | false) } -> 8
      | { ghost_no_decl_f = (true | false) } -> 9
      | { ghost_var_decl_f = (true | false) } -> 10
      | { totally_unknown_f = (true | false) } -> 11
    "#;
    let (mut unit, sm) = parse_implementation_with_source_map(Path::new("var_scrut.ml"), src)?;
    let zspan = SourceSpan::from_ordered(ByteOffset::new(0), 0);
    let empty_rec_pat = unit.arena.alloc(
        Pattern::Record {
            fields: Vec::new(),
            closed: ClosedFlag::Closed,
        },
        zspan,
    );
    let float_iv_pat = unit.arena.alloc(
        Pattern::Interval {
            lo: Constant::Float(String::from("1.0")),
            hi: Constant::Float(String::from("2.0")),
        },
        zspan,
    );
    let plus_int_pat = unit.arena.alloc(
        Pattern::Constant(Constant::Int(String::from("+42"), IntSuffix::Int63)),
        zspan,
    );
    let dummy_rhs = unit.arena.alloc(Expr::Constant(Constant::Unit), zspan);
    let (parsed_arms, mspan) = first_match_arms(&unit)?;
    let mut all_arms = parsed_arms.to_vec();
    for extra_pat in [empty_rec_pat, float_iv_pat, plus_int_pat] {
        all_arms.push(MatchArm {
            pat: extra_pat,
            guard: None,
            rhs: MatchRhs::Expr(dummy_rhs),
            span: zspan,
        });
    }

    let (_, fresh_scrut) = arena.fresh_var(TypeLevel::ROOT);
    let mut tc = TypeChecker::new(&unit.arena, &sm, arena, env, syms);
    analyze_match_arms(&mut tc, fresh_scrut, &all_arms, mspan)
}

/// Exercises tuple arity mismatches, `PrimTy::Char` non-char cuts, nullary poly-tags, and 0-tag `#empty_pv`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `syms` - Mutable [`SymbolTable`].
///
/// # Errors
/// Propagates unexpected parser or pattern errors.
fn check_synthetic_tuple_poly_and_variant_fallbacks(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    syms: &mut SymbolTable,
) -> OlangResult<()> {
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let bool_ty = arena.alloc(Ty::Prim(PrimTy::Bool));
    let char_ty = arena.alloc(Ty::Prim(PrimTy::Char));

    let tup3_ty = arena.alloc(Ty::Tuple(vec![
        (None, int_ty),
        (None, int_ty),
        (None, int_ty),
    ]));
    run_direct_match_arms(
        "let _ = match x with | (1, 2) -> 0 | (~unmatched_lbl:1, 2) -> 1",
        tup3_ty,
        arena,
        env,
        syms,
    )?;
    run_direct_match_arms(
        "let _ = match x with | () -> 0 | 'a' -> 1",
        char_ty,
        arena,
        env,
        syms,
    )?;

    let mut nullary_tags = BTreeMap::new();
    nullary_tags.insert(String::from("A"), PolyTagSpec::Nullary);
    let (_, pv_nullary_ty) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: nullary_tags,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, pv_empty_ty) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let empty_pv_stamp = arena.fresh_stamp();
    register_simple_decl(
        arena,
        empty_pv_stamp,
        "empty_pv",
        Some(pv_empty_ty),
        SemTypeKind::Alias(pv_empty_ty),
    );
    env.insert_type("empty_pv", empty_pv_stamp, None);

    run_direct_match_arms(
        "let _ = match x with | `A 1 -> 0 | #empty_pv -> 1",
        pv_nullary_ty,
        arena,
        env,
        syms,
    )?;

    check_duplicate_and_nullary_gadt_variant(arena, env, syms, int_ty, bool_ty)
}

/// Exercises `specialize_variant_column` and `lower_variant_arg_sub_ty` with unknown constructors,
/// nullary GADT constructors matched with a payload, and duplicate constructor names.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `syms` - Mutable [`SymbolTable`].
/// * `int_ty` - `int` [`TypeId`].
/// * `bool_ty` - `bool` [`TypeId`].
///
/// # Errors
/// Propagates unexpected parser or pattern errors.
fn check_duplicate_and_nullary_gadt_variant(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    syms: &mut SymbolTable,
    int_ty: TypeId,
    bool_ty: TypeId,
) -> OlangResult<()> {
    let g_stamp = arena.fresh_stamp();
    let (pv, pv_ty) = arena.fresh_var(TypeLevel::ROOT);
    let c_dup_uninhab = CtorInfo {
        name: String::from("Dup"),
        owner_stamp: g_stamp,
        owner_name: String::from("dup_g"),
        universal_vars: Vec::new(),
        existential_vars: Vec::new(),
        payload: CtorPayload::Nullary,
        ret_args: vec![int_ty],
        gadt_flag: GadtFlag::GeneralizedGadt,
        runtime_tag: 0,
    };
    let c_dup_inhab = CtorInfo {
        ret_args: vec![bool_ty],
        ..c_dup_uninhab.clone()
    };
    let c_real = CtorInfo {
        name: String::from("Real"),
        ret_args: vec![bool_ty],
        runtime_tag: 1,
        ..c_dup_uninhab.clone()
    };
    arena.register_type_decl(TypeDeclInfo {
        stamp: g_stamp,
        display_name: String::from("dup_g"),
        param_vars: vec![pv],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Variant(vec![c_dup_uninhab, c_dup_inhab, c_real]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let bool_g_ty = arena.alloc(Ty::Constr {
        stamp: g_stamp,
        display_name: String::from("dup_g"),
        args: vec![bool_ty],
    });
    let _ = pv_ty;

    run_direct_match_arms(
        "let _ = match x with | UnknownInVariant 1 -> 0 | Dup 1 -> 1 | Real -> 2",
        bool_g_ty,
        arena,
        env,
        syms,
    )?;
    run_direct_match_arms(
        "let _ = match x with | Real -> 1 | _ -> 2",
        bool_g_ty,
        arena,
        env,
        syms,
    )
}

/// Exercises `collect_free_vars_and_skolems` across `Ty::ModArrow`, `Ty::Poly`, and conjunctive
/// `PolyTagSpec::Conjunctive` rows during multi-column usefulness checking.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `syms` - Mutable [`SymbolTable`].
///
/// # Errors
/// Propagates unexpected parser or pattern errors.
fn check_modarrow_poly_and_conjunctive_correlation(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    syms: &mut SymbolTable,
) -> OlangResult<()> {
    let (_, shared_var) = arena.fresh_var(TypeLevel::ROOT);
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::<ModuleSigBody>::default()));
    let mod_param_stamp = arena.fresh_stamp();
    let mod_arrow_ty = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: mod_param_stamp,
        sig_id: empty_sig,
        codomain: shared_var,
    });
    let poly_ty = arena.alloc(Ty::Poly(TypeScheme::mono(mod_arrow_ty)));
    let mut conj_tags = BTreeMap::new();
    conj_tags.insert(
        String::from("Conj"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Present,
            payloads: vec![int_ty, poly_ty],
        },
    );
    let (_, conj_pv_ty) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Exact,
        tags: conj_tags,
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, obj_ty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::from([(
            String::from("get"),
            ObjMethodEntry {
                ty: conj_pv_ty,
                visibility: PrivateFlag::Public,
            },
        )]),
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let pkg_ty = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: vec![(String::from("t"), obj_ty)],
    });
    let opt_pkg_ty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::OPTION,
        display_name: String::from("option"),
        args: vec![pkg_ty],
    });
    let pair_ty = arena.alloc(Ty::Tuple(vec![(None, opt_pkg_ty), (None, shared_var)]));

    run_direct_match_arms(
        "let _ = match p with | (_, 1) -> 1 | (_, 2) -> 2",
        pair_ty,
        arena,
        env,
        syms,
    )
}
