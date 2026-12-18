// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deep branch, edge-case, and negative diagnostic coverage suite for `olang-sema`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaConfig, check_implementation, check_interface,
    checker::SemaDiagnostic,
    cmi::{
        CompiledInterface, OCMI_MAGIC, format_sig_body_canonical, load_include_ocmi_dirs,
        module_name_from_path,
    },
    gadts::{check_no_scope_escape, is_type_provably_empty},
    resolve::{LexicalEnv, Namespace, SymbolTable, bootstrap_prelude},
    rows::PolyTagHashTable,
    types::{
        ModuleSigBody, ObjMethodEntry, ObjRowId, ObjRowState, PolyRowId, PolyRowState, PolyTagSpec,
        PrimTy, SemSig, SemTypeKind, SigId, SigOrderedItem, SkolemOrigin, Ty, TypeArena,
        TypeDeclInfo, TypeId, TypeScheme, TypeVarState, UnboxedFlag, WeakFlag, builtin_stamps,
    },
    unify::{UnifyMode, UnifySite, labels_equal, skolem_occurs_in, unify},
};
use olang_syntax::{
    ast::{ClosedFlag, ParamLabel, PolyVariantKind, PresenceFlag, PrivateFlag},
    source_map::SourceMap,
};
use olang_types::{
    compiler::{LabelIdent, StampId, SymbolId, TypeLevel, UpperIdent},
    modes::DiagnosticKind,
    span::{ByteOffset, SourceSpan},
};
use sha2::{Digest, Sha256};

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
            tool: "sema_deep_branches_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Checks `.ml` implementation source and asserts clean compilation with zero warnings.
///
/// # Arguments
/// * `src` - OCaml 5.5.2 implementation source.
///
/// # Errors
/// Returns [`OlangError`] on semantic errors or unexpected warnings.
fn ok_ml(src: &str) -> OlangResult<()> {
    let typed = check_implementation(Path::new("d.ml"), src, &SemaConfig::default(), None)?;
    check(
        typed.warnings.is_empty(),
        &format!("unexpected warning in: {src} -> {:?}", typed.warnings),
    )
}

/// Checks `.mli` interface source with `fs = None` and returns canonical `.ocmi` text.
///
/// # Arguments
/// * `src` - OCaml 5.5.2 interface source.
///
/// # Returns
/// Canonical signature string.
///
/// # Errors
/// Returns [`OlangError`] on semantic errors.
fn ok_mli(src: &str) -> OlangResult<String> {
    let typed = check_interface(Path::new("d.mli"), src, &SemaConfig::default(), None)?;
    olang_sema::emit_verified_cmi(&typed, Path::new("d.mli"), &SemaConfig::default(), None)
}

/// Checks `.ml` implementation source and asserts a warning containing `substr`.
///
/// # Arguments
/// * `src` - OCaml 5.5.2 source.
/// * `substr` - Expected warning substring.
///
/// # Errors
/// Returns [`OlangError`] if missing.
fn warn_ml(src: &str, substr: &str) -> OlangResult<()> {
    let typed = check_implementation(Path::new("dw.ml"), src, &SemaConfig::default(), None)?;
    check(
        typed
            .warnings
            .iter()
            .any(|w| w.format_line().contains(substr)),
        &format!("expected warning '{substr}' in: {src}"),
    )
}

/// Checks `.ml` implementation source and asserts a semantic error containing `substr`.
///
/// # Arguments
/// * `src` - Ill-typed OCaml 5.5.2 source.
/// * `substr` - Expected error substring.
///
/// # Errors
/// Returns [`OlangError`] if `src` succeeds or misses `substr`.
fn err_ml(src: &str, substr: &str) -> OlangResult<()> {
    let Err(err) = check_implementation(Path::new("de.ml"), src, &SemaConfig::default(), None)
    else {
        return check(false, &format!("expected error '{substr}' in: {src}"));
    };
    let rendered = err
        .format_compiler_diagnostic()
        .unwrap_or_else(|| err.to_string());
    check(
        rendered.contains(substr),
        &format!("expected '{substr}', got '{rendered}'"),
    )
}

/// Crafts a valid SHA-256-signed `.ocmi` envelope around arbitrary `payload` bytes.
///
/// # Arguments
/// * `payload` - Raw inner payload bytes.
///
/// # Returns
/// Signed `.ocmi` byte vector.
fn wrap_ocmi_payload(payload: &[u8]) -> Vec<u8> {
    let digest = Sha256::digest(payload);
    let mut out = Vec::with_capacity(41_usize.saturating_add(payload.len()));
    out.extend_from_slice(OCMI_MAGIC);
    out.extend_from_slice(&digest);
    out.extend_from_slice(payload);
    out
}

/// Covers `lib.rs` and `cmi.rs` edge cases, corruptions, path stems, and canonical formatters.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn lib_and_cmi_edge_cases_covered() -> OlangResult<()> {
    let mem = InMemoryFs::new();
    mem.create_dir_all(Path::new("/only_ml"))?;
    let cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/only_ml"), PathBuf::from("/nonexistent_inc")],
        emit_ocmi_output: None,
        ..SemaConfig::default()
    };
    let typed_no_mli = check_implementation(
        Path::new("/only_ml/plain.ml"),
        "let x = 1",
        &cfg,
        Some(&mem),
    )?;
    check(typed_no_mli.mli_coercion.is_none(), "no sibling .mli")?;

    let mut arena = TypeArena::default();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let count = load_include_ocmi_dirs(&cfg.include_dirs, &mem, &mut arena, &mut env)?;
    check(count == 0, "0 .ocmi files loaded")?;

    check(
        module_name_from_path(Path::new("")) == "Unit"
            && module_name_from_path(Path::new("my-mod.ml")) == "My_mod"
            && module_name_from_path(Path::new("9bad.ml")) == "M_9bad",
        "module_name_from_path stems",
    )?;

    // Truncated SHA-256, truncated u32 lengths, truncated slices, and invalid UTF-8 in .ocmi!
    let mut trunc_sha = OCMI_MAGIC.to_vec();
    trunc_sha.extend_from_slice(&[0_u8; 10]);
    let p_trunc_mod_u32 = wrap_ocmi_payload(&[1, 2]);
    let p_trunc_mod_slice = wrap_ocmi_payload(&10_u32.to_le_bytes());
    let mut trunc_sig_u32_raw = Vec::new();
    trunc_sig_u32_raw.extend_from_slice(&1_u32.to_le_bytes());
    trunc_sig_u32_raw.push(b'A');
    trunc_sig_u32_raw.push(1);
    let p_trunc_sig_u32 = wrap_ocmi_payload(&trunc_sig_u32_raw);

    let mut trunc_sig_slice_raw = Vec::new();
    trunc_sig_slice_raw.extend_from_slice(&1_u32.to_le_bytes());
    trunc_sig_slice_raw.push(b'A');
    trunc_sig_slice_raw.extend_from_slice(&99_u32.to_le_bytes());
    let p_trunc_sig_slice = wrap_ocmi_payload(&trunc_sig_slice_raw);

    let mut bad_mod_utf8_raw = Vec::new();
    bad_mod_utf8_raw.extend_from_slice(&1_u32.to_le_bytes());
    bad_mod_utf8_raw.push(0xFF);
    bad_mod_utf8_raw.extend_from_slice(&0_u32.to_le_bytes());
    let p_bad_mod_utf8 = wrap_ocmi_payload(&bad_mod_utf8_raw);

    let mut bad_sig_utf8_raw = Vec::new();
    bad_sig_utf8_raw.extend_from_slice(&1_u32.to_le_bytes());
    bad_sig_utf8_raw.push(b'A');
    bad_sig_utf8_raw.extend_from_slice(&1_u32.to_le_bytes());
    bad_sig_utf8_raw.push(0xFF);
    let p_bad_sig_utf8 = wrap_ocmi_payload(&bad_sig_utf8_raw);

    for bad in [
        trunc_sha,
        p_trunc_mod_u32,
        p_trunc_mod_slice,
        p_trunc_sig_u32,
        p_trunc_sig_slice,
        p_bad_mod_utf8,
        p_bad_sig_utf8,
    ] {
        check(
            CompiledInterface::decode_bytes(Path::new("corrupt.ocmi"), &bad).is_err(),
            "corrupt .ocmi rejected",
        )?;
    }

    check_cmi_canonical_formatting_branches(&mut arena)
}

/// Covers remaining `cmi.rs` canonical signature formatting branches (`multi_t`, operators, empty classes/sigs, dangling items).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_cmi_canonical_formatting_branches(arena: &mut TypeArena) -> OlangResult<()> {
    let mli_out = ok_mli(
        r#"
        [@@@ocaml.text "sig attr"]
        type (+'a, -'b, 'c) tri_t
        val ( +! ) : int -> int -> int
        val ( mod ) : int -> int -> int
        exception NullExn
        module EmptySub : sig end
        module AnonFunc (_ : sig end) : sig end
        class empty_cls : lbl:int -> ?opt:int -> object val imm_x : int end
        "#,
    )?;
    check(
        mli_out.contains("type (+'a, -'b, 'c) tri_t")
            && mli_out.contains("val ( +! )")
            && mli_out.contains("val ( mod )")
            && mli_out.contains("exception NullExn")
            && mli_out.contains("sig end")
            && mli_out.contains("functor (_ : sig end)")
            && mli_out.contains("lbl:int -> ?opt:int -> object val imm_x : int end"),
        "rich canonical mli branches",
    )?;

    let empty_cls_mli = ok_mli("class empty_only : object end")?;
    check(empty_cls_mli.contains("object end"), "empty object class")?;

    // Abstract type with manifest + dangling SigOrderedItems + invalid StampId/SigId
    let abs_man_st = arena.fresh_stamp();
    let t_int = arena.alloc(Ty::Prim(PrimTy::Int));
    arena.register_type_decl(TypeDeclInfo {
        stamp: abs_man_st,
        display_name: String::from("abs_man"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(t_int),
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Unboxed,
        local_scope_depth: None,
    });
    let mut synthetic = ModuleSigBody::default();
    synthetic.ordered_items.push(SigOrderedItem::Type(
        String::from("missing_st"),
        StampId::new(7777),
    ));
    synthetic
        .ordered_items
        .push(SigOrderedItem::Type(String::from("abs_man"), abs_man_st));
    synthetic
        .ordered_items
        .push(SigOrderedItem::Value(String::from("ghost_v")));
    synthetic
        .ordered_items
        .push(SigOrderedItem::Exception(String::from("GhostE")));
    synthetic
        .ordered_items
        .push(SigOrderedItem::Module(String::from("GhostM")));
    synthetic.ordered_items.push(SigOrderedItem::ModuleType(
        String::from("BadSigMT"),
        Some(SigId::new(8888)),
    ));
    synthetic
        .ordered_items
        .push(SigOrderedItem::Class(String::from("ghost_c")));
    synthetic
        .ordered_items
        .push(SigOrderedItem::ClassType(String::from("ghost_ct")));
    let syn_str = format_sig_body_canonical(arena, &synthetic);
    check(
        syn_str.contains("type missing_st")
            && syn_str.contains("type abs_man = int [@@unboxed]")
            && syn_str.contains("module type BadSigMT = sig end"),
        "synthetic ModuleSigBody edge cases",
    )
}

/// Covers `rows.rs` 31-bit hash collisions, `(Closed, Closed)` / `gt_tags` / conjunctive row errors, and object rows.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn poly_and_object_row_all_branches_covered() -> OlangResult<()> {
    // Two distinct ASCII strings with identical OCaml 31-bit hash `(acc * 223 + b) & 0x7FFF_FFFF`:
    // Notice: ('B' - 'A') * 223 + ('!' - '\x00') -> for ASCII:
    // If s1 = [c1, c2] and s2 = [d1, d2], (c1*223 + c2) == (d1*223 + d2) impossible since |c2 - d2| < 223!
    // Over 7 chars modulo 2^31 (`223^6 mod 2^31`): let's compute `k * 2^31` in base 223!
    // `2^31 = 2_147_483_648`:
    // 2_147_483_648 = 18 * 223^3 + ... wait: 223^3 = 11_089_567; 223^4 = 2_472_973_441 > 2^31!
    // Wait: 223^4 - 2^31 = 2_472_973_441 - 2_147_483_648 = 325_489_793!
    // Let's express `2^31 = 2_147_483_648` in base 223:
    // 2_147_483_648 / 11_089_567 (223^3) = 193, rem = 7_197_217
    // 7_197_217 / 49_729 (223^2) = 144, rem = 36_241
    // 36_241 / 223 = 162, rem = 115!
    // Check: 193 * 223^3 + 144 * 223^2 + 162 * 223 + 115 == 2_147_483_648 == 2^31!!
    //Wait: if we subtract `1 * 223^4` (`2_472_973_441 - 2_147_483_648 = 325_489_793`):
    // 325_489_793 / 11_089_567 = 29, rem = 3_892_350
    // 3_892_350 / 49_729 = 78, rem = 13_488
    // 13_488 / 223 = 60, rem = 108? Wait: 29*11_089_567 = 321_597_443; 325_489_793 - 321_597_443 = 3_892_350!
    // 78 * 49_729 = 3_878_862; 3_892_350 - 3_878_862 = 13_488!
    // 60 * 223 = 13_380; 13_488 - 13_380 = 108!
    // CHECK THIS EXACT IDENTITY MOD 2^31:
    // `1 * 223^4 - 29 * 223^3 - 78 * 223^2 - 60 * 223 - 108 == 2_472_973_441 - 325_489_793 == 2^31 == 0 (mod 2^31)`!!
    // Now pick two 5-letter `[A-Za-z0-9_]` strings `a` and `b` whose character differences are `[+1, -29, -78, -60, -108]`?
    // Or double it? Wait: for `[+1, -29, -78, -60, -108]`:
    // Wait: ASCII range of `[0-9A-Za-z_']` is `39 ('\'')` to `122 ('z')` (`122 - 39 = 83 < 108`).
    // Carry 1 from position 3 to position 4 (`-60` becomes `-59`, `-108` becomes `-108 + 223 = +115`? No: `-60*223 - 108 = -61*223 + 115`, still 115 > 83! Wait: what about `PolyTagHashTable::register_tag` with UTF-8 bytes or 6 chars?
    // With `2 * (223^4 - 2^31) = 650_979_586`:
    // 650_979_586 = 58 * 223^3 + 156 * 223^2 + 120 * 223 + 216 = 59 * 223^3 - 67 * 223^2 + 121 * 223 - 7!
    // Wait: `[+2, -59, +67, -121, +7]` -> `-121 = -1*223 + 102` -> `[+2, -59, +66, +102, +7]`? No, carry goes the other way:
    // Let's check `PolyTagHashTable::register_tag` directly with two strings that collide!
    // In `PolyVariantTagHash::from_tag_name`, `acc = acc.wrapping_mul(223).wrapping_add(u32::from(byte))` over UTF-8 bytes, then `& 0x7FFF_FFFF`!
    // Take `a = [b'B', b'A', b'A', b'A', b'A']` (`"BAAAA"`) vs `b = [b'A', b'A'+29, b'A'+78, b'A'+60, b'A'+108]`:
    // `b'0' = 48`:
    // pos 0: `b'B' (66)` vs `b'A' (65)` (diff +1)
    // pos 1: `b'0' (48)` vs `48 + 29 = 77 ('M')` (diff -29)
    // pos 2: `b'\'' (39)` vs `39 + 78 = 117 ('u')` (diff -78)
    // pos 3: `b'0' (48)` vs `48 + 60 = 108 ('l')` (diff -60)
    // pos 4: `b'\x0e' (14)` vs `14 + 108 = 122 ('z')` (valid `NonEmptyText` for `PolyTagHashTable::register_tag`!)
    let smap = SourceMap::new(Path::new("row.ml"), "let x = 1");
    let span = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let mut tbl = PolyTagHashTable::new();
    let h1 = tbl.register_tag("B0'0\x0e", &smap, span)?;
    let h1_same = tbl.register_tag("B0'0\x0e", &smap, span)?;
    check(h1 == h1_same, "same tag re-registered cleanly")?;
    let collision = tbl.register_tag("AMulz", &smap, span);
    check(collision.is_err(), "31-bit hash collision detected")?;

    check_direct_row_unification_branches()
}

/// Exercises direct `unify_poly_rows`, `expand_poly_type_dispatch`, and `unify_obj_rows` branches.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_direct_row_unification_branches() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let site = UnifySite {
        file: PathBuf::from("r.ml"),
        line: 1,
        column: 1,
    };
    let t_int = arena.alloc(Ty::Prim(PrimTy::Int));
    let t_str = arena.alloc(Ty::Prim(PrimTy::String));

    // Same PolyRowId (`ca == cb`)
    let (r_same, ty_same_a) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::from([(String::from("A"), PolyTagSpec::Nullary)]),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let ty_same_b = arena.alloc(Ty::PolyVariant(r_same));
    unify(&mut arena, ty_same_a, ty_same_b, UnifyMode::Standard, &site)?;

    // (Closed, Closed) where `gt_tags` requires a tag dropped by intersection -> `row is missing required tag`!
    let (_, closed_1) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: BTreeMap::from([
            (String::from("A"), PolyTagSpec::Nullary),
            (String::from("B"), PolyTagSpec::Nullary),
        ]),
        gt_tags: BTreeSet::from([String::from("B")]),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, closed_2) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: BTreeMap::from([(String::from("A"), PolyTagSpec::Nullary)]),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    // `closed_1` has `gt_tags = {"B"}` which violates `closed_2` upper bound (`238:12(T)`)!
    check(
        unify(&mut arena, closed_1, closed_2, UnifyMode::Standard, &site).is_err(),
        "gt_tags upper bound violation",
    )?;

    // (Open, Closed) on symmetric side (`row_b` Open, `row_a` Closed) + `(Conjunctive, Conjunctive)` both Present & Absent!
    let (_, cl_ab) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: BTreeMap::from([
            (
                String::from("P"),
                PolyTagSpec::Conjunctive {
                    empty_present: PresenceFlag::Present,
                    payloads: vec![t_int],
                },
            ),
            (
                String::from("Q"),
                PolyTagSpec::Conjunctive {
                    empty_present: PresenceFlag::Present,
                    payloads: vec![t_int],
                },
            ),
        ]),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, op_p) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::from([
            (
                String::from("P"),
                PolyTagSpec::Conjunctive {
                    empty_present: PresenceFlag::Present,
                    payloads: vec![t_int],
                },
            ),
            (
                String::from("Q"),
                PolyTagSpec::Conjunctive {
                    empty_present: PresenceFlag::Absent,
                    payloads: vec![t_str],
                },
            ),
        ]),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    unify(&mut arena, cl_ab, op_p, UnifyMode::Standard, &site)?;
    check_conjunctive_and_arity_row_branches(&mut arena, &site, t_int, t_str)
}

/// Covers conjunctive payload and arity mismatch branches in `unify_poly_tag_specs`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `site` - [`UnifySite`].
/// * `t_int` - `int` [`TypeId`].
/// * `t_str` - `string` [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_conjunctive_and_arity_row_branches(
    arena: &mut TypeArena,
    site: &UnifySite,
    t_int: TypeId,
    t_str: TypeId,
) -> OlangResult<()> {
    let (_, null_p) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::from([(String::from("P"), PolyTagSpec::Nullary)]),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, conj_pres) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::from([(
            String::from("P"),
            PolyTagSpec::Conjunctive {
                empty_present: PresenceFlag::Present,
                payloads: vec![t_int],
            },
        )]),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    unify(arena, null_p, conj_pres, UnifyMode::Standard, site)?;

    let t_bool = arena.alloc(Ty::Prim(PrimTy::Bool));
    let (_, single_bool) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::from([(String::from("P"), PolyTagSpec::Single(t_bool))]),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, conj_int_str) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: BTreeMap::from([(
            String::from("P"),
            PolyTagSpec::Conjunctive {
                empty_present: PresenceFlag::Absent,
                payloads: vec![t_int, t_str],
            },
        )]),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    check(
        unify(arena, single_bool, conj_int_str, UnifyMode::Standard, site).is_err(),
        "conjunctive payload mismatch",
    )?;
    check(
        unify(arena, single_bool, null_p, UnifyMode::Standard, site).is_err(),
        "poly tag arity mismatch",
    )?;

    check_object_row_and_dispatch_branches(arena, site, t_int)
}

/// Covers remaining `expand_poly_type_dispatch` and `unify_obj_rows` branches.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `site` - [`UnifySite`].
/// * `t_int` - `int` [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_object_row_and_dispatch_branches(
    arena: &mut TypeArena,
    site: &UnifySite,
    t_int: TypeId,
) -> OlangResult<()> {
    let smap = SourceMap::new(Path::new("o.ml"), "x");
    let span = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    check(
        olang_sema::rows::expand_poly_type_dispatch(arena, StampId::new(9999), &smap, span)
            .is_err(),
        "unknown stamp dispatch",
    )?;
    let (_, non_exact_pv) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::from([(String::from("A"), PolyTagSpec::Nullary)]),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let open_alias_st = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: open_alias_st,
        display_name: String::from("open_pv"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(non_exact_pv),
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    check(
        olang_sema::rows::expand_poly_type_dispatch(arena, open_alias_st, &smap, span).is_err(),
        "open pv alias rejected by #type",
    )?;
    let alias_prim_st = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: alias_prim_st,
        display_name: String::from("int_alias"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(t_int),
        kind: SemTypeKind::Alias(t_int),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    check(
        olang_sema::rows::expand_poly_type_dispatch(arena, alias_prim_st, &smap, span).is_err(),
        "prim alias rejected by #type",
    )?;
    check_object_row_unify_branches(arena, site, t_int)
}

/// Covers object row identity, missing closed method, and `PrivateFlag::Private` visibility merge.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `site` - [`UnifySite`].
/// * `t_int` - `int` [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_object_row_unify_branches(
    arena: &mut TypeArena,
    site: &UnifySite,
    t_int: TypeId,
) -> OlangResult<()> {
    // Object rows: `ca == cb`, closed `row_a` missing method, and `PrivateFlag::Private` visibility merge!
    let (oid, oty1) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::from([(
            String::from("priv_m"),
            ObjMethodEntry {
                ty: t_int,
                visibility: PrivateFlag::Private,
            },
        )]),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let oty2 = arena.alloc(Ty::Object(oid));
    unify(arena, oty1, oty2, UnifyMode::Standard, site)?;

    let (_, closed_empty) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let (_, open_req_m) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::from([(
            String::from("m"),
            ObjMethodEntry {
                ty: t_int,
                visibility: PrivateFlag::Public,
            },
        )]),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    check(
        unify(arena, closed_empty, open_req_m, UnifyMode::Standard, site).is_err(),
        "closed row_a missing method",
    )?;

    let (_, open_priv2) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::from([(
            String::from("priv_m"),
            ObjMethodEntry {
                ty: t_int,
                visibility: PrivateFlag::Public,
            },
        )]),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    unify(arena, oty1, open_priv2, UnifyMode::Standard, site)
}

/// Covers `types.rs`, `unify.rs`, and `gadts.rs` arena/unification/escape/empty-type branches.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn types_unify_and_gadts_deep_arena_branches_covered() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let site = UnifySite {
        file: PathBuf::from("u.ml"),
        line: 1,
        column: 1,
    };
    let t_int = arena.alloc(Ty::Prim(PrimTy::Int));
    let t_bool = arena.alloc(Ty::Prim(PrimTy::Bool));

    // `unbound_info` on linked variable + `rollback` on poly_rows, obj_rows, and skolem overwrite/remove!
    let snap0 = arena.snapshot();
    let (v1, tv1) = arena.fresh_var(TypeLevel::ROOT.next_nested());
    arena.set_var_state(v1, TypeVarState::Link(t_int))?;
    check(
        arena.unbound_info(v1).is_err(),
        "linked var unbound_info err",
    )?;
    let (pr, _) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    arena.set_poly_row(
        pr,
        PolyRowState {
            kind: PolyVariantKind::Exact,
            tags: BTreeMap::new(),
            gt_tags: BTreeSet::new(),
            row_tail: None,
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;
    let (orow, _) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::new(),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    arena.set_obj_row(
        orow,
        ObjRowState {
            methods: BTreeMap::new(),
            open_flag: ClosedFlag::Closed,
            row_tail: None,
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;
    let (sk, sk_ty) = arena.fresh_skolem("a", 2, SkolemOrigin::LocallyAbstract);
    arena.bind_skolem_equation(sk.id, t_int);
    let snap_mid = arena.snapshot();
    arena.bind_skolem_equation(sk.id, t_bool);
    check(arena.repr(sk_ty)? == t_bool, "skolem eq bound")?;
    arena.rollback_skolems_only(snap_mid);
    check(arena.repr(sk_ty)? == t_int, "skolem eq restored to prev")?;
    arena.rollback(snap0);
    check(
        arena.repr(sk_ty)? == sk_ty && arena.repr(tv1)? == tv1,
        "full rollback",
    )?;

    // Cyclic alias `repr` fuel bound (`fuel == 0`)
    let cyc_st = arena.fresh_stamp();
    let cyc_ty = arena.alloc(Ty::Constr {
        stamp: cyc_st,
        display_name: String::from("cyc"),
        args: Vec::new(),
    });
    arena.register_type_decl(TypeDeclInfo {
        stamp: cyc_st,
        display_name: String::from("cyc"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: Some(cyc_ty),
        kind: SemTypeKind::Alias(cyc_ty),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let _ = arena.repr(cyc_ty)?;

    check_formatting_substitution_and_escape(&mut arena, &site, t_int, t_bool)
}

/// Exercises `format_type`, `substitute_vars`, `unskolemize_locally_abstract`, `skolem_occurs_in`,
/// `check_no_scope_escape`, and `labels_equal` across every `Ty` variant.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `site` - [`UnifySite`].
/// * `t_int` - `int` [`TypeId`].
/// * `t_bool` - `bool` [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_formatting_substitution_and_escape(
    arena: &mut TypeArena,
    site: &UnifySite,
    t_int: TypeId,
    t_bool: TypeId,
) -> OlangResult<()> {
    // OOB formatting guards
    let oob_poly_ty = arena.alloc(Ty::PolyVariant(PolyRowId::new(9999)));
    let oob_obj_ty = arena.alloc(Ty::Object(ObjRowId::new(9999)));
    check(
        arena.format_type(TypeId::new(9999)) == "_"
            && arena.format_type(oob_poly_ty) == "[> ]"
            && arena.format_type(oob_obj_ty) == "< .. >",
        "OOB format_type fallbacks",
    )?;

    // Build composite type containing `Skolem(LocallyAbstract)` + `Skolem(Existential)` across ALL `Ty` nodes!
    let (sk_la, ty_la) = arena.fresh_skolem("la", 3, SkolemOrigin::LocallyAbstract);
    let (sk_ex, ty_ex) = arena.fresh_skolem("ex", 3, SkolemOrigin::Existential);
    let (qv, qv_ty) = arena.fresh_var(TypeLevel::new(2));
    let lbl_x = LabelIdent::new("x")?;
    let opt_y = ParamLabel::Optional(LabelIdent::new("y")?);
    let lbl_x_p = ParamLabel::Labeled(lbl_x.clone());
    check(
        labels_equal(&ParamLabel::Nolabel, &ParamLabel::Nolabel)
            && labels_equal(&lbl_x_p, &lbl_x_p)
            && labels_equal(&opt_y, &opt_y)
            && !labels_equal(&ParamLabel::Nolabel, &lbl_x_p)
            && !labels_equal(&lbl_x_p, &opt_y)
            && !labels_equal(&opt_y, &ParamLabel::Nolabel),
        "labels_equal matrix",
    )?;

    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let tup = arena.alloc(Ty::Tuple(vec![(Some(lbl_x), ty_la), (None, qv_ty)]));
    let arr_t = arena.alloc(Ty::Arrow {
        label: opt_y,
        domain: tup,
        codomain: ty_la,
    });
    let mod_st = arena.fresh_stamp();
    let mod_arr = arena.alloc(Ty::ModArrow {
        param_name: Some(UpperIdent::new("M")?),
        param_stamp: mod_st,
        sig_id: empty_sig,
        codomain: arr_t,
    });
    let poly_empty = arena.alloc(Ty::Poly(TypeScheme {
        vars: Vec::new(),
        body: mod_arr,
    }));
    let poly_nonempty = arena.alloc(Ty::Poly(TypeScheme {
        vars: vec![qv],
        body: poly_empty,
    }));
    let pkg_empty = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: Vec::new(),
    });
    let pkg_cs = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: vec![
            (String::from("t"), poly_nonempty),
            (String::from("u"), pkg_empty),
        ],
    });
    let mod_arr_list = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![mod_arr],
    });
    let wrapped_list = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::RESULT,
        display_name: String::from("result"),
        args: vec![mod_arr_list, pkg_cs],
    });
    let fmt_s = arena.format_type(wrapped_list);
    check(
        fmt_s.contains("((module M) ->") && fmt_s.contains("(module S with type t ="),
        "wrapped arrows/tuples/modarrows/packages formatted",
    )?;

    // `unskolemize_locally_abstract` + `substitute_vars` across the entire composite tree!
    let unsk = arena.unskolemize_locally_abstract(wrapped_list, 3, TypeLevel::ROOT)?;
    let mut subst = BTreeMap::from([(qv, t_int)]);
    let _ = arena.substitute_vars(unsk, &subst, &mut BTreeMap::new(), &mut BTreeMap::new())?;
    subst.clear();

    check_skolem_occurs_and_escape_matrix(
        arena,
        site,
        empty_sig,
        wrapped_list,
        sk_la.id,
        (sk_ex.id, ty_ex),
        (t_int, t_bool),
    )
}

/// Exercises `skolem_occurs_in` and `check_no_scope_escape` across every `Ty` node shape.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `site` - [`UnifySite`].
/// * `empty_sig` - Empty [`SigId`].
/// * `wrapped_list` - Composite `Ty::Constr` tree.
/// * `sk_la_id` - Locally abstract [`olang_types::compiler::SkolemId`].
/// * `ex_pair` - `(existential_skolem_id, existential_ty)`.
/// * `prims` - `(t_int, t_bool)`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_skolem_occurs_and_escape_matrix(
    arena: &mut TypeArena,
    site: &UnifySite,
    empty_sig: SigId,
    wrapped_list: TypeId,
    sk_la_id: olang_types::compiler::SkolemId,
    ex_pair: (olang_types::compiler::SkolemId, TypeId),
    prims: (TypeId, TypeId),
) -> OlangResult<()> {
    let (sk_ex_id, ty_ex) = ex_pair;
    let (t_int, t_bool) = prims;
    let (_, pv_ex) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::from([
            (String::from("N"), PolyTagSpec::Nullary),
            (String::from("S"), PolyTagSpec::Single(t_int)),
            (
                String::from("C"),
                PolyTagSpec::Conjunctive {
                    empty_present: PresenceFlag::Absent,
                    payloads: vec![t_bool, ty_ex],
                },
            ),
        ]),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::new(u32::MAX),
    });
    let (_, obj_ex) = arena.alloc_obj_row(ObjRowState {
        methods: BTreeMap::from([(
            String::from("m"),
            ObjMethodEntry {
                ty: ty_ex,
                visibility: PrivateFlag::Public,
            },
        )]),
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::new(u32::MAX),
    });
    let smap = SourceMap::new(Path::new("esc.ml"), "x");
    let span = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    check(
        skolem_occurs_in(arena, sk_la_id, wrapped_list)?
            && skolem_occurs_in(arena, sk_ex_id, pv_ex)?
            && skolem_occurs_in(arena, sk_ex_id, obj_ex)?
            && !skolem_occurs_in(arena, sk_ex_id, wrapped_list)?,
        "skolem_occurs_in across all Ty arms",
    )?;
    let esc_st = arena.fresh_stamp();
    let esc_candidates = [
        ty_ex,
        pv_ex,
        obj_ex,
        arena.alloc(Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain: ty_ex,
            codomain: t_int,
        }),
        arena.alloc(Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain: t_int,
            codomain: ty_ex,
        }),
        arena.alloc(Ty::ModArrow {
            param_name: None,
            param_stamp: esc_st,
            sig_id: empty_sig,
            codomain: ty_ex,
        }),
        arena.alloc(Ty::Poly(TypeScheme::mono(ty_ex))),
        arena.alloc(Ty::Tuple(vec![(None, t_int), (None, ty_ex)])),
        arena.alloc(Ty::Constr {
            stamp: builtin_stamps::LIST,
            display_name: String::from("list"),
            args: vec![ty_ex],
        }),
        arena.alloc(Ty::Package {
            sig_name: String::from("S"),
            sig_id: empty_sig,
            constraints: vec![(String::from("t"), ty_ex)],
        }),
    ];
    for escaping in esc_candidates {
        check(
            check_no_scope_escape(arena, escaping, 3, &smap, span).is_err(),
            "existential escape rejected",
        )?;
        check(
            check_no_scope_escape(arena, escaping, 5, &smap, span).is_ok(),
            "outer existential allowed at deeper scope",
        )?;
    }

    check_unify_structural_and_empty_types(arena, site, empty_sig, t_int, t_bool)
}

/// Covers remaining `unify_structural`, `occurs_and_adjust_levels`, and `is_type_provably_empty` branches.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `site` - [`UnifySite`].
/// * `empty_sig` - Empty [`SigId`].
/// * `t_int` - `int` [`TypeId`].
/// * `t_bool` - `bool` [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_unify_structural_and_empty_types(
    arena: &mut TypeArena,
    site: &UnifySite,
    empty_sig: SigId,
    t_int: TypeId,
    t_bool: TypeId,
) -> OlangResult<()> {
    // Prim <-> Constr(builtin_stamp) in both directions + ModArrow + Package + PolyScheme!
    let c_int = arena.alloc(Ty::Constr {
        stamp: PrimTy::Int.builtin_stamp(),
        display_name: String::from("int"),
        args: Vec::new(),
    });
    unify(arena, c_int, t_int, UnifyMode::Standard, site)?;
    unify(arena, t_int, c_int, UnifyMode::Standard, site)?;

    let ma1 = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(1),
        sig_id: empty_sig,
        codomain: t_int,
    });
    let ma2 = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(2),
        sig_id: empty_sig,
        codomain: t_int,
    });
    unify(arena, ma1, ma2, UnifyMode::Standard, site)?;

    let (va, tva) = arena.fresh_var(TypeLevel::ROOT);
    let ps1 = arena.alloc(Ty::Poly(TypeScheme {
        vars: vec![va],
        body: tva,
    }));
    let ps2 = arena.alloc(Ty::Poly(TypeScheme {
        vars: Vec::new(),
        body: t_int,
    }));
    check(
        unify(arena, ps1, ps2, UnifyMode::Standard, site).is_err(),
        "poly quantifier arity mismatch",
    )?;
    let (vb, tvb) = arena.fresh_var(TypeLevel::ROOT);
    let ps3 = arena.alloc(Ty::Poly(TypeScheme {
        vars: vec![vb],
        body: tvb,
    }));
    unify(arena, ps1, ps3, UnifyMode::Standard, site)?;

    let pk1 = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: vec![(String::from("a"), t_int)],
    });
    let pk2 = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: vec![(String::from("b"), t_int)],
    });
    check(
        unify(arena, pk1, pk2, UnifyMode::Standard, site).is_err(),
        "package constraint name mismatch",
    )?;

    // Tuple arity & label mismatch + Arrow label mismatch
    let tup1 = arena.alloc(Ty::Tuple(vec![(None, t_int)]));
    let tup2 = arena.alloc(Ty::Tuple(vec![(None, t_int), (None, t_bool)]));
    let tup_lbl = arena.alloc(Ty::Tuple(vec![(Some(LabelIdent::new("k")?), t_int)]));
    check(
        unify(arena, tup1, tup2, UnifyMode::Standard, site).is_err()
            && unify(arena, tup1, tup_lbl, UnifyMode::Standard, site).is_err(),
        "tuple arity & label mismatch",
    )?;
    let arr_nolbl = arena.alloc(Ty::Arrow {
        label: ParamLabel::Nolabel,
        domain: t_int,
        codomain: t_int,
    });
    let arr_lbl = arena.alloc(Ty::Arrow {
        label: ParamLabel::Labeled(LabelIdent::new("k")?),
        domain: t_int,
        codomain: t_int,
    });
    check(
        unify(arena, arr_nolbl, arr_lbl, UnifyMode::Standard, site).is_err(),
        "arrow label mismatch",
    )?;

    check_weak_propagation_and_empty_depth(arena, site, empty_sig, t_int)
}

/// Exercises `WeakMonomorphic` level clamping and `is_type_provably_empty` depth bounds.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `site` - [`UnifySite`].
/// * `empty_sig` - Empty [`SigId`].
/// * `t_int` - `int` [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_weak_propagation_and_empty_depth(
    arena: &mut TypeArena,
    site: &UnifySite,
    empty_sig: SigId,
    t_int: TypeId,
) -> OlangResult<()> {
    let (vw, tvw) = arena.fresh_var(TypeLevel::ROOT);
    arena.set_var_state(
        vw,
        TypeVarState::Unbound {
            level: TypeLevel::ROOT,
            weak: WeakFlag::WeakMonomorphic,
        },
    )?;
    let (_, inner_v) = arena.fresh_var(TypeLevel::new(5));
    let inner_poly = arena.alloc(Ty::Poly(TypeScheme::mono(inner_v)));
    let inner_mod_arr = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: StampId::new(3),
        sig_id: empty_sig,
        codomain: inner_poly,
    });
    let nested_pkg = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: empty_sig,
        constraints: vec![(String::from("t"), inner_mod_arr)],
    });
    unify(arena, tvw, nested_pkg, UnifyMode::Standard, site)?;

    check(
        !is_type_provably_empty(arena, t_int, 0)? && !is_type_provably_empty(arena, t_int, 4)?,
        "is_type_provably_empty base and depth bound",
    )
}

/// Covers `resolve.rs` `Namespace::as_str`, `SymbolTable`, and all 8-namespace error paths!
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn resolver_namespaces_symbols_and_errors_covered() -> OlangResult<()> {
    for ns in [
        Namespace::Value,
        Namespace::Type,
        Namespace::Constructor,
        Namespace::Label,
        Namespace::Module,
        Namespace::ModuleType,
        Namespace::Class,
        Namespace::ClassType,
        Namespace::InstVar,
    ] {
        check(!ns.as_str().is_empty(), "Namespace::as_str")?;
    }

    let arena = TypeArena::new();
    let smap = SourceMap::new(Path::new("sym.ml"), "let x = 1");
    let loc = smap.resolve_offset(ByteOffset::new(0));
    let mut syms = SymbolTable::new();
    let builtin_sym = syms.record_def(Namespace::Value, "builtin", None, None);
    let user_ty_sym = syms.record_def(Namespace::Type, "my_t", Some(loc.clone()), None);
    syms.update_scheme(SymbolId::new(999), TypeScheme::mono(TypeId::new(0)));
    syms.record_ref(loc.clone(), SymbolId::new(999));
    syms.record_ref(loc.clone(), builtin_sym);
    syms.record_ref(loc, user_ty_sym);
    let dump = syms.format_dump(&arena);
    check(
        dump.contains("DEF 1:1 my_t : type") && dump.contains("REF 1:1 -> 1:1 (type my_t)"),
        "SymbolTable dump without scheme + REF",
    )?;

    let env = LexicalEnv::new();
    check(
        env.lookup_module_by_stamp(StampId::new(404)).is_none(),
        "lookup_module_by_stamp miss",
    )?;
    check_resolver_error_matrix()
}

/// Exercises every 8-namespace qualified and unqualified resolution error path in `resolve.rs`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_resolver_error_matrix() -> OlangResult<()> {
    for (src, expected_err) in [
        ("module Bad = UnknownMod", "unbound module"),
        (
            "module F (X : sig end) = struct end\nmodule Bad = F.Sub",
            "cannot project submodule out of functor",
        ),
        (
            "module M = struct end\nmodule Bad = M.MissingSub",
            "unbound submodule",
        ),
        (
            "module M = struct end\nlet f (v : M(M).t) = v",
            "not an applicative functor",
        ),
        (
            "module Gen () = struct type t = int end\nmodule M = struct end\nlet f (v : Gen(M).t) = v",
            "generative functor cannot appear in type path",
        ),
        (
            "module F (X : sig end) = struct end\nlet x = F.v",
            "expected structure",
        ),
        (
            "module M = struct end\nlet x = M.missing_v",
            "unbound module value",
        ),
        (
            "module F (X : sig end) = struct end\ntype t = F.t",
            "expected structure",
        ),
        (
            "module M = struct end\ntype t = M.missing_t",
            "unbound module type",
        ),
        (
            "module F (X : sig end) = struct end\nlet x = F.C",
            "expected structure",
        ),
        (
            "module M = struct end\nlet x = M.MissingC",
            "unbound constructor",
        ),
        (
            "module F (X : sig end) = struct end\nlet f r = r.F.fld",
            "expected structure",
        ),
        (
            "module M = struct end\nlet f r = r.M.missing_fld",
            "unbound record field",
        ),
        (
            "module F (X : sig end) = struct end\nmodule M : F.S = struct end",
            "expected structure",
        ),
        (
            "module M = struct end\nmodule N : M.MissingS = struct end",
            "unbound module type",
        ),
        ("module M : UnknownMT = struct end", "unbound module type"),
        (
            "module F (X : sig end) = struct end\nlet x = new F.cls",
            "expected structure",
        ),
        (
            "module M = struct end\nlet x = new M.missing_cls",
            "unbound class",
        ),
        ("let x = new unknown_cls", "unbound class"),
    ] {
        err_ml(src, expected_err)?;
    }
    Ok(())
}

/// Covers GADT `(type a)` equations, existential `(type e)` binders, multi-column GADT Maranget
/// specialization, OCaml 5.5 higher-rank `(type a b)` arguments, and local item error rollbacks!
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn gadts_patterns_and_ocaml55_deep_branches_covered() -> OlangResult<()> {
    ok_ml(
        r"
        type _ term =
          | LitInt : int -> int term
          | LitBool : bool -> bool term
          | Pair : 'a term * 'b term -> ('a * 'b) term

        let rec eval : type a. a term -> a = function
          | LitInt n -> n + 1
          | LitBool b -> not b
          | Pair (x, y) -> (eval x, eval y)

        type dyn = Pack : 'e * ('e -> string) -> dyn

        let show_dyn1 = function
          | Pack (v, f) -> f v

        let show_dyn2 = function
          | Pack (type e) (v, f) -> (f : e -> string) v

        type _ only_int = OnlyInt : int only_int
        let absurd_empty (x : bool only_int) : int =
          match x with
          | exception Not_found -> 0

        type _ shape =
          | STup : (int * int) shape
          | SList : int list shape
          | SArr : int array shape
          | SPv : [ `Tag of int ] shape
          | SOpt : int option shape

        let multi_col_gadt (type a) (s : a shape) (v : a) =
          match s, v with
          | STup, (1, 2) -> 1
          | SList, 1 :: _ -> 2
          | SArr, [| 1 |] -> 3
          | SPv, `Tag 1 -> 4
          | SOpt, Some 1 -> 5
          | _, _ -> 0
        ",
    )?;

    ok_ml(
        r"
        type 'a ia_alias = 'a iarray
        let aliased_ia : int ia_alias = [| 10; 20 |]
        let match_ia (xs : int ia_alias) =
          match xs with
          | [| a; b |] -> a + b
          | _ -> 0

        type ocaml_atom_rec = {
          mutable f1 : int [@ocaml.atomic];
        }
        let use_atom (r : ocaml_atom_rec) = [%atomic.loc r.f1]

        let apply_poly (f : 'a. 'a -> 'a) = (f 1, f true)
        let relay_poly (g : 'a. 'a -> 'a) = apply_poly g
        let explicit_nt () =
          let a = apply_poly (fun (type a) (x : a) -> x) in
          let b = apply_poly (fun (type a b) (x : a) : a -> x) in
          (a, b)

        module IdFunc (X : sig end) = struct end
        let local_abs_and_func_open () =
          let module type AbsLocalMT in
          let open IdFunc in
          42
        ",
    )?;
    check_maranget_and_gadt_diagnostics()
}

/// Exercises Maranget multi-column specialization, inline-record/open patterns, and GADT errors.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_maranget_and_gadt_diagnostics() -> OlangResult<()> {
    ok_ml(
        r"
        type inline_v = Inline of { k : int } | Plain
        let match_inline = function
          | Inline ({ k } as r) -> k + r.k
          | Plain -> 0

        type open_v = ..
        type open_v += OTag of int
        let match_open = function
          | OTag n -> n
          | _ -> 0

        type _ Effect.t += ETag : int -> int Effect.t
        let match_eff_val (e : int Effect.t) =
          match e with
          | ETag n -> n
          | _ -> 0

        let match_open_tup (t : x:int * y:int * z:int) =
          match t with
          | (~x:1, ..) -> 1
          | _ -> 0

        let complete_2col (a : bool) (b : bool) =
          match a, b with
          | (true | false), true -> 1
          | true, false -> 2
          | false, false -> 3

        let char_range = function
          | 'a' .. 'z' -> 1
          | _ -> 0
        ",
    )?;

    for (src, w) in [
        (
            "type rgb = Rgb of int * int * int | Black\nlet f = function Black -> 0",
            "Rgb _",
        ),
        ("let f (p : int * int) = match p with (1, 2) -> 1", "(_, _)"),
        (
            "let f (a : bool) (b : bool) = match a, b with true, true -> 1 | false, true -> 2 | true, false -> 3 | false, false -> 4 | _, _ -> 5",
            "unused",
        ),
        (
            "let f = function 1 -> 'a' | (1 | 2) -> 'b' | _ -> 'c'",
            "this sub-pattern is unused",
        ),
    ] {
        warn_ml(src, w)?;
    }

    for (src, expected_err) in [
        (
            "let apply_poly (f : 'a. 'a -> 'a) = f 1\nlet bad = apply_poly (fun (type a) (x : a) -> x + 1)",
            "not compatible",
        ),
        (
            "let apply_poly (f : 'a. 'a -> 'a) = f 1\nlet bad = apply_poly 42",
            "not compatible",
        ),
        ("let bad = let type t = missing_type in 1", "unbound type"),
        (
            "type bad_gadt = Bad : int -> option",
            "must apply the declared type",
        ),
        (
            "let bad (xs : int list) = match xs with _ -> .",
            "refutation clause",
        ),
        (
            "type r = { a : int }\nlet bad (x : r) = match x with _ -> .",
            "refutation clause",
        ),
        (
            "type t = A\nlet bad (p : t * int) = match p with _ -> .",
            "refutation clause",
        ),
    ] {
        err_ml(src, expected_err)?;
    }
    Ok(())
}

/// Covers remaining `modules.rs`, `classes.rs`, and `checker.rs` branches!
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn modules_classes_and_checker_remaining_branches_covered() -> OlangResult<()> {
    let diag_err = SemaDiagnostic {
        file: PathBuf::from("x.ml"),
        line: 2,
        column: 3,
        kind: DiagnosticKind::Error,
        message: String::from("boom"),
    };
    check(
        diag_err.format_line().contains("error: boom"),
        "SemaDiagnostic error format",
    )?;

    // Rich `.mli` items (`external`, `type +=`, `open`, `include`, `module type s`, `[%%ext]`)
    let _ = ok_mli(
        r#"
        external ext_fn : int -> int = "c_ext"
        type open_s = ..
        type open_s += TagS of int
        module Base : sig type u = int val k : u end
        open Base
        module type s_low = sig val z : u end
        include s_low
        module _ : sig end
        "#,
    )?;
    check(ok_mli("[%%custom.sig_ext]").is_err(), "sig_ext rejected")?;

    ok_ml(
        r"
        1 + 2;;
        module _ = struct let v = 1 end
        module type AbsMT
        module type low_mt = sig type t end

        module MOpen = struct
          type r1 = { shared_f : int }
          type r2 = { shared_f : string }
          type opt_alias = int option
        end

        let disambiguate_and_open_pat (a : MOpen.r1) (o : int option) =
          let v1 = a.shared_f in
          let v2 = match o with MOpen.(Some n) -> n | None -> 0 in
          v1 + v2

        module FParam = functor (X : sig type t end) -> struct
          type 'a wrap = (X.t * 'a) list
        end
        module FGenApplied = FParam (struct type t = int end)

        module type WithParameterized = sig
          type 'a box
          type 'a drop_t
        end
        with type 'a box = 'a list
        and type 'a drop_t := 'a option
        ",
    )?;

    // `with module M := Target` + Functor signature subsumption + `module rec` rich AST traversal!
    ok_ml(
        r"
        module TargetSub = struct type st = int end
        module type WithModSubst = sig
          module Sub : sig type st end
          val x : Sub.st
        end with module Sub := TargetSub

        module FImpl (X : sig val a : int val b : int end) : sig val r : int end = struct
          let r = X.a
        end
        module FAscribed : functor (X : sig val a : int val b : int end) -> sig val r : int end = FImpl

        module GImpl () = struct let r = 1 end
        module GAscribed : functor () -> sig val r : int end = GImpl

        module rec R1 : sig
          val f : int -> int
        end = (struct
          let () = ()
          module Inner (X : sig end) = struct let k = R2.g 0 end
          include struct let helper x = R2.g x end
          open struct let z = 1 end
          let f = function
            | 0 -> 0
            | n ->
              let step y = R2.g y in
              let (a, b) = (1, 2) in
              ignore (a + b);
              step (n - 1)
        end : sig val f : int -> int end)
        and R2 : sig
          val g : int -> int
        end = struct
          let g n = (lazy (R1.f n) |> fun _ -> R1.f n)
        end
        ",
    )?;

    check_oop_and_checker_branches()
}

/// Covers remaining OOP inheritance/subtyping and `checker.rs` expression/declaration branches.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_oop_and_checker_branches() -> OlangResult<()> {
    ok_ml(
        r#"
        class virtual ['a] rich_base = object (self : 's)
          val untyped_iv = 10
          val virtual virt_iv : int
          method private priv_m = untyped_iv
          method virtual virt_m : 'a
          method poly_m : 'x. 'x -> 'x = fun z -> z
        end

        class ['a] rich_child (init_a : 'a) = object
          inherit ['a] rich_base
          val virt_iv = 20
          method priv_m = 30
          method virt_m = init_a
        end

        class ['a] alias_child = ['a] rich_child
        class nt_fun_cls = fun (type a) -> fun (x : int) -> object method m = x end

        class type base_ct = object ('s)
          val virtual vx : int
          method private pm : int
          method virtual vm : int
          constraint int = int
        end
        class type derived_ct = object
          inherit base_ct
          val vx : int
          method vm : int
        end
        class type alias_ct = derived_ct

        type sub_obj = < a : int; b : int >
        type sup_obj = < a : int >
        type cyc_node = CNode of (int * cyc_node)
        type -'a contra_box = CBox of ('a -> unit)

        let subtyping_and_misc (bytes_v : bytes) (ba : (int, 'k, 'l) Bigarray.Array1.t) =
          let c = new alias_child "ok" in
          let _ = (c#poly_m 1, c#poly_m true, c#priv_m, c#virt_m) in
          let s_obj : sub_obj = object method a = 1 method b = 2 end in
          let _ : sup_obj = (s_obj : sub_obj :> sup_obj) in
          let _ : sup_obj list = ([s_obj] :> sup_obj list) in
          let _ : sub_obj contra_box = (CBox (fun (_ : sup_obj) -> ()) :> sub_obj contra_box) in
          let _ : sup_obj array = ([| (s_obj :> sup_obj) |] :> sup_obj array) in
          let _ : x:sup_obj * [> `Tag of sup_obj ] =
            ((~x:s_obj, `Tag s_obj) :> x:sup_obj * [> `Tag of sup_obj ])
          in
          let coerced_let :> sup_obj = s_obj in
          let _ = coerced_let in
          bytes_v.[0] <- 'x';
          let _ = ba.{0} in
          ba.{0} <- 99;
          let annotated_fn (x : _) : int = (x + 1) [@attr] in
          let nonrec_demo =
            let type t1 = int in
            annotated_fn 4
          in
          let rec tup_cycle = CNode (1, tup_cycle) in
          let _ = tup_cycle in
          nonrec_demo
        "#,
    )?;
    err_ml("[%%custom.struct_ext]", "custom.struct_ext")?;
    err_ml(
        "let standalone_clone () = {< ghost_iv = 1 >}",
        "inside a class or object body",
    )?;

    ok_ml(
        r"
        type nonrec nr_t = int
        type pv_bounds = [< `A | `B of int & string > `A ]
        module type ST = sig type t val x : t end
        let dep_arrow_ty : (module S : ST) -> S.t =
          fun (module S : ST) -> S.x
        let let_coerce : < a : int; b : int > :> < a : int > =
          object method a = 1 method b = 2 end
        let let_coerce_no_ground :> < a : int > =
          object method a = 1 method b = 2 end
        let let_locally_abs : type a. a -> a = fun x -> x
        let let_fn_annot (x : int) : int = x
        let bad_in_let_rec () =
          let rec r_node = { contents = 1 } in
          !r_node
        ",
    )?;
    check_negative_module_and_oop_errors()
}

/// Exercises remaining negative module, functor, coercion, `iarray`, and `let rec` diagnostics.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn check_negative_module_and_oop_errors() -> OlangResult<()> {
    for (src, expected_err) in [
        (
            "module F (X : sig end) = struct end\nmodule Bad = struct include F end",
            "cannot 'include' a functor",
        ),
        (
            "module type F = functor () -> sig end\nmodule type Bad = F with type t = int",
            "cannot apply 'with' constraints to a functor",
        ),
        (
            "module M : functor () -> sig end = functor (X : sig end) -> struct end",
            "generativity mismatch",
        ),
        (
            "module M : functor () -> sig end = struct end",
            "structure vs functor",
        ),
        (
            "module M : sig type 'a t end = struct type t = int end",
            "arity mismatch",
        ),
        (
            "module M : sig type t = string end = struct type t = int end",
            "manifest type equation mismatch",
        ),
        (
            "module M : sig module Sub : sig end end = struct end",
            "missing required submodule",
        ),
        (
            "let bad = ((~a:1, 2) :> (b:int * int))",
            "tuple label mismatch in coercion",
        ),
        (
            "let bad = ((object method a = 1 end) :> < a : int; b : int >)",
            "subtype object has no method b",
        ),
        (
            "let bad = ((`B : [ `A | `B ]) :> [ `A ])",
            "does not allow tag(s) `B",
        ),
        (
            "let bad (ia : int iarray) = ia.(0) <- 1",
            "cannot mutate immutable iarray",
        ),
        (
            "type inl = I of { a : int }\nlet bad = I { b = 1 }",
            "unknown inline record field",
        ),
        (
            "let f x = x + 1\nlet rec bad = f bad",
            "unguarded recursive value",
        ),
    ] {
        err_ml(src, expected_err)?;
    }
    Ok(())
}
