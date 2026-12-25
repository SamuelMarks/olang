// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deep branch coverage for `.ocmi` wire/formatting, polymorphic & object rows, and lexical resolution.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaConfig, check_implementation, check_interface,
    cmi::{
        CompiledInterface, OCMI_MAGIC, format_sig_body_canonical, load_include_ocmi_dirs,
        module_name_from_path,
    },
    resolve::{LexicalEnv, Namespace, SymbolTable, bootstrap_prelude},
    rows::PolyTagHashTable,
    types::{
        ModuleSigBody, ObjMethodEntry, ObjRowState, PolyRowState, PolyTagSpec, PrimTy, SemTypeKind,
        SigId, SigOrderedItem, Ty, TypeArena, TypeDeclInfo, TypeId, TypeScheme, UnboxedFlag,
    },
    unify::{UnifyMode, UnifySite, unify},
};
use olang_syntax::{
    ast::{ClosedFlag, PolyVariantKind, PresenceFlag, PrivateFlag},
    source_map::SourceMap,
};
use olang_types::{
    compiler::{StampId, SymbolId, TypeLevel},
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
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) fn ok_ml(src: &str) -> OlangResult<()> {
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
pub(super) fn ok_mli(src: &str) -> OlangResult<String> {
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
pub(super) fn warn_ml(src: &str, substr: &str) -> OlangResult<()> {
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
pub(super) fn err_ml(src: &str, substr: &str) -> OlangResult<()> {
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
