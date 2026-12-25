// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage integration tests for `resolve.rs` namespaces, alerts, shadowing, and ctor/field disambiguation.
//!
//! SPEC: specs/02-language-spec.md#module-system

use std::path::Path;

use olang_error::{OlangError, OlangResult, warnings::OcamlWarningNumber};
use olang_sema::{
    SemaConfig, check_implementation,
    resolve::{
        DisambiguationOutcome, HiddenLookupMode, LexicalEnv, Namespace, SymbolTable,
        bootstrap_prelude, value_name_key,
    },
    types::{
        AtomicFieldFlag, CtorInfo, CtorPayload, FieldInfo, GadtFlag, ModuleSigBody, PrimTy,
        SemFunctorParam, SemSig, SemTypeKind, Ty, TypeArena, TypeDeclInfo, TypeScheme, UnboxedFlag,
    },
};
use olang_syntax::{
    ast::{
        CustomIndexOp, IndexBracket, IndexOpAccess, IndexOpArity, ModPath, MutableFlag,
        OverrideFlag, PrivateFlag, QualIdent, ValueName,
    },
    source_map::SourceMap,
};
use olang_types::{
    compiler::{LowerIdent, StampId, UpperIdent},
    span::{ByteOffset, SourceSpan},
};

use super::sema_cov_classes_and_modules::{check_ml, mk_class_info};

/// Non-panicking assertion helper returning an [`OlangError`] when `cond` is `false`.
///
/// # Arguments
/// * `cond` - Expected boolean condition.
/// * `msg` - Diagnostic failure message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
pub(super) fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "sema_cov_modules_classes_resolve",
            message: msg.to_owned(),
        })
    }
}

/// Constructs a zero-length [`SourceSpan`] at byte offset `0`.
///
/// # Returns
/// Zero [`SourceSpan`].
pub(super) const fn zero_span() -> SourceSpan {
    SourceSpan::from_ordered(ByteOffset::new(0), 0)
}

/// Builds a [`UpperIdent`] without `unwrap`.
///
/// # Arguments
/// * `s` - Valid uppercase OCaml identifier text.
///
/// # Returns
/// Validated [`UpperIdent`].
///
/// # Errors
/// Returns [`OlangError`] if `s` is invalid.
pub(super) fn upper(s: &str) -> OlangResult<UpperIdent> {
    UpperIdent::new(s)
}

/// Builds a [`LowerIdent`] without `unwrap`.
///
/// # Arguments
/// * `s` - Valid lowercase OCaml identifier text.
///
/// # Returns
/// Validated [`LowerIdent`].
///
/// # Errors
/// Returns [`OlangError`] if `s` is invalid.
fn lower(s: &str) -> OlangResult<LowerIdent> {
    LowerIdent::new(s)
}

/// Builds a nullary [`CtorInfo`] for unit-level resolver and module tests.
///
/// # Arguments
/// * `name` - Constructor identifier.
/// * `owner_stamp` - Owning variant [`StampId`].
/// * `owner_name` - Display name of the owning type.
///
/// # Returns
/// Populated [`CtorInfo`].
pub(super) fn mk_ctor(name: &str, owner_stamp: StampId, owner_name: &str) -> CtorInfo {
    CtorInfo {
        name: name.to_owned(),
        owner_stamp,
        owner_name: owner_name.to_owned(),
        universal_vars: Vec::new(),
        existential_vars: Vec::new(),
        payload: CtorPayload::Nullary,
        ret_args: Vec::new(),
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 0,
    }
}

/// Builds an immutable monomorphic [`FieldInfo`] for unit-level resolver and module tests.
///
/// # Arguments
/// * `name` - Field label identifier.
/// * `owner_stamp` - Owning record [`StampId`].
/// * `owner_name` - Display name of the owning record.
/// * `field_ty` - Field [`olang_sema::types::TypeId`].
///
/// # Returns
/// Populated [`FieldInfo`].
pub(super) fn mk_field(
    name: &str,
    owner_stamp: StampId,
    owner_name: &str,
    field_ty: olang_sema::types::TypeId,
) -> FieldInfo {
    FieldInfo {
        name: name.to_owned(),
        owner_stamp,
        owner_name: owner_name.to_owned(),
        type_params: Vec::new(),
        owner_args: Vec::new(),
        field_ty,
        mutability: MutableFlag::Immutable,
        atomic: AtomicFieldFlag::Standard,
        slot_index: 0,
    }
}

/// Builds a simple zero-parameter [`TypeDeclInfo`] with `kind`.
///
/// # Arguments
/// * `stamp` - Nominal [`StampId`].
/// * `name` - Display name.
/// * `kind` - [`SemTypeKind`] body.
///
/// # Returns
/// Populated [`TypeDeclInfo`].
pub(super) fn mk_type_decl(stamp: StampId, name: &str, kind: SemTypeKind) -> TypeDeclInfo {
    TypeDeclInfo {
        stamp,
        display_name: name.to_owned(),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    }
}

/// Exercises `Namespace` tags, `SymbolTable::refs`, `lookup_item_alerts`, and `-H` hidden lookup.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn resolve_namespaces_symbols_alerts_and_hidden_lookup_covered() -> OlangResult<()> {
    let all_ns = [
        Namespace::Type,
        Namespace::Value,
        Namespace::Constructor,
        Namespace::Module,
        Namespace::ModuleType,
        Namespace::Class,
        Namespace::ClassType,
        Namespace::Label,
        Namespace::InstVar,
    ];
    for ns in all_ns {
        ensure(
            Namespace::from_tag_u8(ns.tag_u8()) == Some(ns),
            "namespace tag roundtrip",
        )?;
    }
    ensure(
        Namespace::from_tag_u8(0).is_none() && Namespace::from_tag_u8(99).is_none(),
        "out-of-range namespace tags return None",
    )?;

    let idx_op = ValueName::IndexOperator(CustomIndexOp {
        op: None,
        arity: IndexOpArity::Single,
        bracket: IndexBracket::Paren,
        access: IndexOpAccess::Get,
    });
    ensure(value_name_key(&idx_op) == ".()", "index op canonical key")?;

    let typed = check_ml("let seed = 10\nlet doubled = seed + seed\n")?;
    ensure(
        !typed.symbols.refs().is_empty(),
        "SymbolTable::refs non-empty",
    )?;
    let seed_sym = typed
        .symbols
        .defs()
        .iter()
        .find(|d| d.name == "seed")
        .map(|d| d.id);
    ensure(
        seed_sym.is_some_and(|id| typed.symbols.ref_count_for(id) == 2),
        "seed referenced twice",
    )?;

    check_alert_and_hidden_env_paths(&all_ns)
}

/// Exercises `LexicalEnv` qualified/unqualified alerts across all 9 [`Namespace`]s and `-H` hidden lookup.
///
/// # Arguments
/// * `all_ns` - Slice containing all 9 [`Namespace`] variants.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_alert_and_hidden_env_paths(all_ns: &[Namespace]) -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let mut symbols = SymbolTable::new();
    let sm = SourceMap::new(Path::new("alerts.ml"), "x");
    let sp = zero_span();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));

    env.insert_alerts(Namespace::Value, "noop", Vec::new());
    for &ns in all_ns {
        env.insert_alerts(
            ns,
            "item",
            vec![(String::from("deprecated"), String::from("old"))],
        );
        ensure(
            env.lookup_item_alerts(&mut arena, (ns, None, "item"), &sm, sp, &mut symbols)
                .len()
                == 1,
            "unqualified alert found",
        )?;
    }

    env.push_scope();
    let st = arena.fresh_stamp();
    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    env.insert_value("item", TypeScheme::mono(int_ty), None);
    env.insert_type("item", st, None);
    env.insert_ctor(mk_ctor("item", st, "t"), None);
    env.insert_field(mk_field("item", st, "r", int_ty));
    env.insert_module("item", st, empty_sig, None);
    env.insert_mod_type("item", empty_sig, None);
    env.insert_class(mk_class_info("item", st, int_ty), None);
    env.insert_class_type(mk_class_info("item", st, int_ty), None);
    env.insert_inst_var("item", int_ty, MutableFlag::Immutable, None);
    for &ns in all_ns {
        ensure(
            env.lookup_item_alerts(&mut arena, (ns, None, "item"), &sm, sp, &mut symbols)
                .is_empty(),
            "shadowed alert suppressed",
        )?;
        ensure(
            env.lookup_item_alerts(&mut arena, (ns, None, "other"), &sm, sp, &mut symbols)
                .is_empty(),
            "unshadowed missing alert returns empty",
        )?;
    }
    env.pop_scope();

    check_qualified_alerts_and_hidden_modules(&mut arena, &mut env, &sm, sp, &mut symbols)
}

/// Exercises qualified `lookup_item_alerts` (unbound, functor, structure hit/miss) and hidden `-H` modules.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `sm` - [`SourceMap`].
/// * `sp` - [`SourceSpan`].
/// * `symbols` - Mutable [`SymbolTable`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_qualified_alerts_and_hidden_modules(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    sm: &SourceMap,
    sp: SourceSpan,
    symbols: &mut SymbolTable,
) -> OlangResult<()> {
    let mut alert_body = ModuleSigBody::default();
    alert_body.item_alerts.insert(
        (Namespace::Value.tag_u8(), String::from("dep_v")),
        vec![(String::from("deprecated"), String::from("bye"))],
    );
    alert_body.item_alerts.insert(
        (0, String::from("invalid_tag")),
        vec![(String::from("a"), String::new())],
    );
    env.open_sig_body(&alert_body);

    let alert_sig = arena.alloc_sig(SemSig::Structure(Box::new(alert_body)));
    let alert_st = arena.fresh_stamp();
    env.insert_module("AlertMod", alert_st, alert_sig, None);

    let func_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: alert_sig,
    });
    let func_st = arena.fresh_stamp();
    env.insert_module("FuncMod", func_st, func_sig, None);

    let mp_unbound = ModPath::Ident(upper("MissingMod")?);
    let mp_func = ModPath::Ident(upper("FuncMod")?);
    let mp_alert = ModPath::Ident(upper("AlertMod")?);
    ensure(
        env.lookup_item_alerts(
            arena,
            (Namespace::Value, Some(&mp_unbound), "x"),
            sm,
            sp,
            symbols,
        )
        .is_empty()
            && env
                .lookup_item_alerts(
                    arena,
                    (Namespace::Value, Some(&mp_func), "x"),
                    sm,
                    sp,
                    symbols,
                )
                .is_empty()
            && env
                .lookup_item_alerts(
                    arena,
                    (Namespace::Value, Some(&mp_alert), "dep_v"),
                    sm,
                    sp,
                    symbols,
                )
                .len()
                == 1
            && env
                .lookup_item_alerts(
                    arena,
                    (Namespace::Value, Some(&mp_alert), "clean_v"),
                    sm,
                    sp,
                    symbols,
                )
                .is_empty(),
        "qualified lookup_item_alerts branches",
    )?;

    let hid_st = arena.fresh_stamp();
    env.insert_hidden_module("HiddenUnit", hid_st, alert_sig);
    check_hidden_module_lookup(arena, env, sm, sp, symbols)
}

/// Verifies `-H` hidden module lookup under `HiddenLookupMode::Enabled` and `Disabled`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `sm` - [`SourceMap`].
/// * `sp` - [`SourceSpan`].
/// * `symbols` - Mutable [`SymbolTable`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_hidden_module_lookup(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    sm: &SourceMap,
    sp: SourceSpan,
    symbols: &mut SymbolTable,
) -> OlangResult<()> {
    let mp_hid = ModPath::Ident(upper("HiddenUnit")?);
    let mp_unbound = ModPath::Ident(upper("MissingMod")?);
    env.set_hidden_lookup_mode(HiddenLookupMode::Enabled);
    ensure(
        env.lookup_item_alerts(
            arena,
            (Namespace::Value, Some(&mp_hid), "dep_v"),
            sm,
            sp,
            symbols,
        )
        .len()
            == 1,
        "hidden module resolved when enabled",
    )?;
    ensure(
        env.lookup_item_alerts(
            arena,
            (Namespace::Value, Some(&mp_unbound), "dep_v"),
            sm,
            sp,
            symbols,
        )
        .is_empty(),
        "missing hidden module still fails cleanly when enabled",
    )?;
    env.set_hidden_lookup_mode(HiddenLookupMode::Disabled);
    Ok(())
}

/// Exercises `open` / `open!` tracking (`W33`, `W66`, `W44`, `W45`) across all 8 namespaces and
/// `open_sig_ctors_and_fields` candidate/top/ext combinations.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn resolve_open_shadowing_and_sig_opening_edge_cases_covered() -> OlangResult<()> {
    let mut cfg = SemaConfig::default();
    cfg.warning_filters.apply_warning_spec("+33+44+45+66")?;

    let src = r"
        module type RichSig = sig
          val v : int
          type ty = Ctor
          type rec_t = { lbl : int }
          type ext_t = ..
          type ext_t += ExtC
          module Sub : sig end
          module type MT = sig val k : int end
          class cls : object method m : int end
          class type clst = object method m : int end
        end

        module Rich1 : RichSig = struct
          let v = 1
          type ty = Ctor
          type rec_t = { lbl : int }
          type ext_t = ..
          type ext_t += ExtC
          module Sub = struct end
          module type MT = sig val k : int end
          class cls = object method m = 1 end
          class type clst = object method m : int end
        end

        open Rich1
        open Rich1
        open! Effect.Shallow

        module UserShadowRoot = struct
          let v = 2
          type ty = Ctor
          type rec_t = { lbl : int }
          module Sub = struct end
          module type MT = sig val k : int end
          class cls = object method m = 2 end
          class type clst = object method m : int end
          open Rich1
          module UseMT : MT = struct let k = v end
          let _ = (Ctor, { lbl = 1 }, ExtC)
        end

        module CleanNested = struct
          let unrelated = 0
          open Rich1
        end
    ";
    let typed = check_implementation(Path::new("opens.ml"), src, &cfg, None)?;
    for expected_code in [
        OcamlWarningNumber::UNUSED_OPEN,
        OcamlWarningNumber::UNUSED_OPEN_BANG,
        OcamlWarningNumber::OPEN_SHADOW_IDENTIFIER,
        OcamlWarningNumber::OPEN_SHADOW_LABEL_CONSTRUCTOR,
    ] {
        ensure(
            typed
                .warnings
                .iter()
                .any(|w| w.warning_number() == Some(expected_code)),
            &format!("expected warning {expected_code:?}"),
        )?;
    }

    check_asymmetric_open_sig_ctors_and_fields()
}

/// Exercises `open_sig_ctors_and_fields` when `ModuleSigBody` holds asymmetric candidate/top maps.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_asymmetric_open_sig_ctors_and_fields() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let st1 = arena.fresh_stamp();
    let st2 = arena.fresh_stamp();
    let mut custom = ModuleSigBody::default();
    custom.ctor_candidates.insert(
        String::from("CandOnlyC"),
        vec![mk_ctor("CandOnlyC", st1, "t1")],
    );
    custom
        .ctors
        .insert(String::from("TopOnlyC"), mk_ctor("TopOnlyC", st2, "t2"));
    custom.field_candidates.insert(
        String::from("cand_only_f"),
        vec![mk_field("cand_only_f", st1, "r1", int_ty)],
    );
    custom.fields.insert(
        String::from("top_only_f"),
        mk_field("top_only_f", st2, "r2", int_ty),
    );
    env.open_sig_body(&custom);
    ensure(
        env.top_mut().ctors.contains_key("CandOnlyC")
            && env.top_mut().ctors.contains_key("TopOnlyC")
            && env.top_mut().fields.contains_key("cand_only_f")
            && env.top_mut().fields.contains_key("top_only_f"),
        "open_sig_ctors_and_fields handles asymmetric candidate/top maps",
    )
}

/// Exercises qualified and unqualified `resolve_ctor_with_expected_and_diag` across `Direct`,
/// `Disambiguated`, `Ambiguous`, `OutOfScope`, and `body.types` declaration fallback paths.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn resolve_qualified_and_unqualified_ctor_disambiguation_covered() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let mut symbols = SymbolTable::new();
    let sm = SourceMap::new(Path::new("ctor_disamb.ml"), "C");
    let sp = zero_span();

    let st_a = arena.fresh_stamp();
    let st_b = arena.fresh_stamp();
    let st_nod = arena.fresh_stamp();
    let st_abs = arena.fresh_stamp();
    let st_other_v = arena.fresh_stamp();
    let st_hidden_v = arena.fresh_stamp();

    let c_a = mk_ctor("C", st_a, "ta");
    let c_b = mk_ctor("C", st_b, "tb");
    let c_other = mk_ctor("Other", st_other_v, "to");
    let c_hid = mk_ctor("C", st_hidden_v, "th");

    arena.register_type_decl(mk_type_decl(
        st_a,
        "ta",
        SemTypeKind::Variant(vec![c_a.clone()]),
    ));
    arena.register_type_decl(mk_type_decl(
        st_b,
        "tb",
        SemTypeKind::Variant(vec![c_b.clone()]),
    ));
    arena.register_type_decl(mk_type_decl(st_abs, "tabs", SemTypeKind::Abstract));
    arena.register_type_decl(mk_type_decl(
        st_other_v,
        "to",
        SemTypeKind::Variant(vec![c_other]),
    ));
    arena.register_type_decl(mk_type_decl(
        st_hidden_v,
        "th",
        SemTypeKind::Variant(vec![c_hid]),
    ));

    let mut m_body = ModuleSigBody::default();
    m_body.record_ctor(c_a);
    m_body.record_ctor(c_b);
    m_body.types.insert(String::from("tnod"), st_nod);
    m_body.types.insert(String::from("tabs"), st_abs);
    m_body.types.insert(String::from("to"), st_other_v);
    m_body.types.insert(String::from("th"), st_hidden_v);
    let m_sig = arena.alloc_sig(SemSig::Structure(Box::new(m_body)));
    let m_st = arena.fresh_stamp();
    env.insert_module("M", m_st, m_sig, None);

    let q_mc = QualIdent {
        module_path: Some(ModPath::Ident(upper("M")?)),
        name: upper("C")?,
    };
    let unrelated_st = arena.fresh_stamp();
    for (expected, want) in [
        (Some(st_b), DisambiguationOutcome::Direct),
        (Some(st_a), DisambiguationOutcome::Disambiguated),
        (Some(st_hidden_v), DisambiguationOutcome::Disambiguated),
        (Some(st_nod), DisambiguationOutcome::Direct),
        (Some(st_abs), DisambiguationOutcome::Direct),
        (Some(st_other_v), DisambiguationOutcome::Direct),
        (Some(unrelated_st), DisambiguationOutcome::Direct),
        (None, DisambiguationOutcome::Ambiguous),
    ] {
        let (_, got) = env.resolve_ctor_with_expected_and_diag(
            &mut arena,
            &q_mc,
            expected,
            &sm,
            sp,
            &mut symbols,
        )?;
        ensure(got == want, "qualified ctor disambiguation outcome")?;
    }

    check_unqualified_ctor_disambiguation(
        &mut arena,
        &mut env,
        &sm,
        sp,
        &mut symbols,
        (st_a, st_b, st_hidden_v),
    )
}

/// Exercises unqualified `resolve_ctor_with_expected_and_diag` candidate stacks, `ctors`-only fallback, and `Ambiguous`/`OutOfScope`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `sm` - [`SourceMap`].
/// * `sp` - [`SourceSpan`].
/// * `symbols` - Mutable [`SymbolTable`].
/// * `stamps` - Triple `(st_a, st_b, st_hidden_v)` of variant stamps.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_unqualified_ctor_disambiguation(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    sm: &SourceMap,
    sp: SourceSpan,
    symbols: &mut SymbolTable,
    stamps: (StampId, StampId, StampId),
) -> OlangResult<()> {
    let (st_a, st_b, st_hidden_v) = stamps;
    let sym_a = symbols.record_def(Namespace::Constructor, "C", None, None);
    let sym_b = symbols.record_def(Namespace::Constructor, "C", None, None);
    env.push_scope();
    env.insert_ctor(mk_ctor("C", st_a, "ta"), Some(sym_a));
    env.push_scope();
    env.insert_ctor(mk_ctor("C", st_a, "ta"), Some(sym_a));
    env.insert_ctor(mk_ctor("C", st_b, "tb"), Some(sym_b));
    let st_top_only = arena.fresh_stamp();
    env.top_mut().ctors.insert(
        String::from("TopOnly"),
        (mk_ctor("TopOnly", st_top_only, "tt"), None),
    );

    let q_c = QualIdent {
        module_path: None,
        name: upper("C")?,
    };
    let q_top = QualIdent {
        module_path: None,
        name: upper("TopOnly")?,
    };
    let (_, u_amb) = env.resolve_ctor_with_expected_and_diag(arena, &q_c, None, sm, sp, symbols)?;
    let (_, u_oos) =
        env.resolve_ctor_with_expected_and_diag(arena, &q_c, Some(st_hidden_v), sm, sp, symbols)?;
    let (_, u_top) =
        env.resolve_ctor_with_expected_and_diag(arena, &q_top, None, sm, sp, symbols)?;
    env.pop_scope();
    env.pop_scope();
    ensure(
        u_amb == DisambiguationOutcome::Ambiguous
            && u_oos == DisambiguationOutcome::OutOfScope
            && u_top == DisambiguationOutcome::Direct,
        "unqualified ctor disambiguation outcomes",
    )
}

/// Exercises `resolve_field`, `resolve_field_with_diag` (qualified & unqualified), and `disambiguate_record_fields`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn resolve_field_and_multi_field_record_disambiguation_covered() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let mut symbols = SymbolTable::new();
    let sm = SourceMap::new(Path::new("field_disamb.ml"), "f");
    let sp = zero_span();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));

    let st_r1 = arena.fresh_stamp();
    let st_r2 = arena.fresh_stamp();
    let st_nod = arena.fresh_stamp();
    let st_abs = arena.fresh_stamp();
    let st_rother = arena.fresh_stamp();
    let st_rhid = arena.fresh_stamp();

    let f_r1 = mk_field("f", st_r1, "r1", int_ty);
    let f_r2 = mk_field("f", st_r2, "r2", int_ty);
    let f_other = mk_field("other", st_rother, "ro", int_ty);
    let f_hid = mk_field("f", st_rhid, "rh", int_ty);

    arena.register_type_decl(mk_type_decl(
        st_r1,
        "r1",
        SemTypeKind::Record(vec![f_r1.clone()]),
    ));
    arena.register_type_decl(mk_type_decl(
        st_r2,
        "r2",
        SemTypeKind::Record(vec![f_r2.clone()]),
    ));
    arena.register_type_decl(mk_type_decl(st_abs, "rabs", SemTypeKind::Abstract));
    arena.register_type_decl(mk_type_decl(
        st_rother,
        "ro",
        SemTypeKind::Record(vec![f_other]),
    ));
    arena.register_type_decl(mk_type_decl(
        st_rhid,
        "rh",
        SemTypeKind::Record(vec![f_hid]),
    ));

    let mut m_body = ModuleSigBody::default();
    m_body.record_field(f_r1.clone());
    m_body.record_field(f_r2);
    if let Some(stack) = m_body.field_candidates.get_mut("f") {
        stack.push(f_r1);
    }
    m_body.types.insert(String::from("rnod"), st_nod);
    m_body.types.insert(String::from("rabs"), st_abs);
    m_body.types.insert(String::from("ro"), st_rother);
    m_body.types.insert(String::from("rh"), st_rhid);
    let m_sig = arena.alloc_sig(SemSig::Structure(Box::new(m_body.clone())));
    env.insert_module("M", arena.fresh_stamp(), m_sig, None);
    let fn_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: m_sig,
    });
    env.insert_module("FnMod", arena.fresh_stamp(), fn_sig, None);

    check_qualified_field_outcomes(
        &mut arena,
        &mut env,
        &sm,
        sp,
        &mut symbols,
        (st_r1, st_r2, st_nod, st_abs, st_rother, st_rhid),
    )?;
    check_unqualified_and_multi_field_disambiguation(
        &mut arena,
        &mut env,
        &m_body,
        (&sm, sp),
        &mut symbols,
        (st_r1, st_r2, st_abs, st_rhid),
    )
}

/// Verifies `resolve_field` and qualified `resolve_field_with_diag` disambiguation outcomes.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `sm` - [`SourceMap`].
/// * `sp` - [`SourceSpan`].
/// * `symbols` - Mutable [`SymbolTable`].
/// * `stamps` - Six test stamps `(st_r1, st_r2, st_nod, st_abs, st_rother, st_rhid)`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_qualified_field_outcomes(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    sm: &SourceMap,
    sp: SourceSpan,
    symbols: &mut SymbolTable,
    stamps: (StampId, StampId, StampId, StampId, StampId, StampId),
) -> OlangResult<()> {
    let (st_r1, st_r2, st_nod, st_abs, st_rother, st_rhid) = stamps;
    let q_mf = QualIdent {
        module_path: Some(ModPath::Ident(upper("M")?)),
        name: lower("f")?,
    };
    let resolved_direct = env.resolve_field(arena, &q_mf, Some(st_r2), sm, sp, symbols)?;
    ensure(
        resolved_direct.owner_stamp == st_r2,
        "resolve_field wrapper",
    )?;
    let unrelated = arena.fresh_stamp();
    for (expected, want) in [
        (Some(st_r1), DisambiguationOutcome::Disambiguated),
        (Some(st_rhid), DisambiguationOutcome::Disambiguated),
        (Some(st_nod), DisambiguationOutcome::Direct),
        (Some(st_abs), DisambiguationOutcome::Direct),
        (Some(st_rother), DisambiguationOutcome::Direct),
        (Some(unrelated), DisambiguationOutcome::Direct),
        (None, DisambiguationOutcome::Ambiguous),
    ] {
        let (_, got) = env.resolve_field_with_diag(arena, &q_mf, expected, sm, sp, symbols)?;
        ensure(got == want, "qualified field disambiguation outcome")?;
    }
    Ok(())
}

/// Exercises unqualified `resolve_field_with_diag` and `disambiguate_record_fields` across 0, 1, and >1 candidates.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `m_body` - Opened [`ModuleSigBody`] providing tracked field candidates.
/// * `loc` - Pair `(source_map, span)` for diagnostics.
/// * `symbols` - Mutable [`SymbolTable`].
/// * `stamps` - Tuple `(st_r1, st_r2, st_abs, st_rhid)` of record/abstract stamps.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_unqualified_and_multi_field_disambiguation(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    m_body: &ModuleSigBody,
    loc: (&SourceMap, SourceSpan),
    symbols: &mut SymbolTable,
    stamps: (StampId, StampId, StampId, StampId),
) -> OlangResult<()> {
    let (sm, sp) = loc;
    let (st_r1, st_r2, st_abs, st_rhid) = stamps;
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let q_contents = QualIdent {
        module_path: None,
        name: lower("contents")?,
    };
    let (_, pre_out) = env.resolve_field_with_diag(arena, &q_contents, None, sm, sp, symbols)?;
    ensure(
        pre_out == DisambiguationOutcome::Direct,
        "prelude contents direct",
    )?;

    env.push_scope();
    let _ = env.open_sig_body_tracked(m_body, "M", OverrideFlag::Fresh, sp);
    let q_f = QualIdent {
        module_path: None,
        name: lower("f")?,
    };
    let (_, trk_exp) = env.resolve_field_with_diag(arena, &q_f, Some(st_r1), sm, sp, symbols)?;
    let (_, trk_amb) = env.resolve_field_with_diag(arena, &q_f, None, sm, sp, symbols)?;
    let (_, trk_oos) = env.resolve_field_with_diag(arena, &q_f, Some(st_rhid), sm, sp, symbols)?;
    ensure(
        trk_exp == DisambiguationOutcome::Disambiguated
            && trk_amb == DisambiguationOutcome::Ambiguous
            && trk_oos == DisambiguationOutcome::OutOfScope,
        "tracked open field disambiguation",
    )?;

    env.push_scope();
    let fsym = symbols.record_def(Namespace::Label, "f", None, None);
    env.insert_field_with_symbol(mk_field("f", st_r1, "r1", int_ty), Some(fsym));
    let st_topf = arena.fresh_stamp();
    arena.register_type_decl(mk_type_decl(
        st_topf,
        "rtop",
        SemTypeKind::Record(vec![mk_field("top_lbl", st_topf, "rtop", int_ty)]),
    ));
    env.top_mut().fields.insert(
        String::from("top_lbl"),
        mk_field("top_lbl", st_topf, "rtop", int_ty),
    );

    let q_top_lbl = QualIdent {
        module_path: None,
        name: lower("top_lbl")?,
    };
    let _ = env.resolve_field_with_diag(arena, &q_f, None, sm, sp, symbols)?;
    let _ = env.resolve_field_with_diag(arena, &q_top_lbl, None, sm, sp, symbols)?;
    let _ = env.disambiguate_record_fields(arena, &[&q_f], sm, sp, symbols)?;
    let _ = env.disambiguate_record_fields(arena, &[&q_top_lbl], sm, sp, symbols)?;
    env.pop_scope();
    env.pop_scope();

    check_multi_field_intersection_edges(arena, env, sm, sp, symbols, (st_r1, st_r2, st_abs))
}

/// Exercises `disambiguate_record_fields` empty, unbound, functor-qualified, and `REF`-shadowing branches.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `env` - Mutable [`LexicalEnv`].
/// * `sm` - [`SourceMap`].
/// * `sp` - [`SourceSpan`].
/// * `symbols` - Mutable [`SymbolTable`].
/// * `stamps` - Triple `(st_r1, st_r2, st_abs)` of test stamps.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_multi_field_intersection_edges(
    arena: &mut TypeArena,
    env: &mut LexicalEnv,
    sm: &SourceMap,
    sp: SourceSpan,
    symbols: &mut SymbolTable,
    stamps: (StampId, StampId, StampId),
) -> OlangResult<()> {
    let (st_r1, st_r2, st_abs) = stamps;
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let q_missing = QualIdent {
        module_path: None,
        name: lower("no_such_field")?,
    };
    let q_fn_field = QualIdent {
        module_path: Some(ModPath::Ident(upper("FnMod")?)),
        name: lower("f")?,
    };
    let q_mf = QualIdent {
        module_path: Some(ModPath::Ident(upper("M")?)),
        name: lower("f")?,
    };
    ensure(
        env.disambiguate_record_fields(arena, &[], sm, sp, symbols)?
            .is_none()
            && env
                .disambiguate_record_fields(arena, &[&q_missing], sm, sp, symbols)?
                .is_none()
            && env
                .disambiguate_record_fields(arena, &[&q_fn_field], sm, sp, symbols)?
                .is_none()
            && env.disambiguate_record_fields(arena, &[&q_mf], sm, sp, symbols)?
                == Some((st_r2, DisambiguationOutcome::Ambiguous)),
        "empty, missing, functor, and qualified ambiguous record disambiguation",
    )?;

    env.push_scope();
    let st_uref = arena.fresh_stamp();
    let uref_f = mk_field("contents", st_uref, "uref", int_ty);
    arena.register_type_decl(mk_type_decl(
        st_uref,
        "uref",
        SemTypeKind::Record(vec![uref_f.clone()]),
    ));
    env.insert_field(uref_f);
    let q_contents = QualIdent {
        module_path: None,
        name: lower("contents")?,
    };
    ensure(
        env.disambiguate_record_fields(arena, &[&q_contents], sm, sp, symbols)?
            == Some((st_uref, DisambiguationOutcome::Direct)),
        "user record shadowing prelude contents is Direct",
    )?;
    env.insert_field(mk_field("contents", st_abs, "rabs", int_ty));
    ensure(
        env.disambiguate_record_fields(arena, &[&q_contents], sm, sp, symbols)?
            == Some((st_uref, DisambiguationOutcome::Disambiguated)),
        "non-record top candidate skipped to user record with Disambiguated",
    )?;
    let _ = st_r1;
    env.pop_scope();
    Ok(())
}
