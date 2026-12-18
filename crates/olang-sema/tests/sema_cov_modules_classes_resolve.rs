// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comprehensive coverage integration tests for `modules.rs`, `classes.rs`, and `resolve.rs`.
//!
//! SPEC: specs/02-language-spec.md#module-system
//! SPEC: specs/02-language-spec.md#classes-and-objects

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult, warnings::OcamlWarningNumber};
use olang_syntax::{
    ast::{
        AstArena, ClosedFlag, ConstructorHead, CustomIndexOp, Expr, IndexBracket, IndexOpAccess,
        IndexOpArity, ModExpr, ModPath, ModType, MutableFlag, OverrideFlag, PolyVariantKind,
        PresenceFlag, PrivateFlag, QualIdent, RecModuleBinding, StructItem, ValueName, VirtualFlag,
    },
    parser::parse_interface_with_source_map,
    source_map::SourceMap,
};
use olang_types::{
    compiler::{LowerIdent, StampId, TypeLevel, UpperIdent},
    span::{ByteOffset, SourceSpan},
};

use olang_sema::{
    SemaConfig, TypedModule, check_implementation, check_interface,
    checker::TypeChecker,
    classes::check_subtype,
    modules::{
        check_mod_expr, check_rec_modules, check_sig_items, emit_unexported_struct_unused_warnings,
        substitute_mod_arrow_sig_in_ty, substitute_stamp_in_ty,
    },
    resolve::{
        DisambiguationOutcome, HiddenLookupMode, LexicalEnv, Namespace, SymbolTable,
        bootstrap_prelude, value_name_key,
    },
    types::{
        AtomicFieldFlag, ClassInfo, CtorInfo, CtorPayload, FieldInfo, GadtFlag, ModuleSigBody,
        ObjMethodEntry, ObjRowState, PolyRowState, PolyTagSpec, PrimTy, SemFunctorParam, SemSig,
        SemTypeKind, SigModuleEntry, SigOrderedItem, Ty, TypeArena, TypeDeclInfo, TypeScheme,
        UnboxedFlag,
    },
    unify::UnifySite,
};

/// Non-panicking assertion helper returning an [`OlangError`] when `cond` is `false`.
///
/// # Arguments
/// * `cond` - Expected boolean condition.
/// * `msg` - Diagnostic failure message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "sema_cov_modules_classes_resolve",
            message: msg.to_owned(),
        })
    }
}

/// Checks an OCaml `.ml` snippet with default settings and returns the [`TypedModule`].
///
/// # Arguments
/// * `src` - OCaml 5.5 implementation source text.
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`OlangError`] if semantic checking fails.
fn check_ml(src: &str) -> OlangResult<TypedModule> {
    check_implementation(Path::new("cov_test.ml"), src, &SemaConfig::default(), None)
}

/// Checks an OCaml `.mli` snippet with default settings and returns the [`TypedModule`].
///
/// # Arguments
/// * `src` - OCaml 5.5 interface source text.
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`OlangError`] if interface checking fails.
fn check_mli(src: &str) -> OlangResult<TypedModule> {
    check_interface(Path::new("cov_test.mli"), src, &SemaConfig::default(), None)
}

/// Asserts that checking `src` as `.ml` fails with an error containing `needle`.
///
/// # Arguments
/// * `src` - Ill-typed OCaml 5.5 implementation source.
/// * `needle` - Expected diagnostic substring.
///
/// # Errors
/// Returns [`OlangError`] if `src` succeeds or the rendered error omits `needle`.
fn expect_err_ml(src: &str, needle: &str) -> OlangResult<()> {
    let Err(err) = check_ml(src) else {
        return ensure(false, &format!("expected error '{needle}' for: {src}"));
    };
    let text = err
        .format_compiler_diagnostic()
        .unwrap_or_else(|| err.to_string());
    ensure(
        text.contains(needle),
        &format!("expected '{needle}', got '{text}'"),
    )
}

/// Constructs a zero-length [`SourceSpan`] at byte offset `0`.
///
/// # Returns
/// Zero [`SourceSpan`].
const fn zero_span() -> SourceSpan {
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
fn upper(s: &str) -> OlangResult<UpperIdent> {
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
fn mk_ctor(name: &str, owner_stamp: StampId, owner_name: &str) -> CtorInfo {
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
fn mk_field(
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

/// Builds a minimal [`ClassInfo`] for lexical environment and signature tests.
///
/// # Arguments
/// * `name` - Class or class-type identifier.
/// * `stamp` - Class [`StampId`].
/// * `ctor_ty` - Constructor/object [`olang_sema::types::TypeId`].
///
/// # Returns
/// Populated [`ClassInfo`].
fn mk_class_info(name: &str, stamp: StampId, ctor_ty: olang_sema::types::TypeId) -> ClassInfo {
    ClassInfo {
        stamp,
        name: name.to_owned(),
        type_params: Vec::new(),
        virtual_flag: VirtualFlag::Concrete,
        constructor_ty: ctor_ty,
        public_methods: BTreeMap::new(),
        private_methods: BTreeMap::new(),
        virtual_members: BTreeSet::new(),
        inst_vars: BTreeMap::new(),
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
fn mk_type_decl(stamp: StampId, name: &str, kind: SemTypeKind) -> TypeDeclInfo {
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

/// Exercises contravariant `[-'a]` and bivariant `[+-'a]` class variance checks, polarity walks,
/// `class type` / `class` attributed & floating fields, and extension error branches.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn classes_variance_polarities_and_extensions_covered() -> OlangResult<()> {
    let valid_src = r#"
        module type S = sig end
        module type BoxS = sig type t end
        type +-'a biv_phantom = int
        type -'a contra_sink = 'a -> unit

        class [-'a] valid_contra = object
          method consume (_ : 'a) = ()
          method via_contra : 'a contra_sink = fun _ -> ()
        end

        class [+-'a] valid_biv = object
          method ghost : 'a biv_phantom = 0
        end

        class ['a] constrained_param = object
          constraint 'a = int
          method m : 'a = 42 [@@inline]
        end

        class ['a] rich_polarities (x : 'a) = object
          method mod_fn (module M : S) : 'a = x
          method pvar : [< `Empty | `One of 'a | `Conj of 'a & int ] -> 'a = fun _ -> x
        end

        class ['a] pkg_polarities (p : (module BoxS with type t = 'a)) = object
          method pkg = p
        end

        class type ['a] mod_arrow_ct = object
          method mod_fn : (module M : S) -> 'a
        end

        class type fancy_ct = object
          [@@@ocaml.doc "floating in class sig"]
          method m : int [@@deprecated "attr on class sig field"]
        end
    "#;
    let _ = check_ml(valid_src)?;

    for (bad_src, expected) in [
        (
            "class [-'a] bad_contra (x : 'a) = object method get = x end",
            "contravariant '-' class parameter",
        ),
        (
            "class [+-'a] bad_biv_pos (x : 'a) = object method get = x end",
            "bivariant '+-' class parameter",
        ),
        (
            "class [+-'a] bad_biv_neg = object method put (_ : 'a) = () end",
            "bivariant '+-' class parameter",
        ),
        ("class bad_ce = [%unknown_ce]", "unknown_ce"),
        ("class type bad_ct = [%unknown_ct]", "unknown_ct"),
        (
            "class type bad_csf = object [%%unknown_csf] end",
            "unknown_csf",
        ),
        ("class bad_cf = object [%%unknown_cf] end", "unknown_cf"),
    ] {
        expect_err_ml(bad_src, expected)?;
    }
    Ok(())
}

/// Exercises `inherit` / `inherit!` (`W7`, `W13`), `subtype_mod_arrows`, and row/conjunctive subtyping.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn classes_inheritance_overrides_and_subtyping_covered() -> OlangResult<()> {
    let mut cfg = SemaConfig::default();
    cfg.warning_filters.apply_warning_spec("+7+13")?;
    let oop_src = r"
        class val_base = object val x = 1 end
        class meth_base = object method m = 1 end
        class virtual virt_base = object
          val virtual x : int
          method virtual m : int
        end

        class warn_overrides = object
          val x = 2
          method m = 2
          inherit val_base as _unused_anc
          inherit meth_base
        end

        class bang_val_only = object
          val x = 3
          inherit! val_base
        end

        class concrete_before_virt_parent = object
          val x = 4
          method m = 4
          inherit virt_base
        end

        class virtual virt_redecl = object
          val x = 5
          val virtual x : int
          method m = 5
          method virtual m : int
          inherit val_base
        end

        module type S1 = sig type t val a : int end
        module type S2 = sig type t val a : int val b : int end
        let f_sub : (module M : S1) -> < x : int; y : int > =
          fun (module M : S1) -> object method x = M.a method y = 0 end
        let f_sup : (module M : S2) -> < x : int > =
          (f_sub :> (module M : S2) -> < x : int >)
    ";
    let typed = check_implementation(Path::new("oop_overrides.ml"), oop_src, &cfg, None)?;
    ensure(
        typed
            .warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::METHOD_OVERRIDE))
            && typed.warnings.iter().any(|w| {
                w.warning_number() == Some(OcamlWarningNumber::INSTANCE_VARIABLE_OVERRIDE)
            }),
        "W7 and W13 emitted on unflagged inherit concrete overrides",
    )?;

    expect_err_ml(
        r"
        module type S1 = sig val a : int end
        module type S2 = sig val a : int val b : int end
        let f2 : (module M : S2) -> int = fun (module M : S2) -> M.b
        let bad = (f2 :> (module M : S1) -> int)
        ",
        "module-dependent parameter signature mismatch",
    )?;
    expect_err_ml(
        "let bad (x : [> `A ]) = (x :> [ `A ])",
        "cannot coerce an open",
    )?;

    check_direct_subtyping_rows_and_conjunctive_tags()
}

/// Exercises `check_subtype` on open-var-to-object with private methods excluded and conjunctive poly tags.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_direct_subtyping_rows_and_conjunctive_tags() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let site = UnifySite {
        file: PathBuf::from("sub.ml"),
        line: 1,
        column: 1,
    };
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let str_ty = arena.alloc(Ty::Prim(PrimTy::String));
    let (_, var_ty) = arena.fresh_var(TypeLevel::ROOT);

    let mut methods = BTreeMap::new();
    methods.insert(
        String::from("pub_m"),
        ObjMethodEntry {
            ty: int_ty,
            visibility: PrivateFlag::Public,
        },
    );
    methods.insert(
        String::from("priv_m"),
        ObjMethodEntry {
            ty: str_ty,
            visibility: PrivateFlag::Private,
        },
    );
    let (_, target_obj) = arena.alloc_obj_row(ObjRowState {
        methods,
        open_flag: ClosedFlag::Closed,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    check_subtype(&mut arena, var_ty, target_obj, &site)?;
    let var_root = arena.repr(var_ty)?;
    if let Ty::Object(oid) = *arena.get(var_root)? {
        let (_, row) = arena.repr_obj_row(oid)?;
        ensure(
            row.methods.contains_key("pub_m") && !row.methods.contains_key("priv_m"),
            "private methods excluded from coerced open object row",
        )?;
    } else {
        return ensure(false, "expected Ty::Object after var coercion");
    }

    check_conjunctive_poly_tag_subtyping(&mut arena, int_ty, &site)
}

/// Exercises `subtype_poly_tag_specs` across single and conjunctive polymorphic variant tag specs.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - Primitive `int` [`olang_sema::types::TypeId`].
/// * `site` - Diagnostic [`UnifySite`].
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_conjunctive_poly_tag_subtyping(
    arena: &mut TypeArena,
    int_ty: olang_sema::types::TypeId,
    site: &UnifySite,
) -> OlangResult<()> {
    let mk_closed_poly = |arena: &mut TypeArena, spec: PolyTagSpec| -> olang_sema::types::TypeId {
        let mut tags = BTreeMap::new();
        tags.insert(String::from("T"), spec);
        arena
            .alloc_poly_row(PolyRowState {
                kind: PolyVariantKind::Closed,
                tags,
                gt_tags: BTreeSet::new(),
                row_tail: None,
                link: None,
                level: TypeLevel::ROOT,
            })
            .1
    };

    let s_int = mk_closed_poly(arena, PolyTagSpec::Single(int_ty));
    let c1_abs = mk_closed_poly(
        arena,
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![int_ty],
        },
    );
    let c1_abs_dup = mk_closed_poly(
        arena,
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![int_ty],
        },
    );
    let c2_abs = mk_closed_poly(
        arena,
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![int_ty, int_ty],
        },
    );
    let c1_pres = mk_closed_poly(
        arena,
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Present,
            payloads: vec![int_ty],
        },
    );
    let c1_pres_dup = mk_closed_poly(
        arena,
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Present,
            payloads: vec![int_ty],
        },
    );

    check_subtype(arena, s_int, c2_abs, site)?;
    check_subtype(arena, c1_abs, s_int, site)?;
    check_subtype(arena, c1_abs, c1_abs_dup, site)?;
    check_subtype(arena, c1_pres, c1_pres_dup, site)?;
    ensure(
        check_subtype(arena, c2_abs, s_int, site).is_err()
            && check_subtype(arena, c1_abs, c2_abs, site).is_err()
            && check_subtype(arena, c1_pres, c1_abs, site).is_err(),
        "conjunctive poly tag arity and empty_present mismatches rejected",
    )
}

/// Exercises `with module type =` / `:=`, alerts, floating attrs, `W67`, `W73`, nested functor submodules,
/// and `substitute_mod_arrow_sig_in_ty` / `substitute_stamp_in_ty`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn modules_with_modtype_alerts_floating_attrs_and_functors_covered() -> OlangResult<()> {
    let mut cfg = SemaConfig::default();
    cfg.warning_filters.apply_warning_spec("+67+73")?;

    let src = r#"
        [@@@alert "-deprecated"]
        [@@@alert]
        [@@@ocaml.text]
        [@@@warnerror "-67"]

        module ConcreteT = struct type t = A | B end
        module type Base = sig
          type t = ConcreteT.t = A | B
          type iv_t
          val v : int
          module type TargetMT
          module type KeepMT = sig end
          module Sub : sig module type InnerMT end
          class iv_cls : object val iv : iv_t method m : iv_t end
        end

        module type Refined = Base
          with type t = ConcreteT.t = A | B
          and type iv_t = int
          and module type TargetMT = sig val z : int end
          and module type Sub.InnerMT = sig val w : int end

        module type Erased = Base
          with module type TargetMT := sig end
          and module type Sub.InnerMT := sig end

        type ext_base = ..
        type ext_base += OldExt [@@deprecated "old ext"]
        module[@deprecated "old mod"] DepMod = struct let x = 1 end
        module type DepMT = sig end [@@deprecated "old mt"]

        (** rec doc *)
        module rec DocA : sig val f : int -> int end = struct let f x = x end
        (** cls doc *)
        class doc_cls = object method m = 1 end
        (** ct doc *)
        class type doc_ct = object method m : int end

        module BivSat : sig type +'a t end = struct type 'a t = int end
    "#;
    let _ = check_ml(src)?;
    let _ = check_mli(
        r#"
        module DepSigMod : sig end [@@deprecated "dep sig mod"]
        module type DepSigMT = sig end [@@deprecated "dep sig mt"]
        "#,
    )?;
    check_functors_nested_submodules_and_warnings(&cfg)?;
    check_module_negative_and_stamp_subst_cases()
}

/// Exercises `W67`, `W73`, nested functor submodules, contravariant functor alignment, and dependent submodules.
///
/// # Arguments
/// * `cfg` - [`SemaConfig`] with `+67+73` warning filters enabled.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_functors_nested_submodules_and_warnings(cfg: &SemaConfig) -> OlangResult<()> {
    let functor_src = r"
        module UnusedParam (X : sig end) = struct end
        module IgnoredParam (_ : sig end) = struct end
        module AppNested (X : sig type t end) = struct
          let x = 7
          module Sub = struct
            module Deep = struct type dt = X.t end
            type st = int
          end
          module SubFn (Y : sig end) = struct end
        end
        module ArgM = struct type t = int end
        let app_sub_ty : AppNested(ArgM).Sub.st = 1
        let app_deep_ty : AppNested(ArgM).Sub.Deep.dt = 2

        module GenNested () = struct
          module Sub = struct type gt = int end
        end
        module G1 = GenNested ()
        module G2 = GenNested (struct end)

        module ContraFunctor :
          functor (X : sig module Sub : sig type t end module Extra : sig end end) ->
            sig type out = X.Sub.t end =
          functor (X : sig module Sub : sig type t end end) ->
            struct type out = X.Sub.t end

        module type NestedDepS = sig module Sub : sig type t val v : t end end
        module ConcreteNestedDep = struct module Sub = struct type t = int let v = 9 end end
        let use_nested_dep (module M : NestedDepS) (x : M.Sub.t) : M.Sub.t = x
        let nested_dep_val : int = use_nested_dep (module ConcreteNestedDep) 5
    ";
    let typed = check_implementation(Path::new("mods_cov.ml"), functor_src, cfg, None)?;
    ensure(
        typed
            .warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::UNUSED_FUNCTOR_PARAMETER))
            && typed.warnings.iter().any(|w| {
                w.warning_number() == Some(OcamlWarningNumber::GENERATIVE_APPLICATION_EXPECTS_UNIT)
            }),
        "W67 and W73 emitted",
    )
}

/// Exercises negative `with module type`, floating filter spec errors, fatal `W73`, and `substitute_stamp_in_ty`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_module_negative_and_stamp_subst_cases() -> OlangResult<()> {
    for (bad_src, needle) in [
        (
            "module type S = sig end with module type Missing.T = sig end",
            "unbound submodule in 'with module type' path",
        ),
        (
            "module type S = sig module F (X : sig end) : sig end end with module type F.T = sig end",
            "cannot project 'with module type' through functor submodule",
        ),
        (
            "module type S = sig end with module type MissingT = sig end",
            "unbound module type in 'with module type'",
        ),
        ("[@@@alert \"???invalid???\"]", "alert"),
        ("[@@@warnerror \"???invalid???\"]", "warning"),
        (
            "[@@@warnerror \"+73\"]\nmodule F () = struct end\nmodule Bad = F (struct end)",
            "deprecated",
        ),
        (
            "module F () = struct end\nmodule Bad = F (struct let x = 1 end)",
            "functor argument mismatch",
        ),
        ("module Bad = [%unknown_mod_expr]", "unknown_mod_expr"),
        ("module type Bad = [%unknown_mod_type]", "unknown_mod_type"),
    ] {
        expect_err_ml(bad_src, needle)?;
    }

    check_nested_submodule_stamp_substitution()
}

/// Exercises `substitute_mod_arrow_sig_in_ty` and `substitute_stamp_in_ty` across nested structure/functor submodules.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_nested_submodule_stamp_substitution() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let cand_st = arena.fresh_stamp();
    arena.register_type_decl(mk_type_decl(
        cand_st,
        "Formal.Sub.Deep.t",
        SemTypeKind::Abstract,
    ));
    let actual_st = arena.fresh_stamp();
    arena.register_type_decl(mk_type_decl(
        actual_st,
        "Actual.Sub.Deep.t",
        SemTypeKind::Abstract,
    ));

    let mut deep_body = ModuleSigBody::default();
    deep_body.types.insert(String::from("t"), actual_st);
    let deep_sig = arena.alloc_sig(SemSig::Structure(Box::new(deep_body)));

    let mut sub_body = ModuleSigBody::default();
    sub_body.modules.insert(
        String::from("Deep"),
        SigModuleEntry {
            stamp: arena.fresh_stamp(),
            sig_id: deep_sig,
        },
    );
    let sub_sig = arena.alloc_sig(SemSig::Structure(Box::new(sub_body)));

    let fn_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: deep_sig,
    });

    let mut arg_body = ModuleSigBody::default();
    arg_body.modules.insert(
        String::from("Sub"),
        SigModuleEntry {
            stamp: arena.fresh_stamp(),
            sig_id: sub_sig,
        },
    );
    arg_body.modules.insert(
        String::from("FnSub"),
        SigModuleEntry {
            stamp: arena.fresh_stamp(),
            sig_id: fn_sig,
        },
    );
    let arg_sig = arena.alloc_sig(SemSig::Structure(Box::new(arg_body)));

    let mut formal_only = ModuleSigBody::default();
    formal_only.modules.insert(
        String::from("MissingInArg"),
        SigModuleEntry {
            stamp: arena.fresh_stamp(),
            sig_id: deep_sig,
        },
    );
    let formal_sig = arena.alloc_sig(SemSig::Structure(Box::new(formal_only)));

    let dep_ty = arena.alloc(Ty::Constr {
        stamp: cand_st,
        display_name: String::from("Formal.Sub.Deep.t"),
        args: Vec::new(),
    });
    let p_st1 = arena.fresh_stamp();
    let p_st2 = arena.fresh_stamp();
    let a_st2 = arena.fresh_stamp();
    let _ = substitute_mod_arrow_sig_in_ty(&mut arena, dep_ty, Some(formal_sig), p_st1, arg_sig)?;
    let subst_ty = substitute_stamp_in_ty(&mut arena, dep_ty, p_st2, arg_sig, a_st2, "Actual")?;
    ensure(subst_ty != dep_ty, "nested submodule stamp substituted")
}

/// Exercises `module rec` signature skeleton rebinding, Tarjan SCC class/lazy/open/pattern walks,
/// `emit_unexported_struct_unused_warnings`, and `splice_sig_body`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
#[test]
fn modules_rec_check_and_unexported_unused_warnings_covered() -> OlangResult<()> {
    let rec_src = r"
        module type BaseInc = sig
          type base_t = int
          module BaseSub : sig end
        end
        module type NestedRecS = sig
          module rec PeerA : sig
            include BaseInc
            type t = int
            module Sub : sig type u = int end
            module F (X : sig end) : sig end
            module rec Inner1 : sig type i1 = int end
            and Inner2 : sig type i2 = Inner1.i1 end
          end
        end

        module ExtM = struct
          type r = { a : int; b : int }
          type v = VA of int | VB of int
          let ( .%() ) (arr : int array) (i : int) = Array.get arr i
        end
        module IdFn (X : sig val f : int -> int end) = struct let run = X.f end

        module rec FnPeer : functor (X : sig end) -> sig end = functor (_ : sig end) -> struct end
        and HelperPeer : sig
          type adt = PureC
          exception PeerExn
          val f : int -> int
          module Sub : sig exception SubExn val k : int -> int end
        end = struct
          type adt = PureC
          exception PeerExn
          let rec f n =
            let rec local_id x = x in
            let fn_opt ?(opt = 1) y = local_id y + opt in
            let pat_check lst opt_v rec_v arr_v var_v =
              match (lst, opt_v, rec_v, arr_v, var_v) with
              | (hd :: (tl as _alias_tl), Some pv, { ExtM.a = ra; b }, [| av |], (ExtM.VA ov | ExtM.VB ov)) ->
                let ExtM.( _ ) = 0 in
                hd + List.length tl + pv + ra + b + av + ov
              | _ -> 0
            in
            for _ = 0 to 1 do () done;
            let a = 1 in
            let b = 2 in
            let _ = ({ ExtM.a; ExtM.b }, [| 1 |].ExtM.%(0)) in
            let class lc = object method m = 1 end in
            let _ = new lc in
            fn_opt n + pat_check [1] (Some 2) { ExtM.a = 1; b = 2 } [| 3 |] (ExtM.VA 4)
          module Sub = struct exception SubExn let k x = x end
        end
        and ConsumerPeer : sig
          val g : int -> int
          module SafeSub : sig val h : int -> int end
          val lz : int lazy_t
        end = struct
          open FnPeer
          open HelperPeer
          module NestedRec = struct
            module rec N1 : sig val z : int -> int end = struct let z x = x end
          end
          class c0 = object (_self) method m = 1 [@@inline] end
          class c_inh = object inherit c0 end
          class c1 (p : int) = object method m = p end
          class c_path = c0
          class c_fun = fun (_y : int) -> object method m = 0 end
          class c_app = c1 5
          class c_let = let v = 1 and fn z = z in object method m = fn v end
          class c_con = (c0 : object method m : int end)
          type loc_pun_r = { pun_a : int }
          let g n =
            let lam = fun ?(opt = 1) (type a) (y : int) -> y + opt in
            let pun_a = 1 in
            let _ = ({ pun_a }, List.length [], HelperPeer.PureC, Some 1, HelperPeer.Sub.SubExn, PeerExn, Sub.k) in
            lam (f n)
          module SafeSub = struct let h x = x end
          let lz = lazy (g 1)
        end
    ";
    let _ = check_ml(rec_src)?;
    check_synthetic_modpath_apply_in_mod_expr_and_rec()?;
    check_rec_negative_and_unused_struct_warnings()
}

/// Exercises `ModPath::Apply` inside `ModExpr::Path` and `RecDepWalker` via constructed [`AstArena`] nodes.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_synthetic_modpath_apply_in_mod_expr_and_rec() -> OlangResult<()> {
    let sp = zero_span();
    let sm = SourceMap::new(Path::new("synth_apply.ml"), "");
    let mut ast = AstArena::new();
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let mut symbols = SymbolTable::new();

    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let fn_param_st = arena.fresh_stamp();
    let fn_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Named {
            name: None,
            param_stamp: fn_param_st,
            sig_id: empty_sig,
        },
        result: empty_sig,
    });
    let fna_st = arena.fresh_stamp();
    let arga_st = arena.fresh_stamp();
    env.insert_module("FnA", fna_st, fn_sig, None);
    env.insert_module("ArgA", arga_st, empty_sig, None);

    let mp_apply = ModPath::Apply(
        Box::new(ModPath::Ident(upper("FnA")?)),
        Box::new(ModPath::Ident(upper("ArgA")?)),
    );
    let mod_expr_app = ast.alloc(ModExpr::Path(mp_apply.clone()), sp);
    let mut tc = TypeChecker::new(&ast, &sm, &mut arena, &mut env, &mut symbols);
    let _ = check_mod_expr(&mut tc, mod_expr_app)?;

    let ctor_expr = tc.ast;
    let _ = ctor_expr;
    let mut ast2 = AstArena::new();
    let e_ctor = ast2.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Named(QualIdent {
                module_path: Some(mp_apply.clone()),
                name: upper("Some")?,
            }),
            arg: None,
        },
        sp,
    );
    let it_eval = ast2.alloc(StructItem::Eval(e_ctor), sp);
    let inc_me = ast2.alloc(ModExpr::Path(mp_apply), sp);
    let it_inc = ast2.alloc(StructItem::Include(inc_me), sp);
    let me_struct = ast2.alloc(ModExpr::Struct(vec![it_eval, it_inc]), sp);
    let mt_empty = ast2.alloc(ModType::Sig(Vec::new()), sp);
    let rec_b = RecModuleBinding {
        name: upper("RecP")?,
        sig_ty: mt_empty,
        expr: me_struct,
        attrs: Vec::new(),
        span: sp,
    };
    let mut tc2 = TypeChecker::new(&ast2, &sm, &mut arena, &mut env, &mut symbols);
    let _ = check_rec_modules(&mut tc2, &[rec_b]);
    Ok(())
}

/// Exercises unsafe `module rec` class/extension edges, `emit_unexported_struct_unused_warnings`, and `splice_sig_body`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_rec_negative_and_unused_struct_warnings() -> OlangResult<()> {
    for (bad_src, needle) in [
        (
            r"
            module rec SafeP : sig val f : unit -> int end = struct
              let f = let _ = new ClsP.c in fun () -> 0
            end
            and ClsP : sig class c : object method m : int end end = struct
              open ClsP
              class d = c
              class c = object method m = SafeP.f () end
            end
            ",
            "unguarded eager dereference cycle",
        ),
        ("module rec A : sig end = [%bad_rec_me]", "bad_rec_me"),
        (
            "module rec A : sig end = struct class c = [%bad_rec_ce] end",
            "bad_rec_ce",
        ),
        (
            "[@@@warning \"+38\"]\n[@@@warnerror \"+38\"]\nmodule M : sig end = struct type t = .. type t += UnExt end",
            "unused extension constructor UnExt",
        ),
        (
            "[@@@warning \"+38\"]\n[@@@warnerror \"+38\"]\nmodule M : sig end = struct exception UnExn end",
            "unused exception UnExn",
        ),
        (
            "[@@@warning \"+34\"]\n[@@@warnerror \"+34\"]\nmodule M : sig end = struct type un_alias = int end",
            "unused type un_alias",
        ),
        (
            "[@@@warning \"+37\"]\n[@@@warnerror \"+37\"]\nmodule M : sig end = struct type v = UnCtor end",
            "unused constructor UnCtor",
        ),
        (
            "[@@@warning \"+69\"]\n[@@@warnerror \"+69\"]\nmodule M : sig end = struct type r = { un_f : int } end",
            "unused record field un_f",
        ),
    ] {
        expect_err_ml(bad_src, needle)?;
    }

    let mut cfg = SemaConfig::default();
    cfg.warning_filters
        .apply_warning_spec("+32+34+37+38+60+69")?;
    let unused_ok = r"
        module FunctorAscribed : functor (X : sig end) -> sig end = functor (_ : sig end) -> struct end
        module Sealed : sig
          type t = ..
          type t += ExpExt
        end = struct
          let _ok_val = 1
          type _ok_ty = int
          type used_ty = int
          let _ : used_ty = 0
          type t = ..
          type t += ExpExt | UsedExt | UnusedExt
          let _ = UsedExt
          exception UsedExn
          let _ = UsedExn
          type r = { _ok_f : int; used_f : int }
          let _ = fun (x : r) -> x.used_f
          include Effect.Shallow
        end
    ";
    let typed = check_implementation(Path::new("unused_struct.ml"), unused_ok, &cfg, None)?;
    ensure(
        typed
            .warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::UNUSED_EXTENSION)),
        "unused extension constructor warning emitted",
    )?;

    check_synthetic_unused_and_splice_branches()
}

/// Exercises synthetic [`ModuleSigBody`] branches in `emit_unexported_struct_unused_warnings` and `splice_sig_body`.
///
/// # Errors
/// Returns [`OlangError`] on assertion failure.
fn check_synthetic_unused_and_splice_branches() -> OlangResult<()> {
    let (unit, sm) = parse_interface_with_source_map(Path::new("inc.mli"), "include CustomInc\n")?;
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let mut symbols = SymbolTable::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));

    let st1 = arena.fresh_stamp();
    let st2 = arena.fresh_stamp();
    let mut custom_inc = ModuleSigBody::default();
    custom_inc
        .ctor_candidates
        .insert(String::from("CandC"), vec![mk_ctor("CandC", st1, "t1")]);
    custom_inc
        .ctors
        .insert(String::from("TopC"), mk_ctor("TopC", st2, "t2"));
    custom_inc.field_candidates.insert(
        String::from("cand_f"),
        vec![mk_field("cand_f", st1, "r1", int_ty)],
    );
    custom_inc
        .fields
        .insert(String::from("top_f"), mk_field("top_f", st2, "r2", int_ty));
    custom_inc.record_field(mk_field("both_f", st1, "r1", int_ty));
    let inc_sig = arena.alloc_sig(SemSig::Structure(Box::new(custom_inc)));
    env.insert_mod_type("CustomInc", inc_sig, None);

    let mut tc = TypeChecker::new(&unit.arena, &sm, &mut arena, &mut env, &mut symbols);
    let spliced = check_sig_items(&mut tc, &unit.items)?;
    ensure(
        spliced.ctors.contains_key("CandC")
            && spliced.ctors.contains_key("TopC")
            && spliced.fields.contains_key("cand_f")
            && spliced.fields.contains_key("top_f"),
        "splice_sig_body handles asymmetric ctor/field maps",
    )?;

    let empty_ast = AstArena::new();
    let mut tc2 = TypeChecker::new(&empty_ast, &sm, &mut arena, &mut env, &mut symbols);
    let no_decl_st = tc2.arena.fresh_stamp();
    let var_st = tc2.arena.fresh_stamp();
    let rec_st = tc2.arena.fresh_stamp();
    tc2.arena.register_type_decl(mk_type_decl(
        var_st,
        "vt",
        SemTypeKind::Variant(vec![
            mk_ctor("_PrivC", var_st, "vt"),
            mk_ctor("NoSymC", var_st, "vt"),
        ]),
    ));
    let sym_priv_c = tc2
        .symbols
        .record_def(Namespace::Constructor, "_PrivC", None, None);
    let _ = sym_priv_c;
    tc2.arena.register_type_decl(mk_type_decl(
        rec_st,
        "rt",
        SemTypeKind::Record(vec![mk_field("no_sym_f", rec_st, "rt", int_ty)]),
    ));

    let mut impl_b = ModuleSigBody::default();
    impl_b.modules.insert(
        String::from("_HiddenSub"),
        SigModuleEntry {
            stamp: no_decl_st,
            sig_id: inc_sig,
        },
    );
    impl_b
        .ext_ctors
        .push(mk_ctor("_HiddenExt", no_decl_st, "ex"));
    impl_b.ext_ctors.push(mk_ctor("NoSymExt", no_decl_st, "ex"));
    impl_b
        .ordered_items
        .push(SigOrderedItem::Exception(String::from("_HiddenExn")));
    impl_b.types.insert(String::from("_no_decl"), no_decl_st);
    impl_b.types.insert(String::from("vt"), var_st);
    impl_b.types.insert(String::from("rt"), rec_st);

    let impl_sig = tc2.arena.alloc_sig(SemSig::Structure(Box::new(impl_b)));
    let targ_sig = tc2.arena.alloc_sig(SemSig::Structure(Box::default()));
    emit_unexported_struct_unused_warnings(&mut tc2, impl_sig, targ_sig, zero_span())
}
