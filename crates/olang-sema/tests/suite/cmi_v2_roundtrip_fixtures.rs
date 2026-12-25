// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `.ocmi` v2 wire buffer fixtures, stamp classification, and rich arena roundtrip tests.

use olang_error::OlangError;
use olang_error::OlangResult;
use olang_sema::BinarySemSigGraph;
use olang_sema::CompiledInterface;
use olang_sema::cmi::decode_binary_cmi_v2;
use olang_sema::cmi::encode_binary_cmi_v2;
use olang_sema::cmi::format_sig_body_canonical;
use olang_sema::cmi::module_name_from_path;
use olang_sema::resolve::LexicalEnv;
use olang_sema::resolve::bootstrap_prelude;
use olang_sema::types::AtomicFieldFlag;
use olang_sema::types::ClassInfo;
use olang_sema::types::CtorInfo;
use olang_sema::types::CtorPayload;
use olang_sema::types::DynamicSlot;
use olang_sema::types::ExternalAllocMode;
use olang_sema::types::ExternalDeclMeta;
use olang_sema::types::FieldInfo;
use olang_sema::types::GadtFlag;
use olang_sema::types::ImmediateFlag;
use olang_sema::types::ModuleSigBody;
use olang_sema::types::ObjMethodEntry;
use olang_sema::types::ObjRowState;
use olang_sema::types::PolyRowState;
use olang_sema::types::PolyTagSpec;
use olang_sema::types::PrimTy;
use olang_sema::types::SemFunctorParam;
use olang_sema::types::SemSig;
use olang_sema::types::SemTypeKind;
use olang_sema::types::SigId;
use olang_sema::types::SigModuleEntry;
use olang_sema::types::SigOrderedItem;
use olang_sema::types::SigValueEntry;
use olang_sema::types::SkolemOrigin;
use olang_sema::types::Ty;
use olang_sema::types::TypeArena;
use olang_sema::types::TypeDeclInfo;
use olang_sema::types::TypeId;
use olang_sema::types::TypeScheme;
use olang_sema::types::TypeVarState;
use olang_sema::types::UnboxedFlag;
use olang_sema::types::WeakFlag;
use olang_sema::types::builtin_stamps;
use olang_syntax::ast::ClosedFlag;
use olang_syntax::ast::InjectivityFlag;
use olang_syntax::ast::MutableFlag;
use olang_syntax::ast::ParamLabel;
use olang_syntax::ast::PolyVariantKind;
use olang_syntax::ast::PresenceFlag;
use olang_syntax::ast::PrivateFlag;
use olang_syntax::ast::Variance;
use olang_syntax::ast::VirtualFlag;
use olang_types::compiler::ExternalTypeTag;
use olang_types::compiler::LabelIdent;
use olang_types::compiler::StampId;
use olang_types::compiler::TypeLevel;
use olang_types::compiler::UpperIdent;
use sha2::Digest;
use sha2::Sha256;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::path::Path;

/// Asserts that `cond` holds without panicking.
///
/// # Arguments
/// * `cond` - Expected `true` predicate.
/// * `msg` - Failure message when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "sema_cov_cmi_v2",
            message: msg.to_owned(),
        })
    }
}

/// Little-endian binary payload builder for `.ocmi` v1/v2 and `.ocmt` v2 wire tests.
pub(super) struct WireBuf {
    /// Raw unframed payload bytes.
    pub(super) buf: Vec<u8>,
}

impl WireBuf {
    /// Creates an empty `WireBuf`.
    ///
    /// # Returns
    /// Fresh `WireBuf`.
    pub(super) const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Creates a `WireBuf` pre-populated with a `.ocmi` v2 header and `root_sig_idx`.
    ///
    /// # Arguments
    /// * `root_sig_idx` - Root signature table index in the binary graph.
    ///
    /// # Returns
    /// `WireBuf` positioned at the `graph.stamps` pool count.
    pub(super) fn v2_prefix(root_sig_idx: u32) -> Self {
        let mut w = Self::new();
        w.str("W");
        w.str("");
        w.u32(0);
        w.str("W");
        w.u32(root_sig_idx);
        w
    }

    /// Appends a single `u8` byte.
    ///
    /// # Arguments
    /// * `val` - Byte to append.
    pub(super) fn u8(&mut self, val: u8) {
        self.buf.push(val);
    }

    /// Appends a little-endian `u32`.
    ///
    /// # Arguments
    /// * `val` - 32-bit integer to append.
    pub(super) fn u32(&mut self, val: u32) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Appends `count` zero `u32` length fields.
    ///
    /// # Arguments
    /// * `count` - Number of zero `u32` values to emit.
    pub(super) fn zeros(&mut self, count: usize) {
        for _ in 0..count {
            self.u32(0);
        }
    }

    /// Appends a length-prefixed UTF-8 string.
    ///
    /// # Arguments
    /// * `text` - UTF-8 string slice.
    pub(super) fn str(&mut self, text: &str) {
        self.u32(u32::try_from(text.len()).unwrap_or(u32::MAX));
        self.buf.extend_from_slice(text.as_bytes());
    }

    /// Appends an optional UTF-8 string (`0` or `1` + length-prefixed string).
    ///
    /// # Arguments
    /// * `opt` - Optional string slice.
    pub(super) fn opt_str(&mut self, opt: Option<&str>) {
        match opt {
            Some(s) => {
                self.u8(1);
                self.str(s);
            }
            None => self.u8(0),
        }
    }

    /// Appends an optional `u32` (`0` or `1` + `u32`).
    ///
    /// # Arguments
    /// * `opt` - Optional `u32` value.
    pub(super) fn opt_u32(&mut self, opt: Option<u32>) {
        match opt {
            Some(v) => {
                self.u8(1);
                self.u32(v);
            }
            None => self.u8(0),
        }
    }

    /// Appends an empty `BinarySemSig::Structure` entry (tag `0` + 17 empty tables).
    pub(super) fn empty_struct_sig(&mut self) {
        self.u8(0);
        self.zeros(17);
    }

    /// Frames `self.buf` with `magic` and a 32-byte outer SHA-256 digest.
    ///
    /// # Arguments
    /// * `magic` - 9-byte artifact magic constant.
    ///
    /// # Returns
    /// Complete framed envelope bytes.
    pub(super) fn frame(self, magic: &[u8; 9]) -> Vec<u8> {
        let digest = Sha256::digest(&self.buf);
        let mut out = Vec::with_capacity(
            magic
                .len()
                .saturating_add(32)
                .saturating_add(self.buf.len()),
        );
        out.extend_from_slice(magic);
        out.extend_from_slice(digest.as_slice());
        out.extend_from_slice(&self.buf);
        out
    }
}

/// Asserts that `decode_binary_cmi_v2` rejects `bytes` with an error containing `needle`.
///
/// # Arguments
/// * `bytes` - Framed `.ocmi` bytes to decode.
/// * `needle` - Expected diagnostic substring.
///
/// # Errors
/// Returns [`OlangError`] if decoding succeeds or the diagnostic lacks `needle`.
pub(super) fn expect_decode_err(bytes: &[u8], needle: &str) -> OlangResult<()> {
    match decode_binary_cmi_v2(Path::new("wire.ocmi"), bytes) {
        Ok(_) => check(false, &format!("expected decode error '{needle}', got Ok")),
        Err(err) => {
            let text = err.to_string();
            check(
                text.contains(needle),
                &format!("expected '{needle}' in '{text}'"),
            )
        }
    }
}

/// Decodes `bytes` as `.ocmi` v2 and asserts `hydrate_into_arena` fails with `needle`.
///
/// # Arguments
/// * `bytes` - Framed `.ocmi` v2 bytes whose graph contains invalid hydration handles.
/// * `needle` - Expected diagnostic substring.
///
/// # Errors
/// Returns [`OlangError`] if decoding fails, hydration succeeds, or `needle` is absent.
pub(super) fn expect_hydrate_err(bytes: &[u8], needle: &str) -> OlangResult<()> {
    let (_, _, graph_opt) = decode_binary_cmi_v2(Path::new("hyd.ocmi"), bytes)?;
    let Some(graph) = graph_opt else {
        return check(false, "expected v2 BinarySemSigGraph");
    };
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    match graph.hydrate_into_arena(Path::new("hyd.ocmi"), &mut arena, &mut env) {
        Ok(_) => check(false, &format!("expected hydrate error '{needle}', got Ok")),
        Err(err) => {
            let text = err.to_string();
            check(
                text.contains(needle),
                &format!("expected '{needle}' in '{text}'"),
            )
        }
    }
}

/// Builds a minimal [`ClassInfo`] with custom `stamp`, `name`, and constructor `ty`.
///
/// # Arguments
/// * `stamp` - Class or class-type [`StampId`].
/// * `name` - Class or class-type identifier.
/// * `ty` - Constructor / object [`TypeId`].
///
/// # Returns
/// Initialized concrete [`ClassInfo`].
pub(super) fn minimal_class(stamp: StampId, name: &str, ty: TypeId) -> ClassInfo {
    ClassInfo {
        stamp,
        name: name.to_owned(),
        type_params: Vec::new(),
        virtual_flag: VirtualFlag::Concrete,
        constructor_ty: ty,
        public_methods: BTreeMap::new(),
        private_methods: BTreeMap::new(),
        virtual_members: BTreeSet::new(),
        inst_vars: BTreeMap::new(),
    }
}

/// Registers an abstract nullary [`TypeDeclInfo`] under `stamp` with `display_name`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `stamp` - Target [`StampId`].
/// * `display_name` - Display name stored on the declaration.
pub(super) fn register_nullary_abstract(arena: &mut TypeArena, stamp: StampId, display_name: &str) {
    arena.register_type_decl(TypeDeclInfo {
        stamp,
        display_name: display_name.to_owned(),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
}

/// Populates an external library `SemSig::Structure` containing `< 100` and `>= 100` stamps.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - Shared `int` [`TypeId`].
///
/// # Returns
/// Tuple `(ext_sig_id, ext_type_stamp, ext_cls_stamp, ext_ct_stamp, ext_sub_stamp)`.
pub(super) fn build_external_classification_sig(
    arena: &mut TypeArena,
    int_ty: TypeId,
) -> (SigId, StampId, StampId, StampId, StampId) {
    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let ext_type_st = arena.fresh_stamp();
    register_nullary_abstract(arena, ext_type_st, "ExtLib.ext_t");
    let ext_cls_st = arena.fresh_stamp();
    let ext_ct_st = arena.fresh_stamp();
    let ext_sub_st = arena.fresh_stamp();

    let mut ext_body = ModuleSigBody::default();
    ext_body
        .types
        .insert(String::from("prim_t"), StampId::new(4));
    ext_body.types.insert(String::from("ext_t"), ext_type_st);
    ext_body.classes.insert(
        String::from("prim_cls"),
        minimal_class(StampId::new(50), "prim_cls", int_ty),
    );
    ext_body.classes.insert(
        String::from("ext_cls"),
        minimal_class(ext_cls_st, "ext_cls", int_ty),
    );
    ext_body.class_types.insert(
        String::from("prim_ct"),
        minimal_class(StampId::new(51), "prim_ct", int_ty),
    );
    ext_body.class_types.insert(
        String::from("ext_ct"),
        minimal_class(ext_ct_st, "ext_ct", int_ty),
    );
    ext_body.modules.insert(
        String::from("PrimSub"),
        SigModuleEntry {
            stamp: StampId::new(52),
            sig_id: empty_sig,
        },
    );
    ext_body.modules.insert(
        String::from("ExtSub"),
        SigModuleEntry {
            stamp: ext_sub_st,
            sig_id: empty_sig,
        },
    );
    let ext_sig = arena.alloc_sig(SemSig::Structure(Box::new(ext_body)));
    (ext_sig, ext_type_st, ext_cls_st, ext_ct_st, ext_sub_st)
}

/// Appends orphan, upgraded, and edge-case qualified `Ty::Constr` items to `local_body`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `local_body` - Target [`ModuleSigBody`].
/// * `ext_cls_st` - External `class` [`StampId`].
/// * `ext_ct_st` - External `class type` [`StampId`].
pub(super) fn append_stamp_origin_edge_items(
    arena: &mut TypeArena,
    local_body: &mut ModuleSigBody,
    ext_cls_st: StampId,
    ext_ct_st: StampId,
) {
    let orphan_no_decl = arena.fresh_stamp();
    let orphan_ext_decl = arena.fresh_stamp();
    register_nullary_abstract(arena, orphan_ext_decl, "RemotePkg.remote_t");
    local_body
        .ordered_items
        .push(SigOrderedItem::Type(String::from("o1"), orphan_no_decl));
    local_body
        .ordered_items
        .push(SigOrderedItem::Type(String::from("o2"), orphan_ext_decl));

    let upgrade_st = arena.fresh_stamp();
    let mut tuple_elems = Vec::new();
    for dname in ["plain", "UpgradedExt.box", "UpgradedExt.box"] {
        let tid = arena.alloc(Ty::Constr {
            stamp: upgrade_st,
            display_name: dname.to_owned(),
            args: Vec::new(),
        });
        tuple_elems.push((None, tid));
    }
    for dname in [
        "NoDot",
        "Bad.(paren",
        "Bad.paren)",
        "lower.ty",
        "Upper.",
        "SelfUnit.ty",
        "LocMod.ty",
    ] {
        let st = arena.fresh_stamp();
        let tid = arena.alloc(Ty::Constr {
            stamp: st,
            display_name: dname.to_owned(),
            args: Vec::new(),
        });
        tuple_elems.push((None, tid));
    }
    for (st, dname) in [(ext_cls_st, "ExtLib.ext_cls"), (ext_ct_st, "ExtLib.ext_ct")] {
        let tid = arena.alloc(Ty::Constr {
            stamp: st,
            display_name: dname.to_owned(),
            args: Vec::new(),
        });
        tuple_elems.push((None, tid));
    }
    let tup = arena.alloc(Ty::Tuple(tuple_elems));
    local_body.values.insert(
        String::from("probe"),
        SigValueEntry {
            scheme: TypeScheme::mono(tup),
            symbol_id: None,
        },
    );
}

/// Builds a local `SemSig::Structure` mixing built-in, re-exported external, and local stamps.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - Shared `int` [`TypeId`].
/// * `ext_stamps` - Tuple `(ext_type_st, ext_cls_st, ext_ct_st, ext_sub_st)`.
///
/// # Returns
/// Allocated local [`SigId`].
pub(super) fn build_local_classification_sig(
    arena: &mut TypeArena,
    int_ty: TypeId,
    ext_stamps: (StampId, StampId, StampId, StampId),
) -> SigId {
    let (ext_type_st, ext_cls_st, ext_ct_st, ext_sub_st) = ext_stamps;
    let empty_sig = arena.alloc_sig(SemSig::Structure(Box::default()));
    let loc_type_st = arena.fresh_stamp();
    register_nullary_abstract(arena, loc_type_st, "loc_t");
    let loc_mod_st = arena.fresh_stamp();
    let loc_cls_st = arena.fresh_stamp();
    let loc_ct_st = arena.fresh_stamp();

    let mut local_body = ModuleSigBody::default();
    local_body
        .types
        .insert(String::from("b_ty"), StampId::new(4));
    local_body.types.insert(String::from("re_ty"), ext_type_st);
    local_body.types.insert(String::from("loc_ty"), loc_type_st);
    for (mname, mst) in [
        ("BMod", StampId::new(53)),
        ("ReMod", ext_sub_st),
        ("LocMod", loc_mod_st),
    ] {
        local_body.modules.insert(
            mname.to_owned(),
            SigModuleEntry {
                stamp: mst,
                sig_id: empty_sig,
            },
        );
    }
    for (cname, cst) in [
        ("b_cls", StampId::new(54)),
        ("re_cls", ext_cls_st),
        ("loc_cls", loc_cls_st),
    ] {
        local_body
            .classes
            .insert(cname.to_owned(), minimal_class(cst, cname, int_ty));
    }
    for (ctname, ctst) in [
        ("b_ct", StampId::new(55)),
        ("re_ct", ext_ct_st),
        ("loc_ct", loc_ct_st),
    ] {
        local_body
            .class_types
            .insert(ctname.to_owned(), minimal_class(ctst, ctname, int_ty));
    }
    append_stamp_origin_edge_items(arena, &mut local_body, ext_cls_st, ext_ct_st);
    arena.alloc_sig(SemSig::Structure(Box::new(local_body)))
}

/// Exercises external vs local stamp indexing, `ExternalClass` / `ExternalModule` / `ExternalType`
/// classification, stamp-origin upgrading, and live stamp reuse on hydration.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
pub(super) fn subgraph_collector_external_and_local_stamp_classification() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    check(
        BinarySemSigGraph::from_arena_sig("Bad", &arena, SigId::new(9999)).is_err(),
        "out-of-bounds root SigId must fail cleanly",
    )?;

    let (ext_sig, ext_type_st, ext_cls_st, ext_ct_st, ext_sub_st) =
        build_external_classification_sig(&mut arena, int_ty);
    let local_sig = build_local_classification_sig(
        &mut arena,
        int_ty,
        (ext_type_st, ext_cls_st, ext_ct_st, ext_sub_st),
    );

    let mut ext_map = BTreeMap::new();
    ext_map.insert(String::from("BogusOob"), SigId::new(9999));
    ext_map.insert(String::from("ExtLib"), ext_sig);
    ext_map.insert(String::from("ExtLibAlias"), ext_sig);
    ext_map.insert(String::from("SelfUnit"), ext_sig);

    let graph = BinarySemSigGraph::from_arena_sig_with_externals(
        "SelfUnit",
        &arena,
        local_sig,
        Some(&ext_map),
    )?;
    let cmi = CompiledInterface {
        module_name: String::from("SelfUnit"),
        canonical_signature: String::new(),
    };
    let encoded = encode_binary_cmi_v2(&cmi, &graph, &[]);
    let (_, _, decoded_opt) = decode_binary_cmi_v2(Path::new("self_unit.ocmi"), &encoded)?;
    let Some(decoded_graph) = decoded_opt else {
        return check(false, "expected v2 graph");
    };
    check(
        decoded_graph == graph,
        "ExternalClass/Module/Type graph roundtrip",
    )?;

    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let ext_mod_stamp = arena.fresh_stamp();
    env.insert_module("ExtLib", ext_mod_stamp, ext_sig, None);
    let (_, hydrated_sig) = decoded_graph.hydrate_and_register_module(
        Path::new("self_unit.ocmi"),
        &mut arena,
        &mut env,
    )?;
    let SemSig::Structure(hbody) = arena.get_sig(hydrated_sig)? else {
        return check(false, "expected hydrated Structure");
    };
    check(
        hbody.types.get("re_ty") == Some(&ext_type_st)
            && hbody.classes.get("re_cls").map(|c| c.stamp) == Some(ext_cls_st)
            && hbody.class_types.get("re_ct").map(|c| c.stamp) == Some(ext_ct_st)
            && hbody.modules.get("ReMod").map(|m| m.stamp) == Some(ext_sub_st),
        "live external type, class, class_type, and submodule stamps reused",
    )
}

/// Adds type declarations covering destructive aliases, local stamp levels, `[@@immediate64]`,
/// `constraint`, `+-!` variance/injectivity, `External` tags, and GADT `existential_vars`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `body` - Target [`ModuleSigBody`].
/// * `int_ty` - Shared `int` [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on invalid domain identifiers.
pub(super) fn populate_rich_type_decls(
    arena: &mut TypeArena,
    body: &mut ModuleSigBody,
    int_ty: TypeId,
) -> OlangResult<()> {
    let destr_st = arena.fresh_stamp();
    arena.mark_destructive_alias(destr_st);
    arena.set_local_stamp_level(destr_st, TypeLevel::new(3));
    arena.set_type_immediate(destr_st, ImmediateFlag::Immediate64);
    let (pvar, pvar_ty) = arena.fresh_var(TypeLevel::ROOT);
    arena.set_type_param_constraints(destr_st, vec![(0, int_ty)]);
    arena.register_type_decl(TypeDeclInfo {
        stamp: destr_st,
        display_name: String::from("destr_imm"),
        param_vars: vec![pvar],
        variances: vec![Variance::Bivariant],
        injectivities: vec![InjectivityFlag::Injective],
        manifest: Some(pvar_ty),
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Private,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: Some(2),
    });
    body.types.insert(String::from("destr_imm"), destr_st);
    body.ordered_items
        .push(SigOrderedItem::Type(String::from("destr_imm"), destr_st));

    let ext_tag_st = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: ext_tag_st,
        display_name: String::from("ffi_t"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::External(ExternalTypeTag::new("ffi_handle")?),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    body.types.insert(String::from("ffi_t"), ext_tag_st);
    body.ordered_items
        .push(SigOrderedItem::Type(String::from("ffi_t"), ext_tag_st));

    let gadt_st = arena.fresh_stamp();
    let (ex_var, ex_ty) = arena.fresh_var(TypeLevel::ROOT);
    let inline_field = FieldInfo {
        name: String::from("witness"),
        owner_stamp: gadt_st,
        owner_name: String::from("any_gadt"),
        type_params: Vec::new(),
        owner_args: Vec::new(),
        field_ty: ex_ty,
        mutability: MutableFlag::Immutable,
        atomic: AtomicFieldFlag::Standard,
        slot_index: 0,
    };
    let gadt_ctor = CtorInfo {
        name: String::from("Pack"),
        owner_stamp: gadt_st,
        owner_name: String::from("any_gadt"),
        universal_vars: Vec::new(),
        existential_vars: vec![(String::from("$ex"), ex_var)],
        payload: CtorPayload::InlineRecord(vec![inline_field]),
        ret_args: Vec::new(),
        gadt_flag: GadtFlag::GeneralizedGadt,
        runtime_tag: 0,
    };
    arena.register_type_decl(TypeDeclInfo {
        stamp: gadt_st,
        display_name: String::from("any_gadt"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Variant(vec![gadt_ctor.clone()]),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    body.record_ctor(gadt_ctor);
    body.types.insert(String::from("any_gadt"), gadt_st);
    body.ordered_items
        .push(SigOrderedItem::Type(String::from("any_gadt"), gadt_st));
    Ok(())
}

/// Allocates equirecursive, conjunctive, and open polymorphic-variant and object row types.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - Shared `int` [`TypeId`].
///
/// # Returns
/// Tuple `(eq_poly_ty, eq_poly_dup_ty, closed_poly_ty, obj_ty1, obj_ty2)`.
///
/// # Errors
/// Returns [`OlangError`] on arena mutation failure.
pub(super) fn build_rich_row_types(
    arena: &mut TypeArena,
    int_ty: TypeId,
) -> OlangResult<(TypeId, TypeId, TypeId, TypeId, TypeId)> {
    let string_ty = arena.alloc(Ty::Prim(PrimTy::String));
    let (eq_row_id, eq_poly_ty) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Open,
        tags: BTreeMap::new(),
        gt_tags: BTreeSet::new(),
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let mut eq_tags = BTreeMap::new();
    eq_tags.insert(String::from("Rec"), PolyTagSpec::Single(eq_poly_ty));
    let (_, tail_v_ty) = arena.fresh_var(TypeLevel::ROOT);
    arena.set_poly_row(
        eq_row_id,
        PolyRowState {
            kind: PolyVariantKind::Open,
            tags: eq_tags,
            gt_tags: BTreeSet::new(),
            row_tail: Some(tail_v_ty),
            link: None,
            level: TypeLevel::ROOT,
        },
    )?;
    let eq_poly_dup_ty = arena.alloc(Ty::PolyVariant(eq_row_id));

    let mut conj_tags = BTreeMap::new();
    conj_tags.insert(
        String::from("Both"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Absent,
            payloads: vec![int_ty, string_ty],
        },
    );
    conj_tags.insert(
        String::from("OptConj"),
        PolyTagSpec::Conjunctive {
            empty_present: PresenceFlag::Present,
            payloads: vec![int_ty],
        },
    );
    conj_tags.insert(String::from("Base"), PolyTagSpec::Nullary);
    let mut gt_tags = BTreeSet::new();
    gt_tags.insert(String::from("Base"));
    let (_, closed_poly_ty) = arena.alloc_poly_row(PolyRowState {
        kind: PolyVariantKind::Closed,
        tags: conj_tags,
        gt_tags,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });

    let mut obj_methods = BTreeMap::new();
    obj_methods.insert(
        String::from("get"),
        ObjMethodEntry {
            ty: int_ty,
            visibility: PrivateFlag::Public,
        },
    );
    let (obj_row_id, obj_ty1) = arena.alloc_obj_row(ObjRowState {
        methods: obj_methods,
        open_flag: ClosedFlag::Open,
        row_tail: None,
        link: None,
        level: TypeLevel::ROOT,
    });
    let obj_ty2 = arena.alloc(Ty::Object(obj_row_id));
    Ok((eq_poly_ty, eq_poly_dup_ty, closed_poly_ty, obj_ty1, obj_ty2))
}

/// Builds a composite [`TypeId`] combining weak/linked vars, skolems, rows, `ModArrow`, and `Package`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `int_ty` - Shared `int` [`TypeId`].
/// * `pkg_sig` - Target [`SigId`] for `ModArrow` and `Package`.
///
/// # Returns
/// Tuple `(composite_ty, equirecursive_poly_ty)`.
///
/// # Errors
/// Returns [`OlangError`] on invalid domain identifiers or arena updates.
pub(super) fn build_rich_composite_types(
    arena: &mut TypeArena,
    int_ty: TypeId,
    pkg_sig: SigId,
) -> OlangResult<(TypeId, TypeId)> {
    let (_, weak_ty) = arena.alloc_var_with_state(TypeVarState::Unbound {
        level: TypeLevel::new(1),
        weak: WeakFlag::WeakMonomorphic,
    });
    let (linked_v, linked_ty) = arena.fresh_var(TypeLevel::ROOT);
    arena.set_var_state(linked_v, TypeVarState::Link(int_ty))?;

    let (sk_la, sk_la_ty) = arena.fresh_skolem("la", 1, SkolemOrigin::LocallyAbstract);
    let sk_la_dup_ty = arena.alloc(Ty::Skolem(sk_la));
    let (_, sk_ex_ty) = arena.fresh_skolem("ex", 2, SkolemOrigin::Existential);
    let (_, sk_pc_ty) = arena.fresh_skolem("pc", 0, SkolemOrigin::PolyCheck);

    let (eq_poly_ty, eq_poly_dup_ty, closed_poly_ty, obj_ty1, obj_ty2) =
        build_rich_row_types(arena, int_ty)?;

    let ma_named_st = arena.fresh_stamp();
    let mod_arrow_named = arena.alloc(Ty::ModArrow {
        param_name: Some(UpperIdent::new("M")?),
        param_stamp: ma_named_st,
        sig_id: pkg_sig,
        codomain: int_ty,
    });
    let ma_anon_st = arena.fresh_stamp();
    let mod_arrow_anon = arena.alloc(Ty::ModArrow {
        param_name: None,
        param_stamp: ma_anon_st,
        sig_id: pkg_sig,
        codomain: mod_arrow_named,
    });
    let package_ty = arena.alloc(Ty::Package {
        sig_name: String::from("S"),
        sig_id: pkg_sig,
        constraints: vec![(String::from("t"), int_ty)],
    });
    let opt_arrow = arena.alloc(Ty::Arrow {
        label: ParamLabel::Optional(LabelIdent::new("opt")?),
        domain: int_ty,
        codomain: int_ty,
    });
    let labeled_arrow = arena.alloc(Ty::Arrow {
        label: ParamLabel::Labeled(LabelIdent::new("lbl")?),
        domain: int_ty,
        codomain: opt_arrow,
    });
    let composite = arena.alloc(Ty::Tuple(vec![
        (Some(LabelIdent::new("weak")?), weak_ty),
        (None, linked_ty),
        (None, sk_la_ty),
        (None, sk_la_dup_ty),
        (None, sk_ex_ty),
        (None, sk_pc_ty),
        (None, eq_poly_ty),
        (None, eq_poly_dup_ty),
        (None, closed_poly_ty),
        (None, obj_ty1),
        (None, obj_ty2),
        (None, mod_arrow_anon),
        (None, package_ty),
        (None, labeled_arrow),
    ]));
    Ok((composite, eq_poly_ty))
}

/// Attaches a virtual class, anonymous/named functors, `DynamicSlot`s, and `ExternalDeclMeta` to `body`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `body` - Target [`ModuleSigBody`].
/// * `int_ty` - Shared `int` [`TypeId`].
/// * `pkg_sig` - Parameter/result [`SigId`] for functor types.
///
/// # Errors
/// Returns [`OlangError`] on invalid uppercase identifier construction.
pub(super) fn attach_virtual_class_functors_and_slots(
    arena: &mut TypeArena,
    body: &mut ModuleSigBody,
    int_ty: TypeId,
    pkg_sig: SigId,
) -> OlangResult<()> {
    let cls_st = arena.fresh_stamp();
    let mut cls = minimal_class(cls_st, "virt_cls", int_ty);
    cls.virtual_flag = VirtualFlag::Virtual;
    cls.private_methods.insert(String::from("secret"), int_ty);
    cls.public_methods.insert(String::from("pub_m"), int_ty);
    cls.inst_vars
        .insert(String::from("vx"), (int_ty, MutableFlag::Mutable));
    cls.virtual_members.insert(String::from("vx"));
    cls.virtual_members.insert(String::from("pub_m"));
    body.classes.insert(String::from("virt_cls"), cls);
    body.ordered_items
        .push(SigOrderedItem::Class(String::from("virt_cls")));

    let anon_func_st = arena.fresh_stamp();
    let anon_func = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Named {
            name: None,
            param_stamp: anon_func_st,
            sig_id: pkg_sig,
        },
        result: pkg_sig,
    });
    let named_func_st = arena.fresh_stamp();
    let named_func = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Named {
            name: Some(UpperIdent::new("X")?),
            param_stamp: named_func_st,
            sig_id: pkg_sig,
        },
        result: anon_func,
    });
    body.mod_types.insert(String::from("F"), named_func);
    body.ordered_items.push(SigOrderedItem::ModuleType(
        String::from("F"),
        Some(named_func),
    ));
    body.dynamic_slots = vec![
        DynamicSlot::Value(String::from("all_tys")),
        DynamicSlot::Exception(String::from("Ex")),
        DynamicSlot::Module(String::from("Sub")),
        DynamicSlot::Class(String::from("virt_cls")),
    ];
    body.external_decls.insert(
        String::from("c_prim"),
        ExternalDeclMeta {
            prim_names: vec![String::from("caml_c_prim")],
            alloc_mode: ExternalAllocMode::MayAllocate,
            unboxed_return: UnboxedFlag::Unboxed,
            unboxed_args: vec![UnboxedFlag::Boxed, UnboxedFlag::Unboxed],
        },
    );
    Ok(())
}

/// Roundtrips rich [`TypeArena`] constructs across `.ocmi` v2 collection, wire codec, and hydration.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
pub(super) fn arena_rich_types_skolems_rows_mod_arrows_and_decls_roundtrip() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let mut pkg_body = ModuleSigBody::default();
    let pkg_t_st = arena.fresh_stamp();
    register_nullary_abstract(&mut arena, pkg_t_st, "t");
    pkg_body.types.insert(String::from("t"), pkg_t_st);
    pkg_body
        .ordered_items
        .push(SigOrderedItem::Type(String::from("t"), pkg_t_st));
    let pkg_sig = arena.alloc_sig(SemSig::Structure(Box::new(pkg_body)));

    let mut body = ModuleSigBody::default();
    populate_rich_type_decls(&mut arena, &mut body, int_ty)?;
    let (composite_ty, eq_poly_ty) = build_rich_composite_types(&mut arena, int_ty, pkg_sig)?;
    body.values.insert(
        String::from("eq_rec"),
        SigValueEntry {
            scheme: TypeScheme::mono(eq_poly_ty),
            symbol_id: None,
        },
    );
    body.values.insert(
        String::from("all_tys"),
        SigValueEntry {
            scheme: TypeScheme::mono(composite_ty),
            symbol_id: None,
        },
    );
    attach_virtual_class_functors_and_slots(&mut arena, &mut body, int_ty, pkg_sig)?;

    let struct_sig = arena.alloc_sig(SemSig::Structure(Box::new(body)));
    let (cmi, graph) = CompiledInterface::from_arena_sig("RichUnit", &arena, struct_sig)?;
    check(
        cmi.canonical_signature.contains("+-!'a")
            && cmi.canonical_signature.contains("constraint 'a = int")
            && cmi.canonical_signature.contains("[@@immediate64]")
            && cmi.canonical_signature.contains("external \"ffi_handle\"")
            && cmi
                .canonical_signature
                .contains("val mutable virtual vx : int"),
        &format!(
            "unexpected canonical signature:\n{}",
            cmi.canonical_signature
        ),
    )?;
    let bytes = encode_binary_cmi_v2(&cmi, &graph, &[]);
    let (_, _, dec_opt) = decode_binary_cmi_v2(Path::new("rich.ocmi"), &bytes)?;
    let Some(dec_graph) = dec_opt else {
        return check(false, "expected decoded v2 graph");
    };
    let mut target_arena = TypeArena::new();
    let mut target_env = LexicalEnv::new();
    let _ =
        dec_graph.hydrate_into_arena(Path::new("rich.ocmi"), &mut target_arena, &mut target_env)?;
    check(
        target_arena.type_decls_iter().any(|(&st, _)| {
            target_arena.is_destructive_alias(st)
                && target_arena.local_stamp_level(st) == Some(TypeLevel::new(3))
                && target_arena.type_immediate(st) == ImmediateFlag::Immediate64
                && !target_arena.type_param_constraints(st).is_empty()
        }),
        "hydrated destructive_alias, local_stamp_level, Immediate64, and constraints",
    )
}

/// Registers arity-1 and arity-2 open types and appends ADT and GADT `ext_ctors` entries to `body`.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `body` - Target [`ModuleSigBody`].
pub(super) fn append_parameterized_open_ext_ctors(arena: &mut TypeArena, body: &mut ModuleSigBody) {
    let open1_st = arena.fresh_stamp();
    let (v_a, v_a_ty) = arena.fresh_var(TypeLevel::ROOT);
    arena.register_type_decl(TypeDeclInfo {
        stamp: open1_st,
        display_name: String::from("open1"),
        param_vars: vec![v_a],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Open,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    body.ext_ctors.push(CtorInfo {
        name: String::from("Ext1Std"),
        owner_stamp: open1_st,
        owner_name: String::from("open1"),
        universal_vars: vec![v_a],
        existential_vars: Vec::new(),
        payload: CtorPayload::Tuple(vec![v_a_ty]),
        ret_args: vec![v_a_ty],
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 0,
    });

    let open2_st = arena.fresh_stamp();
    let (second_var, second_var_ty) = arena.fresh_var(TypeLevel::ROOT);
    arena.register_type_decl(TypeDeclInfo {
        stamp: open2_st,
        display_name: String::from("open2"),
        param_vars: vec![v_a, second_var],
        variances: vec![Variance::Invariant, Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective, InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Open,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    for (cname, gflag) in [
        ("Ext2Std", GadtFlag::StandardAdt),
        ("Ext2Gadt", GadtFlag::GeneralizedGadt),
    ] {
        body.ext_ctors.push(CtorInfo {
            name: cname.to_owned(),
            owner_stamp: open2_st,
            owner_name: String::from("open2"),
            universal_vars: vec![v_a, second_var],
            existential_vars: Vec::new(),
            payload: CtorPayload::Nullary,
            ret_args: vec![v_a_ty, second_var_ty],
            gadt_flag: gflag,
            runtime_tag: 0,
        });
    }
}

/// Populates `body.ext_ctors` covering `Exn` dedup, `Effect.t`, and arity `1`/`2` ADT & GADT cases.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `body` - Target [`ModuleSigBody`].
/// * `int_ty` - Shared `int` [`TypeId`].
pub(super) fn populate_ext_ctor_cases(
    arena: &mut TypeArena,
    body: &mut ModuleSigBody,
    int_ty: TypeId,
) {
    let dup_exn = CtorInfo {
        name: String::from("DupExn"),
        owner_stamp: PrimTy::Exn.builtin_stamp(),
        owner_name: String::from("exn"),
        universal_vars: Vec::new(),
        existential_vars: Vec::new(),
        payload: CtorPayload::Nullary,
        ret_args: Vec::new(),
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 0,
    };
    body.record_ctor(dup_exn.clone());
    body.ordered_items
        .push(SigOrderedItem::Exception(String::from("DupExn")));
    body.ext_ctors.push(dup_exn);
    body.ext_ctors.push(CtorInfo {
        name: String::from("ExtraExn"),
        owner_stamp: PrimTy::Exn.builtin_stamp(),
        owner_name: String::from("exn"),
        universal_vars: Vec::new(),
        existential_vars: Vec::new(),
        payload: CtorPayload::Tuple(vec![int_ty]),
        ret_args: Vec::new(),
        gadt_flag: GadtFlag::StandardAdt,
        runtime_tag: 1,
    });
    body.ext_ctors.push(CtorInfo {
        name: String::from("Ping"),
        owner_stamp: builtin_stamps::EFFECT_T,
        owner_name: String::from("Effect.t"),
        universal_vars: Vec::new(),
        existential_vars: Vec::new(),
        payload: CtorPayload::Nullary,
        ret_args: vec![int_ty],
        gadt_flag: GadtFlag::GeneralizedGadt,
        runtime_tag: 0,
    });
    append_parameterized_open_ext_ctors(arena, body);
}

/// Exercises `module_name_from_path`, `[@@deprecated]` / `[@@alert]` formatting, and `type +=` canonical formatting.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
pub(super) fn canonical_signature_alerts_ext_ctors_and_module_names() -> OlangResult<()> {
    check(
        module_name_from_path(Path::new("/src/counter.ml")) == "Counter"
            && module_name_from_path(Path::new("/src/my-unit.mli")) == "My_unit"
            && module_name_from_path(Path::new("/src/9bad.ml")) == "M_9bad"
            && module_name_from_path(Path::new("")) == "Unit",
        "module_name_from_path edge cases",
    )?;

    let mut arena = TypeArena::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let mut body = ModuleSigBody::default();
    for (vname, alerts) in [
        ("v1", vec![(String::from("deprecated"), String::new())]),
        (
            "v2",
            vec![(String::from("deprecated"), String::from("old"))],
        ),
        ("v3", vec![(String::from("unsafe"), String::new())]),
        (
            "v4",
            vec![(String::from("unsafe"), String::from("careful"))],
        ),
    ] {
        body.values.insert(
            vname.to_owned(),
            SigValueEntry {
                scheme: TypeScheme::mono(int_ty),
                symbol_id: None,
            },
        );
        body.ordered_items
            .push(SigOrderedItem::Value(vname.to_owned()));
        body.item_alerts.insert((2, vname.to_owned()), alerts);
    }
    populate_ext_ctor_cases(&mut arena, &mut body, int_ty);

    let rendered = format_sig_body_canonical(&arena, &body);
    check(
        rendered.contains("val v1 : int [@@deprecated]\n")
            && rendered.contains("val v2 : int [@@deprecated \"old\"]\n")
            && rendered.contains("val v3 : int [@@alert unsafe]\n")
            && rendered.contains("val v4 : int [@@alert unsafe \"careful\"]\n")
            && !rendered.contains("type exn += DupExn")
            && rendered.contains("type exn += ExtraExn of int")
            && rendered.contains("type _ Effect.t += Ping : int Effect.t")
            && rendered.contains("type 'a open1 += Ext1Std of 'a")
            && rendered.contains("type ('a, 'b) open2 += Ext2Std")
            && rendered.contains("type (_, _) open2 += Ext2Gadt : ('a, 'b) open2"),
        &format!("unexpected canonical output:\n{rendered}"),
    )
}
