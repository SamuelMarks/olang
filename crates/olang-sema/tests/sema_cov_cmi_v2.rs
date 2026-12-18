// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Complete function, line, and branch coverage integration tests for `olang_sema::cmi`.
//!
//! SPEC: specs/03-architecture.md#separate-compilation-and-cmi

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    BinarySemSigGraph, CompiledInterface, CompiledTypedArtifact, OCMI_MAGIC, OCMI_V2_MAGIC,
    OCMT_V2_MAGIC, PersistentSigLoader, SemaConfig, check_implementation, check_interface,
    cmi::{
        CmiVisibility, RawCmiEnvelope, decode_binary_cmi_v2, encode_binary_cmi_v2,
        format_sig_body_canonical, load_include_ocmi_dirs, module_name_from_path,
        register_decoded_cmi,
    },
    emit_verified_cmi, load_ocmi_module_on_demand,
    resolve::{LexicalEnv, Namespace, bootstrap_prelude},
    types::{
        AtomicFieldFlag, ClassInfo, CtorInfo, CtorPayload, DynamicSlot, ExternalAllocMode,
        ExternalDeclMeta, FieldInfo, GadtFlag, ImmediateFlag, ModuleSigBody, ObjMethodEntry,
        ObjRowState, PolyRowState, PolyTagSpec, PrimTy, SemFunctorParam, SemSig, SemTypeKind,
        SigId, SigModuleEntry, SigOrderedItem, SigValueEntry, SkolemOrigin, Ty, TypeArena,
        TypeDeclInfo, TypeId, TypeScheme, TypeVarState, UnboxedFlag, WeakFlag, builtin_stamps,
    },
};
use olang_syntax::ast::{
    ClosedFlag, InjectivityFlag, MutableFlag, ParamLabel, PolyVariantKind, PresenceFlag,
    PrivateFlag, Variance, VirtualFlag,
};
use olang_types::{
    compiler::{ExprId, ExternalTypeTag, LabelIdent, PatId, StampId, TypeLevel, UpperIdent},
    span::{ByteOffset, SourceSpan},
};
use sha2::{Digest, Sha256};

/// Asserts that `cond` holds without panicking.
///
/// # Arguments
/// * `cond` - Expected `true` predicate.
/// * `msg` - Failure message when `cond` is `false`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
struct WireBuf {
    /// Raw unframed payload bytes.
    buf: Vec<u8>,
}

impl WireBuf {
    /// Creates an empty `WireBuf`.
    ///
    /// # Returns
    /// Fresh `WireBuf`.
    const fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Creates a `WireBuf` pre-populated with a `.ocmi` v2 header and `root_sig_idx`.
    ///
    /// # Arguments
    /// * `root_sig_idx` - Root signature table index in the binary graph.
    ///
    /// # Returns
    /// `WireBuf` positioned at the `graph.stamps` pool count.
    fn v2_prefix(root_sig_idx: u32) -> Self {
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
    fn u8(&mut self, val: u8) {
        self.buf.push(val);
    }

    /// Appends a little-endian `u32`.
    ///
    /// # Arguments
    /// * `val` - 32-bit integer to append.
    fn u32(&mut self, val: u32) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }

    /// Appends `count` zero `u32` length fields.
    ///
    /// # Arguments
    /// * `count` - Number of zero `u32` values to emit.
    fn zeros(&mut self, count: usize) {
        for _ in 0..count {
            self.u32(0);
        }
    }

    /// Appends a length-prefixed UTF-8 string.
    ///
    /// # Arguments
    /// * `text` - UTF-8 string slice.
    fn str(&mut self, text: &str) {
        self.u32(u32::try_from(text.len()).unwrap_or(u32::MAX));
        self.buf.extend_from_slice(text.as_bytes());
    }

    /// Appends an optional UTF-8 string (`0` or `1` + length-prefixed string).
    ///
    /// # Arguments
    /// * `opt` - Optional string slice.
    fn opt_str(&mut self, opt: Option<&str>) {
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
    fn opt_u32(&mut self, opt: Option<u32>) {
        match opt {
            Some(v) => {
                self.u8(1);
                self.u32(v);
            }
            None => self.u8(0),
        }
    }

    /// Appends an empty `BinarySemSig::Structure` entry (tag `0` + 17 empty tables).
    fn empty_struct_sig(&mut self) {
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
    fn frame(self, magic: &[u8; 9]) -> Vec<u8> {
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
fn expect_decode_err(bytes: &[u8], needle: &str) -> OlangResult<()> {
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
fn expect_hydrate_err(bytes: &[u8], needle: &str) -> OlangResult<()> {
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
fn minimal_class(stamp: StampId, name: &str, ty: TypeId) -> ClassInfo {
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
fn register_nullary_abstract(arena: &mut TypeArena, stamp: StampId, display_name: &str) {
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
fn build_external_classification_sig(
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
fn append_stamp_origin_edge_items(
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
fn build_local_classification_sig(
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
fn subgraph_collector_external_and_local_stamp_classification() -> OlangResult<()> {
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
fn populate_rich_type_decls(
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
fn build_rich_row_types(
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
fn build_rich_composite_types(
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
fn attach_virtual_class_functors_and_slots(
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
fn arena_rich_types_skolems_rows_mod_arrows_and_decls_roundtrip() -> OlangResult<()> {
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
fn append_parameterized_open_ext_ctors(arena: &mut TypeArena, body: &mut ModuleSigBody) {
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
fn populate_ext_ctor_cases(arena: &mut TypeArena, body: &mut ModuleSigBody, int_ty: TypeId) {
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
fn canonical_signature_alerts_ext_ctors_and_module_names() -> OlangResult<()> {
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

/// Verifies envelope magic, SHA-256 truncation/mismatch, and legacy `.ocmi` v1 roundtrip/hydration.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_envelope_and_v1_errors() -> OlangResult<()> {
    expect_decode_err(b"SHORT", "truncated .ocmi header")?;
    expect_decode_err(b"BADMAGIC!\x00\x01\x02", "invalid .ocmi magic")?;

    let mut trunc_sha = OCMI_V2_MAGIC.to_vec();
    trunc_sha.extend_from_slice(&[0_u8; 10]);
    expect_decode_err(&trunc_sha, "truncated .ocmi SHA-256")?;

    let cmi_v1 = CompiledInterface {
        module_name: String::from("LegacyV1"),
        canonical_signature: String::from("val answer : int\n"),
    };
    let dep_digest = [7_u8; 32];
    let v1_bytes = cmi_v1.encode_bytes_with_assumptions(&[(String::from("DepMod"), dep_digest)]);
    let (dec_v1, dec_assumps) =
        CompiledInterface::decode_bytes_with_assumptions(Path::new("v1.ocmi"), &v1_bytes)?;
    check(
        dec_v1 == cmi_v1 && dec_assumps.len() == 1,
        "legacy v1 assumptions roundtrip",
    )?;
    let plain_v1 = cmi_v1.encode_bytes();
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let hydrated_v1 = RawCmiEnvelope::new(Path::new("v1.ocmi"), &plain_v1)
        .verify_checksum()?
        .verify_assumptions(&mut arena)?
        .hydrate(&mut arena, &mut env)?;
    check(
        hydrated_v1.module_name == "LegacyV1" && env.root_module_sigs().contains_key("LegacyV1"),
        "AssumptionsVerifiedCmi::hydrate legacy v1 fallback",
    )?;

    let mut bad_sha = plain_v1;
    for last in bad_sha.iter_mut().rev().take(1) {
        *last = last.wrapping_add(1);
    }
    expect_decode_err(&bad_sha, "SHA-256 integrity checksum mismatch")?;

    let mut v1_trail = WireBuf::new();
    v1_trail.str("V1");
    v1_trail.str("");
    v1_trail.u32(0);
    v1_trail.u8(99);
    expect_decode_err(&v1_trail.frame(OCMI_MAGIC), "unexpected trailing bytes")
}

/// Verifies `.ocmi` v2 and `.ocmt` v2 truncated fields, forged counts, invalid UTF-8, and trailing bytes.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_v2_and_ocmt_truncation_and_trailing_errors() -> OlangResult<()> {
    let mut v2_trunc_u8 = WireBuf::v2_prefix(0);
    v2_trunc_u8.u32(1);
    v2_trunc_u8.u8(1);
    expect_decode_err(&v2_trunc_u8.frame(OCMI_V2_MAGIC), "truncated binary field")?;

    let mut v2_trunc_u32 = WireBuf::new();
    v2_trunc_u32.u8(0);
    expect_decode_err(&v2_trunc_u32.frame(OCMI_V2_MAGIC), "truncated binary field")?;

    let mut v2_forged = WireBuf::new();
    v2_forged.u32(500);
    expect_decode_err(&v2_forged.frame(OCMI_V2_MAGIC), "exceeds remaining payload")?;

    let mut v2_utf8 = WireBuf::new();
    v2_utf8.u32(2);
    v2_utf8.u8(0xFF);
    v2_utf8.u8(0xFE);
    expect_decode_err(&v2_utf8.frame(OCMI_V2_MAGIC), "invalid UTF-8")?;

    let mut v2_trail = WireBuf::v2_prefix(0);
    v2_trail.zeros(7);
    v2_trail.u32(1);
    v2_trail.empty_struct_sig();
    v2_trail.u8(0xAA);
    expect_decode_err(&v2_trail.frame(OCMI_V2_MAGIC), "unexpected trailing bytes")?;

    let mut ocmt_trail = WireBuf::new();
    ocmt_trail.str("U");
    ocmt_trail.str("u.ml");
    ocmt_trail.str("");
    ocmt_trail.zeros(5);
    ocmt_trail.u8(0xBB);
    check(
        CompiledTypedArtifact::decode_bytes(
            Path::new("trail.ocmt"),
            &ocmt_trail.frame(OCMT_V2_MAGIC),
        )
        .is_err(),
        "trailing bytes in .ocmt v2 must be rejected",
    )
}

/// Exercises invalid wire tags in `read_binary_stamp_entry`, `decode_variance_tag`, and `decode_injectivity_tag`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_wire_stamp_and_decl_tag_errors() -> OlangResult<()> {
    let mut bad_origin = WireBuf::v2_prefix(0);
    bad_origin.u32(1);
    bad_origin.u8(9);
    expect_decode_err(
        &bad_origin.frame(OCMI_V2_MAGIC),
        "invalid stamp origin tag 9",
    )?;

    let mut bad_has_decl = WireBuf::v2_prefix(0);
    bad_has_decl.u32(1);
    bad_has_decl.u8(1);
    bad_has_decl.u8(9);
    expect_decode_err(
        &bad_has_decl.frame(OCMI_V2_MAGIC),
        "invalid stamp.has_decl tag 9",
    )?;

    let mut bad_imm = WireBuf::v2_prefix(0);
    bad_imm.u32(1);
    bad_imm.u8(1);
    bad_imm.u8(0);
    bad_imm.u8(9);
    expect_decode_err(
        &bad_imm.frame(OCMI_V2_MAGIC),
        "invalid immediate_flag tag 9",
    )?;

    let mut bad_cls_var = WireBuf::v2_prefix(0);
    bad_cls_var.u32(1);
    bad_cls_var.u8(1);
    bad_cls_var.u8(0);
    bad_cls_var.u8(0);
    bad_cls_var.u32(0);
    bad_cls_var.u8(9);
    expect_decode_err(
        &bad_cls_var.frame(OCMI_V2_MAGIC),
        "invalid has_cls_var tag 9",
    )?;

    let mut bad_destr = WireBuf::v2_prefix(0);
    bad_destr.u32(1);
    bad_destr.u8(1);
    bad_destr.u8(0);
    bad_destr.u8(0);
    bad_destr.u32(0);
    bad_destr.u8(0);
    bad_destr.u8(9);
    expect_decode_err(
        &bad_destr.frame(OCMI_V2_MAGIC),
        "invalid destructive_alias tag 9",
    )?;

    let mut bad_opt_u32 = WireBuf::v2_prefix(0);
    bad_opt_u32.u32(1);
    bad_opt_u32.u8(1);
    bad_opt_u32.u8(0);
    bad_opt_u32.u8(0);
    bad_opt_u32.u32(0);
    bad_opt_u32.u8(0);
    bad_opt_u32.u8(0);
    bad_opt_u32.u8(2);
    expect_decode_err(&bad_opt_u32.frame(OCMI_V2_MAGIC), "invalid option tag 2")?;

    let mut bad_var = WireBuf::v2_prefix(0);
    bad_var.u32(1);
    bad_var.u8(1);
    bad_var.u8(1);
    bad_var.str("t");
    bad_var.u32(0);
    bad_var.u32(1);
    bad_var.u8(9);
    expect_decode_err(&bad_var.frame(OCMI_V2_MAGIC), "invalid variance tag 9")?;

    let mut bad_inj = WireBuf::v2_prefix(0);
    bad_inj.u32(1);
    bad_inj.u8(1);
    bad_inj.u8(1);
    bad_inj.str("t");
    bad_inj.u32(0);
    bad_inj.u32(0);
    bad_inj.u32(1);
    bad_inj.u8(9);
    expect_decode_err(&bad_inj.frame(OCMI_V2_MAGIC), "invalid injectivity tag 9")
}

/// Exercises `SemTypeKind`, `private_flag`, `unboxed_flag`, `mutable_flag`, `atomic`, `ctor.payload`,
/// and `gadt_flag` invalid wire tags inside a `BinaryTypeDeclInfo`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_wire_type_decl_ctor_and_field_tags() -> OlangResult<()> {
    let decl_head = |kind_tag: u8| -> WireBuf {
        let mut w = WireBuf::v2_prefix(0);
        w.u32(1);
        w.u8(1);
        w.u8(1);
        w.str("t");
        w.zeros(3);
        w.u8(0);
        w.u8(kind_tag);
        w
    };

    expect_decode_err(
        &decl_head(9).frame(OCMI_V2_MAGIC),
        "invalid SemTypeKind tag 9",
    )?;

    let mut bad_priv = decl_head(0);
    bad_priv.u8(9);
    expect_decode_err(&bad_priv.frame(OCMI_V2_MAGIC), "invalid private_flag tag 9")?;

    let mut bad_unbox = decl_head(0);
    bad_unbox.u8(0);
    bad_unbox.u8(9);
    expect_decode_err(
        &bad_unbox.frame(OCMI_V2_MAGIC),
        "invalid unboxed_flag tag 9",
    )?;

    let mut bad_ctor_pay = decl_head(2);
    bad_ctor_pay.u32(1);
    bad_ctor_pay.str("C");
    bad_ctor_pay.u32(0);
    bad_ctor_pay.str("t");
    bad_ctor_pay.zeros(2);
    bad_ctor_pay.u8(9);
    expect_decode_err(
        &bad_ctor_pay.frame(OCMI_V2_MAGIC),
        "invalid ctor payload tag 9",
    )?;

    let mut bad_gadt = decl_head(2);
    bad_gadt.u32(1);
    bad_gadt.str("C");
    bad_gadt.u32(0);
    bad_gadt.str("t");
    bad_gadt.zeros(2);
    bad_gadt.u8(0);
    bad_gadt.u32(0);
    bad_gadt.u8(9);
    expect_decode_err(&bad_gadt.frame(OCMI_V2_MAGIC), "invalid gadt_flag tag 9")?;

    let mut bad_mut = decl_head(3);
    bad_mut.u32(1);
    bad_mut.str("f");
    bad_mut.u32(0);
    bad_mut.str("t");
    bad_mut.zeros(3);
    bad_mut.u8(9);
    expect_decode_err(&bad_mut.frame(OCMI_V2_MAGIC), "invalid mutable_flag tag 9")?;

    let mut bad_atom = decl_head(3);
    bad_atom.u32(1);
    bad_atom.str("f");
    bad_atom.u32(0);
    bad_atom.str("t");
    bad_atom.zeros(3);
    bad_atom.u8(0);
    bad_atom.u8(9);
    expect_decode_err(&bad_atom.frame(OCMI_V2_MAGIC), "invalid atomic flag 9")
}

/// Exercises invalid wire tags across `vars`, `skolems`, `poly_rows`, and `obj_rows`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_wire_var_skolem_and_row_tag_errors() -> OlangResult<()> {
    let mut bad_weak = WireBuf::v2_prefix(0);
    bad_weak.zeros(2);
    bad_weak.u32(1);
    bad_weak.u8(0);
    bad_weak.u32(0);
    bad_weak.u8(9);
    expect_decode_err(&bad_weak.frame(OCMI_V2_MAGIC), "invalid WeakFlag tag 9")?;

    let mut bad_vstate = WireBuf::v2_prefix(0);
    bad_vstate.zeros(2);
    bad_vstate.u32(1);
    bad_vstate.u8(9);
    expect_decode_err(
        &bad_vstate.frame(OCMI_V2_MAGIC),
        "invalid TypeVarState tag 9",
    )?;

    let mut bad_sk = WireBuf::v2_prefix(0);
    bad_sk.zeros(3);
    bad_sk.u32(1);
    bad_sk.str("a");
    bad_sk.u32(0);
    bad_sk.u8(9);
    expect_decode_err(&bad_sk.frame(OCMI_V2_MAGIC), "invalid SkolemOrigin tag 9")?;

    let mut bad_pkind = WireBuf::v2_prefix(0);
    bad_pkind.zeros(4);
    bad_pkind.u32(1);
    bad_pkind.u8(9);
    expect_decode_err(
        &bad_pkind.frame(OCMI_V2_MAGIC),
        "invalid PolyVariantKind tag 9",
    )?;

    let mut bad_pspec = WireBuf::v2_prefix(0);
    bad_pspec.zeros(4);
    bad_pspec.u32(1);
    bad_pspec.u8(0);
    bad_pspec.u32(1);
    bad_pspec.str("A");
    bad_pspec.u8(9);
    expect_decode_err(&bad_pspec.frame(OCMI_V2_MAGIC), "invalid PolyTagSpec tag 9")?;

    let mut bad_pres = WireBuf::v2_prefix(0);
    bad_pres.zeros(4);
    bad_pres.u32(1);
    bad_pres.u8(2);
    bad_pres.u32(1);
    bad_pres.str("A");
    bad_pres.u8(2);
    bad_pres.u8(9);
    expect_decode_err(&bad_pres.frame(OCMI_V2_MAGIC), "invalid PresenceFlag tag 9")?;

    let mut bad_closed = WireBuf::v2_prefix(0);
    bad_closed.zeros(5);
    bad_closed.u32(1);
    bad_closed.u32(0);
    bad_closed.u8(9);
    expect_decode_err(&bad_closed.frame(OCMI_V2_MAGIC), "invalid ClosedFlag tag 9")
}

/// Exercises invalid wire tags inside `read_binary_ty`, `SemSig`, and `FunctorParam`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_wire_ty_and_functor_tag_errors() -> OlangResult<()> {
    let mut bad_prim = WireBuf::v2_prefix(0);
    bad_prim.zeros(6);
    bad_prim.u32(1);
    bad_prim.u8(1);
    bad_prim.u8(99);
    expect_decode_err(&bad_prim.frame(OCMI_V2_MAGIC), "invalid PrimTy tag 99")?;

    let mut bad_opt_str = WireBuf::v2_prefix(0);
    bad_opt_str.zeros(6);
    bad_opt_str.u32(1);
    bad_opt_str.u8(2);
    bad_opt_str.u32(1);
    bad_opt_str.u8(2);
    expect_decode_err(&bad_opt_str.frame(OCMI_V2_MAGIC), "invalid option tag 2")?;

    let mut bad_albl = WireBuf::v2_prefix(0);
    bad_albl.zeros(6);
    bad_albl.u32(1);
    bad_albl.u8(3);
    bad_albl.u8(9);
    expect_decode_err(&bad_albl.frame(OCMI_V2_MAGIC), "invalid arrow label tag 9")?;

    let mut bad_bty = WireBuf::v2_prefix(0);
    bad_bty.zeros(6);
    bad_bty.u32(1);
    bad_bty.u8(99);
    expect_decode_err(&bad_bty.frame(OCMI_V2_MAGIC), "invalid BinaryTy tag 99")?;

    let mut bad_semsig = WireBuf::v2_prefix(0);
    bad_semsig.zeros(7);
    bad_semsig.u32(1);
    bad_semsig.u8(9);
    expect_decode_err(&bad_semsig.frame(OCMI_V2_MAGIC), "invalid SemSig tag 9")?;

    let mut bad_fparam = WireBuf::v2_prefix(0);
    bad_fparam.zeros(7);
    bad_fparam.u32(1);
    bad_fparam.u8(1);
    bad_fparam.u8(9);
    expect_decode_err(
        &bad_fparam.frame(OCMI_V2_MAGIC),
        "invalid FunctorParam tag 9",
    )
}

/// Exercises invalid wire tags inside `read_binary_class`, `ordered_items`, `DynamicSlot`, and `ExternalAllocMode`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_wire_sig_body_item_tag_errors() -> OlangResult<()> {
    let mut bad_virt = WireBuf::v2_prefix(0);
    bad_virt.zeros(7);
    bad_virt.u32(1);
    bad_virt.u8(0);
    bad_virt.zeros(6);
    bad_virt.u32(1);
    bad_virt.str("c");
    bad_virt.u32(0);
    bad_virt.str("c");
    bad_virt.u32(0);
    bad_virt.u8(9);
    expect_decode_err(&bad_virt.frame(OCMI_V2_MAGIC), "invalid VirtualFlag tag 9")?;

    let mut bad_ord = WireBuf::v2_prefix(0);
    bad_ord.zeros(7);
    bad_ord.u32(1);
    bad_ord.u8(0);
    bad_ord.zeros(8);
    bad_ord.u32(1);
    bad_ord.u8(9);
    expect_decode_err(&bad_ord.frame(OCMI_V2_MAGIC), "invalid ordered_item tag 9")?;

    let mut bad_dyn = WireBuf::v2_prefix(0);
    bad_dyn.zeros(7);
    bad_dyn.u32(1);
    bad_dyn.u8(0);
    bad_dyn.zeros(9);
    bad_dyn.u32(1);
    bad_dyn.u8(9);
    expect_decode_err(&bad_dyn.frame(OCMI_V2_MAGIC), "invalid DynamicSlot tag 9")?;

    let mut bad_alloc = WireBuf::v2_prefix(0);
    bad_alloc.zeros(7);
    bad_alloc.u32(1);
    bad_alloc.u8(0);
    bad_alloc.zeros(14);
    bad_alloc.u32(1);
    bad_alloc.str("ext_fn");
    bad_alloc.u32(0);
    bad_alloc.u8(9);
    expect_decode_err(
        &bad_alloc.frame(OCMI_V2_MAGIC),
        "invalid ExternalAllocMode tag 9",
    )
}

/// Runs the complete `.ocmi` v1, `.ocmi` v2, and `.ocmt` v2 malformed envelope and invalid wire tag suite.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn wire_v1_v2_and_ocmt_malformed_envelopes_and_tags() -> OlangResult<()> {
    verify_envelope_and_v1_errors()?;
    verify_v2_and_ocmt_truncation_and_trailing_errors()?;
    verify_wire_stamp_and_decl_tag_errors()?;
    verify_wire_type_decl_ctor_and_field_tags()?;
    verify_wire_var_skolem_and_row_tag_errors()?;
    verify_wire_ty_and_functor_tag_errors()?;
    verify_wire_sig_body_item_tag_errors()
}

/// Builds a valid `.ocmi` v2 envelope containing a single `BinaryTy` (written by `write_ty`) and 1 empty sig.
///
/// # Arguments
/// * `write_ty` - Callback appending one serialized `BinaryTy` to `WireBuf`.
///
/// # Returns
/// Framed `OLANGCMI\x02` byte vector.
fn single_ty_v2_bytes(write_ty: impl FnOnce(&mut WireBuf)) -> Vec<u8> {
    let mut w = WireBuf::v2_prefix(0);
    w.zeros(6);
    w.u32(1);
    write_ty(&mut w);
    w.u32(1);
    w.empty_struct_sig();
    w.frame(OCMI_V2_MAGIC)
}

/// Verifies cyclic and out-of-bounds `BinaryTy` errors plus invalid tuple, arrow, and `ModArrow` labels.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_hydration_cycle_and_label_errors() -> OlangResult<()> {
    let cyc = single_ty_v2_bytes(|w| {
        w.u8(2);
        w.u32(1);
        w.opt_str(None);
        w.u32(0);
    });
    expect_hydrate_err(&cyc, "cyclic direct BinaryTy index 0")?;

    let oob_ty = single_ty_v2_bytes(|w| {
        w.u8(2);
        w.u32(1);
        w.opt_str(None);
        w.u32(99);
    });
    expect_hydrate_err(&oob_ty, "out-of-bounds BinaryTy index 99")?;

    let bad_tlbl = single_ty_v2_bytes(|w| {
        w.u8(2);
        w.u32(1);
        w.opt_str(Some("BadUpper"));
        w.u32(0);
    });
    expect_hydrate_err(&bad_tlbl, "invalid tuple label 'BadUpper'")?;

    let bad_arrow_label = single_ty_v2_bytes(|w| {
        w.u8(3);
        w.u8(1);
        w.str("BadUpper");
        w.u32(0);
        w.u32(0);
    });
    expect_hydrate_err(&bad_arrow_label, "invalid arrow label 'BadUpper'")?;

    let bad_optional_label = single_ty_v2_bytes(|w| {
        w.u8(3);
        w.u8(2);
        w.str("BadUpper");
        w.u32(0);
        w.u32(0);
    });
    expect_hydrate_err(&bad_optional_label, "invalid optional label 'BadUpper'")?;

    let bad_mod_arrow = single_ty_v2_bytes(|w| {
        w.u8(4);
        w.opt_str(Some("lower"));
        w.u32(0);
        w.u32(0);
        w.u32(0);
    });
    expect_hydrate_err(&bad_mod_arrow, "invalid ModArrow param 'lower'")
}

/// Verifies out-of-bounds `var`, `stamp`, `skolem`, `poly_row`, `obj_row`, `sig`, and `lookup_ty` handles.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_hydration_oob_handle_errors() -> OlangResult<()> {
    expect_hydrate_err(
        &single_ty_v2_bytes(|w| {
            w.u8(0);
            w.u32(99);
        }),
        "out-of-bounds var index 99",
    )?;
    expect_hydrate_err(
        &single_ty_v2_bytes(|w| {
            w.u8(5);
            w.u32(99);
            w.str("t");
            w.u32(0);
        }),
        "out-of-bounds stamp index 99",
    )?;
    expect_hydrate_err(
        &single_ty_v2_bytes(|w| {
            w.u8(6);
            w.u32(99);
        }),
        "out-of-bounds skolem index 99",
    )?;
    expect_hydrate_err(
        &single_ty_v2_bytes(|w| {
            w.u8(8);
            w.u32(99);
        }),
        "out-of-bounds poly_row index 99",
    )?;
    expect_hydrate_err(
        &single_ty_v2_bytes(|w| {
            w.u8(9);
            w.u32(99);
        }),
        "out-of-bounds obj_row index 99",
    )?;

    let mut oob_root_sig = WireBuf::v2_prefix(99);
    oob_root_sig.zeros(7);
    oob_root_sig.u32(1);
    oob_root_sig.empty_struct_sig();
    expect_hydrate_err(
        &oob_root_sig.frame(OCMI_V2_MAGIC),
        "out-of-bounds sig index 99",
    )?;

    let mut oob_link_ty = WireBuf::v2_prefix(0);
    oob_link_ty.zeros(2);
    oob_link_ty.u32(1);
    oob_link_ty.u8(1);
    oob_link_ty.u32(99);
    oob_link_ty.zeros(4);
    oob_link_ty.u32(1);
    oob_link_ty.empty_struct_sig();
    expect_hydrate_err(
        &oob_link_ty.frame(OCMI_V2_MAGIC),
        "out-of-bounds ty index 99",
    )
}

/// Verifies invalid functor param, invalid external type tag, and linked `PolyRowState` / `ObjRowState` hydration.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_hydration_functor_ext_tag_and_linked_rows() -> OlangResult<()> {
    let mut bad_fparam = WireBuf::v2_prefix(0);
    bad_fparam.zeros(7);
    bad_fparam.u32(1);
    bad_fparam.u8(1);
    bad_fparam.u8(1);
    bad_fparam.opt_str(Some("bad_lower"));
    bad_fparam.u32(0);
    bad_fparam.u32(0);
    bad_fparam.u32(0);
    expect_hydrate_err(
        &bad_fparam.frame(OCMI_V2_MAGIC),
        "invalid functor param 'bad_lower'",
    )?;

    let mut bad_ext_tag = WireBuf::v2_prefix(0);
    bad_ext_tag.u32(1);
    bad_ext_tag.u8(1);
    bad_ext_tag.u8(1);
    bad_ext_tag.str("t");
    bad_ext_tag.zeros(3);
    bad_ext_tag.opt_u32(None);
    bad_ext_tag.u8(5);
    bad_ext_tag.str("");
    bad_ext_tag.u8(0);
    bad_ext_tag.u8(0);
    bad_ext_tag.opt_u32(None);
    bad_ext_tag.u8(0);
    bad_ext_tag.u32(0);
    bad_ext_tag.u8(0);
    bad_ext_tag.u8(0);
    bad_ext_tag.opt_u32(None);
    bad_ext_tag.zeros(6);
    bad_ext_tag.u32(1);
    bad_ext_tag.empty_struct_sig();
    expect_hydrate_err(
        &bad_ext_tag.frame(OCMI_V2_MAGIC),
        "invalid external type tag ''",
    )?;

    let mut linked_rows = WireBuf::v2_prefix(0);
    linked_rows.zeros(4);
    linked_rows.u32(2);
    for link in [Some(1_u32), None] {
        linked_rows.u8(1);
        linked_rows.u32(0);
        linked_rows.u32(0);
        linked_rows.opt_u32(Some(0));
        linked_rows.opt_u32(link);
        linked_rows.u32(0);
    }
    linked_rows.u32(2);
    for link in [Some(1_u32), None] {
        linked_rows.u32(0);
        linked_rows.u8(1);
        linked_rows.opt_u32(Some(0));
        linked_rows.opt_u32(link);
        linked_rows.u32(0);
    }
    linked_rows.u32(1);
    linked_rows.u8(1);
    linked_rows.u8(3);
    linked_rows.u32(1);
    linked_rows.empty_struct_sig();
    let (_, _, lr_graph) = decode_binary_cmi_v2(
        Path::new("linked_rows.ocmi"),
        &linked_rows.frame(OCMI_V2_MAGIC),
    )?;
    let Some(g) = lr_graph else {
        return check(false, "expected linked_rows graph");
    };
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let _ = g.hydrate_into_arena(Path::new("linked_rows.ocmi"), &mut arena, &mut env)?;
    Ok(())
}

/// Appends one bare stamp entry (no `type_decl`, standard flags) with a custom `origin` encoder.
///
/// # Arguments
/// * `w` - Destination `WireBuf`.
/// * `write_origin` - Callback writing the `BinaryStampOrigin` tag and payload.
fn push_bare_stamp_origin(w: &mut WireBuf, write_origin: impl FnOnce(&mut WireBuf)) {
    write_origin(w);
    w.u8(0);
    w.u8(0);
    w.u32(0);
    w.u8(0);
    w.u8(0);
    w.opt_u32(None);
}

/// Encodes a `.ocmi` v2 graph containing 17 stamp origins covering the full external resolution matrix.
///
/// # Returns
/// Framed `OLANGCMI\x02` byte vector.
fn build_external_matrix_v2_bytes() -> Vec<u8> {
    let mut w = WireBuf::v2_prefix(0);
    w.u32(17);
    push_bare_stamp_origin(&mut w, |b| {
        b.u8(2);
        b.u32(0);
        b.str("t");
    });
    for (mod_path, tname) in [
        (vec!["UnloadedRoot"], "t"),
        (vec!["FuncRoot"], "t"),
        (vec!["FuncRoot", "Sub"], "t"),
        (vec!["StructRoot", "MissingSub"], "t"),
        (vec!["StructRoot"], "missing_ty"),
        (vec!["StructRoot", "InnerSub"], "sub_ty"),
    ] {
        push_bare_stamp_origin(&mut w, |b| {
            b.u8(2);
            b.u32(u32::try_from(mod_path.len()).unwrap_or(0));
            for seg in mod_path {
                b.str(seg);
            }
            b.str(tname);
        });
    }
    for mod_path in [
        vec!["StructRoot"],
        vec!["HiddenRoot"],
        vec!["StructRoot", "InnerSub"],
        vec!["UnloadedMod"],
    ] {
        push_bare_stamp_origin(&mut w, |b| {
            b.u8(3);
            b.u32(u32::try_from(mod_path.len()).unwrap_or(0));
            for seg in mod_path {
                b.str(seg);
            }
        });
    }
    for (root, cname, ktag) in [
        ("UnloadedCls", "c", 0_u8),
        ("FuncRoot", "c", 0_u8),
        ("StructRoot", "live_c", 0_u8),
        ("StructRoot", "missing_c", 0_u8),
        ("StructRoot", "live_ct", 1_u8),
        ("StructRoot", "missing_ct", 1_u8),
    ] {
        push_bare_stamp_origin(&mut w, |b| {
            b.u8(4);
            b.u32(1);
            b.str(root);
            b.str(cname);
            b.u8(ktag);
        });
    }
    w.zeros(6);
    w.u32(1);
    w.empty_struct_sig();
    w.frame(OCMI_V2_MAGIC)
}

/// Exercises every branch of `resolve_external_module_sig` and `resolve_or_mint_stamp` plus OOB/cycle hydration.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn hydration_oob_cycles_row_links_and_external_resolution_matrix() -> OlangResult<()> {
    verify_hydration_cycle_and_label_errors()?;
    verify_hydration_oob_handle_errors()?;
    verify_hydration_functor_ext_tag_and_linked_rows()?;

    let matrix_bytes = build_external_matrix_v2_bytes();
    let (_, _, dec_opt) = decode_binary_cmi_v2(Path::new("matrix.ocmi"), &matrix_bytes)?;
    let Some(graph) = dec_opt else {
        return check(false, "expected matrix graph");
    };

    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    let int_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let sub_ty_st = arena.fresh_stamp();
    let mut sub_body = ModuleSigBody::default();
    sub_body.types.insert(String::from("sub_ty"), sub_ty_st);
    let sub_sig = arena.alloc_sig(SemSig::Structure(Box::new(sub_body)));
    let sub_mod_st = arena.fresh_stamp();

    let mut root_body = ModuleSigBody::default();
    root_body.modules.insert(
        String::from("InnerSub"),
        SigModuleEntry {
            stamp: sub_mod_st,
            sig_id: sub_sig,
        },
    );
    root_body.classes.insert(
        String::from("live_c"),
        minimal_class(arena.fresh_stamp(), "live_c", int_ty),
    );
    root_body.class_types.insert(
        String::from("live_ct"),
        minimal_class(arena.fresh_stamp(), "live_ct", int_ty),
    );
    let root_sig = arena.alloc_sig(SemSig::Structure(Box::new(root_body)));
    let root_mod_st = arena.fresh_stamp();
    env.insert_module("StructRoot", root_mod_st, root_sig, None);

    let func_sig = arena.alloc_sig(SemSig::Functor {
        param: SemFunctorParam::Unit,
        result: sub_sig,
    });
    let func_mod_st = arena.fresh_stamp();
    env.insert_module("FuncRoot", func_mod_st, func_sig, None);

    let hid_mod_st = arena.fresh_stamp();
    env.insert_hidden_module("HiddenRoot", hid_mod_st, sub_sig);

    let _ = graph.hydrate_into_arena(Path::new("matrix.ocmi"), &mut arena, &mut env)?;
    Ok(())
}

/// Exercises `PersistentSigLoader` shadowing, duplicate inner `module_name` files, post-index
/// filesystem fallback (`Visible` + `Hidden`), and demand-hook loading.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn persistent_sig_loader_shadowing_fallback_and_demand_hook() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let dir1 = PathBuf::from("/inc1");
    let dir2 = PathBuf::from("/inc2");
    let missing_dir = PathBuf::from("/does_not_exist");
    let hid = PathBuf::from("/hid");

    let hid_typed = check_interface(
        Path::new("/hid/hiddenDep.mli"),
        "type box_t = int\n",
        &SemaConfig::default(),
        None,
    )?;
    let (_, hid_bytes) = CompiledInterface::encode_v2_from_typed(&hid_typed)?;
    fs.write_bytes(&hid.join("hiddenDep.ocmi"), &hid_bytes)?;

    let user_cfg = SemaConfig {
        include_dirs: vec![hid.clone()],
        ..SemaConfig::default()
    };
    let consumer_typed = check_interface(
        Path::new("/inc1/consumer.mli"),
        "val use_box : HiddenDep.box_t -> int\n",
        &user_cfg,
        Some(&fs),
    )?;
    let (consumer_cmi, consumer_graph) = CompiledInterface::from_typed_module(&consumer_typed)?;
    let no_assump_bytes = consumer_cmi.encode_v2_with_assumptions(&consumer_graph, &[]);
    fs.write_bytes(&dir1.join("consumer.ocmi"), &no_assump_bytes)?;
    fs.write_bytes(&dir1.join("consumer.cmi"), &no_assump_bytes)?;
    fs.write_bytes(&dir2.join("consumer.ocmi"), &no_assump_bytes)?;
    fs.write_bytes(&hid.join("consumer.ocmi"), &no_assump_bytes)?;

    let shared_typed = check_interface(
        Path::new("/inc1/sharedInner.mli"),
        "val k : int\n",
        &SemaConfig::default(),
        None,
    )?;
    let (_, shared_bytes) = CompiledInterface::encode_v2_from_typed(&shared_typed)?;
    fs.write_bytes(&dir1.join("aliasOne.ocmi"), &shared_bytes)?;
    fs.write_bytes(&dir1.join("aliasTwo.ocmi"), &shared_bytes)?;

    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let loaded_n = load_include_ocmi_dirs(
        &[missing_dir, dir1.clone(), dir2],
        &fs,
        &mut arena,
        &mut env,
    )?;
    check(
        loaded_n >= 3,
        "preloaded consumer + duplicate-name alias files",
    )?;

    let mut loader =
        PersistentSigLoader::new(std::slice::from_ref(&dir1), std::slice::from_ref(&hid), &fs)?;
    let mut demand_arena = TypeArena::new();
    let mut demand_env = LexicalEnv::new();
    bootstrap_prelude(&mut demand_arena, &mut demand_env);
    let c_sig1 = loader.load_module("Consumer", &fs, &mut demand_arena, &mut demand_env)?;
    let c_sig2 = loader.load_module("Consumer", &fs, &mut demand_arena, &mut demand_env)?;
    let cached = load_ocmi_module_on_demand(
        "Consumer",
        std::slice::from_ref(&dir1),
        &fs,
        &mut demand_arena,
        &mut demand_env,
    )?;
    check(
        c_sig1.is_some() && c_sig1 == c_sig2 && cached == c_sig1,
        "demand-hook loaded HiddenDep and memoized Consumer in env",
    )?;

    fs.write_bytes(&dir1.join("lateVis.ocmi"), &shared_bytes)?;
    fs.write_bytes(&hid.join("lateHid.ocmi"), &hid_bytes)?;
    check(
        loader
            .find_artifact("LateVis", &fs)
            .is_some_and(|a| a.visibility == CmiVisibility::Visible)
            && loader
                .find_artifact("LateHid", &fs)
                .is_some_and(|a| a.visibility == CmiVisibility::Hidden)
            && loader.find_artifact("NeverCreated", &fs).is_none(),
        "find_artifact post-index Visible, Hidden, and None fallback",
    )
}

/// Exercises `ChecksumVerifiedCmi::verify_assumptions` conflict detection and `register_decoded_cmi`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn typestate_assumptions_conflict_and_register_decoded_cmi() -> OlangResult<()> {
    let shared_typed = check_interface(
        Path::new("/inc1/sharedInner.mli"),
        "val k : int\n",
        &SemaConfig::default(),
        None,
    )?;
    let (shared_cmi, shared_graph) = CompiledInterface::from_typed_module(&shared_typed)?;
    let with_dep =
        shared_cmi.encode_v2_with_assumptions(&shared_graph, &[(String::from("DepA"), [1_u8; 32])]);
    let mut assump_arena = TypeArena::new();
    let _ = RawCmiEnvelope::new(Path::new("s1.ocmi"), &with_dep)
        .verify_checksum()?
        .verify_assumptions(&mut assump_arena)?;

    let conflict_dep =
        shared_cmi.encode_v2_with_assumptions(&shared_graph, &[(String::from("DepA"), [2_u8; 32])]);
    let conflict_res = RawCmiEnvelope::new(Path::new("s2.ocmi"), &conflict_dep)
        .verify_checksum()?
        .verify_assumptions(&mut assump_arena);
    check(
        matches!(
            conflict_res,
            Err(OlangError::InconsistentAssumptions { .. })
        ),
        "conflicting assumption digest must yield InconsistentAssumptions",
    )?;

    let mut self_conflict_arena = TypeArena::new();
    self_conflict_arena.record_cmi_assumption(
        &shared_cmi.module_name,
        &shared_cmi.module_name,
        [0xFF_u8; 32],
        Path::new("pre.ocmi"),
    )?;
    let self_conflict_v2 = RawCmiEnvelope::new(Path::new("s3.ocmi"), &with_dep)
        .verify_checksum()?
        .verify_assumptions(&mut self_conflict_arena);
    let mut conflict_env = LexicalEnv::new();
    let self_conflict_reg = register_decoded_cmi(
        Path::new("reg_conflict.ocmi"),
        &shared_cmi,
        &mut self_conflict_arena,
        &mut conflict_env,
    );
    check(
        self_conflict_v2.is_err() && self_conflict_reg.is_err(),
        "self-digest InconsistentAssumptions on verify_assumptions and register_decoded_cmi",
    )?;

    let mut reg_arena = TypeArena::new();
    let mut reg_env = LexicalEnv::new();
    bootstrap_prelude(&mut reg_arena, &mut reg_env);
    register_decoded_cmi(
        Path::new("reg.ocmi"),
        &shared_cmi,
        &mut reg_arena,
        &mut reg_env,
    )?;
    let _ = emit_verified_cmi(
        &shared_typed,
        Path::new("shared.mli"),
        &SemaConfig::default(),
        None,
    )?;
    check(
        reg_env.root_module_sigs().contains_key("SharedInner"),
        "register_decoded_cmi registered SharedInner",
    )
}

/// Exercises `CompiledTypedArtifact` on `.mli` units, out-of-bounds AST IDs, symbols, `item_docs`, and cursor queries.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn ocmt_v2_mli_oob_ast_ids_scopes_symbols_and_docstrings() -> OlangResult<()> {
    let mli_typed = check_interface(
        Path::new("/proj/iface.mli"),
        "(** Interface doc *)\nval f : int -> int\n",
        &SemaConfig::default(),
        None,
    )?;
    let mli_ocmt =
        CompiledTypedArtifact::from_typed_module(&mli_typed, Path::new("/proj/iface.mli"));
    let mli_round = CompiledTypedArtifact::decode_bytes(
        Path::new("/proj/iface.ocmt"),
        &mli_ocmt.encode_bytes(),
    )?;
    check(
        mli_round == mli_ocmt && mli_round.expr_types.is_empty() && mli_round.pat_types.is_empty(),
        ".mli CompiledTypedArtifact roundtrip with ast_unit == None",
    )?;

    let ml_src = concat!(
        "(** Top doc *)\n",
        "type local_t = int\n",
        "module Sub = struct\n",
        "  let helper v = match Some v with (Some n as p) -> (match p with Some k -> n + k | None -> 0) | None -> 0\n",
        "end\n",
        "let top_val : local_t = Sub.helper 21\n",
    );
    let mut impl_typed = check_implementation(
        Path::new("/proj/impl.ml"),
        ml_src,
        &SemaConfig::default(),
        None,
    )?;
    let int_ty = impl_typed.arena.alloc(Ty::Prim(PrimTy::Int));
    impl_typed.expr_types.insert(ExprId::new(999_999), int_ty);
    impl_typed.pat_types.insert(PatId::new(999_999), int_ty);
    let _ = impl_typed
        .symbols
        .record_def(Namespace::Value, "synthetic_builtin", None, None);

    impl_typed
        .sig_body
        .item_docs
        .insert((0, String::new()), String::from("Floating unit header"));
    impl_typed.sig_body.item_docs.insert(
        (2, String::from("extra_documented")),
        String::from("Spanned item doc"),
    );
    impl_typed.sig_body.item_spans.insert(
        (2, String::from("extra_documented")),
        SourceSpan::from_ordered(ByteOffset::new(4), 12),
    );
    if let Some(existing_doc) = impl_typed.docstrings.first().cloned() {
        impl_typed.sig_body.item_docs.insert(
            (4, existing_doc.item_name.unwrap_or_default()),
            existing_doc.body,
        );
    }

    let ocmt = CompiledTypedArtifact::from_typed_module(&impl_typed, Path::new("/proj/impl.ml"));
    let decoded =
        CompiledTypedArtifact::decode_bytes(Path::new("/proj/impl.ocmt"), &ocmt.encode_bytes())?;
    check(decoded == ocmt, ".ml CompiledTypedArtifact full roundtrip")?;

    let helper_body_off = u64::try_from(ml_src.find("n + k").unwrap_or(0)).unwrap_or(0);
    check(
        decoded.innermost_scope_at(0).is_none()
            && decoded.innermost_scope_at(helper_body_off).is_some()
            && decoded.innermost_scope_at(999_999).is_none()
            && decoded.innermost_expr_type_at(999_999).is_none()
            && decoded.innermost_pat_type_at(999_999).is_none(),
        "innermost_scope_at / expr_type_at / pat_type_at before, inside, and after spans",
    )?;
    check(
        decoded
            .docstrings
            .iter()
            .any(|d| d.item_name.is_none() && d.body == "Floating unit header")
            && decoded.docstrings.iter().any(|d| {
                d.item_name.as_deref() == Some("extra_documented")
                    && d.start_byte == 4
                    && d.end_byte == 16
            }),
        "floating and spanned item_docs extracted into CompiledTypedArtifact",
    )
}
