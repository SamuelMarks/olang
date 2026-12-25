// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Hloml, Oml, dialect registration, and floatarray/stack builder branch coverage.

use mlir_sys::MlirLogicalResult;
use mlir_sys::MlirModule;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_mlir::BuilderFault;
use olang_mlir::DialectsRegistered;
use olang_mlir::HLOML_IRDL_SPEC;
use olang_mlir::MeliorBackend;
use olang_mlir::MlirBackendPort;
use olang_mlir::MlirEngine;
use olang_mlir::Unregistered;
use olang_mlir::VerifiedMlirText;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BlockId;
use olang_mlir::builder::BlockSpec;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::HlomlCmpPred;
use olang_mlir::builder::HlomlFloatBinOp;
use olang_mlir::builder::HlomlIntBinOp;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::LlvmIntBinOp;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleBuilder;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;
use olang_types::paths::MlirSourcePath;
use std::collections::HashSet;

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "mlir_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Generic `Clone` helper avoiding `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned value.
pub(super) fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// C-API stub returning `MlirLogicalResult { value: 0 }` (failure) on the first call.
///
/// # Arguments
/// * `_module` - Ignored `MlirModule` handle.
///
/// # Returns
/// Failure `MlirLogicalResult`.
///
/// # Safety
/// Safe to invoke with any `MlirModule` value as the handle is not dereferenced.
pub(super) const unsafe extern "C" fn always_fail_irdl_loader(
    _module: MlirModule,
) -> MlirLogicalResult {
    MlirLogicalResult { value: 0 }
}

/// Fake [`MlirBackendPort`] failing exclusively on `"oml"` registration to cover second `?` region.
#[derive(Debug, Default)]
pub(super) struct FailOnOmlBackend {
    /// Recorded registered dialects.
    pub(super) dialects: Vec<String>,
}

impl MlirBackendPort for FailOnOmlBackend {
    fn register_irdl_dialect(&mut self, dialect_name: &str, _irdl_source: &str) -> OlangResult<()> {
        if dialect_name == "oml" {
            return Err(OlangError::MlirIrdlRegistration {
                dialect: String::from("oml"),
                reason: String::from("simulated oml failure"),
            });
        }
        self.dialects.push(dialect_name.to_owned());
        Ok(())
    }

    fn parse_and_verify(
        &self,
        _artifact_name: &str,
        mlir_source: &str,
    ) -> OlangResult<VerifiedMlirText> {
        Ok(VerifiedMlirText::new(mlir_source.to_owned()))
    }

    fn build_and_verify_module(
        &self,
        artifact_name: &str,
        _module_spec: &MlirModuleSpec,
    ) -> OlangResult<VerifiedMlirText> {
        Ok(VerifiedMlirText::new(artifact_name.to_owned()))
    }

    fn registered_dialects(&self) -> &[String] {
        &self.dialects
    }
}

/// Exercises real `MeliorBackend` IRDL registration, `hloml`/`oml` verification, and error branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
pub(super) fn melior_engine_registers_dialects_and_verifies_ir() -> OlangResult<()> {
    let u = Unregistered;
    let r = DialectsRegistered;
    check(
        u == clone_val(&u) && r == clone_val(&r) && !format!("{u:?}{r:?}").is_empty(),
        "typestate markers eq/debug",
    )?;
    let vt_a = VerifiedMlirText::new(String::from("module {}"));
    let vt_b = VerifiedMlirText::new(String::from("module { }"));
    check(
        vt_a.as_str() == "module {}"
            && vt_a == clone_val(&vt_a)
            && vt_a != vt_b
            && !format!("{vt_a:?}{:?}", MeliorBackend::default()).is_empty(),
        "VerifiedMlirText & default backend",
    )?;

    let mut parse_err_backend = MeliorBackend::new();
    check(
        parse_err_backend
            .register_irdl_dialect("broken", "not valid mlir {{{")
            .is_err(),
        "broken irdl rejected",
    )?;
    let mut failing_backend = MeliorBackend::with_irdl_loader(always_fail_irdl_loader);
    check(
        MlirEngine::new(&mut failing_backend)
            .register_olang_dialects()
            .is_err(),
        "c-api 0 status rejected",
    )?;

    let mut fail_oml_backend = FailOnOmlBackend::default();
    check(
        fail_oml_backend.parse_and_verify("a", "m")?.as_str() == "m"
            && fail_oml_backend
                .build_and_verify_module("art", &MlirModuleSpec::default())?
                .as_str()
                == "art"
            && fail_oml_backend.registered_dialects().is_empty(),
        "FailOnOmlBackend trait methods",
    )?;
    check(
        MlirEngine::new(&mut fail_oml_backend)
            .register_olang_dialects()
            .is_err(),
        "second dialect registration err region",
    )?;

    let mut real_backend = MeliorBackend::new();
    let _ = MlirEngine::new(&mut real_backend).register_olang_dialects()?;
    let unregistered = MlirEngine::new(&mut real_backend);
    check(!format!("{unregistered:?}").is_empty(), "MlirEngine debug")?;
    let engine = unregistered.register_olang_dialects()?;
    check(
        engine.registered_dialects() == [String::from("hloml"), String::from("oml")],
        "both dialects registered",
    )?;

    let sample_ir = r#"
module {
  func.func @ocaml5_demo(%x: !hloml.int, %ds: !oml.domain_state) -> !oml.value {
    %sum = "hloml.int_add"(%x, %x) : (!hloml.int, !hloml.int) -> !hloml.int
    "oml.poll_safepoint"(%ds) : (!oml.domain_state) -> ()
    %tagged = "oml.tag_int"(%sum) : (!hloml.int) -> !oml.value
    return %tagged : !oml.value
  }
}
"#;
    let path = MlirSourcePath::new("demo.mlir")?;
    let printed = engine.parse_and_verify_module(&path, sample_ir)?;
    check(
        engine.parse_and_verify_stdin(printed.as_str())? == printed,
        "idempotent roundtrip",
    )?;
    let bad_arity = r#"module { func.func @b(%x: !hloml.int) { "hloml.int_add"(%x) : (!hloml.int) -> !hloml.int return } }"#;
    check(
        engine.parse_and_verify_module(&path, bad_arity).is_err()
            && engine.parse_and_verify_stdin("unregistered.op").is_err()
            && !HLOML_IRDL_SPEC.is_empty(),
        "IRDL negative verifier checks",
    )?;
    Ok(())
}

/// Covers 100% of `HlomlType`, `OmlType`, `BuiltinScalarType`, and `MlirType` variants and derives.
///
/// # Errors
/// Returns an [`OlangError`] if any syntax string or derived impl mismatches.
#[test]
pub(super) fn mlir_type_enums_cover_every_variant() -> OlangResult<()> {
    let hloml_tys = [
        HlomlType::Unit,
        HlomlType::Bool,
        HlomlType::Char,
        HlomlType::Int,
        HlomlType::Int32,
        HlomlType::Int64,
        HlomlType::Nativeint,
        HlomlType::Float,
        HlomlType::String,
        HlomlType::Bytes,
        HlomlType::Tuple,
        HlomlType::Record,
        HlomlType::Adt,
        HlomlType::PolyVar,
        HlomlType::Array,
        HlomlType::Iarray,
        HlomlType::FloatArray,
        HlomlType::Closure,
        HlomlType::Module,
        HlomlType::Object,
        HlomlType::Lazy,
        HlomlType::Effect,
        HlomlType::ContDeep,
        HlomlType::ContShallow,
        HlomlType::Domain,
        HlomlType::Atomic,
        HlomlType::AtomicLoc,
        HlomlType::DlsKey,
        HlomlType::Val,
    ];
    let mut seen = HashSet::new();
    for t in hloml_tys {
        let mt = MlirType::Hloml(t);
        check(
            mt == clone_val(&mt)
                && t == clone_val(&t)
                && mt.mlir_syntax().starts_with("!hloml.")
                && MlirType::from_mlir_syntax(mt.mlir_syntax()) == Some(mt)
                && !format!("{mt:?}").is_empty(),
            "HlomlType",
        )?;
        let _ = seen.insert((t, mt));
    }
    check(seen.len() == 29, "all 29 HlomlType variants")?;

    let mut oml_set = HashSet::new();
    for t in [
        OmlType::Value,
        OmlType::Header,
        OmlType::DomainState,
        OmlType::Fiber,
        OmlType::CPtr,
    ] {
        let mt = MlirType::Oml(t);
        check(
            t == clone_val(&t)
                && mt.mlir_syntax().starts_with("!oml.")
                && MlirType::from_mlir_syntax(mt.mlir_syntax()) == Some(mt)
                && !format!("{t:?}").is_empty(),
            "OmlType",
        )?;
        let _ = oml_set.insert(t);
    }
    let mut b_set = HashSet::new();
    for t in [
        BuiltinScalarType::I1,
        BuiltinScalarType::I8,
        BuiltinScalarType::I32,
        BuiltinScalarType::I64,
        BuiltinScalarType::F64,
        BuiltinScalarType::LlvmPtr,
    ] {
        let mt = MlirType::Builtin(t);
        check(
            t == clone_val(&t)
                && !mt.mlir_syntax().is_empty()
                && MlirType::from_mlir_syntax(mt.mlir_syntax()) == Some(mt)
                && !format!("{t:?}").is_empty(),
            "BuiltinScalarType",
        )?;
        let _ = b_set.insert(t);
    }
    check(
        MlirType::from_mlir_syntax(" !hloml.int ") == Some(MlirType::Hloml(HlomlType::Int))
            && MlirType::from_mlir_syntax("!unknown.ty").is_none(),
        "from_mlir_syntax trim and unknown",
    )?;
    check(
        oml_set.len() == 5 && b_set.len() == 6,
        "Oml & Builtin counts",
    )?;
    Ok(())
}

/// Covers 100% of `HlomlIntBinOp`, `HlomlFloatBinOp`, `HlomlCmpPred`, `LlvmIntBinOp`, and helper structs.
///
/// # Errors
/// Returns an [`OlangError`] on mismatch.
#[test]
pub(super) fn mlir_operator_and_attribute_enums_cover_every_variant() -> OlangResult<()> {
    for iop in [
        HlomlIntBinOp::Add,
        HlomlIntBinOp::Sub,
        HlomlIntBinOp::Mul,
        HlomlIntBinOp::Div,
        HlomlIntBinOp::Rem,
        HlomlIntBinOp::And,
        HlomlIntBinOp::Or,
        HlomlIntBinOp::Xor,
        HlomlIntBinOp::Shl,
        HlomlIntBinOp::Lshr,
        HlomlIntBinOp::Ashr,
    ] {
        check(
            iop == clone_val(&iop)
                && iop.op_name().starts_with("hloml.int_")
                && !format!("{iop:?}").is_empty(),
            "HlomlIntBinOp",
        )?;
    }
    for fop in [
        HlomlFloatBinOp::Add,
        HlomlFloatBinOp::Sub,
        HlomlFloatBinOp::Mul,
        HlomlFloatBinOp::Div,
    ] {
        check(
            fop == clone_val(&fop)
                && fop.op_name().starts_with("hloml.float_")
                && !format!("{fop:?}").is_empty(),
            "HlomlFloatBinOp",
        )?;
    }
    for pred in [
        HlomlCmpPred::StructEq,
        HlomlCmpPred::StructNe,
        HlomlCmpPred::PhysEq,
        HlomlCmpPred::PhysNe,
        HlomlCmpPred::Lt,
        HlomlCmpPred::Le,
        HlomlCmpPred::Gt,
        HlomlCmpPred::Ge,
    ] {
        check(
            pred == clone_val(&pred)
                && !pred.as_str().is_empty()
                && !format!("{pred:?}").is_empty(),
            "HlomlCmpPred",
        )?;
    }
    for lop in [
        LlvmIntBinOp::Add,
        LlvmIntBinOp::Sub,
        LlvmIntBinOp::Mul,
        LlvmIntBinOp::Sdiv,
        LlvmIntBinOp::Srem,
        LlvmIntBinOp::And,
        LlvmIntBinOp::Or,
        LlvmIntBinOp::Xor,
        LlvmIntBinOp::Shl,
        LlvmIntBinOp::Lshr,
        LlvmIntBinOp::Ashr,
    ] {
        check(
            lop == clone_val(&lop)
                && lop.op_name().starts_with("llvm.")
                && !format!("{lop:?}").is_empty(),
            "LlvmIntBinOp",
        )?;
    }
    let mut bset = HashSet::new();
    let _ = bset.insert(BlockId::ENTRY);
    let mut vset = HashSet::new();
    let sv = SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Int),
    };
    let _ = vset.insert(clone_val(&sv));
    let attr_a = MlirAttr::I64(1);
    check(
        AttrFlag::Disabled.as_bit_i64() == 0
            && AttrFlag::Enabled.as_bit_i64() == 1
            && AttrFlag::Disabled != clone_val(&AttrFlag::Enabled)
            && SymbolVisibility::Public != clone_val(&SymbolVisibility::Private)
            && BuilderFault::default() == clone_val(&BuilderFault::None)
            && BlockId::new(3).raw() == 3
            && BlockId::ENTRY == clone_val(&BlockId::ENTRY)
            && attr_a == clone_val(&attr_a)
            && !format!(
                "{:?}{:?}{:?}{sv:?}{attr_a:?}",
                AttrFlag::Enabled,
                SymbolVisibility::Private,
                BuilderFault::FailOpBuild
            )
            .is_empty(),
        "flags, BlockId, SsaVal, MlirAttr",
    )?;
    Ok(())
}

/// Emits scalar, aggregate, array, `iarray`, closure, module, and object `hloml` operations into `hb`.
///
/// # Arguments
/// * `hb` - Active [`olang_mlir::builder::HlomlBuilder`].
/// * `poly_in` - Polymorphic `!hloml.val` entry parameter.
///
/// # Returns
/// Pair `(closure_val, record_val, int_val, bool_val)`.
///
/// # Errors
/// Returns an [`OlangError`] on assertion failure.
pub(super) fn populate_hloml_core_ops(
    hb: &mut olang_mlir::builder::HlomlBuilder<'_>,
    poly_in: SsaVal,
) -> OlangResult<(SsaVal, SsaVal, SsaVal, SsaVal)> {
    let u = hb.const_unit();
    let b_t = hb.const_bool(AttrFlag::Enabled);
    let b_f = hb.const_bool(AttrFlag::Disabled);
    let ch = hb.const_char(b'A');
    let i0 = hb.const_int(0);
    let i1 = hb.const_int(7);
    let f0 = hb.const_float(1.5);
    let s0 = hb.const_string("olang");
    let b32 = hb.box_int32(32);
    let b64 = hb.box_int64(64);
    let bnat = hb.box_nativeint(128);

    let already_val = hb.ensure_val(poly_in);
    let coerced_self = hb.coerce_to(i1, MlirType::Hloml(HlomlType::Int));
    let coerced_val = hb.coerce_to(coerced_self, MlirType::Hloml(HlomlType::Val));
    let unboxed_int = hb.coerce_to(already_val, MlirType::Hloml(HlomlType::Int));
    check(hb.homogenize_variadic(&[]).is_empty(), "empty homogenize")?;

    let add = hb.int_binop(HlomlIntBinOp::Add, i1, unboxed_int);
    let neg = hb.int_neg(add);
    let fadd = hb.float_binop(HlomlFloatBinOp::Add, f0, f0);
    let fneg = hb.float_neg(fadd);
    let eq_same = hb.cmp(HlomlCmpPred::StructEq, neg, i0);
    let eq_hetero = hb.cmp(HlomlCmpPred::PhysNe, b_t, b_f);
    let _ = hb.cmp(HlomlCmpPred::StructNe, s0, coerced_val);

    let tup_homo = hb.construct_tuple(&[i0, i1]);
    let tup_hetero = hb.construct_tuple(&[b32, b64, bnat, u]);
    let adt = hb.construct_adt(i0, &[tup_homo, tup_hetero]);
    let _ = hb.read_tag(adt);
    let _ = hb.read_exn_tag(adt);
    let rec_init = hb.construct_record(&[i1, fneg]);
    let rec_upd = hb.record_with_update(rec_init, &[0], &[i0]);
    let f_proj = hb.project_field(rec_upd, i0, MlirType::Hloml(HlomlType::Int));
    let _ = hb.mutate_field(rec_upd, i0, f_proj);

    let pv0 = hb.poly_var_make(i0, None);
    let pv1 = hb.poly_var_make(i1, Some(s0));
    let _ = hb.poly_var_hash(pv0);
    let _ = hb.poly_var_hash(pv1);

    let arr = hb.construct_array(&[i0, i1]);
    let iarr = hb.construct_iarray(&[i0, i1]);
    let farr = hb.construct_float_array(&[f0, fneg]);
    let _ = hb.array_len(arr);
    let _ = hb.array_len(iarr);
    let _ = hb.array_len(farr);
    let _ = hb.array_len(poly_in);
    let got = hb.array_get(iarr, i0, MlirType::Hloml(HlomlType::Int));
    let _ = hb.array_set(arr, i0, got);
    let _ = hb.array_set(farr, i0, f0);

    let cl = hb.make_closure("ext_helper", 1, &[i0]);
    let group_fns = hb.make_rec_closures(&[String::from("ext_helper")], &[i1]);
    let group_first = group_fns.first().copied().unwrap_or(cl);
    let app = hb.apply(group_first, &[got], MlirType::Hloml(HlomlType::Int));
    let m = hb.pack_module(&[app]);
    let _ = hb.unpack_module(m, i0, MlirType::Hloml(HlomlType::Int));
    let _ = hb.apply_functor(m, m);

    let obj = hb.make_object("pt", &[cl, i0]);
    let _ = hb.method_lookup(obj, i0);
    let _ = hb.send_method(obj, i0, &[i1], MlirType::Hloml(HlomlType::Int));
    let _ = hb.clone_object(obj);
    let _ = hb.switch_int(i0, &[0, 1]);
    let _ = hb.switch_int(eq_same, &[0, 1]);
    let _ = hb.switch_int(ch, &[65]);
    let _ = hb.switch_int(poly_in, &[0]);
    Ok((cl, rec_upd, i0, eq_hetero))
}

/// Emits effect, domain, atomic, `Atomic.Loc`, DLS, `try_region`, and `external_call` ops into `hb`.
///
/// # Arguments
/// * `hb` - Active [`olang_mlir::builder::HlomlBuilder`].
/// * `cl` - `!hloml.closure` operand.
/// * `rec_upd` - `!hloml.record` operand.
/// * `i0` - `!hloml.int` operand.
/// * `poly_in` - `!hloml.val` operand.
/// * `k_deep` - `!hloml.cont_deep` operand.
///
/// # Returns
/// `!hloml.int` result of `external_call`.
pub(super) fn populate_hloml_concurrency_ops(
    hb: &mut olang_mlir::builder::HlomlBuilder<'_>,
    cl: SsaVal,
    rec_upd: SsaVal,
    i0: SsaVal,
    poly_in: SsaVal,
    k_deep: SsaVal,
) -> SsaVal {
    let u = hb.const_unit();
    let exn = hb.make_exn("Exit", &[]);
    let lz = hb.make_lazy(cl);
    let _ = hb.force_lazy(lz, MlirType::Hloml(HlomlType::Int));
    let eff = hb.effect_new("Ping", &[i0]);
    let _ = hb.perform(eff, MlirType::Hloml(HlomlType::Int));
    let _ = hb.match_with_deep(cl, u, cl, cl, cl, MlirType::Hloml(HlomlType::Int));
    let k_sh = hb.fiber_shallow(cl);
    let _ = hb.continue_deep(k_deep, i0, MlirType::Hloml(HlomlType::Int));
    let _ = hb.discontinue_deep(k_deep, exn, MlirType::Hloml(HlomlType::Int));
    let _ = hb.continue_with_shallow(k_sh, i0, cl, cl, cl, MlirType::Hloml(HlomlType::Int));
    let dom = hb.domain_spawn(cl);
    let _ = hb.domain_join(dom, MlirType::Hloml(HlomlType::Int));
    let cell = hb.atomic_make(i0);
    let _ = hb.atomic_get(cell, MlirType::Hloml(HlomlType::Int));
    let _ = hb.atomic_set(cell, i0);
    let _ = hb.atomic_exchange(cell, i0, MlirType::Hloml(HlomlType::Int));
    let _ = hb.atomic_cas(cell, i0, i0);
    let _ = hb.atomic_fetch_add(cell, i0);
    let loc = hb.atomic_field_loc(rec_upd, i0);
    let _ = hb.atomic_loc_get(loc, MlirType::Hloml(HlomlType::Int));
    let _ = hb.atomic_loc_set(loc, i0);
    let _ = hb.atomic_loc_exchange(loc, i0, MlirType::Hloml(HlomlType::Int));
    let _ = hb.atomic_loc_cas(loc, i0, i0);
    let _ = hb.atomic_loc_faa(loc, i0);
    let _ = hb.dls_get(poly_in, MlirType::Hloml(HlomlType::Int));
    let _ = hb.dls_set(poly_in, i0);
    let tok_try = hb.push_try_trap();
    let _ = hb.try_trap_caught(tok_try);
    hb.pop_try_trap(tok_try);
    let _ = hb.caught_exn();
    let tried = hb.try_region(cl, cl, MlirType::Hloml(HlomlType::Int));
    hb.external_call(
        "caml_stub",
        AttrFlag::Enabled,
        &[tried],
        MlirType::Hloml(HlomlType::Int),
    )
}

/// Exercises `HlomlBuilder` across effects, domains, atomics, `Atomic.Loc`, CFG blocks, and LLVM 23 verification.
///
/// # Errors
/// Returns an [`OlangError`] on MLIR construction or verification failure.
#[test]
pub(super) fn hloml_builder_constructs_and_verifies_complete_module() -> OlangResult<()> {
    let mut mb = MlirModuleBuilder::default();
    check(!format!("{mb:?}").is_empty(), "MlirModuleBuilder debug")?;
    mb = MlirModuleBuilder::new();
    mb.declare_external_func(
        "ext_helper",
        &[MlirType::Hloml(HlomlType::Int)],
        &[MlirType::Hloml(HlomlType::Int)],
    );

    let mut fb = FunctionBuilder::new(
        "hloml_all_ops",
        SymbolVisibility::Public,
        &[
            MlirType::Hloml(HlomlType::Val),
            MlirType::Hloml(HlomlType::ContDeep),
        ],
        &[MlirType::Hloml(HlomlType::Int)],
    );
    check(
        fb.current_block() == BlockId::ENTRY
            && fb.switch_to_block(BlockId::new(99)).is_err()
            && !format!("{fb:?}").is_empty(),
        "FunctionBuilder entry & out-of-bounds block check",
    )?;
    let poly_in = fb.entry_args().first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Val),
    });
    let k_deep = fb.entry_args().get(1).copied().unwrap_or(SsaVal {
        id: 1,
        ty: MlirType::Hloml(HlomlType::ContDeep),
    });
    let (then_blk, then_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Int)]);
    let (else_blk, else_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Int)]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Hloml(HlomlType::Int)]);

    let (pred_i1, ext) = {
        let mut hb = fb.hloml();
        check(!format!("{hb:?}").is_empty(), "HlomlBuilder debug")?;
        let (cl, rec_upd, i0, eq_hetero) = populate_hloml_core_ops(&mut hb, poly_in)?;
        let ext_res = populate_hloml_concurrency_ops(&mut hb, cl, rec_upd, i0, poly_in, k_deep);
        (hb.bool_to_i1(eq_hetero), ext_res)
    };

    let called = fb.func_call("ext_helper", &[ext], MlirType::Hloml(HlomlType::Int));
    fb.cf_cond_br(pred_i1, then_blk, &[called], else_blk, &[called]);
    fb.switch_to_block(then_blk)?;
    fb.cf_br(join_blk, &then_args);
    fb.switch_to_block(else_blk)?;
    let raised = {
        let mut hb = fb.hloml();
        let exn = hb.make_exn("Fail", &else_args);
        hb.raise(exn, MlirType::Hloml(HlomlType::Int))
    };
    fb.cf_br(join_blk, &[raised]);
    fb.switch_to_block(join_blk)?;
    fb.func_return(&join_args);

    let finished_fn = fb.finish();
    check(
        finished_fn == clone_val(&finished_fn),
        "FunctionSpec clone/eq",
    )?;
    mb.add_function(finished_fn);
    let mod_spec = mb.finish();
    check(mod_spec == clone_val(&mod_spec), "MlirModuleSpec clone/eq")?;

    let mut backend = MeliorBackend::new();
    let engine = MlirEngine::new(&mut backend).register_olang_dialects()?;
    let verified = engine.build_and_verify_module("hloml_all.mlir", &mod_spec)?;
    check(
        verified.as_str().contains("hloml.atomic_field_loc")
            && verified.as_str().contains("hloml.try_region"),
        "built HLOML module verified",
    )?;
    Ok(())
}

/// Exercises `OmlBuilder` and `LlvmDialectBuilder` against live LLVM/MLIR 23 verification.
///
/// # Errors
/// Returns an [`OlangError`] on build or verification failure.
#[test]
pub(super) fn oml_and_llvm_builders_verify_cleanly() -> OlangResult<()> {
    let mut mb = MlirModuleBuilder::new();
    let mut fb_oml = FunctionBuilder::new(
        "oml_all_ops",
        SymbolVisibility::Private,
        &[
            MlirType::Oml(OmlType::DomainState),
            MlirType::Oml(OmlType::CPtr),
        ],
        &[MlirType::Oml(OmlType::Value)],
    );
    let ds = fb_oml.entry_args().first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: MlirType::Oml(OmlType::DomainState),
    });
    let code_ptr = fb_oml.entry_args().get(1).copied().unwrap_or(SsaVal {
        id: 1,
        ty: MlirType::Oml(OmlType::CPtr),
    });
    let idx = fb_oml.arith_const_i64(0);
    let wosize = fb_oml.arith_const_i64(2);
    let out_oml = {
        let mut ob = fb_oml.oml();
        check(!format!("{ob:?}").is_empty(), "OmlBuilder debug")?;
        ob.poll_safepoint(ds);
        let tagged = ob.tag_int(idx);
        let untagged = ob.untag_int(tagged);
        let _ = ob.is_immediate(tagged);
        let _ = ob.is_block(tagged);
        let hdr = ob.make_header(wosize, idx);
        let blk = ob.alloc_small(ds, hdr);
        ob.store_init(blk, idx, tagged);
        let loaded = ob.load_field(blk, idx);
        ob.caml_modify(ds, blk, idx, loaded);
        let afl = ob.atomic_field_load_acq(blk, idx);
        ob.atomic_field_store_rel(ds, blk, idx, afl);
        let cl = ob.alloc_closure(ds, hdr, code_ptr, untagged, &[afl]);
        let app = ob.apply_closure(ds, cl, &[afl]);
        let dir = ob.direct_call(ds, "oml_all_ops", &[app]);
        let trap = ob.push_exn_trap(ds);
        ob.frametable_anchor(&[dir]);
        ob.pop_exn_trap(ds, trap);
        let itrap = ob.push_inline_exn_trap(ds);
        ob.pop_inline_exn_trap(ds, itrap);
        let _ = ob.caught_exn(ds);
        let _ = ob.raise_value(ds, dir);
        dir
    };
    fb_oml.func_return(&[out_oml]);
    let non_empty_rehydrated = FunctionBuilder::from_spec(fb_oml.finish(), BlockId::ENTRY);
    check(
        non_empty_rehydrated.entry_args().len() == 2,
        "from_spec non-empty blocks",
    )?;
    mb.add_function(non_empty_rehydrated.finish());

    let mut fb_llvm = FunctionBuilder::new(
        "llvm_all_ops",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Builtin(BuiltinScalarType::I64)],
    );
    let out_llvm = {
        let mut lb = fb_llvm.llvm();
        check(!format!("{lb:?}").is_empty(), "LlvmDialectBuilder debug")?;
        let c1 = lb.const_i64(40);
        let c2 = lb.const_i64(2);
        let sum = lb.int_binop(LlvmIntBinOp::Add, c1, c2);
        let np = lb.null_ptr();
        let p = lb.inttoptr(sum);
        let w1 = lb.ptrtoint(p);
        let w2 = lb.ptrtoint(np);
        lb.int_binop(LlvmIntBinOp::Add, w1, w2)
    };
    fb_llvm.func_return(&[out_llvm]);
    mb.add_function(fb_llvm.finish());

    let mod_spec = mb.finish();
    let mut backend = MeliorBackend::new();
    check(
        backend
            .build_and_verify_module("unreg.mlir", &mod_spec)
            .is_err(),
        "unregistered dialect type parse fails",
    )?;
    backend.register_irdl_dialect("hloml", HLOML_IRDL_SPEC)?;
    backend.register_irdl_dialect("oml", olang_mlir::OML_IRDL_SPEC)?;
    let verified = backend.build_and_verify_module("oml_llvm.mlir", &mod_spec)?;
    check(
        verified.as_str().contains("oml.alloc_closure")
            && verified.as_str().contains("llvm.inttoptr"),
        "OML and LLVM dialect ops verified",
    )?;
    Ok(())
}

/// Covers deterministic `BuilderFault` modes and malformed `MlirModuleSpec` rejection paths.
///
/// # Errors
/// Returns an [`OlangError`] if any expected error fails to trigger.
#[test]
pub(super) fn builder_fault_injection_and_malformed_specs_cover_all_error_paths() -> OlangResult<()>
{
    let mut mb = MlirModuleBuilder::new();
    let mut fb = FunctionBuilder::new(
        "simple",
        SymbolVisibility::Public,
        &[MlirType::Hloml(HlomlType::Int)],
        &[MlirType::Hloml(HlomlType::Int)],
    );
    let a0 = fb.entry_args().first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Int),
    });
    let sum = fb.hloml().int_binop(HlomlIntBinOp::Add, a0, a0);
    fb.func_return(&[sum]);
    mb.add_function(fb.finish());
    let valid_spec = mb.finish();

    let mut backend = MeliorBackend::new();
    backend.register_irdl_dialect("hloml", HLOML_IRDL_SPEC)?;
    backend.register_irdl_dialect("oml", olang_mlir::OML_IRDL_SPEC)?;

    for fault in [
        BuilderFault::FailTypeParse,
        BuilderFault::FailOpBuild,
        BuilderFault::FailValExtract,
        BuilderFault::FailModuleVerify,
    ] {
        backend.set_builder_fault(fault);
        check(
            backend
                .build_and_verify_module("fault", &valid_spec)
                .is_err(),
            "fault injection rejected",
        )?;
    }
    backend.set_builder_fault(BuilderFault::None);

    let mut empty_rehydrated = FunctionBuilder::from_spec(
        FunctionSpec {
            debug: olang_mlir::builder::FunctionDebugInfo::empty(),
            sym_name: String::from("empty"),
            visibility: SymbolVisibility::Public,
            arg_types: Vec::new(),
            ret_types: Vec::new(),
            blocks: Vec::new(),
            num_ssa_vals: 0,
        },
        BlockId::ENTRY,
    );
    empty_rehydrated.func_return(&[]);
    check(empty_rehydrated.entry_args().is_empty(), "empty from_spec")?;

    for bad_op in [
        OpKind::FuncReturn {
            operands: vec![SsaVal {
                id: 42,
                ty: MlirType::Builtin(BuiltinScalarType::I64),
            }],
        },
        OpKind::CfBr {
            dest: BlockId::new(9),
            args: Vec::new(),
        },
        OpKind::Generic {
            op_name: String::from("hloml.int_add"),
            operands: Vec::new(),
            results: Vec::new(),
            attrs: Vec::new(),
        },
    ] {
        let bad_mod = MlirModuleSpec {
            functions: vec![FunctionSpec {
                debug: olang_mlir::builder::FunctionDebugInfo::empty(),
                sym_name: String::from("bad"),
                visibility: SymbolVisibility::Public,
                arg_types: Vec::new(),
                ret_types: Vec::new(),
                blocks: vec![BlockSpec {
                    args: Vec::new(),
                    ops: vec![bad_op],
                }],
                num_ssa_vals: 0,
            }],
        };
        check(
            backend.build_and_verify_module("bad", &bad_mod).is_err(),
            "malformed OpKind rejected",
        )?;
    }
    Ok(())
}

/// Verifies `HlomlBuilder::direct_call` construction and IRDL verification.
///
/// # Errors
/// Returns an [`OlangError`] on MLIR registration or verification failure.
#[test]
pub(super) fn direct_call_builder_and_irdl_verification_covered() -> OlangResult<()> {
    let mut backend = MeliorBackend::new();
    backend.register_irdl_dialect("hloml", HLOML_IRDL_SPEC)?;
    let mut dc_mod = MlirModuleBuilder::new();
    let mut fb = FunctionBuilder::new(
        "call_ext",
        SymbolVisibility::Public,
        &[MlirType::Hloml(HlomlType::Val)],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let arg0 = fb.entry_args().first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Val),
    });
    let res = fb.hloml().direct_call(
        "Hashtbl__find_opt",
        &[arg0],
        MlirType::Hloml(HlomlType::Val),
    );
    fb.func_return(&[res]);
    dc_mod.add_function(fb.finish());
    let dc_verified = backend.build_and_verify_module("direct_call", &dc_mod.finish())?;
    check(
        dc_verified.as_str().contains("hloml.direct_call")
            && dc_verified.as_str().contains("@Hashtbl__find_opt"),
        "hloml.direct_call verified by IRDL",
    )?;

    let mut llvm_fb = FunctionBuilder::new(
        "llvm_ext_ops",
        SymbolVisibility::Public,
        &[MlirType::Builtin(BuiltinScalarType::I64)],
        &[MlirType::Builtin(BuiltinScalarType::I64)],
    );
    let c32 = llvm_fb.llvm().const_i32(7);
    let _cf = llvm_fb.llvm().const_f64(2.5);
    let _gptr = llvm_fb.llvm().addressof("some_global_sym");
    let z64 = llvm_fb.llvm().zext_i64(c32);
    let s64 = llvm_fb.llvm().sext_i64(c32);
    let t32 = llvm_fb.llvm().trunc_i32(s64);
    let out64 = llvm_fb.llvm().zext_i64(t32);
    let sum64 = llvm_fb.llvm().int_binop(LlvmIntBinOp::Add, z64, out64);
    llvm_fb.func_return(&[sum64]);
    let spec = llvm_fb.finish();
    check(
        spec.blocks.len() == 1 && spec.num_ssa_vals >= 7,
        "LlvmDialectBuilder extended scalar/global helpers",
    )
}

/// C-API verifier stub returning `false` to exercise [`LlvmDialectBuilder::with_verifier`] failure seam.
///
/// # Arguments
/// * `_op` - Ignored `MlirOperation` handle.
///
/// # Returns
/// `false` unconditionally.
///
/// # Safety
/// Safe to invoke with any `MlirOperation` handle as it is not dereferenced.
pub(super) const unsafe extern "C" fn always_fail_llvm_verifier(
    _op: mlir_sys::MlirOperation,
) -> bool {
    false
}

/// Verifies `Clone`, `Copy`, `Debug`, `PartialEq`, `Eq`, and `Hash` across distinct slice items.
///
/// # Arguments
/// * `items` - Distinct values of `T`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if any trait invariant fails.
pub(super) fn check_copy_eq_hash_slice<T: Copy + Clone + std::fmt::Debug + Eq + std::hash::Hash>(
    items: &[T],
) -> OlangResult<()> {
    use std::hash::Hasher as _;
    let mut set = HashSet::new();
    for (idx, &v) in items.iter().enumerate() {
        let cp = v;
        let cl = clone_val(&v);
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        v.hash(&mut hasher);
        let _ = hasher.finish();
        let _ = set.insert(v);
        check(
            cp == v && cl == v && !format!("{v:?}").is_empty(),
            "copy/clone/debug/eq",
        )?;
        for (other_idx, &ov) in items.iter().enumerate() {
            if idx != other_idx {
                check(v != ov, "distinct items ne")?;
            }
        }
    }
    check(set.len() == items.len(), "hash set cardinality")
}

/// Verifies `Display` and `from_mlir_syntax` roundtripping for all 29 [`HlomlType`] variants.
///
/// # Errors
/// Returns an [`OlangError`] if any variant fails roundtripping.
pub(super) fn verify_hloml_type_display_and_parse() -> OlangResult<()> {
    let all_hloml_tys = [
        HlomlType::Unit,
        HlomlType::Bool,
        HlomlType::Char,
        HlomlType::Int,
        HlomlType::Int32,
        HlomlType::Int64,
        HlomlType::Nativeint,
        HlomlType::Float,
        HlomlType::String,
        HlomlType::Bytes,
        HlomlType::Tuple,
        HlomlType::Record,
        HlomlType::Adt,
        HlomlType::PolyVar,
        HlomlType::Array,
        HlomlType::Iarray,
        HlomlType::FloatArray,
        HlomlType::Closure,
        HlomlType::Module,
        HlomlType::Object,
        HlomlType::Lazy,
        HlomlType::Effect,
        HlomlType::ContDeep,
        HlomlType::ContShallow,
        HlomlType::Domain,
        HlomlType::Atomic,
        HlomlType::AtomicLoc,
        HlomlType::DlsKey,
        HlomlType::Val,
    ];
    for &ht in &all_hloml_tys {
        let formatted = ht.to_string();
        check(
            formatted == ht.mlir_syntax() && HlomlType::from_mlir_syntax(&formatted) == Some(ht),
            "HlomlType Display and from_mlir_syntax roundtrip",
        )?;
    }
    check(
        HlomlType::FloatArray.to_string() == "!hloml.float_array"
            && HlomlType::from_mlir_syntax("!hloml.unknown").is_none(),
        "HlomlType FloatArray syntax and unknown None",
    )
}

/// Builds an [`MlirModuleBuilder`] module exercising Wave 00A `hloml` and `oml` float-array and stack ops.
///
/// # Returns
/// Assembled [`MlirModuleSpec`].
pub(super) fn build_wave_00a_hloml_and_oml_spec() -> MlirModuleSpec {
    use olang_mlir::builder::{HlomlOpBuilder, OmlOpBuilder};
    use olang_types::BoundsCheckMode;

    let mut mb = MlirModuleBuilder::new();
    let mut fb_h = FunctionBuilder::new(
        "hloml_00a_ops",
        SymbolVisibility::Public,
        &[
            MlirType::Hloml(HlomlType::Int),
            MlirType::Hloml(HlomlType::Float),
        ],
        &[MlirType::Hloml(HlomlType::Float)],
    );
    let n_arg = fb_h.entry_args().first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Int),
    });
    let f_arg = fb_h.entry_args().get(1).copied().unwrap_or(SsaVal {
        id: 1,
        ty: MlirType::Hloml(HlomlType::Float),
    });
    let hb: &mut HlomlOpBuilder<'_> = &mut fb_h.hloml();
    let farr = hb.float_array_alloc(n_arg, f_arg);
    let flen = hb.float_array_len(farr);
    let _u = hb.float_array_set(farr, flen, f_arg, BoundsCheckMode::Checked);
    let fgot = hb.float_array_get(farr, n_arg, BoundsCheckMode::ProvablyInBounds);
    let _fgot2 = hb.float_array_get(farr, n_arg, BoundsCheckMode::ExplicitUnsafe);
    let stup = hb.stack_construct_tuple(&[n_arg, flen]);
    let _sadt = hb.stack_construct_adt(n_arg, &[stup]);
    fb_h.func_return(&[fgot]);
    mb.add_function(fb_h.finish());

    let mut fb_o = FunctionBuilder::new(
        "oml_00a_ops",
        SymbolVisibility::Public,
        &[
            MlirType::Oml(OmlType::DomainState),
            MlirType::Builtin(BuiltinScalarType::I64),
            MlirType::Builtin(BuiltinScalarType::F64),
        ],
        &[MlirType::Builtin(BuiltinScalarType::F64)],
    );
    let ds = fb_o.entry_args().first().copied().unwrap_or(SsaVal {
        id: 0,
        ty: MlirType::Oml(OmlType::DomainState),
    });
    let idx64 = fb_o.entry_args().get(1).copied().unwrap_or(SsaVal {
        id: 1,
        ty: MlirType::Builtin(BuiltinScalarType::I64),
    });
    let val64 = fb_o.entry_args().get(2).copied().unwrap_or(SsaVal {
        id: 2,
        ty: MlirType::Builtin(BuiltinScalarType::F64),
    });
    let ob: &mut OmlOpBuilder<'_> = &mut fb_o.oml();
    let hdr = ob.make_header(idx64, idx64);
    let sblk = ob.alloc_stack_block(hdr);
    let darr = ob.alloc_double_array(ds, idx64);
    ob.float_array_set(darr, idx64, val64, BoundsCheckMode::Checked);
    let elem = ob.float_array_get(darr, idx64, BoundsCheckMode::ProvablyInBounds);
    ob.store_init(sblk, idx64, darr);
    fb_o.func_return(&[elem]);
    mb.add_function(fb_o.finish());
    mb.finish()
}

/// Exercises Wave 00A `HlomlType`, `HlomlOpBuilder`, and `OmlOpBuilder` float-array and stack-alloc ops.
///
/// # Errors
/// Returns an [`OlangError`] if IRDL verification or type roundtripping fails.
#[test]
pub(super) fn wave_00a_hloml_and_oml_float_array_and_stack_builders_covered() -> OlangResult<()> {
    verify_hloml_type_display_and_parse()?;

    let mut session = olang_mlir::PersistentMlirSession::default();
    check(
        session.irdl_state() == olang_mlir::IrdlLoadState::Unloaded
            && !format!("{session:?}").is_empty(),
        "PersistentMlirSession starts Unloaded",
    )?;

    let spec = build_wave_00a_hloml_and_oml_spec();
    let mut backend = MeliorBackend::new();
    backend.register_irdl_dialect("hloml", HLOML_IRDL_SPEC)?;
    backend.register_irdl_dialect("oml", olang_mlir::OML_IRDL_SPEC)?;
    let verified = backend.build_and_verify_module("wave_00a_ops.mlir", &spec)?;
    let reparsed = session.parse_and_verify_with_irdl("wave_00a_ops.mlir", verified.as_str())?;
    session.ensure_irdl_loaded()?;
    check(
        session.irdl_state() == olang_mlir::IrdlLoadState::Loaded
            && reparsed.as_str().contains("hloml.float_array_alloc")
            && reparsed.as_str().contains("hloml.stack_construct_adt")
            && reparsed.as_str().contains("oml.alloc_stack_block"),
        "PersistentMlirSession lazy IRDL verification succeeded",
    )?;
    check(
        session
            .parse_and_verify_with_irdl("bad.mlir", "not valid mlir {{{")
            .is_err(),
        "PersistentMlirSession rejects malformed MLIR",
    )?;

    let mut bad_parse_session = olang_mlir::PersistentMlirSession::new();
    check(
        bad_parse_session
            .ensure_irdl_loaded_with_specs("invalid {{{", olang_mlir::OML_IRDL_SPEC)
            .is_err(),
        "PersistentMlirSession rejects invalid IRDL syntax",
    )?;

    let mut bad_load_session =
        olang_mlir::PersistentMlirSession::with_irdl_loader(always_fail_irdl_loader);
    check(
        bad_load_session.ensure_irdl_loaded().is_err(),
        "PersistentMlirSession surfaces mlirLoadIRDLDialects failure",
    )?;

    check_copy_eq_hash_slice(&[
        olang_mlir::IrdlLoadState::Unloaded,
        olang_mlir::IrdlLoadState::Loaded,
    ])
}
