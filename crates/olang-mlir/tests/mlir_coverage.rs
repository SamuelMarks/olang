// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, region, and branch coverage for `olang-mlir`.

use std::collections::HashSet;

use mlir_sys::{MlirLogicalResult, MlirModule};
use olang_error::{OlangError, OlangResult};
use olang_mlir::{
    BuilderFault, DialectsRegistered, HLOML_IRDL_SPEC, MeliorBackend, MlirBackendPort, MlirEngine,
    Unregistered, VerifiedMlirText,
    builder::{
        AttrFlag, BlockId, BlockSpec, BuiltinScalarType, FunctionBuilder, FunctionSpec,
        HlomlCmpPred, HlomlFloatBinOp, HlomlIntBinOp, HlomlType, LlvmIntBinOp, MlirAttr,
        MlirModuleBuilder, MlirModuleSpec, MlirType, OmlType, OpKind, SsaVal, SymbolVisibility,
    },
};
use olang_types::paths::MlirSourcePath;

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
fn clone_val<T: Clone>(val: &T) -> T {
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
const unsafe extern "C" fn always_fail_irdl_loader(_module: MlirModule) -> MlirLogicalResult {
    MlirLogicalResult { value: 0 }
}

/// Fake [`MlirBackendPort`] failing exclusively on `"oml"` registration to cover second `?` region.
#[derive(Debug, Default)]
struct FailOnOmlBackend {
    /// Recorded registered dialects.
    dialects: Vec<String>,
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
fn melior_engine_registers_dialects_and_verifies_ir() -> OlangResult<()> {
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
fn mlir_type_enums_cover_every_variant() -> OlangResult<()> {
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
fn mlir_operator_and_attribute_enums_cover_every_variant() -> OlangResult<()> {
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
fn populate_hloml_core_ops(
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
fn populate_hloml_concurrency_ops(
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
fn hloml_builder_constructs_and_verifies_complete_module() -> OlangResult<()> {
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
fn oml_and_llvm_builders_verify_cleanly() -> OlangResult<()> {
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
fn builder_fault_injection_and_malformed_specs_cover_all_error_paths() -> OlangResult<()> {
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
fn direct_call_builder_and_irdl_verification_covered() -> OlangResult<()> {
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
const unsafe extern "C" fn always_fail_llvm_verifier(_op: mlir_sys::MlirOperation) -> bool {
    false
}

/// Verifies `Clone`, `Copy`, `Debug`, `PartialEq`, `Eq`, and `Hash` across distinct slice items.
///
/// # Arguments
/// * `items` - Distinct values of `T`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if any trait invariant fails.
fn check_copy_eq_hash_slice<T: Copy + Clone + std::fmt::Debug + Eq + std::hash::Hash>(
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
fn verify_hloml_type_display_and_parse() -> OlangResult<()> {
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
fn build_wave_00a_hloml_and_oml_spec() -> MlirModuleSpec {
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
fn wave_00a_hloml_and_oml_float_array_and_stack_builders_covered() -> OlangResult<()> {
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

/// Emits every `LlvmFloatBinOp`, `FastMathMode`, `LlvmIcmpPred`, and `LlvmFcmpPred` variant into `entry`.
///
/// # Arguments
/// * `b` - Active [`olang_mlir::LlvmDialectBuilder`].
/// * `entry` - Entry [`melior::ir::Block`].
/// * `int_pair` - `(lhs, rhs)` `i64` operands.
/// * `float_pair` - `(lhs, rhs)` `f64` operands.
///
/// # Returns
/// Final `i1` integer comparison [`melior::ir::Value`].
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if any instruction builder fails.
fn emit_all_llvm_arith_and_cmp<'c, 'b>(
    b: &olang_mlir::LlvmDialectBuilder<'c>,
    entry: &'b melior::ir::Block<'c>,
    int_pair: (melior::ir::Value<'c, 'b>, melior::ir::Value<'c, 'b>),
    float_pair: (melior::ir::Value<'c, 'b>, melior::ir::Value<'c, 'b>),
) -> OlangResult<melior::ir::Value<'c, 'b>> {
    use olang_mlir::llvm_builder::{FastMathMode, LlvmFcmpPred, LlvmFloatBinOp, LlvmIcmpPred};

    let (sum_i64, c64) = int_pair;
    let (double_val, cf) = float_pair;
    for fop in [
        LlvmFloatBinOp::Add,
        LlvmFloatBinOp::Sub,
        LlvmFloatBinOp::Mul,
        LlvmFloatBinOp::Div,
        LlvmFloatBinOp::Rem,
    ] {
        let _ = b.float_binop(entry, fop, double_val, cf, FastMathMode::Strict)?;
    }
    let fma_mul = b.float_binop(
        entry,
        LlvmFloatBinOp::Mul,
        double_val,
        cf,
        FastMathMode::Contract,
    )?;
    let _neg_s = b.fneg(entry, fma_mul, FastMathMode::Strict)?;
    let _neg_c = b.fneg(entry, fma_mul, FastMathMode::Contract)?;

    let mut cond = b.const_i1(entry, AttrFlag::Enabled)?;
    for ipred in [
        LlvmIcmpPred::Eq,
        LlvmIcmpPred::Ne,
        LlvmIcmpPred::Slt,
        LlvmIcmpPred::Sle,
        LlvmIcmpPred::Sgt,
        LlvmIcmpPred::Sge,
        LlvmIcmpPred::Ult,
        LlvmIcmpPred::Ule,
        LlvmIcmpPred::Ugt,
        LlvmIcmpPred::Uge,
    ] {
        cond = b.icmp(entry, ipred, sum_i64, c64)?;
    }
    for fpred in [
        LlvmFcmpPred::False,
        LlvmFcmpPred::Oeq,
        LlvmFcmpPred::Ogt,
        LlvmFcmpPred::Oge,
        LlvmFcmpPred::Olt,
        LlvmFcmpPred::Ole,
        LlvmFcmpPred::One,
        LlvmFcmpPred::Ord,
        LlvmFcmpPred::Ueq,
        LlvmFcmpPred::Ugt,
        LlvmFcmpPred::Uge,
        LlvmFcmpPred::Ult,
        LlvmFcmpPred::Ule,
        LlvmFcmpPred::Une,
        LlvmFcmpPred::Uno,
        LlvmFcmpPred::True,
    ] {
        let _ = b.fcmp(entry, fpred, double_val, cf)?;
    }
    Ok(cond)
}

/// Extracts block argument `index` from `block` as a typed [`melior::ir::Value`].
///
/// # Arguments
/// * `block` - Containing [`melior::ir::Block`].
/// * `index` - Zero-based block argument position.
///
/// # Returns
/// Block argument [`melior::ir::Value`].
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if `index` is out of bounds.
fn block_arg<'c, 'b>(
    block: &'b melior::ir::Block<'c>,
    index: usize,
) -> OlangResult<melior::ir::Value<'c, 'b>> {
    use melior::ir::BlockLike;

    block
        .argument(index)
        .map(melior::ir::Value::from)
        .map_err(|e| OlangError::LlvmDialectBuild {
            operation: String::from("block_arg"),
            reason: e.to_string(),
        })
}

/// Emits integer conversions, atomics, and direct/indirect calls into `entry`, returning the call result.
///
/// # Arguments
/// * `b` - Active [`olang_mlir::LlvmDialectBuilder`].
/// * `entry` - Entry [`melior::ir::Block`].
/// * `ptrs` - `(from_gc, stack0)` pointer [`melior::ir::Value`]s.
/// * `ints` - `(c_false, c32, c64)` integer [`melior::ir::Value`]s.
///
/// # Returns
/// `i64` direct tail-call result [`melior::ir::Value`].
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if any instruction builder fails.
fn emit_llvm_atomics_and_calls<'c, 'b>(
    b: &olang_mlir::LlvmDialectBuilder<'c>,
    entry: &'b melior::ir::Block<'c>,
    ptrs: (melior::ir::Value<'c, 'b>, melior::ir::Value<'c, 'b>),
    ints: (
        melior::ir::Value<'c, 'b>,
        melior::ir::Value<'c, 'b>,
        melior::ir::Value<'c, 'b>,
    ),
) -> OlangResult<melior::ir::Value<'c, 'b>> {
    use olang_mlir::llvm_builder::{LlvmAtomicBinOp, LlvmAtomicOrdering, LlvmTailKind};

    let (from_gc, stack0) = ptrs;
    let (c_false, c32, c64) = ints;
    let s64 = b.sext(entry, c32, b.i64_type())?;
    let z64 = b.zext(entry, c_false, b.i64_type())?;
    let _ = b.trunc(entry, s64, b.i32_type())?;
    for (aop, ord) in [
        (LlvmAtomicBinOp::Xchg, LlvmAtomicOrdering::Monotonic),
        (LlvmAtomicBinOp::Add, LlvmAtomicOrdering::Acquire),
        (LlvmAtomicBinOp::Sub, LlvmAtomicOrdering::Release),
        (LlvmAtomicBinOp::Add, LlvmAtomicOrdering::AcqRel),
        (LlvmAtomicBinOp::Add, LlvmAtomicOrdering::SeqCst),
    ] {
        let _ = b.atomicrmw(entry, aop, from_gc, z64, ord)?;
    }
    let prev_atomic = b.atomicrmw_add(entry, stack0, c64, LlvmAtomicOrdering::SeqCst)?;
    let _ = b.cmpxchg_seqcst(entry, stack0, c64, prev_atomic)?;
    let _ = b.call_direct(
        entry,
        "ext_void_helper",
        &[from_gc],
        None,
        LlvmTailKind::None,
    )?;
    let direct_val = b
        .call_direct(
            entry,
            "ext_leaf_helper",
            &[from_gc, prev_atomic],
            Some(b.i64_type()),
            LlvmTailKind::Tail,
        )?
        .unwrap_or(prev_atomic);
    let _ = b.call_indirect(entry, from_gc, &[from_gc], None, LlvmTailKind::None)?;
    Ok(direct_val)
}

/// Populates a comprehensive function body in `b` exercising every `LlvmDialectBuilder` instruction.
///
/// # Arguments
/// * `b` - Active [`olang_mlir::LlvmDialectBuilder`].
///
/// # Errors
/// Returns [`OlangError::LlvmDialectBuild`] if any instruction builder fails.
fn populate_all_llvm_instructions(b: &olang_mlir::LlvmDialectBuilder<'_>) -> OlangResult<()> {
    use melior::ir::{Block, Region, RegionLike};
    use olang_mlir::llvm_builder::{
        LlvmColdness, LlvmFramePointer, LlvmFuncConfig, LlvmFuncGcStrategy, LlvmGepBounds,
        LlvmLinkage, LlvmTailKind,
    };
    use olang_types::GcLeafStatus;

    let loc = melior::ir::Location::unknown(b.context());
    let region = Region::new();
    let entry = region.append_block(Block::new(&[
        (b.ptr_type(), loc),
        (b.gc_ptr_type(), loc),
        (b.i64_type(), loc),
        (b.f64_type(), loc),
    ]));
    let then_blk = region.append_block(Block::new(&[(b.i64_type(), loc)]));
    let else_blk = region.append_block(Block::new(&[]));

    let (p0, gp1, n2, x3) = (
        block_arg(&entry, 0)?,
        block_arg(&entry, 1)?,
        block_arg(&entry, 2)?,
        block_arg(&entry, 3)?,
    );
    let c_false = b.const_i1(&entry, AttrFlag::Disabled)?;
    let (c32, c64, cf) = (
        b.const_i32(&entry, 5)?,
        b.const_i64(&entry, 8)?,
        b.const_f64(&entry, 1.25)?,
    );
    let _ = (
        b.null_ptr(&entry, b.ptr_type())?,
        b.null_ptr(&entry, b.gc_ptr_type())?,
        b.undef_val(&entry, b.i64_type())?,
        b.addressof_global(&entry, "g_const_bytes", b.ptr_type())?,
    );

    let stack0 = b.alloca_array(&entry, b.i64_type(), c64, 8)?;
    let _ = b.alloca_array(&entry, b.i8_type(), c64, 0)?;
    let gep_word = b.gep_i64(&entry, stack0, &[n2], LlvmGepBounds::InBounds)?;
    let _ = b.gep_i64(&entry, p0, &[n2], LlvmGepBounds::Unchecked)?;
    let gep_double = b.gep_f64(&entry, p0, &[n2], LlvmGepBounds::InBounds)?;
    let _ = b.gep_f64(&entry, gp1, &[n2], LlvmGepBounds::Unchecked)?;

    b.store_typed(&entry, c64, gep_word, 8)?;
    b.store_typed(&entry, x3, gep_double, 0)?;
    let word_val = b.load_typed(&entry, gep_word, b.i64_type(), 8)?;
    let double_val = b.load_typed(&entry, gep_double, b.f64_type(), 0)?;

    let as_ptr = b.inttoptr(&entry, word_val, b.ptr_type())?;
    let back_i64 = b.ptrtoint(&entry, as_ptr, b.i64_type())?;
    let from_gc = b.addrspacecast(
        &entry,
        b.addrspacecast(&entry, p0, b.gc_ptr_type())?,
        b.ptr_type(),
    )?;
    let sum_i64 = b.int_binop(
        &entry,
        LlvmIntBinOp::Add,
        back_i64,
        b.bitcast(&entry, double_val, b.i64_type())?,
    )?;
    let cond = emit_all_llvm_arith_and_cmp(b, &entry, (sum_i64, c64), (double_val, cf))?;
    let direct_val =
        emit_llvm_atomics_and_calls(b, &entry, (from_gc, stack0), (c_false, c32, c64))?;
    b.cond_br(
        &entry,
        cond,
        (&then_blk, &else_blk),
        (&[direct_val], &[]),
        Some((2000, 1)),
    )?;

    let then_arg = block_arg(&then_blk, 0)?;
    let tail_res = b
        .call_indirect(
            &then_blk,
            p0,
            &[p0, gp1, then_arg, x3],
            Some(b.i64_type()),
            LlvmTailKind::MustTail,
        )?
        .unwrap_or(then_arg);
    b.return_val(&then_blk, tail_res)?;
    b.br(&else_blk, &then_blk, &[sum_i64])?;

    b.define_func(
        "ocaml_entry_demo",
        &[b.ptr_type(), b.gc_ptr_type(), b.i64_type(), b.f64_type()],
        Some(b.i64_type()),
        LlvmFuncConfig {
            linkage: LlvmLinkage::External,
            gc_strategy: LlvmFuncGcStrategy::StatepointExample,
            gc_leaf: GcLeafStatus::MayTriggerGc,
            coldness: LlvmColdness::Default,
            frame_pointer: LlvmFramePointer::NonLeaf,
            ..LlvmFuncConfig::default()
        },
        region,
    )
}

/// Verifies derived traits across global and function configuration enums/structs in `llvm_builder`.
///
/// # Errors
/// Returns an [`OlangError`] if any derived trait invariant fails.
fn verify_llvm_config_traits() -> OlangResult<()> {
    use olang_mlir::llvm_builder::{
        LlvmBuilderFault, LlvmCallingConv, LlvmColdness, LlvmFramePointer, LlvmFuncConfig,
        LlvmFuncGcStrategy, LlvmGepBounds, LlvmGlobalConfig, LlvmGlobalMutability, LlvmLinkage,
        LlvmUwTableMode,
    };
    use olang_types::GcLeafStatus;

    check_copy_eq_hash_slice(&[
        LlvmBuilderFault::None,
        LlvmBuilderFault::FailOpBuild,
        LlvmBuilderFault::FailResultExtract,
    ])?;
    check_copy_eq_hash_slice(&[
        LlvmLinkage::External,
        LlvmLinkage::Internal,
        LlvmLinkage::Private,
        LlvmLinkage::WeakOdr,
    ])?;
    check_copy_eq_hash_slice(&[
        LlvmGlobalMutability::Constant,
        LlvmGlobalMutability::Mutable,
    ])?;
    check_copy_eq_hash_slice(&[
        LlvmGlobalConfig {
            linkage: LlvmLinkage::Private,
            mutability: LlvmGlobalMutability::Constant,
            alignment: 8,
        },
        LlvmGlobalConfig {
            linkage: LlvmLinkage::External,
            mutability: LlvmGlobalMutability::Mutable,
            alignment: 0,
        },
    ])?;
    check_copy_eq_hash_slice(&[
        LlvmFuncGcStrategy::None,
        LlvmFuncGcStrategy::StatepointExample,
    ])?;
    check_copy_eq_hash_slice(&[LlvmColdness::Default, LlvmColdness::Cold])?;
    check_copy_eq_hash_slice(&[
        LlvmFramePointer::None,
        LlvmFramePointer::NonLeaf,
        LlvmFramePointer::All,
    ])?;
    check_copy_eq_hash_slice(&[LlvmUwTableMode::default(), LlvmUwTableMode::SyncUwTable])?;
    check_copy_eq_hash_slice(&[
        LlvmFuncConfig::default(),
        LlvmFuncConfig {
            linkage: LlvmLinkage::Private,
            call_conv: LlvmCallingConv::TailCc,
            uwtable: LlvmUwTableMode::SyncUwTable,
            gc_strategy: LlvmFuncGcStrategy::StatepointExample,
            gc_leaf: GcLeafStatus::GcLeaf,
            coldness: LlvmColdness::Cold,
            frame_pointer: LlvmFramePointer::All,
        },
    ])?;
    check_copy_eq_hash_slice(&[LlvmGepBounds::Unchecked, LlvmGepBounds::InBounds])
}

/// Verifies derived `Copy`, `Clone`, `Debug`, `PartialEq`, `Eq`, and `Hash` traits across `llvm_builder` types.
///
/// # Errors
/// Returns an [`OlangError`] if any derived trait invariant fails.
fn verify_llvm_builder_derived_traits() -> OlangResult<()> {
    use olang_mlir::llvm_builder::{
        FastMathMode, LlvmAtomicBinOp, LlvmAtomicOrdering, LlvmFcmpPred, LlvmFloatBinOp,
        LlvmIcmpPred, LlvmTailKind,
    };

    verify_llvm_config_traits()?;
    check_copy_eq_hash_slice(&[
        LlvmFloatBinOp::Add,
        LlvmFloatBinOp::Sub,
        LlvmFloatBinOp::Mul,
        LlvmFloatBinOp::Div,
        LlvmFloatBinOp::Rem,
    ])?;
    check_copy_eq_hash_slice(&[FastMathMode::Strict, FastMathMode::Contract])?;
    check_copy_eq_hash_slice(&[
        LlvmIcmpPred::Eq,
        LlvmIcmpPred::Ne,
        LlvmIcmpPred::Slt,
        LlvmIcmpPred::Sle,
        LlvmIcmpPred::Sgt,
        LlvmIcmpPred::Sge,
        LlvmIcmpPred::Ult,
        LlvmIcmpPred::Ule,
        LlvmIcmpPred::Ugt,
        LlvmIcmpPred::Uge,
    ])?;
    check_copy_eq_hash_slice(&[
        LlvmFcmpPred::False,
        LlvmFcmpPred::Oeq,
        LlvmFcmpPred::Ogt,
        LlvmFcmpPred::Oge,
        LlvmFcmpPred::Olt,
        LlvmFcmpPred::Ole,
        LlvmFcmpPred::One,
        LlvmFcmpPred::Ord,
        LlvmFcmpPred::Ueq,
        LlvmFcmpPred::Ugt,
        LlvmFcmpPred::Uge,
        LlvmFcmpPred::Ult,
        LlvmFcmpPred::Ule,
        LlvmFcmpPred::Une,
        LlvmFcmpPred::Uno,
        LlvmFcmpPred::True,
    ])?;
    check_copy_eq_hash_slice(&[
        LlvmAtomicBinOp::Xchg,
        LlvmAtomicBinOp::Add,
        LlvmAtomicBinOp::Sub,
    ])?;
    check_copy_eq_hash_slice(&[
        LlvmAtomicOrdering::Monotonic,
        LlvmAtomicOrdering::Acquire,
        LlvmAtomicOrdering::Release,
        LlvmAtomicOrdering::AcqRel,
        LlvmAtomicOrdering::SeqCst,
    ])?;
    check_copy_eq_hash_slice(&[
        LlvmTailKind::None,
        LlvmTailKind::Tail,
        LlvmTailKind::MustTail,
    ])
}

/// Verifies verifier-failure, fault-injection, and bare-context error paths in [`olang_mlir::LlvmDialectBuilder`].
///
/// # Arguments
/// * `session` - Active [`olang_mlir::PersistentMlirSession`].
///
/// # Errors
/// Returns an [`OlangError`] if any expected error path fails to trigger.
fn verify_llvm_builder_error_paths(session: &olang_mlir::PersistentMlirSession) -> OlangResult<()> {
    use melior::ir::{Block, Region, RegionLike as _};
    use olang_mlir::llvm_builder::{LlvmBuilderFault, LlvmFuncConfig};
    use olang_types::GcLeafStatus;

    let bare_ctx = melior::Context::new();
    check(
        olang_mlir::LlvmDialectBuilder::new_module(&bare_ctx).is_err(),
        "new_module fails cleanly when llvm dialect is not loaded",
    )?;
    check(
        block_arg(&Block::new(&[]), 0).is_err(),
        "block_arg helper surfaces out-of-bounds error",
    )?;

    let b_invalid = session.new_llvm_builder()?;
    let bad_region = Region::new();
    let _unterminated = bad_region.append_block(Block::new(&[]));
    b_invalid.define_func(
        "missing_terminator",
        &[],
        None,
        LlvmFuncConfig::default(),
        bad_region,
    )?;
    check(
        matches!(
            b_invalid.finish_verified_module(),
            Err(OlangError::LlvmDialectBuild { .. })
        ),
        "real mlirOperationVerify rejects unterminated block",
    )?;

    let b_seam_fail = olang_mlir::LlvmDialectBuilder::with_verifier(
        session.context(),
        always_fail_llvm_verifier,
    )?;
    check(
        matches!(
            b_seam_fail.finish_verified_module(),
            Err(OlangError::LlvmDialectBuild { .. })
        ),
        "verifier seam failure returns OlangError::LlvmDialectBuild",
    )?;

    let mut b_fault = session.new_llvm_builder()?;
    let fault_blk = Block::new(&[]);
    b_fault.set_fault(LlvmBuilderFault::FailOpBuild);
    check(
        b_fault
            .declare_external_func("f", &[], None, GcLeafStatus::GcLeaf)
            .is_err()
            && b_fault.return_void(&fault_blk).is_err()
            && b_fault.const_i64(&fault_blk, 1).is_err(),
        "FailOpBuild covers module, op0, and op1 error paths",
    )?;
    b_fault.set_fault(LlvmBuilderFault::FailResultExtract);
    check(
        b_fault.const_i64(&fault_blk, 1).is_err(),
        "FailResultExtract covers result extraction error path",
    )?;
    b_fault.set_fault(LlvmBuilderFault::default());
    check(
        b_fault.const_i64(&fault_blk, 1).is_ok(),
        "resetting LlvmBuilderFault::None restores normal operation",
    )
}

/// Exercises `PersistentMlirSession` multi-unit reuse and every `LlvmDialectBuilder` method and branch.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected builder or verification failure.
#[test]
fn persistent_session_and_llvm_dialect_builder_cover_all_branches() -> OlangResult<()> {
    use melior::ir::{Block, Region, RegionLike as _};
    use olang_mlir::llvm_builder::{
        LlvmColdness, LlvmFramePointer, LlvmFuncConfig, LlvmFuncGcStrategy, LlvmGlobalConfig,
        LlvmGlobalMutability, LlvmLinkage,
    };
    use olang_types::GcLeafStatus;

    let session = olang_mlir::PersistentMlirSession::new();
    let b1 = session.new_llvm_builder()?;
    check(
        !format!("{b1:?}").is_empty()
            && b1.void_type() != b1.i64_type()
            && b1.array_type(b1.i8_type(), 4) != b1.struct_type(&[b1.i32_type(), b1.i1_type()]),
        "LlvmDialectBuilder Debug and composite type helpers",
    )?;

    b1.emit_global_bytes(
        "g_const_bytes",
        b"olang\0",
        LlvmGlobalConfig {
            linkage: LlvmLinkage::Private,
            mutability: LlvmGlobalMutability::Constant,
            alignment: 8,
        },
    )?;
    b1.emit_global_i64_array(
        "g_mut_words",
        &[1024, 3],
        LlvmGlobalConfig {
            linkage: LlvmLinkage::Internal,
            mutability: LlvmGlobalMutability::Mutable,
            alignment: 0,
        },
    )?;
    b1.emit_global_i64_array(
        "g_ext_words",
        &[7],
        LlvmGlobalConfig {
            linkage: LlvmLinkage::External,
            mutability: LlvmGlobalMutability::Constant,
            alignment: 8,
        },
    )?;
    b1.declare_external_func(
        "ext_leaf_helper",
        &[b1.ptr_type(), b1.i64_type()],
        Some(b1.i64_type()),
        GcLeafStatus::GcLeaf,
    )?;
    b1.declare_external_func(
        "ext_void_helper",
        &[b1.ptr_type()],
        None,
        GcLeafStatus::MayTriggerGc,
    )?;
    populate_all_llvm_instructions(&b1)?;

    let cold_region = Region::new();
    let cold_entry = cold_region.append_block(Block::new(&[]));
    let c_pred = b1.const_i1(&cold_entry, AttrFlag::Disabled)?;
    let cold_exit = cold_region.append_block(Block::new(&[]));
    b1.cond_br(
        &cold_entry,
        c_pred,
        (&cold_exit, &cold_exit),
        (&[], &[]),
        None,
    )?;
    b1.return_void(&cold_exit)?;
    b1.define_func(
        "cold_leaf_helper",
        &[],
        None,
        LlvmFuncConfig {
            linkage: LlvmLinkage::Private,
            gc_strategy: LlvmFuncGcStrategy::None,
            gc_leaf: GcLeafStatus::GcLeaf,
            coldness: LlvmColdness::Cold,
            frame_pointer: LlvmFramePointer::All,
            ..LlvmFuncConfig::default()
        },
        cold_region,
    )?;

    let rendered1 = b1.finish_verified_module()?.as_operation().to_string();
    check(
        rendered1.contains("statepoint-example")
            && rendered1.contains("gc-leaf-function")
            && rendered1.contains("musttail")
            && rendered1.contains("contract")
            && session.irdl_state() == olang_mlir::IrdlLoadState::Unloaded,
        "unit 1 verified in-memory without loading IRDL",
    )?;

    verify_second_unit_session_reuse(&session)?;
    verify_llvm_builder_error_paths(&session)?;
    verify_llvm_builder_derived_traits()
}

/// Verifies second-unit `PersistentMlirSession` reuse and `from_existing_module` extension without IRDL loading.
///
/// # Arguments
/// * `session` - Shared [`PersistentMlirSession`].
///
/// # Errors
/// Returns [`OlangError`] on builder, verification, or invariant failure.
fn verify_second_unit_session_reuse(
    session: &olang_mlir::PersistentMlirSession,
) -> OlangResult<()> {
    use melior::ir::{Block, Region, RegionLike as _};
    use olang_mlir::llvm_builder::LlvmFuncConfig;

    let b2 = session.new_llvm_builder()?;
    let r2 = Region::new();
    let e2 = r2.append_block(Block::new(&[]));
    b2.return_void(&e2)?;
    b2.define_func("unit2_init", &[], None, LlvmFuncConfig::default(), r2)?;
    let m2 = b2.finish_verified_module()?;
    let m2_ext = extend_existing_llvm_module(session, m2)?;
    check(
        !olang_mlir::raw_mlir_module(&m2_ext).ptr.is_null()
            && session.irdl_state() == olang_mlir::IrdlLoadState::Unloaded,
        "unit 2 reused PersistentMlirSession and extended existing module without loading IRDL",
    )
}

/// Exercises `from_existing_module`, `define_global_i64`, `declare_external_global`, `WeakOdr`,
/// `top_level_symbol_names`, and `remove_external_global_stub` across all branches.
///
/// # Arguments
/// * `session` - Shared [`PersistentMlirSession`].
/// * `base_mod` - Verified base [`olang_mlir::InMemoryModule`].
///
/// # Returns
/// Re-verified [`olang_mlir::InMemoryModule`].
///
/// # Errors
/// Returns [`OlangError`] if any builder operation or invariant check fails.
fn extend_existing_llvm_module<'c>(
    session: &'c olang_mlir::PersistentMlirSession,
    base_mod: olang_mlir::InMemoryModule<'c>,
) -> OlangResult<olang_mlir::InMemoryModule<'c>> {
    use melior::ir::{Block, Region, RegionLike as _};
    use olang_mlir::{
        LlvmDialectBuilder,
        llvm_builder::{LlvmFuncConfig, LlvmGlobalConfig, LlvmGlobalMutability, LlvmLinkage},
    };

    let parsed_unnamed = melior::ir::Module::parse(session.context(), "module { module {} }")
        .ok_or_else(|| OlangError::MlirVerification {
            artifact: String::from("nested"),
            diagnostic: String::from("failed to parse nested unnamed module"),
        })?;
    let b_unnamed = LlvmDialectBuilder::from_existing_module(session.context(), parsed_unnamed)?;
    b_unnamed.remove_external_global_stub("absent");
    check(
        b_unnamed.top_level_symbol_names().is_empty(),
        "unnamed nested module yields empty top-level symbol set",
    )?;

    let b = LlvmDialectBuilder::from_existing_module(session.context(), base_mod)?;
    b.define_global_i64(
        "olang_unit_mod_Demo",
        1,
        LlvmGlobalConfig {
            linkage: LlvmLinkage::External,
            mutability: LlvmGlobalMutability::Mutable,
            alignment: 0,
        },
    )?;
    b.declare_external_global(
        "_LLVM_StackMaps",
        b.i8_type(),
        LlvmGlobalMutability::Constant,
    )?;
    b.declare_external_global(
        "olang_prim_Demo_f",
        b.i64_type(),
        LlvmGlobalMutability::Mutable,
    )?;
    b.remove_external_global_stub("olang_prim_Demo_f");
    b.declare_external_func(
        "olang_global_Demo_g",
        &[],
        Some(b.i64_type()),
        olang_types::GcLeafStatus::MayTriggerGc,
    )?;
    b.declare_external_func(
        "olang_global_Keep_ext",
        &[],
        Some(b.i64_type()),
        olang_types::GcLeafStatus::MayTriggerGc,
    )?;
    b.remove_external_global_stub("olang_global_Demo_g");
    check(
        !b.top_level_symbol_names().contains("olang_global_Demo_g")
            && b.top_level_symbol_names().contains("olang_global_Keep_ext"),
        "remove_external_global_stub strips matching declaration-only llvm.func while preserving others",
    )?;

    let wr = Region::new();
    let we = wr.append_block(Block::new(&[]));
    let z = b.const_i64(&we, 1)?;
    b.return_val(&we, z)?;
    b.define_func(
        "olang_prim_Demo_f",
        &[],
        Some(b.i64_type()),
        LlvmFuncConfig {
            linkage: LlvmLinkage::WeakOdr,
            ..LlvmFuncConfig::default()
        },
        wr,
    )?;
    let syms = b.top_level_symbol_names();
    check(
        syms.contains("unit2_init")
            && syms.contains("olang_unit_mod_Demo")
            && syms.contains("_LLVM_StackMaps")
            && syms.contains("olang_prim_Demo_f"),
        "top_level_symbol_names tracks globals and weak_odr wrapper functions",
    )?;
    exercise_cconv_and_uwtable_on_builder(&b)?;
    b.finish_verified_module()
}

/// Exercises `TailCc`, `FastCc`, `Win64Cc`, `SyncUwTable`, and `*_with_cconv` builders through MLIR verification.
///
/// # Arguments
/// * `b` - Active [`olang_mlir::LlvmDialectBuilder`].
///
/// # Errors
/// Returns [`OlangError`] if operation construction or verification fails.
fn exercise_cconv_and_uwtable_on_builder(
    b: &olang_mlir::LlvmDialectBuilder<'_>,
) -> OlangResult<()> {
    use melior::ir::{Block, Location, Region, RegionLike as _};
    use olang_mlir::llvm_builder::{
        LlvmCallingConv, LlvmFuncConfig, LlvmLinkage, LlvmTailKind, LlvmUwTableMode,
    };
    use olang_types::GcLeafStatus;

    let loc = Location::unknown(b.context());
    b.declare_external_func_with_cconv(
        "Ext__fast_peer",
        &[b.i64_type()],
        Some(b.i64_type()),
        GcLeafStatus::GcLeaf,
        LlvmCallingConv::FastCc,
    )?;
    b.declare_external_func_with_cconv(
        "Ext__win64_peer",
        &[b.i64_type()],
        Some(b.i64_type()),
        GcLeafStatus::MayTriggerGc,
        LlvmCallingConv::Win64Cc,
    )?;
    exercise_wasm_passthrough_on_builder(b)?;

    let reg = Region::new();
    let entry = reg.append_block(Block::new(&[(b.ptr_type(), loc), (b.i64_type(), loc)]));
    let fn_ptr = block_arg(&entry, 0)?;
    let arg_x = block_arg(&entry, 1)?;
    let fast_v = b
        .call_direct_with_cconv(
            &entry,
            "Ext__fast_peer",
            &[arg_x],
            Some(b.i64_type()),
            LlvmTailKind::None,
            LlvmCallingConv::FastCc,
        )?
        .unwrap_or(arg_x);
    let win_v = b
        .call_direct_with_cconv(
            &entry,
            "Ext__win64_peer",
            &[fast_v],
            Some(b.i64_type()),
            LlvmTailKind::None,
            LlvmCallingConv::Win64Cc,
        )?
        .unwrap_or(fast_v);
    let tail_v = b
        .call_indirect_with_cconv(
            &entry,
            fn_ptr,
            &[win_v],
            Some(b.i64_type()),
            LlvmTailKind::Tail,
            LlvmCallingConv::TailCc,
        )?
        .unwrap_or(win_v);
    b.return_val(&entry, tail_v)?;
    b.define_func(
        "Demo__tailcc_uwtable",
        &[b.ptr_type(), b.i64_type()],
        Some(b.i64_type()),
        LlvmFuncConfig {
            linkage: LlvmLinkage::External,
            call_conv: LlvmCallingConv::TailCc,
            uwtable: LlvmUwTableMode::SyncUwTable,
            ..LlvmFuncConfig::default()
        },
        reg,
    )
}

/// Exercises `declare_external_wasm_import` and `define_func_with_passthrough` on `b`.
///
/// # Arguments
/// * `b` - Active [`olang_mlir::LlvmDialectBuilder`].
///
/// # Errors
/// Returns [`OlangError`] if operation construction fails.
fn exercise_wasm_passthrough_on_builder(b: &olang_mlir::LlvmDialectBuilder<'_>) -> OlangResult<()> {
    use melior::ir::{Block, Location, Region, RegionLike as _};
    use olang_mlir::llvm_builder::{LlvmFuncConfig, LlvmTailKind};

    let loc = Location::unknown(b.context());
    b.declare_external_wasm_import(
        "host_ping",
        &[b.i64_type()],
        Some(b.i64_type()),
        "env",
        "ping",
    )?;
    let wasm_exp_reg = Region::new();
    let wasm_exp_entry = wasm_exp_reg.append_block(Block::new(&[(b.i64_type(), loc)]));
    let wasm_in = block_arg(&wasm_exp_entry, 0)?;
    let wasm_out = b
        .call_direct(
            &wasm_exp_entry,
            "host_ping",
            &[wasm_in],
            Some(b.i64_type()),
            LlvmTailKind::None,
        )?
        .unwrap_or(wasm_in);
    b.return_val(&wasm_exp_entry, wasm_out)?;
    b.define_func_with_passthrough(
        "exported_ping",
        &[b.i64_type()],
        Some(b.i64_type()),
        LlvmFuncConfig::default(),
        &[("wasm-export-name", "exported_ping")],
        wasm_exp_reg,
    )
}

/// Verifies `FunctionBuilder::cf_switch` (`cf.switch`) and `LlvmDialectBuilder::switch` (`llvm.switch`)
/// across multi-arm jump tables, forwarded block arguments, and zero-case fallbacks.
///
/// # Errors
/// Returns [`OlangError`] if MLIR dialect construction, verification, or roundtrip parsing fails.
#[test]
fn phase_3b2_cf_switch_and_llvm_switch_verified() -> OlangResult<()> {
    use melior::ir::{Block, Location, Region, RegionLike as _};
    use olang_mlir::llvm_builder::LlvmFuncConfig;

    let mut mb = MlirModuleBuilder::new();
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let mut fb = FunctionBuilder::new("sw_demo", SymbolVisibility::Public, &[i64_ty], &[i64_ty]);
    let arg0 = fb
        .entry_args()
        .first()
        .copied()
        .ok_or_else(|| OlangError::LlvmDialectBuild {
            operation: String::from("entry_args"),
            reason: String::from("missing entry arg0 in sw_demo"),
        })?;
    let c10 = fb.arith_const_i64(10);
    let c20 = fb.arith_const_i64(20);
    let (def_b, def_args) = fb.create_block(&[i64_ty]);
    let (case0_b, _) = fb.create_block(&[]);
    let (case1_b, c1_args) = fb.create_block(&[i64_ty]);
    let (empty_sw_b, _) = fb.create_block(&[]);
    fb.cf_switch(
        arg0,
        def_b,
        &[arg0],
        &[(0, case0_b, Vec::new()), (7, case1_b, vec![c20])],
    );
    fb.switch_to_block(case0_b)?;
    fb.cf_switch(arg0, empty_sw_b, &[], &[]);
    fb.switch_to_block(empty_sw_b)?;
    fb.push_raw_op(OpKind::CfSwitch {
        flag: arg0,
        default_dest: def_b,
        default_args: vec![c10],
        cases: Vec::new(),
    });
    fb.switch_to_block(case1_b)?;
    fb.func_return(&c1_args);
    fb.switch_to_block(def_b)?;
    fb.func_return(&def_args);
    mb.add_function(fb.finish());

    let mut backend = MeliorBackend::new();
    backend.register_irdl_dialect("hloml", HLOML_IRDL_SPEC)?;
    backend.register_irdl_dialect("oml", olang_mlir::OML_IRDL_SPEC)?;
    let verified_cf = backend.build_and_verify_module("cf_switch.mlir", &mb.finish())?;
    check(
        verified_cf.as_str().contains("cf.switch"),
        "cf.switch materialized and verified",
    )?;

    let mut session = olang_mlir::PersistentMlirSession::new();
    let lb = session.new_llvm_builder()?;
    let loc = Location::unknown(lb.context());
    let reg = Region::new();
    let entry = reg.append_block(Block::new(&[(lb.i64_type(), loc)]));
    let b_def = reg.append_block(Block::new(&[(lb.i64_type(), loc)]));
    let b_c0 = reg.append_block(Block::new(&[]));
    let b_c1 = reg.append_block(Block::new(&[(lb.i64_type(), loc)]));
    let v_in = block_arg(&entry, 0)?;
    let k100 = lb.const_i64(&entry, 100)?;
    let k200 = lb.const_i64(&entry, 200)?;
    lb.switch(
        &entry,
        v_in,
        (&b_def, &[v_in]),
        &[(0, &b_c0, &[]), (42, &b_c1, &[k200])],
    )?;
    lb.switch(&b_c0, v_in, (&b_def, &[k100]), &[])?;
    let c1_v = block_arg(&b_c1, 0)?;
    lb.return_val(&b_c1, c1_v)?;
    let def_v = block_arg(&b_def, 0)?;
    lb.return_val(&b_def, def_v)?;
    lb.define_func(
        "llvm_sw_demo",
        &[lb.i64_type()],
        Some(lb.i64_type()),
        LlvmFuncConfig::default(),
        reg,
    )?;
    let llvm_mod = lb.finish_verified_module()?;
    let printed = llvm_mod.as_operation().to_string();
    drop(llvm_mod);
    check(
        printed.contains("llvm.switch"),
        "llvm.switch materialized and verified",
    )?;
    let reparsed = session.parse_and_verify_with_irdl("llvm_sw.mlir", &printed)?;
    check(
        reparsed.as_str().contains("llvm.switch"),
        "printed llvm.switch roundtrips through MLIR parser",
    )
}

/// Covers nested [`olang_mlir::builder::MlirOpLocation::with_outer_inlined_at`],
/// [`FunctionBuilder::current_loc`], [`FunctionBuilder::set_fn_loc`] when `current_loc` is preset,
/// 0-arg result extraction faults, and `cf.switch` / `llvm.switch` build-fault branches.
///
/// # Errors
/// Returns [`OlangError`] if location chaining, verification, or fault injection fails.
#[test]
fn builder_locations_and_switch_fault_branches_covered() -> OlangResult<()> {
    use olang_mlir::builder::{MlirDebugVar, MlirDebugVarKind, MlirOpLocation};

    let loc_inner = MlirOpLocation::new("inner.ml", 12, 3);
    let loc_mid = MlirOpLocation::new("mid.ml", 24, 5);
    let loc_outer = MlirOpLocation::new("outer.ml", 36, 7);
    let chained_once = loc_inner.with_outer_inlined_at(&loc_mid);
    let chained_twice = chained_once.with_outer_inlined_at(&loc_outer);
    check(
        chained_twice != chained_once && !format!("{chained_twice:?}").is_empty(),
        "2-level MlirOpLocation::with_outer_inlined_at recursive chaining",
    )?;

    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let mut fb_unset = FunctionBuilder::new("loc_default", SymbolVisibility::Private, &[], &[]);
    fb_unset.set_fn_loc(loc_inner.clone());
    check(
        fb_unset.current_loc() == Some(&loc_inner),
        "set_fn_loc initializes current_loc when None",
    )?;

    let mut fb = FunctionBuilder::new("loc_zero_arg", SymbolVisibility::Public, &[], &[i64_ty]);
    check(fb.current_loc().is_none(), "initial current_loc is None")?;
    let prev = fb.set_current_loc(Some(chained_twice.clone()));
    check(
        prev.is_none() && fb.current_loc() == Some(&chained_twice),
        "set_current_loc and current_loc",
    )?;
    fb.set_fn_loc(loc_outer);
    check(
        fb.current_loc() == Some(&chained_twice),
        "set_fn_loc preserves preset current_loc",
    )?;
    let c7 = fb.arith_const_i64(7);
    let dbg_var = MlirDebugVar {
        name: String::from("v"),
        ssa_id: c7.id,
        kind: MlirDebugVarKind::Local,
        line: 12,
        col: 3,
    };
    let param_kind = MlirDebugVarKind::Parameter { arg_no: 1 };
    check(
        dbg_var == clone_val(&dbg_var)
            && param_kind == clone_val(&param_kind)
            && param_kind != MlirDebugVarKind::Local
            && !format!("{dbg_var:?}{param_kind:?}").is_empty(),
        "MlirDebugVar and MlirDebugVarKind traits",
    )?;
    fb.record_debug_var(dbg_var);
    fb.func_return(&[c7]);
    let mut mb_zero = MlirModuleBuilder::new();
    mb_zero.add_function(fb.finish());
    let zero_arg_spec = mb_zero.finish();

    let mut backend = MeliorBackend::new();
    let verified_loc = backend.build_and_verify_module("loc_zero_arg.mlir", &zero_arg_spec)?;
    check(
        verified_loc.as_str().contains("@loc_zero_arg"),
        "nested callsite MlirOpLocation materializes cleanly",
    )?;
    backend.set_builder_fault(BuilderFault::FailValExtract);
    check(
        backend
            .build_and_verify_module("res_fault", &zero_arg_spec)
            .is_err(),
        "FailValExtract on 0-arg 1-result function fails on op_ref.result",
    )?;

    verify_cf_and_llvm_switch_faults(&mut backend)
}

/// Exercises `BuilderFault::FailOpBuild` on `cf.switch` (with and without case arms) and
/// `LlvmBuilderFault::FailOpBuild` on `llvm.switch` with case arms.
///
/// # Arguments
/// * `backend` - Mutable [`MeliorBackend`] used to run faulted `cf.switch` specs.
///
/// # Errors
/// Returns [`OlangError`] if any expected switch build error fails to trigger.
fn verify_cf_and_llvm_switch_faults(backend: &mut MeliorBackend) -> OlangResult<()> {
    use melior::ir::{Block, Location, Region, RegionLike as _};
    use olang_mlir::llvm_builder::LlvmBuilderFault;

    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    for with_cases in [true, false] {
        let mut fb_sw = FunctionBuilder::new("sw_fault", SymbolVisibility::Public, &[i64_ty], &[]);
        let flag = fb_sw
            .entry_args()
            .first()
            .copied()
            .unwrap_or(SsaVal { id: 0, ty: i64_ty });
        let (exit_b, _) = fb_sw.create_block(&[]);
        if with_cases {
            fb_sw.cf_switch(flag, exit_b, &[], &[(0, exit_b, Vec::new())]);
        } else {
            fb_sw.push_raw_op(OpKind::CfSwitch {
                flag,
                default_dest: exit_b,
                default_args: Vec::new(),
                cases: Vec::new(),
            });
        }
        fb_sw.switch_to_block(exit_b)?;
        fb_sw.func_return(&[]);
        let mut mb_sw = MlirModuleBuilder::new();
        mb_sw.add_function(fb_sw.finish());
        backend.set_builder_fault(BuilderFault::FailOpBuild);
        check(
            backend
                .build_and_verify_module("cf_sw_fault", &mb_sw.finish())
                .is_err(),
            "FailOpBuild triggers cf.switch dense-attr and op-build errors",
        )?;
    }
    backend.set_builder_fault(BuilderFault::None);

    let session = olang_mlir::PersistentMlirSession::new();
    let mut lb = session.new_llvm_builder()?;
    let loc = Location::unknown(lb.context());
    let reg = Region::new();
    let entry = reg.append_block(Block::new(&[(lb.i64_type(), loc)]));
    let dest = reg.append_block(Block::new(&[]));
    let sel = block_arg(&entry, 0)?;
    lb.set_fault(LlvmBuilderFault::FailOpBuild);
    check(
        lb.switch(&entry, sel, (&dest, &[]), &[(1, &dest, &[])])
            .is_err(),
        "LlvmBuilderFault::FailOpBuild triggers llvm.switch dense-attr error closure",
    )
}

/// Exercises [`MlirModuleBuilder::set_inline_policy_from`] and [`olang_mlir::builder::HlomlBuilder::direct_call_with_unboxed_abi`].
///
/// # Errors
/// Returns [`OlangError`] on MLIR verification or policy assertion failure.
#[test]
fn inline_policy_stamping_and_direct_call_unboxed_abi_are_covered() -> OlangResult<()> {
    use olang_mlir::builder::FunctionInlinePolicy;

    let f64_ty = MlirType::Builtin(BuiltinScalarType::F64);
    let mut mb = MlirModuleBuilder::new();

    let mut fb_keep = FunctionBuilder::new(
        "Keep__default",
        SymbolVisibility::Public,
        &[f64_ty],
        &[f64_ty],
    );
    let arg0 = fb_keep
        .entry_args()
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: f64_ty });
    fb_keep.func_return(&[arg0]);
    mb.add_function(fb_keep.finish());

    let start_idx = mb.function_count();
    let mut fb_noinline = FunctionBuilder::new(
        "Caller__unboxed",
        SymbolVisibility::Public,
        &[f64_ty],
        &[f64_ty],
    );
    let x = fb_noinline
        .entry_args()
        .first()
        .copied()
        .unwrap_or(SsaVal { id: 0, ty: f64_ty });
    let called = fb_noinline.hloml().direct_call_with_unboxed_abi(
        "Callee__go$unboxed",
        &[x],
        f64_ty,
        "f64->f64",
    );
    fb_noinline.func_return(&[called]);
    mb.add_function(fb_noinline.finish());
    mb.set_inline_policy_from(start_idx, FunctionInlinePolicy::Never);

    let spec = mb.finish();
    let mut backend = MeliorBackend::new();
    let engine = MlirEngine::<Unregistered>::new(&mut backend).register_olang_dialects()?;
    let verified = engine.build_and_verify_module("inline_policy_mod", &spec)?;
    let first_default = spec
        .functions
        .first()
        .is_some_and(|f| f.debug.inline_policy == FunctionInlinePolicy::Default);
    let second_never = spec
        .functions
        .get(1)
        .is_some_and(|f| f.debug.inline_policy == FunctionInlinePolicy::Never);
    check(
        first_default
            && second_never
            && verified.as_str().contains("Callee__go$unboxed")
            && verified.as_str().contains("f64->f64"),
        "set_inline_policy_from and direct_call_with_unboxed_abi verified",
    )
}
