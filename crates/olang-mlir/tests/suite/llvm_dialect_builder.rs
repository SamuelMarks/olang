// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! In-memory LlvmDialectBuilder, PersistentMlirSession, switch, and location coverage.

use super::hloml_oml_builders::{
    always_fail_llvm_verifier, check, check_copy_eq_hash_slice, clone_val,
};
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_mlir::BuilderFault;
use olang_mlir::HLOML_IRDL_SPEC;
use olang_mlir::MeliorBackend;
use olang_mlir::MlirBackendPort;
use olang_mlir::MlirEngine;
use olang_mlir::Unregistered;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::LlvmIntBinOp;
use olang_mlir::builder::MlirModuleBuilder;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OpKind;
use olang_mlir::builder::SsaVal;
use olang_mlir::builder::SymbolVisibility;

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
pub(super) fn emit_all_llvm_arith_and_cmp<'c, 'b>(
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
pub(super) fn block_arg<'c, 'b>(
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
pub(super) fn emit_llvm_atomics_and_calls<'c, 'b>(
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
pub(super) fn populate_all_llvm_instructions(
    b: &olang_mlir::LlvmDialectBuilder<'_>,
) -> OlangResult<()> {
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
pub(super) fn verify_llvm_config_traits() -> OlangResult<()> {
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
pub(super) fn verify_llvm_builder_derived_traits() -> OlangResult<()> {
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
pub(super) fn verify_llvm_builder_error_paths(
    session: &olang_mlir::PersistentMlirSession,
) -> OlangResult<()> {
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
pub(super) fn persistent_session_and_llvm_dialect_builder_cover_all_branches() -> OlangResult<()> {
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
pub(super) fn verify_second_unit_session_reuse(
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
pub(super) fn extend_existing_llvm_module<'c>(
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
pub(super) fn exercise_cconv_and_uwtable_on_builder(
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
pub(super) fn exercise_wasm_passthrough_on_builder(
    b: &olang_mlir::LlvmDialectBuilder<'_>,
) -> OlangResult<()> {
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
pub(super) fn phase_3b2_cf_switch_and_llvm_switch_verified() -> OlangResult<()> {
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
pub(super) fn builder_locations_and_switch_fault_branches_covered() -> OlangResult<()> {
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
pub(super) fn verify_cf_and_llvm_switch_faults(backend: &mut MeliorBackend) -> OlangResult<()> {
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
pub(super) fn inline_policy_stamping_and_direct_call_unboxed_abi_are_covered() -> OlangResult<()> {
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
