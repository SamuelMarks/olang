// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Pure-Rust textual LLVM IR (`.ll`) showcase emitter with source-span correlation.

use super::{
    LoweredFunction, LoweredInst, ShowcaseIntBin, ShowcaseOp, TailCallMode,
    collect_block_incoming_edges, llvm_ir_type_str, push_mapped_line,
};
use olang_mlir::PrintedTextArtifact;

/// Emits textual opaque-pointer LLVM 23 IR (`.ll`) with `source_line -> llvm_line_range` spans.
///
/// Lowers 63-bit tagged integers `(n << 1) | 1`, inline nursery bump allocations, `musttail` tail
/// recursion, fused local effect `phi` blocks, and `@olang_frametable_<unit>`.
///
/// # Arguments
/// * `clean_unit` - Sanitized unit identifier.
/// * `functions` - Normalized `oml` [`LoweredFunction`]s.
///
/// # Returns
/// [`PrintedTextArtifact`] containing opaque-pointer `.ll` text and source-line correlation map.
pub(super) fn emit_llvm_ir(clean_unit: &str, functions: &[LoweredFunction]) -> PrintedTextArtifact {
    let mut out = PrintedTextArtifact::default();
    let mut ln: u32 = 1;
    let total_safepoints: u32 = functions.iter().map(|f| f.safepoint_count).sum();

    push_mapped_line(
        &mut out,
        &mut ln,
        None,
        &format!("; ModuleID = 'olang_{clean_unit}'"),
    );
    push_mapped_line(
        &mut out,
        &mut ln,
        None,
        "target datalayout = \"e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128\"",
    );
    push_mapped_line(
        &mut out,
        &mut ln,
        None,
        "declare coldcc void @olang_rt_call_gc(ptr)",
    );
    push_mapped_line(
        &mut out,
        &mut ln,
        None,
        "declare i32 @host_write_stdout(ptr nocapture readonly, i32)",
    );
    push_mapped_line(
        &mut out,
        &mut ln,
        None,
        &format!(
            "@olang_frametable_{clean_unit} = constant {{ i64, [1 x i64] }} {{ i64 {total_safepoints}, [1 x i64] [i64 0] }}, align 8"
        ),
    );
    push_mapped_line(&mut out, &mut ln, None, "");

    for func in functions {
        emit_llvm_function(func, &mut out, &mut ln);
    }
    out
}

/// Emits one [`LoweredFunction`] in opaque-pointer LLVM IR format into `out`.
///
/// # Arguments
/// * `func` - Normalized [`LoweredFunction`].
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_function(
    func: &LoweredFunction,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let ret_s = func.ret_ty.map_or("void", llvm_ir_type_str);
    if func.blocks.is_empty() {
        let p_tys: Vec<&str> = func
            .params
            .iter()
            .map(|(_, t)| llvm_ir_type_str(*t))
            .collect();
        push_mapped_line(
            out,
            ln,
            func.fn_line,
            &format!(
                "declare tailcc {ret_s} @{}({})",
                func.sym_name,
                p_tys.join(", ")
            ),
        );
        return;
    }

    let p_defs: Vec<String> = func
        .params
        .iter()
        .map(|(id, t)| format!("{} %v{id}", llvm_ir_type_str(*t)))
        .collect();
    push_mapped_line(
        out,
        ln,
        func.fn_line,
        &format!(
            "define tailcc {ret_s} @{}({}) {{",
            func.sym_name,
            p_defs.join(", ")
        ),
    );

    let incoming = collect_block_incoming_edges(&func.blocks);
    let mut alloc_seq: u32 = 0;

    for blk in &func.blocks {
        push_mapped_line(out, ln, func.fn_line, &format!("bb{}:", blk.index));
        if blk.index > 0 && !blk.params.is_empty() {
            let preds = incoming.get(&blk.index).map_or(&[][..], Vec::as_slice);
            for (p_pos, &param_id) in blk.params.iter().enumerate() {
                let pairs: Vec<String> = preds
                    .iter()
                    .map(|(pred_bb, pargs)| {
                        let incoming_val = pargs
                            .get(p_pos)
                            .map_or_else(|| String::from("1"), |id| format!("%v{id}"));
                        format!("[ {incoming_val}, %bb{pred_bb} ]")
                    })
                    .collect();
                push_mapped_line(
                    out,
                    ln,
                    func.fn_line,
                    &format!("  %v{param_id} = phi i64 {}", pairs.join(", ")),
                );
            }
        }
        for inst in &blk.insts {
            emit_llvm_inst(func, inst, &mut alloc_seq, out, ln);
        }
    }

    push_mapped_line(out, ln, func.fn_line, "}");
    push_mapped_line(out, ln, None, "");
}

/// Emits a single [`LoweredInst`] as opaque-pointer LLVM IR lines into `out`.
///
/// # Arguments
/// * `func` - Enclosing [`LoweredFunction`].
/// * `inst` - Normalized [`LoweredInst`].
/// * `alloc_seq` - Monotonic counter for nursery bump slow-path labels.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_inst(
    func: &LoweredFunction,
    inst: &LoweredInst,
    alloc_seq: &mut u32,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let sl = inst.source_line.or(func.fn_line);
    match &inst.kind {
        ShowcaseOp::ConstI64 { dst, value } => {
            push_mapped_line(out, ln, sl, &format!("  %v{dst} = add i64 0, {value}"));
        }
        ShowcaseOp::ConstF64 { dst, bits } => emit_llvm_const_f64(*dst, *bits, sl, out, ln),
        ShowcaseOp::TagInt { dst, src } => emit_llvm_tag_int(*dst, *src, sl, out, ln),
        ShowcaseOp::UntagInt { dst, src } => {
            push_mapped_line(out, ln, sl, &format!("  %v{dst} = ashr i64 %v{src}, 1"));
        }
        ShowcaseOp::IntBin { dst, op, lhs, rhs } => {
            emit_llvm_int_bin((*dst, *lhs, *rhs), *op, sl, out, ln);
        }
        ShowcaseOp::Icmp {
            dst,
            pred,
            lhs,
            rhs,
        } => emit_llvm_icmp((*dst, *lhs, *rhs), pred, sl, out, ln),
        ShowcaseOp::MakeHeader { dst, wosize, tag } => {
            emit_llvm_make_header((*dst, *wosize, *tag), sl, out, ln);
        }
        ShowcaseOp::AllocSmall {
            dst,
            domain,
            header,
        } => emit_llvm_alloc_small((*dst, *domain, *header), alloc_seq, sl, out, ln),
        ShowcaseOp::LoadField { dst, block, index } => {
            emit_llvm_gep_load("i64", "blk", (*dst, *block, *index), sl, out, ln);
        }
        ShowcaseOp::StoreField {
            block,
            index,
            value,
        } => emit_llvm_gep_store(
            "i64",
            "st",
            (*block, *index, *value),
            alloc_seq,
            sl,
            out,
            ln,
        ),
        ShowcaseOp::FloatArrayGet { dst, array, index } => {
            emit_llvm_gep_load("double", "fa", (*dst, *array, *index), sl, out, ln);
        }
        ShowcaseOp::FloatArraySet {
            array,
            index,
            value,
        } => emit_llvm_gep_store(
            "double",
            "fas",
            (*array, *index, *value),
            alloc_seq,
            sl,
            out,
            ln,
        ),
        ShowcaseOp::Call {
            dst,
            callee,
            args,
            tail,
        } => emit_llvm_call(func, (*dst, callee, args, *tail), sl, out, ln),
        ShowcaseOp::RuntimeIntrinsic {
            dst,
            helper,
            operands,
        } => emit_llvm_runtime_intrinsic(*dst, helper, operands, sl, out, ln),
        ShowcaseOp::Br { dest, .. } => {
            push_mapped_line(out, ln, sl, &format!("  br label %bb{dest}"));
        }
        ShowcaseOp::CondBr {
            cond,
            true_dest,
            false_dest,
            ..
        } => emit_llvm_cond_br((*cond, *true_dest, *false_dest), alloc_seq, sl, out, ln),
        ShowcaseOp::Switch {
            flag,
            default_dest,
            cases,
        } => emit_llvm_switch(*flag, *default_dest, cases, sl, out, ln),
        ShowcaseOp::Return { val } => emit_llvm_return(func, *val, sl, out, ln),
    }
}

/// Emits a `bitcast i64 <bits> to double` floating-point constant in LLVM IR.
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `bits` - IEEE-754 raw 64-bit representation.
/// * `sl` - Optional 1-based source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_const_f64(
    dst: u32,
    bits: u64,
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %v{dst} = bitcast i64 {bits} to double"),
    );
}

/// Emits a 64-bit integer binary arithmetic or bitwise instruction in LLVM IR.
///
/// # Arguments
/// * `ids` - `(dst, lhs, rhs)` SSA IDs.
/// * `op` - [`ShowcaseIntBin`] operation selector.
/// * `sl` - Optional 1-based source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_int_bin(
    ids: (u32, u32, u32),
    op: ShowcaseIntBin,
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (dst, lhs, rhs) = ids;
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %v{dst} = {} i64 %v{lhs}, %v{rhs}", op.llvm_mnemonic()),
    );
}

/// Emits 63-bit OCaml integer tagging (`(v << 1) | 1`) in LLVM IR.
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `src` - Untapped integer operand SSA ID.
/// * `sl` - Optional 1-based source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_tag_int(
    dst: u32,
    src: u32,
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %tag_shl_{dst} = shl i64 %v{src}, 1"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %v{dst} = or disjoint i64 %tag_shl_{dst}, 1"),
    );
}

/// Emits an `icmp` comparison followed by `zext i1 ... to i64` in LLVM IR.
///
/// # Arguments
/// * `ids` - `(dst, lhs, rhs)` SSA IDs.
/// * `pred` - LLVM `icmp` predicate string.
/// * `sl` - Optional 1-based source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_icmp(
    ids: (u32, u32, u32),
    pred: &str,
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (dst, lhs, rhs) = ids;
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %cmp_{dst} = icmp {pred} i64 %v{lhs}, %v{rhs}"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %v{dst} = zext i1 %cmp_{dst} to i64"),
    );
}

/// Emits 64-bit OCaml block header construction (`(wosize << 10) | tag`) in LLVM IR.
///
/// # Arguments
/// * `ids` - `(dst, wosize, tag)` SSA IDs.
/// * `sl` - Optional 1-based source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_make_header(
    ids: (u32, u32, u32),
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (dst, wosize, tag) = ids;
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %hdr_wo_{dst} = shl i64 %v{wosize}, 10"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %v{dst} = or i64 %hdr_wo_{dst}, %v{tag}"),
    );
}

/// Emits an `i64 -> i1` conditional branch instruction sequence in LLVM IR.
///
/// # Arguments
/// * `targets` - `(cond, true_dest, false_dest)` SSA ID and destination block indices.
/// * `alloc_seq` - Monotonic counter for temporary branch SSA names.
/// * `sl` - Optional 1-based source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_cond_br(
    targets: (u32, u32, u32),
    alloc_seq: &mut u32,
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (cond, true_dest, false_dest) = targets;
    let seq = *alloc_seq;
    *alloc_seq = alloc_seq.saturating_add(1);
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %cbr_{seq} = trunc i64 %v{cond} to i1"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  br i1 %cbr_{seq}, label %bb{true_dest}, label %bb{false_dest}"),
    );
}

/// Emits a multi-way `switch i64` terminator in LLVM IR.
///
/// # Arguments
/// * `flag` - Discriminant SSA ID.
/// * `default_dest` - Fallback block index.
/// * `cases` - `(case_value, dest_block)` arm pairs.
/// * `sl` - Optional 1-based source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_switch(
    flag: u32,
    default_dest: u32,
    cases: &[(i64, u32)],
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let arms: Vec<String> = cases
        .iter()
        .map(|(v, b)| format!("i64 {v}, label %bb{b}"))
        .collect();
    push_mapped_line(
        out,
        ln,
        sl,
        &format!(
            "  switch i64 %v{flag}, label %bb{default_dest} [ {} ]",
            arms.join(" ")
        ),
    );
}

/// Emits a `ret` terminator in LLVM IR.
///
/// # Arguments
/// * `func` - Enclosing [`LoweredFunction`] supplying return type metadata.
/// * `val` - Optional returned SSA ID (`None` for `ret void`).
/// * `sl` - Optional 1-based source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_return(
    func: &LoweredFunction,
    val: Option<u32>,
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    match val {
        Some(v) => {
            let rt = func.ret_ty.map_or("i64", llvm_ir_type_str);
            push_mapped_line(out, ln, sl, &format!("  ret {rt} %v{v}"));
        }
        None => push_mapped_line(out, ln, sl, "  ret void"),
    }
}

/// Emits inline minor-heap nursery bump-allocation LLVM IR (`young_ptr` check + `@olang_rt_call_gc` slow path).
///
/// # Arguments
/// * `ids` - `(dst, domain, header)` SSA IDs.
/// * `alloc_seq` - Monotonic label counter.
/// * `sl` - Optional 1-based OCaml source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_alloc_small(
    ids: (u32, u32, u32),
    alloc_seq: &mut u32,
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (dst, domain, header) = ids;
    let seq = *alloc_seq;
    *alloc_seq = alloc_seq.saturating_add(1);
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %yp_slot_{seq} = getelementptr inbounds nuw i8, ptr %v{domain}, i64 0"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %yl_slot_{seq} = getelementptr inbounds nuw i8, ptr %v{domain}, i64 8"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %yp_cur_{seq} = load i64, ptr %yp_slot_{seq}, align 8"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %yl_cur_{seq} = load i64, ptr %yl_slot_{seq}, align 8"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %wo_{seq} = lshr i64 %v{header}, 10"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %words_{seq} = add nuw i64 %wo_{seq}, 1"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %bytes_{seq} = shl i64 %words_{seq}, 3"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %yp_next_{seq} = sub i64 %yp_cur_{seq}, %bytes_{seq}"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %need_gc_{seq} = icmp ult i64 %yp_next_{seq}, %yl_cur_{seq}"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  br i1 %need_gc_{seq}, label %gc_slow_{seq}, label %gc_fast_{seq}"),
    );
    push_mapped_line(out, ln, sl, &format!("gc_slow_{seq}:"));
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  call coldcc void @olang_rt_call_gc(ptr %v{domain})"),
    );
    push_mapped_line(out, ln, sl, &format!("  br label %gc_fast_{seq}"));
    push_mapped_line(out, ln, sl, &format!("gc_fast_{seq}:"));
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  store i64 %yp_next_{seq}, ptr %yp_slot_{seq}, align 8"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %hdr_ptr_{seq} = inttoptr i64 %yp_next_{seq} to ptr"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  store i64 %v{header}, ptr %hdr_ptr_{seq}, align 8"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %v{dst} = add nuw i64 %yp_next_{seq}, 8"),
    );
}

/// Emits an opaque-pointer `inttoptr` + `getelementptr` + `load` triple in LLVM IR.
///
/// # Arguments
/// * `elem_ty` - Element LLVM IR type (`"i64"` or `"double"`).
/// * `tag` - SSA name prefix.
/// * `ids` - `(dst, base, index)` SSA IDs.
/// * `sl` - Optional 1-based source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_gep_load(
    elem_ty: &str,
    tag: &str,
    ids: (u32, u32, u32),
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (dst, base, index) = ids;
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %{tag}_base_{dst} = inttoptr i64 %v{base} to ptr"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!(
            "  %{tag}_ptr_{dst} = getelementptr inbounds {elem_ty}, ptr %{tag}_base_{dst}, i64 %v{index}"
        ),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %v{dst} = load {elem_ty}, ptr %{tag}_ptr_{dst}, align 8"),
    );
}

/// Emits an opaque-pointer `inttoptr` + `getelementptr` + `store` triple in LLVM IR.
///
/// # Arguments
/// * `elem_ty` - Element LLVM IR type (`"i64"` or `"double"`).
/// * `tag` - SSA name prefix.
/// * `ids` - `(base, index, value)` SSA IDs.
/// * `alloc_seq` - Monotonic SSA disambiguator.
/// * `sl` - Optional 1-based source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_gep_store(
    elem_ty: &str,
    tag: &str,
    ids: (u32, u32, u32),
    alloc_seq: &mut u32,
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (base, index, value) = ids;
    let seq = *alloc_seq;
    *alloc_seq = alloc_seq.saturating_add(1);
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  %{tag}_base_{seq} = inttoptr i64 %v{base} to ptr"),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!(
            "  %{tag}_ptr_{seq} = getelementptr inbounds {elem_ty}, ptr %{tag}_base_{seq}, i64 %v{index}"
        ),
    );
    push_mapped_line(
        out,
        ln,
        sl,
        &format!("  store {elem_ty} %v{value}, ptr %{tag}_ptr_{seq}, align 8"),
    );
}

/// Emits a `call tailcc` or `musttail call tailcc` LLVM IR instruction.
///
/// # Arguments
/// * `func` - Enclosing [`LoweredFunction`].
/// * `call_spec` - `(dst, callee, args, tail)` call metadata.
/// * `sl` - Optional 1-based source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_call(
    func: &LoweredFunction,
    call_spec: (Option<u32>, &str, &[u32], TailCallMode),
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (dst, callee, args, tail) = call_spec;
    let fargs: Vec<String> = args
        .iter()
        .enumerate()
        .map(|(i, id)| {
            if i == 0
                && func
                    .params
                    .first()
                    .is_some_and(|(_, t)| llvm_ir_type_str(*t) == "ptr")
            {
                format!("ptr %v{id}")
            } else {
                format!("i64 %v{id}")
            }
        })
        .collect();
    let prefix = match tail {
        TailCallMode::TailCall => "musttail call tailcc",
        TailCallMode::Standard => "call tailcc",
    };
    if let Some(d) = dst {
        push_mapped_line(
            out,
            ln,
            sl,
            &format!("  %v{d} = {prefix} i64 @{callee}({})", fargs.join(", ")),
        );
        if tail == TailCallMode::TailCall {
            push_mapped_line(out, ln, sl, &format!("  ret i64 %v{d}"));
        }
    } else {
        push_mapped_line(
            out,
            ln,
            sl,
            &format!("  {prefix} void @{callee}({})", fargs.join(", ")),
        );
        if tail == TailCallMode::TailCall {
            push_mapped_line(out, ln, sl, "  ret void");
        }
    }
}

/// Emits a commented runtime intrinsic placeholder line in LLVM IR.
///
/// # Arguments
/// * `dst` - Optional result SSA ID.
/// * `helper` - Runtime intrinsic label.
/// * `operands` - Operand SSA IDs.
/// * `sl` - Optional 1-based source line.
/// * `out` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_llvm_runtime_intrinsic(
    dst: Option<u32>,
    helper: &str,
    operands: &[u32],
    sl: Option<u32>,
    out: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let comment_ops: Vec<String> = operands.iter().map(|id| format!("%v{id}")).collect();
    if let Some(d) = dst {
        push_mapped_line(
            out,
            ln,
            sl,
            &format!(
                "  %v{d} = add i64 0, 1 ; {helper}({})",
                comment_ops.join(", ")
            ),
        );
    } else {
        push_mapped_line(
            out,
            ln,
            sl,
            &format!("  ; {helper}({})", comment_ops.join(", ")),
        );
    }
}
