// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Pure-Rust `x86_64` SysV and `AArch64` AAPCS64 native assembly showcase emitters.

use super::{LoweredFunction, LoweredInst, ShowcaseOp, TailCallMode, push_mapped_line};
use olang_mlir::PrintedTextArtifact;

/// Emits `SysV` 64-bit `x86_64` assembly (`.s`) with `source_line -> asm_line_range` spans.
///
/// Shows `%r15` nursery pointer bump allocation, 63-bit tagged shifts, and `jmp` tail calls.
///
/// # Arguments
/// * `clean_unit` - Sanitized compilation unit name.
/// * `functions` - Normalized [`LoweredFunction`]s.
///
/// # Returns
/// [`PrintedTextArtifact`] containing `SysV` `x86_64` `.s` assembly and source-line map.
pub(super) fn emit_x86_64_asm(
    clean_unit: &str,
    functions: &[LoweredFunction],
) -> PrintedTextArtifact {
    let mut asm = PrintedTextArtifact::default();
    let mut ln: u32 = 1;
    push_mapped_line(&mut asm, &mut ln, None, "\t.text");
    push_mapped_line(
        &mut asm,
        &mut ln,
        None,
        &format!("\t.file\t\"olang_{clean_unit}.ml\""),
    );

    let mut label_seq: u32 = 0;
    for func in functions {
        if func.blocks.is_empty() {
            continue;
        }
        push_mapped_line(
            &mut asm,
            &mut ln,
            func.fn_line,
            &format!("\t.globl\t{}", func.sym_name),
        );
        push_mapped_line(&mut asm, &mut ln, func.fn_line, "\t.p2align\t4");
        push_mapped_line(
            &mut asm,
            &mut ln,
            func.fn_line,
            &format!("{}:", func.sym_name),
        );

        for blk in &func.blocks {
            if blk.index > 0 {
                push_mapped_line(
                    &mut asm,
                    &mut ln,
                    func.fn_line,
                    &format!(".L{}_bb{}:", func.sym_name, blk.index),
                );
            }
            for inst in &blk.insts {
                emit_x86_64_inst(func, inst, &mut label_seq, &mut asm, &mut ln);
            }
        }
    }
    asm
}

/// Emits one [`LoweredInst`] as `SysV` `x86_64` instructions (`%r14` domain, `%r15` `young_ptr`).
///
/// # Arguments
/// * `func` - Enclosing [`LoweredFunction`].
/// * `inst` - Normalized [`LoweredInst`].
/// * `label_seq` - Unique local label counter.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_x86_64_inst(
    func: &LoweredFunction,
    inst: &LoweredInst,
    label_seq: &mut u32,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let sl = inst.source_line.or(func.fn_line);
    match &inst.kind {
        ShowcaseOp::ConstI64 { dst, value } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!("\tmovabsq\t${value}, %rax\t\t# %v{dst}"),
            );
        }
        ShowcaseOp::ConstF64 { dst, bits } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!("\tmovabsq\t${bits}, %rax\t\t# f64 %v{dst}"),
            );
        }
        ShowcaseOp::TagInt { dst, src } => emit_x86_64_tag_int(*dst, *src, sl, asm, ln),
        ShowcaseOp::UntagInt { dst, src } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!("\tsarq\t$1, %rax\t\t\t# untag_int %v{src} -> %v{dst}"),
            );
        }
        ShowcaseOp::IntBin { dst, op, lhs, rhs } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!(
                    "\t{}\t%rcx, %rax\t\t# %v{dst} = %v{lhs}, %v{rhs}",
                    op.x86_mnemonic()
                ),
            );
        }
        ShowcaseOp::Icmp { dst, pred, .. } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!("\tcmpq\t%rcx, %rax\t\t# icmp {pred} -> %v{dst}"),
            );
        }
        ShowcaseOp::MakeHeader { dst, .. } => emit_x86_64_make_header(*dst, sl, asm, ln),
        ShowcaseOp::AllocSmall { dst, .. } => {
            emit_x86_64_alloc_small(*dst, label_seq, sl, asm, ln);
        }
        ShowcaseOp::LoadField { dst, .. } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!("\tmovq\t(%rax,%rcx,8), %rax\t# load_field -> %v{dst}"),
            );
        }
        ShowcaseOp::StoreField { .. } => {
            push_mapped_line(asm, ln, sl, "\tmovq\t%rdx, (%rax,%rcx,8)\t# store_field");
        }
        ShowcaseOp::FloatArrayGet { dst, .. } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!("\tmovupd\t(%rax,%rcx,8), %xmm0\t# floatarray load -> %v{dst}"),
            );
        }
        ShowcaseOp::FloatArraySet { .. } => emit_x86_64_float_array_set(sl, asm, ln),
        ShowcaseOp::Call { callee, tail, .. } => emit_x86_64_call(callee, *tail, sl, asm, ln),
        ShowcaseOp::RuntimeIntrinsic { helper, .. } => {
            push_mapped_line(asm, ln, sl, &format!("\t# intrinsic {helper}"));
        }
        ShowcaseOp::Br { dest, .. } => {
            push_mapped_line(asm, ln, sl, &format!("\tjmp\t.L{}_bb{dest}", func.sym_name));
        }
        ShowcaseOp::CondBr {
            true_dest,
            false_dest,
            ..
        } => emit_x86_64_cond_br(&func.sym_name, (*true_dest, *false_dest), sl, asm, ln),
        ShowcaseOp::Switch { default_dest, .. } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!(
                    "\tjmp\t.L{}_bb{default_dest}\t# switch dispatch",
                    func.sym_name
                ),
            );
        }
        ShowcaseOp::Return { .. } => push_mapped_line(asm, ln, sl, "\tretq"),
    }
}

/// Emits `SysV` `x86_64` 63-bit integer tagging instructions (`shlq $1` + `orq $1`).
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `src` - Source SSA ID.
/// * `sl` - Optional 1-based source line.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_x86_64_tag_int(
    dst: u32,
    src: u32,
    sl: Option<u32>,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(asm, ln, sl, &format!("\t# tag_int %v{src} -> %v{dst}"));
    push_mapped_line(asm, ln, sl, "\tshlq\t$1, %rax");
    push_mapped_line(asm, ln, sl, "\torq\t$1, %rax");
}

/// Emits `SysV` `x86_64` OCaml block header construction (`shlq $10` + `orq`).
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `sl` - Optional 1-based source line.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_x86_64_make_header(
    dst: u32,
    sl: Option<u32>,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(
        asm,
        ln,
        sl,
        &format!("\tshlq\t$10, %rax\t\t# make_header -> %v{dst}"),
    );
    push_mapped_line(asm, ln, sl, "\torq\t%rcx, %rax");
}

/// Emits `SysV` `x86_64` packed `f64x2` SSE2 store instructions.
///
/// # Arguments
/// * `sl` - Optional 1-based source line.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_x86_64_float_array_set(
    sl: Option<u32>,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(asm, ln, sl, "\taddpd\t%xmm1, %xmm0");
    push_mapped_line(
        asm,
        ln,
        sl,
        "\tmovupd\t%xmm0, (%rax,%rcx,8)\t# floatarray store",
    );
}

/// Emits `SysV` `x86_64` direct call (`callq`) or tail call (`jmp`).
///
/// # Arguments
/// * `callee` - Target symbol name.
/// * `tail` - [`TailCallMode`] selector.
/// * `sl` - Optional 1-based source line.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_x86_64_call(
    callee: &str,
    tail: TailCallMode,
    sl: Option<u32>,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    match tail {
        TailCallMode::TailCall => {
            push_mapped_line(asm, ln, sl, &format!("\tjmp\t{callee}\t\t\t# tail call"));
        }
        TailCallMode::Standard => push_mapped_line(asm, ln, sl, &format!("\tcallq\t{callee}")),
    }
}

/// Emits `SysV` `x86_64` conditional branch instructions (`testq`, `jne`, `jmp`).
///
/// # Arguments
/// * `sym_name` - Enclosing function symbol name.
/// * `dests` - `(true_dest, false_dest)` target block indices.
/// * `sl` - Optional 1-based source line.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_x86_64_cond_br(
    sym_name: &str,
    dests: (u32, u32),
    sl: Option<u32>,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (true_dest, false_dest) = dests;
    push_mapped_line(asm, ln, sl, "\ttestq\t%rax, %rax");
    push_mapped_line(asm, ln, sl, &format!("\tjne\t.L{sym_name}_bb{true_dest}"));
    push_mapped_line(asm, ln, sl, &format!("\tjmp\t.L{sym_name}_bb{false_dest}"));
}

/// Emits `SysV` `x86_64` inline `%r15` nursery bump-allocation instructions.
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `label_seq` - Unique local label counter.
/// * `sl` - Optional 1-based source line.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_x86_64_alloc_small(
    dst: u32,
    label_seq: &mut u32,
    sl: Option<u32>,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let seq = *label_seq;
    *label_seq = label_seq.saturating_add(1);
    push_mapped_line(
        asm,
        ln,
        sl,
        &format!("\tsubq\t$24, %r15\t\t# nursery bump young_ptr -> %v{dst}"),
    );
    push_mapped_line(asm, ln, sl, "\tcmpq\t8(%r14), %r15");
    push_mapped_line(asm, ln, sl, &format!("\tjae\t.Lgc_ok_{seq}"));
    push_mapped_line(asm, ln, sl, "\tcallq\tolang_rt_call_gc");
    push_mapped_line(asm, ln, sl, &format!(".Lgc_ok_{seq}:"));
    push_mapped_line(asm, ln, sl, "\tmovq\t%rax, (%r15)");
    push_mapped_line(asm, ln, sl, "\tleaq\t8(%r15), %rax");
}

/// Emits AAPCS64 `AArch64` assembly (`.s`) with `source_line -> asm_line_range` spans.
///
/// Shows `x28` nursery bump allocation, `lsl`/`orr`/`asr` 63-bit tagging, `b` tail calls, and NEON `v0.2d`.
///
/// # Arguments
/// * `clean_unit` - Sanitized compilation unit name.
/// * `functions` - Normalized [`LoweredFunction`]s.
///
/// # Returns
/// [`PrintedTextArtifact`] containing AAPCS64 `AArch64` `.s` assembly and source-line map.
pub(super) fn emit_aarch64_asm(
    clean_unit: &str,
    functions: &[LoweredFunction],
) -> PrintedTextArtifact {
    let mut asm = PrintedTextArtifact::default();
    let mut ln: u32 = 1;
    push_mapped_line(&mut asm, &mut ln, None, "\t.text");
    push_mapped_line(
        &mut asm,
        &mut ln,
        None,
        &format!("\t.file\t\"olang_{clean_unit}.ml\""),
    );

    let mut label_seq: u32 = 0;
    for func in functions {
        if func.blocks.is_empty() {
            continue;
        }
        push_mapped_line(
            &mut asm,
            &mut ln,
            func.fn_line,
            &format!("\t.global\t{}", func.sym_name),
        );
        push_mapped_line(&mut asm, &mut ln, func.fn_line, "\t.p2align\t2");
        push_mapped_line(
            &mut asm,
            &mut ln,
            func.fn_line,
            &format!("{}:", func.sym_name),
        );

        for blk in &func.blocks {
            if blk.index > 0 {
                push_mapped_line(
                    &mut asm,
                    &mut ln,
                    func.fn_line,
                    &format!(".L{}_bb{}:", func.sym_name, blk.index),
                );
            }
            for inst in &blk.insts {
                emit_aarch64_inst(func, inst, &mut label_seq, &mut asm, &mut ln);
            }
        }
    }
    asm
}

/// Emits one [`LoweredInst`] as AAPCS64 `AArch64` instructions (`x27` domain, `x28` `young_ptr`, `v0.2d` NEON).
///
/// # Arguments
/// * `func` - Enclosing [`LoweredFunction`].
/// * `inst` - Normalized [`LoweredInst`].
/// * `label_seq` - Unique local label counter.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_aarch64_inst(
    func: &LoweredFunction,
    inst: &LoweredInst,
    label_seq: &mut u32,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let sl = inst.source_line.or(func.fn_line);
    match &inst.kind {
        ShowcaseOp::ConstI64 { dst, value } => {
            push_mapped_line(asm, ln, sl, &format!("\tmov\tx0, #{value}\t\t\t// %v{dst}"));
        }
        ShowcaseOp::ConstF64 { dst, bits } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!("\tldr\td0, ={bits}\t\t\t// f64 %v{dst}"),
            );
        }
        ShowcaseOp::TagInt { dst, src } => emit_aarch64_tag_int(*dst, *src, sl, asm, ln),
        ShowcaseOp::UntagInt { dst, src } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!("\tasr\tx0, x0, #1\t\t\t// untag_int %v{src} -> %v{dst}"),
            );
        }
        ShowcaseOp::IntBin { dst, op, lhs, rhs } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!(
                    "\t{}\tx0, x0, x1\t\t// %v{dst} = %v{lhs}, %v{rhs}",
                    op.arm64_mnemonic()
                ),
            );
        }
        ShowcaseOp::Icmp { dst, pred, .. } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!("\tcmp\tx0, x1\t\t\t// icmp {pred} -> %v{dst}"),
            );
        }
        ShowcaseOp::MakeHeader { dst, .. } => emit_aarch64_make_header(*dst, sl, asm, ln),
        ShowcaseOp::AllocSmall { dst, .. } => {
            emit_aarch64_alloc_small(*dst, label_seq, sl, asm, ln);
        }
        ShowcaseOp::LoadField { dst, .. } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!("\tldr\tx0, [x0, x1, lsl #3]\t// load_field -> %v{dst}"),
            );
        }
        ShowcaseOp::StoreField { .. } => {
            push_mapped_line(asm, ln, sl, "\tstr\tx2, [x0, x1, lsl #3]\t// store_field");
        }
        ShowcaseOp::FloatArrayGet { dst, .. } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!("\tldr\tq0, [x0, x1, lsl #3]\t// NEON f64x2 load -> %v{dst}"),
            );
        }
        ShowcaseOp::FloatArraySet { .. } => emit_aarch64_float_array_set(sl, asm, ln),
        ShowcaseOp::Call { callee, tail, .. } => emit_aarch64_call(callee, *tail, sl, asm, ln),
        ShowcaseOp::RuntimeIntrinsic { helper, .. } => {
            push_mapped_line(asm, ln, sl, &format!("\t// intrinsic {helper}"));
        }
        ShowcaseOp::Br { dest, .. } => {
            push_mapped_line(asm, ln, sl, &format!("\tb\t.L{}_bb{dest}", func.sym_name));
        }
        ShowcaseOp::CondBr {
            true_dest,
            false_dest,
            ..
        } => emit_aarch64_cond_br(&func.sym_name, (*true_dest, *false_dest), sl, asm, ln),
        ShowcaseOp::Switch { default_dest, .. } => {
            push_mapped_line(
                asm,
                ln,
                sl,
                &format!(
                    "\tb\t.L{}_bb{default_dest}\t// switch dispatch",
                    func.sym_name
                ),
            );
        }
        ShowcaseOp::Return { .. } => push_mapped_line(asm, ln, sl, "\tret"),
    }
}

/// Emits AAPCS64 `AArch64` 63-bit integer tagging instructions (`lsl` + `orr`).
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `src` - Source SSA ID.
/// * `sl` - Optional 1-based source line.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_aarch64_tag_int(
    dst: u32,
    src: u32,
    sl: Option<u32>,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(
        asm,
        ln,
        sl,
        &format!("\tlsl\tx0, x0, #1\t\t\t// tag_int %v{src} -> %v{dst}"),
    );
    push_mapped_line(asm, ln, sl, "\torr\tx0, x0, #1");
}

/// Emits AAPCS64 `AArch64` OCaml block header construction (`lsl #10` + `orr`).
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `sl` - Optional 1-based source line.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_aarch64_make_header(
    dst: u32,
    sl: Option<u32>,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(
        asm,
        ln,
        sl,
        &format!("\tlsl\tx9, x0, #10\t\t\t// make_header -> %v{dst}"),
    );
    push_mapped_line(asm, ln, sl, "\torr\tx9, x9, x1");
}

/// Emits AAPCS64 `AArch64` NEON `v0.2d` vector add and store instructions.
///
/// # Arguments
/// * `sl` - Optional 1-based source line.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_aarch64_float_array_set(
    sl: Option<u32>,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(
        asm,
        ln,
        sl,
        "\tfadd\tv0.2d, v0.2d, v1.2d\t// NEON f64x2 vector op",
    );
    push_mapped_line(
        asm,
        ln,
        sl,
        "\tstr\tq0, [x0, x1, lsl #3]\t// NEON f64x2 store",
    );
}

/// Emits AAPCS64 `AArch64` direct call (`bl`) or tail call (`b`).
///
/// # Arguments
/// * `callee` - Target symbol name.
/// * `tail` - [`TailCallMode`] selector.
/// * `sl` - Optional 1-based source line.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_aarch64_call(
    callee: &str,
    tail: TailCallMode,
    sl: Option<u32>,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    match tail {
        TailCallMode::TailCall => {
            push_mapped_line(asm, ln, sl, &format!("\tb\t{callee}\t\t\t// tail call"));
        }
        TailCallMode::Standard => push_mapped_line(asm, ln, sl, &format!("\tbl\t{callee}")),
    }
}

/// Emits AAPCS64 `AArch64` conditional branch instructions (`cbnz` + `b`).
///
/// # Arguments
/// * `sym_name` - Enclosing function symbol name.
/// * `dests` - `(true_dest, false_dest)` target block indices.
/// * `sl` - Optional 1-based source line.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_aarch64_cond_br(
    sym_name: &str,
    dests: (u32, u32),
    sl: Option<u32>,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (true_dest, false_dest) = dests;
    push_mapped_line(
        asm,
        ln,
        sl,
        &format!("\tcbnz\tx0, .L{sym_name}_bb{true_dest}"),
    );
    push_mapped_line(asm, ln, sl, &format!("\tb\t.L{sym_name}_bb{false_dest}"));
}

/// Emits AAPCS64 `AArch64` inline `x28` nursery bump-allocation instructions.
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `label_seq` - Unique local label counter.
/// * `sl` - Optional 1-based source line.
/// * `asm` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_aarch64_alloc_small(
    dst: u32,
    label_seq: &mut u32,
    sl: Option<u32>,
    asm: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let seq = *label_seq;
    *label_seq = label_seq.saturating_add(1);
    push_mapped_line(
        asm,
        ln,
        sl,
        &format!("\tsub\tx28, x28, #24\t\t// nursery bump young_ptr -> %v{dst}"),
    );
    push_mapped_line(asm, ln, sl, "\tldr\tx16, [x27, #8]");
    push_mapped_line(asm, ln, sl, "\tcmp\tx28, x16");
    push_mapped_line(asm, ln, sl, &format!("\tb.hs\t.Larm_gc_ok_{seq}"));
    push_mapped_line(asm, ln, sl, "\tbl\tolang_rt_call_gc");
    push_mapped_line(asm, ln, sl, &format!(".Larm_gc_ok_{seq}:"));
    push_mapped_line(asm, ln, sl, "\tstr\tx9, [x28]");
    push_mapped_line(asm, ln, sl, "\tadd\tx0, x28, #8");
}
