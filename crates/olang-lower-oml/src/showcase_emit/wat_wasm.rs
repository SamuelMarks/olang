// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Pure-Rust WebAssembly `.wat` text emitter and standalone `.wasm` binary encoder.

use super::{
    LoweredFunction, LoweredInst, ShowcaseIntBin, ShowcaseOp, TailCallMode, push_mapped_line,
};
use olang_mlir::PrintedTextArtifact;

/// Emits WebAssembly Text Format (`.wat`) and a valid standalone `.wasm` binary module.
///
/// Features `host_write_stdout` imports, `i64` 63-bit tagged arithmetic, `return_call` (`0x12`) tail
/// calls, and `simd128` (`0xFD` `f64x2`) floatarray vector loops.
///
/// # Arguments
/// * `clean_unit` - Sanitized unit identifier.
/// * `functions` - Normalized [`LoweredFunction`]s.
///
/// # Returns
/// Pair `(wat_artifact, standalone_wasm_bytes)`.
pub(super) fn emit_wat_and_wasm(
    clean_unit: &str,
    functions: &[LoweredFunction],
) -> (PrintedTextArtifact, Vec<u8>) {
    let mut wat = PrintedTextArtifact::default();
    let mut ln: u32 = 1;

    push_mapped_line(
        &mut wat,
        &mut ln,
        None,
        &format!("(module $olang_{clean_unit}"),
    );
    push_mapped_line(
        &mut wat,
        &mut ln,
        None,
        "  (import \"env\" \"host_write_stdout\" (func $host_write_stdout (param i32 i32) (result i32)))",
    );
    push_mapped_line(&mut wat, &mut ln, None, "  (memory (export \"memory\") 4)");
    push_mapped_line(
        &mut wat,
        &mut ln,
        None,
        "  (global $young_ptr (mut i32) (i32.const 262144))",
    );

    // Emit SIMD128 `f64x2` unboxed floatarray vector loop kernel (`Double_array_tag = 254`).
    let first_fa_line = functions
        .iter()
        .find(|f| f.uses_float_array)
        .and_then(|f| f.fn_line);
    push_mapped_line(
        &mut wat,
        &mut ln,
        first_fa_line,
        "  (func $olang_simd_f64x2_add_loop (export \"olang_simd_f64x2_add_loop\") (param $dst i32) (param $src i32) (param $bytes i32)",
    );
    push_mapped_line(&mut wat, &mut ln, first_fa_line, "    (local $off i32)");
    push_mapped_line(
        &mut wat,
        &mut ln,
        first_fa_line,
        "    (block $exit (loop $simd_step",
    );
    push_mapped_line(
        &mut wat,
        &mut ln,
        first_fa_line,
        "      (br_if $exit (i32.ge_u (local.get $off) (local.get $bytes)))",
    );
    push_mapped_line(
        &mut wat,
        &mut ln,
        first_fa_line,
        "      (v128.store (i32.add (local.get $dst) (local.get $off))",
    );
    push_mapped_line(
        &mut wat,
        &mut ln,
        first_fa_line,
        "        (f64x2.add (v128.load (i32.add (local.get $dst) (local.get $off)))",
    );
    push_mapped_line(
        &mut wat,
        &mut ln,
        first_fa_line,
        "                   (v128.load (i32.add (local.get $src) (local.get $off)))))",
    );
    push_mapped_line(
        &mut wat,
        &mut ln,
        first_fa_line,
        "      (local.set $off (i32.add (local.get $off) (i32.const 16)))",
    );
    push_mapped_line(&mut wat, &mut ln, first_fa_line, "      (br $simd_step))))");

    for func in functions {
        if func.blocks.is_empty() {
            continue;
        }
        emit_wat_function(func, &mut wat, &mut ln);
    }

    push_mapped_line(&mut wat, &mut ln, None, ")");
    let wasm_bytes = encode_standalone_showcase_wasm(clean_unit, functions);
    (wat, wasm_bytes)
}

/// Emits one defined [`LoweredFunction`] into `.wat` format with `return_call`, 63-bit tagged `i64`
/// arithmetic, and `$young_ptr` nursery bump allocations.
///
/// # Arguments
/// * `func` - Normalized [`LoweredFunction`].
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_function(
    func: &LoweredFunction,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let params_s: Vec<String> = func
        .params
        .iter()
        .map(|(id, _)| format!("(param $v{id} i64)"))
        .collect();
    let res_s = if func.ret_ty.is_some() {
        " (result i64)"
    } else {
        ""
    };
    let header = if params_s.is_empty() {
        format!(
            "  (func ${sym} (export \"{sym}\"){res_s}",
            sym = func.sym_name
        )
    } else {
        format!(
            "  (func ${sym} (export \"{sym}\") {}{res_s}",
            params_s.join(" "),
            sym = func.sym_name
        )
    };
    push_mapped_line(wat, ln, func.fn_line, &header);

    for blk in &func.blocks {
        if blk.index > 0 {
            push_mapped_line(
                wat,
                ln,
                func.fn_line,
                &format!("    ;; ^bb{} (SSA merge / effect handler block)", blk.index),
            );
        }
        for inst in &blk.insts {
            emit_wat_inst(func, inst, wat, ln);
        }
    }
    push_mapped_line(wat, ln, func.fn_line, "  )");
}

/// Emits one [`LoweredInst`] in WebAssembly Text Format (`.wat`).
///
/// # Arguments
/// * `func` - Enclosing [`LoweredFunction`].
/// * `inst` - Normalized [`LoweredInst`].
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_inst(
    func: &LoweredFunction,
    inst: &LoweredInst,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let sl = inst.source_line.or(func.fn_line);
    match &inst.kind {
        ShowcaseOp::ConstI64 { dst, value } => emit_wat_const_i64(*dst, *value, sl, wat, ln),
        ShowcaseOp::ConstF64 { dst, bits } => emit_wat_const_f64(*dst, *bits, sl, wat, ln),
        ShowcaseOp::TagInt { dst, src } => emit_wat_tag_int(*dst, *src, sl, wat, ln),
        ShowcaseOp::UntagInt { dst, src } => emit_wat_untag_int(*dst, *src, sl, wat, ln),
        ShowcaseOp::IntBin { dst, op, lhs, rhs } => {
            emit_wat_int_bin((*dst, *lhs, *rhs), *op, sl, wat, ln);
        }
        ShowcaseOp::Icmp {
            dst,
            pred,
            lhs,
            rhs,
        } => emit_wat_icmp((*dst, *lhs, *rhs), pred, sl, wat, ln),
        ShowcaseOp::MakeHeader { dst, wosize, tag } => {
            emit_wat_make_header((*dst, *wosize, *tag), sl, wat, ln);
        }
        ShowcaseOp::AllocSmall { dst, header, .. } => {
            emit_wat_alloc_small(*dst, *header, sl, wat, ln);
        }
        ShowcaseOp::LoadField { dst, block, index } => {
            emit_wat_load_field((*dst, *block, *index), sl, wat, ln);
        }
        ShowcaseOp::StoreField {
            block,
            index,
            value,
        } => emit_wat_store_field((*block, *index, *value), sl, wat, ln),
        ShowcaseOp::FloatArrayGet { dst, array, index } => {
            emit_wat_float_array_get((*dst, *array, *index), sl, wat, ln);
        }
        ShowcaseOp::FloatArraySet {
            array,
            index,
            value,
        } => emit_wat_float_array_set((*array, *index, *value), sl, wat, ln),
        ShowcaseOp::Call {
            dst,
            callee,
            args,
            tail,
        } => emit_wat_call((*dst, callee, args, *tail), sl, wat, ln),
        ShowcaseOp::RuntimeIntrinsic { dst, helper, .. } => {
            emit_wat_runtime_intrinsic(*dst, helper, sl, wat, ln);
        }
        ShowcaseOp::Br { dest, .. } => {
            push_mapped_line(wat, ln, sl, &format!("    (br $bb{dest})"));
        }
        ShowcaseOp::CondBr {
            cond,
            true_dest,
            false_dest,
            ..
        } => emit_wat_cond_br((*cond, *true_dest, *false_dest), sl, wat, ln),
        ShowcaseOp::Switch {
            flag, default_dest, ..
        } => emit_wat_switch(*flag, *default_dest, sl, wat, ln),
        ShowcaseOp::Return { val } => emit_wat_return(*val, sl, wat, ln),
    }
}

/// Emits a 64-bit integer constant assignment in `.wat`.
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `value` - Signed 64-bit constant literal.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_const_i64(
    dst: u32,
    value: i64,
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!("    (local.set $v{dst} (i64.const {value}))"),
    );
}

/// Emits an IEEE-754 `f64` constant reinterpreted into an `i64` local in `.wat`.
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `bits` - Raw 64-bit IEEE-754 float bits.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_const_f64(
    dst: u32,
    bits: u64,
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!(
            "    (local.set $v{dst} (i64.reinterpret_f64 (f64.const {})))",
            f64::from_bits(bits)
        ),
    );
}

/// Emits 63-bit OCaml integer tagging (`(v << 1) | 1`) in `.wat`.
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `src` - Source SSA ID.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_tag_int(
    dst: u32,
    src: u32,
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!(
            "    (local.set $v{dst} (i64.or (i64.shl (local.get $v{src}) (i64.const 1)) (i64.const 1)))"
        ),
    );
}

/// Emits 63-bit OCaml integer arithmetic right-shift untagging (`v >> 1`) in `.wat`.
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `src` - Source SSA ID.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_untag_int(
    dst: u32,
    src: u32,
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!("    (local.set $v{dst} (i64.shr_s (local.get $v{src}) (i64.const 1)))"),
    );
}

/// Emits a 64-bit integer binary operation in `.wat`.
///
/// # Arguments
/// * `ids` - `(dst, lhs, rhs)` SSA IDs.
/// * `op` - [`ShowcaseIntBin`] operation selector.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_int_bin(
    ids: (u32, u32, u32),
    op: ShowcaseIntBin,
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (dst, lhs, rhs) = ids;
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!(
            "    (local.set $v{dst} ({} (local.get $v{lhs}) (local.get $v{rhs})))",
            op.wat_mnemonic()
        ),
    );
}

/// Emits a `(br_table ...)` multi-way switch terminator in `.wat`.
///
/// # Arguments
/// * `flag` - Discriminant SSA ID.
/// * `default_dest` - Fallback block index.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_switch(
    flag: u32,
    default_dest: u32,
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!("    (br_table $bb{default_dest} (i32.wrap_i64 (local.get $v{flag})))"),
    );
}

/// Emits an integer comparison zero-extended to `i64` in `.wat`.
///
/// # Arguments
/// * `ids` - `(dst, lhs, rhs)` SSA IDs.
/// * `pred` - LLVM `icmp` predicate token.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_icmp(
    ids: (u32, u32, u32),
    pred: &str,
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (dst, lhs, rhs) = ids;
    let wop = wat_icmp_mnemonic(pred);
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!(
            "    (local.set $v{dst} (i64.extend_i32_u ({wop} (local.get $v{lhs}) (local.get $v{rhs}))))"
        ),
    );
}

/// Emits 64-bit OCaml block header construction in `.wat`.
///
/// # Arguments
/// * `ids` - `(dst, wosize, tag)` SSA IDs.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_make_header(
    ids: (u32, u32, u32),
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (dst, wosize, tag) = ids;
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!(
            "    (local.set $v{dst} (i64.or (i64.shl (local.get $v{wosize}) (i64.const 10)) (local.get $v{tag})))"
        ),
    );
}

/// Emits linear-memory nursery bump allocation via `$young_ptr` in `.wat`.
///
/// # Arguments
/// * `dst` - Result block SSA ID.
/// * `header` - Header word SSA ID.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_alloc_small(
    dst: u32,
    header: u32,
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    push_mapped_line(
        wat,
        ln,
        sl,
        "    (global.set $young_ptr (i32.sub (global.get $young_ptr) (i32.const 24)))",
    );
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!("    (i64.store (global.get $young_ptr) (local.get $v{header}))"),
    );
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!(
            "    (local.set $v{dst} (i64.extend_i32_u (i32.add (global.get $young_ptr) (i32.const 8))))"
        ),
    );
}

/// Emits an 8-byte-indexed OCaml block field `i64.load` in `.wat`.
///
/// # Arguments
/// * `ids` - `(dst, block, index)` SSA IDs.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_load_field(
    ids: (u32, u32, u32),
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (dst, block, index) = ids;
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!(
            "    (local.set $v{dst} (i64.load (i32.wrap_i64 (i64.add (local.get $v{block}) (i64.shl (local.get $v{index}) (i64.const 3))))))"
        ),
    );
}

/// Emits an 8-byte-indexed OCaml block field `i64.store` in `.wat`.
///
/// # Arguments
/// * `ids` - `(block, index, value)` SSA IDs.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_store_field(
    ids: (u32, u32, u32),
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (block, index, value) = ids;
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!(
            "    (i64.store (i32.wrap_i64 (i64.add (local.get $v{block}) (i64.shl (local.get $v{index}) (i64.const 3)))) (local.get $v{value}))"
        ),
    );
}

/// Emits an unboxed float-array element `f64.load` reinterpreted as `i64` in `.wat`.
///
/// # Arguments
/// * `ids` - `(dst, array, index)` SSA IDs.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_float_array_get(
    ids: (u32, u32, u32),
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (dst, array, index) = ids;
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!(
            "    (local.set $v{dst} (i64.reinterpret_f64 (f64.load (i32.wrap_i64 (i64.add (local.get $v{array}) (i64.shl (local.get $v{index}) (i64.const 3)))))))"
        ),
    );
}

/// Emits an unboxed float-array element `f64.store` in `.wat`.
///
/// # Arguments
/// * `ids` - `(array, index, value)` SSA IDs.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_float_array_set(
    ids: (u32, u32, u32),
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (array, index, value) = ids;
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!(
            "    (f64.store (i32.wrap_i64 (i64.add (local.get $v{array}) (i64.shl (local.get $v{index}) (i64.const 3)))) (f64.reinterpret_i64 (local.get $v{value})))"
        ),
    );
}

/// Emits a runtime intrinsic placeholder comment or tagged unit assignment in `.wat`.
///
/// # Arguments
/// * `dst` - Optional result SSA ID.
/// * `helper` - Runtime intrinsic symbol name.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_runtime_intrinsic(
    dst: Option<u32>,
    helper: &str,
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    if let Some(d) = dst {
        push_mapped_line(
            wat,
            ln,
            sl,
            &format!("    (local.set $v{d} (i64.const 1)) ;; {helper}"),
        );
    } else {
        push_mapped_line(wat, ln, sl, &format!("    ;; {helper}"));
    }
}

/// Emits a conditional `(if ... (then (br ...)) (else (br ...)))` branch in `.wat`.
///
/// # Arguments
/// * `targets` - `(cond, true_dest, false_dest)` SSA ID and target block indices.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_cond_br(
    targets: (u32, u32, u32),
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (cond, true_dest, false_dest) = targets;
    push_mapped_line(
        wat,
        ln,
        sl,
        &format!(
            "    (if (i32.wrap_i64 (local.get $v{cond})) (then (br $bb{true_dest})) (else (br $bb{false_dest})))"
        ),
    );
}

/// Emits a `(return ...)` terminator in `.wat`.
///
/// # Arguments
/// * `val` - Optional returned SSA ID.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_return(
    val: Option<u32>,
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    if let Some(v) = val {
        push_mapped_line(wat, ln, sl, &format!("    (return (local.get $v{v}))"));
    } else {
        push_mapped_line(wat, ln, sl, "    (return)");
    }
}

/// Maps an LLVM `icmp` predicate string to its WAT `i64.*` comparison mnemonic.
///
/// # Arguments
/// * `pred` - LLVM `icmp` predicate token.
///
/// # Returns
/// Static WAT `i64.*` comparison mnemonic.
pub(super) fn wat_icmp_mnemonic(pred: &str) -> &'static str {
    match pred {
        "eq" => "i64.eq",
        "ne" => "i64.ne",
        "slt" => "i64.lt_s",
        "sle" => "i64.le_s",
        "sgt" => "i64.gt_s",
        _ => "i64.ge_s",
    }
}

/// Emits a `call` or `return_call` line in WebAssembly Text Format (`.wat`).
///
/// # Arguments
/// * `call_spec` - `(dst, callee, args, tail)` tuple.
/// * `sl` - Optional 1-based source line.
/// * `wat` - Destination [`PrintedTextArtifact`].
/// * `ln` - Mutable 1-based line counter.
pub(super) fn emit_wat_call(
    call_spec: (Option<u32>, &str, &[u32], TailCallMode),
    sl: Option<u32>,
    wat: &mut PrintedTextArtifact,
    ln: &mut u32,
) {
    let (dst, callee, args, tail) = call_spec;
    let gets: Vec<String> = args
        .iter()
        .map(|id| format!("(local.get $v{id})"))
        .collect();
    let operands_wat = if gets.is_empty() {
        String::new()
    } else {
        format!(" {}", gets.join(" "))
    };
    match (tail, dst) {
        (TailCallMode::TailCall, _) => {
            push_mapped_line(
                wat,
                ln,
                sl,
                &format!("    (return_call ${callee}{operands_wat})"),
            );
        }
        (TailCallMode::Standard, Some(d)) => {
            push_mapped_line(
                wat,
                ln,
                sl,
                &format!("    (local.set $v{d} (call ${callee}{operands_wat}))"),
            );
        }
        (TailCallMode::Standard, None) => {
            push_mapped_line(wat, ln, sl, &format!("    (call ${callee}{operands_wat})"));
        }
    }
}

/// Appends an unsigned LEB128-encoded `u32` into `buf`.
///
/// # Arguments
/// * `buf` - Destination byte buffer.
/// * `val` - Unsigned 32-bit value to encode.
pub(super) fn push_uleb128(buf: &mut Vec<u8>, mut val: u32) {
    loop {
        let low = u8::try_from(val & 0x7F).unwrap_or(0);
        val >>= 7;
        if val == 0 {
            buf.push(low);
            break;
        }
        buf.push(low | 0x80);
    }
}

/// Appends a length-prefixed UTF-8 name into a WebAssembly binary buffer.
///
/// # Arguments
/// * `buf` - Destination byte buffer.
/// * `name` - UTF-8 identifier.
pub(super) fn push_wasm_name(buf: &mut Vec<u8>, name: &str) {
    push_uleb128(buf, u32::try_from(name.len()).unwrap_or(0));
    buf.extend_from_slice(name.as_bytes());
}

/// Appends a WebAssembly binary section `(section_id, payload)` into `wasm`.
///
/// # Arguments
/// * `wasm` - Output `.wasm` module buffer.
/// * `section_id` - WebAssembly section tag (`1..=11`).
/// * `payload` - Encoded section body bytes.
pub(super) fn push_wasm_section(wasm: &mut Vec<u8>, section_id: u8, payload: &[u8]) {
    wasm.push(section_id);
    push_uleb128(wasm, u32::try_from(payload.len()).unwrap_or(0));
    wasm.extend_from_slice(payload);
}

/// Encodes a valid standalone WebAssembly binary module (`.wasm`, version 1).
///
/// Bundles `("env", "host_write_stdout")`, exported 4-page linear `memory` and `$young_ptr`,
/// `olang_simd_f64x2_add` (`simd128` `0xFD`), and `olang_tag_tail_entry` (`return_call` `0x12`).
///
/// # Arguments
/// * `clean_unit` - Sanitized unit name exported as `<clean_unit>__wasm_entry`.
/// * `functions` - Lowered `oml` functions.
///
/// # Returns
/// Valid WebAssembly binary byte vector (`\0asm\x01\0\0\0...`).
pub(super) fn encode_standalone_showcase_wasm(
    clean_unit: &str,
    functions: &[LoweredFunction],
) -> Vec<u8> {
    let defined: Vec<&LoweredFunction> =
        functions.iter().filter(|f| !f.blocks.is_empty()).collect();

    let mut wasm = Vec::with_capacity(256);
    wasm.extend_from_slice(&[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00]);

    // Section 1: Type section — 3 function signatures:
    //   type 0: (i32, i32) -> i32  (`host_write_stdout`)
    //   type 1: (i32, i32) -> ()   (`olang_simd_f64x2_add`)
    //   type 2: (i64) -> i64       (63-bit tagged OCaml `return_call` functions)
    let mut types = Vec::new();
    push_uleb128(&mut types, 3);
    types.extend_from_slice(&[0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F]);
    types.extend_from_slice(&[0x60, 0x02, 0x7F, 0x7F, 0x00]);
    types.extend_from_slice(&[0x60, 0x01, 0x7E, 0x01, 0x7E]);
    push_wasm_section(&mut wasm, 1, &types);

    // Section 2: Import section — `(import "env" "host_write_stdout" (func (type 0)))` (func index 0).
    let mut imports = Vec::new();
    push_uleb128(&mut imports, 1);
    push_wasm_name(&mut imports, "env");
    push_wasm_name(&mut imports, "host_write_stdout");
    imports.extend_from_slice(&[0x00, 0x00]);
    push_wasm_section(&mut wasm, 2, &imports);

    // Section 3: Function section:
    //   func 1: `olang_simd_f64x2_add` (type 1)
    //   func 2: `olang_tag_worker` (type 2: `(n << 1) | 1`)
    //   func 3..: `<unit>__wasm_entry` + each defined function (type 2, tail-calling func 2 via `return_call` 0x12!)
    let extra_fn_count = u32::try_from(defined.len()).unwrap_or(0);
    let total_local_fns = 3_u32.saturating_add(extra_fn_count);
    let mut funcs = Vec::new();
    push_uleb128(&mut funcs, total_local_fns);
    funcs.push(1); // func 1 -> type 1
    funcs.push(2); // func 2 -> type 2
    funcs.push(2); // func 3 -> type 2
    funcs.extend(std::iter::repeat_n(2_u8, defined.len()));
    push_wasm_section(&mut wasm, 3, &funcs);

    // Section 5: Memory section — 1 memory with min 4 pages (256 KiB nursery + data).
    push_wasm_section(&mut wasm, 5, &[0x01, 0x00, 0x04]);

    // Section 6: Global section — `(global $young_ptr (mut i32) (i32.const 262144))`.
    let mut globals = Vec::new();
    push_uleb128(&mut globals, 1);
    globals.extend_from_slice(&[0x7F, 0x01, 0x41]);
    push_uleb128(&mut globals, 262_144);
    globals.push(0x0B);
    push_wasm_section(&mut wasm, 6, &globals);

    // Section 7: Export section — `memory`, `olang_simd_f64x2_add`, `<clean_unit>__wasm_entry`, and defined functions.
    let mut exports = Vec::new();
    push_uleb128(&mut exports, 3_u32.saturating_add(extra_fn_count));
    push_wasm_name(&mut exports, "memory");
    exports.extend_from_slice(&[0x02, 0x00]);
    push_wasm_name(&mut exports, "olang_simd_f64x2_add");
    exports.extend_from_slice(&[0x00, 0x01]);
    push_wasm_name(&mut exports, &format!("{clean_unit}__wasm_entry"));
    exports.extend_from_slice(&[0x00, 0x03]);
    for (idx, df) in defined.iter().enumerate() {
        let fn_idx = 4_u32.saturating_add(u32::try_from(idx).unwrap_or(0));
        push_wasm_name(&mut exports, &df.sym_name);
        exports.push(0x00);
        push_uleb128(&mut exports, fn_idx);
    }
    push_wasm_section(&mut wasm, 7, &exports);

    append_showcase_wasm_code_section(&mut wasm, total_local_fns, defined.len());
    wasm
}

/// Appends Section 10 (Code section) containing `simd128` `f64x2.add`, 63-bit tagging, and `return_call` bodies.
///
/// # Arguments
/// * `wasm` - Output `.wasm` module buffer.
/// * `total_local_fns` - Number of local functions encoded in Section 3.
/// * `defined_count` - Number of defined user functions tail-calling `$olang_tag_worker`.
pub(super) fn append_showcase_wasm_code_section(
    wasm: &mut Vec<u8>,
    total_local_fns: u32,
    defined_count: usize,
) {
    let mut code = Vec::new();
    push_uleb128(&mut code, total_local_fns);

    // Body of func 1 (`olang_simd_f64x2_add`):
    // local.get 0; local.get 0; v128.load align=3 offset=0; local.get 1; v128.load align=3 offset=0;
    // f64x2.add (0xFD, 0xF0, 0x01); v128.store align=3 offset=0; end
    let mut simd_body = vec![
        0x00, // 0 local decls
        0x20, 0x00, // local.get $dst
        0x20, 0x00, // local.get $dst
        0xFD, 0x00, 0x03, 0x00, // v128.load align=8 offset=0
        0x20, 0x01, // local.get $src
        0xFD, 0x00, 0x03, 0x00, // v128.load align=8 offset=0
    ];
    simd_body.push(0xFD);
    push_uleb128(&mut simd_body, 240); // f64x2.add = 0xFD 240 (0xF0 0x01)
    simd_body.extend_from_slice(&[
        0xFD, 0x0B, 0x03, 0x00, // v128.store align=8 offset=0
        0x0B, // end
    ]);
    push_uleb128(&mut code, u32::try_from(simd_body.len()).unwrap_or(0));
    code.extend_from_slice(&simd_body);

    // Body of func 2 (`olang_tag_worker`): `(local.get 0 << 1) | 1` in 64-bit tagged representation.
    let tag_body: [u8; 10] = [
        0x00, // 0 locals
        0x20, 0x00, // local.get 0
        0x42, 0x01, // i64.const 1
        0x86, // i64.shl
        0x42, 0x01, // i64.const 1
        0x84, // i64.or
        0x0B, // end
    ];
    push_uleb128(&mut code, u32::try_from(tag_body.len()).unwrap_or(0));
    code.extend_from_slice(&tag_body);

    // Body of func 3 (`<clean_unit>__wasm_entry`) & each defined function:
    // tail-dispatches via `return_call 2` (`0x12 0x02`).
    let tail_body: [u8; 6] = [
        0x00, // 0 locals
        0x20, 0x00, // local.get 0
        0x12, 0x02, // return_call $olang_tag_worker (opcode 0x12!)
        0x0B, // end
    ];
    for _ in 0..=defined_count {
        push_uleb128(&mut code, u32::try_from(tail_body.len()).unwrap_or(0));
        code.extend_from_slice(&tail_body);
    }
    push_wasm_section(wasm, 10, &code);
}
