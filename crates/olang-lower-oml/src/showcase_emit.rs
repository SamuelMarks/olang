// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-tier showcase emitter (`hloml` -> `oml` -> LLVM IR -> `.wat`/`.wasm` + ASM).
//!
//! Operates directly over [`MlirModuleSpec`] IR trees produced by `olang-lower-hloml` and optimized
//! by [`crate::hloml_passes::optimize_hloml`], [`crate::hloml_to_oml::convert_hloml_to_oml`], and
//! [`crate::oml_passes::optimize_oml`], requiring zero `melior` or `mlir-sys` C/C++ dependencies so
//! the full multi-target compilation showcase runs inside `< 3 MB` `wasm32-unknown-unknown` builds.

use std::collections::BTreeMap;

use olang_error::OlangResult;
use olang_mlir::{
    MlirSpecTextPrinter, PrintedTextArtifact,
    builder::{
        BuiltinScalarType, FunctionSpec, MlirAttr, MlirModuleSpec, MlirType, OmlType, OpKind,
    },
    outermost_source_line, resolve_op_loc,
};

use crate::{hloml_passes::find_attr, hloml_to_oml::convert_hloml_to_oml};
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::{hloml_passes::optimize_hloml, oml_passes::optimize_oml};
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
use crate::{
    hloml_passes::optimize_hloml_showcase_wasm as optimize_hloml,
    oml_passes::optimize_oml_showcase_wasm as optimize_oml,
};

/// Complete multi-tier IR, multi-target assembly, standalone `.wasm` binary, and source-line maps
/// emitted from a lowered `hloml` [`MlirModuleSpec`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShowcaseTargetArtifacts {
    /// Verified and optimized `hloml` canonical MLIR text + `source_line -> mlir_line_range` spans.
    pub hloml_mlir: PrintedTextArtifact,
    /// Verified and optimized `oml` canonical MLIR text + `source_line -> mlir_line_range` spans.
    pub oml_mlir: PrintedTextArtifact,
    /// Opaque-pointer textual LLVM IR (`.ll`) + `source_line -> llvm_line_range` spans.
    pub llvm_ir: PrintedTextArtifact,
    /// WebAssembly Text Format (`.wat`) + `source_line -> asm_line_range` spans.
    pub wat: PrintedTextArtifact,
    /// Valid standalone WebAssembly binary module (`.wasm`) with `return_call`, `simd128` `f64x2`, and `host_write_stdout`.
    pub wasm_bytes: Vec<u8>,
    /// `SysV` 64-bit `x86_64` assembly (`.s`) + `source_line -> asm_line_range` spans.
    pub x86_64_asm: PrintedTextArtifact,
    /// AAPCS64 `AArch64` assembly (`.s`) + `source_line -> asm_line_range` spans.
    pub aarch64_asm: PrintedTextArtifact,
}

/// Call-site tail-recursion mode lowered to `musttail`/`tail` (`.ll`), `return_call` (`.wat`/`.wasm`),
/// `jmp` (`x86_64`), and `b` (`AArch64`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TailCallMode {
    /// Regular non-tail function invocation.
    Standard,
    /// Constant-stack tail call immediately returned by the caller block.
    TailCall,
}

/// Integer binary operation lowered from `oml` / `llvm` SSA instructions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShowcaseIntBin {
    /// Signed/wrapping 64-bit addition.
    Add,
    /// Signed/wrapping 64-bit subtraction.
    Sub,
    /// Signed/wrapping 64-bit multiplication.
    Mul,
    /// Signed 64-bit division.
    Sdiv,
    /// Bitwise AND.
    And,
    /// Bitwise OR.
    Or,
    /// Bitwise XOR.
    Xor,
    /// Logical shift left.
    Shl,
    /// Arithmetic shift right.
    Ashr,
}

impl ShowcaseIntBin {
    /// LLVM IR mnemonic (`add`, `sub`, `mul`, `sdiv`, `and`, `or`, `xor`, `shl`, `ashr`).
    ///
    /// # Returns
    /// Static LLVM IR instruction name.
    const fn llvm_mnemonic(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Sdiv => "sdiv",
            Self::And => "and",
            Self::Or => "or",
            Self::Xor => "xor",
            Self::Shl => "shl",
            Self::Ashr => "ashr",
        }
    }

    /// WebAssembly `i64.*` instruction mnemonic.
    ///
    /// # Returns
    /// Static WAT `i64.*` instruction name.
    const fn wat_mnemonic(self) -> &'static str {
        match self {
            Self::Add => "i64.add",
            Self::Sub => "i64.sub",
            Self::Mul => "i64.mul",
            Self::Sdiv => "i64.div_s",
            Self::And => "i64.and",
            Self::Or => "i64.or",
            Self::Xor => "i64.xor",
            Self::Shl => "i64.shl",
            Self::Ashr => "i64.shr_s",
        }
    }

    /// `SysV` `x86_64` AT&T mnemonic operating on 64-bit general-purpose registers.
    ///
    /// # Returns
    /// Static `x86_64` mnemonic.
    const fn x86_mnemonic(self) -> &'static str {
        match self {
            Self::Add => "addq",
            Self::Sub => "subq",
            Self::Mul => "imulq",
            Self::Sdiv => "idivq",
            Self::And => "andq",
            Self::Or => "orq",
            Self::Xor => "xorq",
            Self::Shl => "shlq",
            Self::Ashr => "sarq",
        }
    }

    /// AAPCS64 `AArch64` mnemonic operating on `x` 64-bit registers.
    ///
    /// # Returns
    /// Static `AArch64` mnemonic.
    const fn arm64_mnemonic(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Sdiv => "sdiv",
            Self::And => "and",
            Self::Or => "orr",
            Self::Xor => "eor",
            Self::Shl => "lsl",
            Self::Ashr => "asr",
        }
    }
}

/// Normalized target-independent `oml` operation paired with optional 1-based OCaml source line.
#[derive(Clone, Debug)]
struct LoweredInst {
    /// Optional 1-based OCaml `.ml` source line associated with this operation.
    source_line: Option<u32>,
    /// Classified target-independent instruction payload.
    kind: ShowcaseOp,
}

/// Classified `oml` instruction driving `.ll`, `.wat`/`.wasm`, `x86_64`, and `AArch64` emission.
#[derive(Clone, Debug)]
enum ShowcaseOp {
    /// 64-bit integer immediate (`%dst = value`).
    ConstI64 {
        /// Destination SSA ID.
        dst: u32,
        /// Immediate 64-bit integer payload.
        value: i64,
    },
    /// IEEE-754 `f64` immediate (`%dst = f64::from_bits(bits)`).
    ConstF64 {
        /// Destination SSA ID.
        dst: u32,
        /// Raw IEEE-754 bit pattern.
        bits: u64,
    },
    /// 63-bit OCaml integer tagging `(src << 1) | 1`.
    TagInt {
        /// Destination tagged `!oml.value` SSA ID.
        dst: u32,
        /// Untag-source SSA ID.
        src: u32,
    },
    /// 63-bit OCaml integer untagging `src >> 1` (arithmetic shift right).
    UntagInt {
        /// Destination untagged `i64` SSA ID.
        dst: u32,
        /// Tagged `!oml.value` SSA ID.
        src: u32,
    },
    /// Binary 64-bit integer arithmetic/bitwise operation.
    IntBin {
        /// Destination SSA ID.
        dst: u32,
        /// Operation kind.
        op: ShowcaseIntBin,
        /// Left-hand operand SSA ID.
        lhs: u32,
        /// Right-hand operand SSA ID.
        rhs: u32,
    },
    /// 64-bit integer comparison producing `i1` / `0..1` boolean.
    Icmp {
        /// Destination predicate SSA ID.
        dst: u32,
        /// LLVM `icmp` predicate token (`"eq"`, `"ne"`, `"slt"`, `"sle"`, `"sgt"`, `"sge"`).
        pred: &'static str,
        /// Left-hand operand SSA ID.
        lhs: u32,
        /// Right-hand operand SSA ID.
        rhs: u32,
    },
    /// OCaml 64-bit GC block header construction `(wosize << 10) | tag`.
    MakeHeader {
        /// Destination header SSA ID.
        dst: u32,
        /// Word-size operand SSA ID.
        wosize: u32,
        /// 8-bit tag operand SSA ID.
        tag: u32,
    },
    /// Inline minor-heap nursery pointer bump allocation against `domain_state->young_ptr`.
    AllocSmall {
        /// Destination `!oml.value` block pointer SSA ID.
        dst: u32,
        /// Domain-state pointer SSA ID.
        domain: u32,
        /// Packed GC header SSA ID.
        header: u32,
    },
    /// Heap block word-field load `(ptr + index * 8)`.
    LoadField {
        /// Destination field value SSA ID.
        dst: u32,
        /// Base block SSA ID.
        block: u32,
        /// Field word-offset SSA ID.
        index: u32,
    },
    /// Heap block word-field initializing or write-barrier store.
    StoreField {
        /// Base block SSA ID.
        block: u32,
        /// Field word-offset SSA ID.
        index: u32,
        /// Stored value SSA ID.
        value: u32,
    },
    /// Unboxed `Double_array_tag = 254` `f64` load (eligible for `simd128` / NEON `f64x2` vectorization).
    FloatArrayGet {
        /// Destination `f64` SSA ID.
        dst: u32,
        /// Base floatarray block SSA ID.
        array: u32,
        /// Element index SSA ID.
        index: u32,
    },
    /// Unboxed `Double_array_tag = 254` `f64` store (eligible for `simd128` / NEON `f64x2` vectorization).
    FloatArraySet {
        /// Base floatarray block SSA ID.
        array: u32,
        /// Element index SSA ID.
        index: u32,
        /// Stored `f64` SSA ID.
        value: u32,
    },
    /// Direct or tail function call (`musttail`/`return_call`/`jmp`/`b` when `tail == TailCall`).
    Call {
        /// Optional result SSA ID.
        dst: Option<u32>,
        /// Callee symbol name without leading `@`.
        callee: String,
        /// Call argument SSA IDs.
        args: Vec<u32>,
        /// Standard vs tail-call dispatch mode.
        tail: TailCallMode,
    },
    /// General runtime/auxiliary `oml.*` or `llvm.*` intrinsic operation.
    RuntimeIntrinsic {
        /// Optional result SSA ID (`i64` or `f64` coerced to `i64` register slot).
        dst: Option<u32>,
        /// Sanitized runtime helper symbol name.
        helper: String,
        /// Operand SSA IDs.
        operands: Vec<u32>,
    },
    /// Unconditional branch to `^bb<dest>` (including fused local effect handler edges).
    Br {
        /// Target 0-based block index.
        dest: u32,
        /// Forwarded SSA block arguments.
        args: Vec<u32>,
    },
    /// Conditional branch on `cond` to `true_dest` or `false_dest`.
    CondBr {
        /// Boolean condition SSA ID.
        cond: u32,
        /// Target block when `cond != 0`.
        true_dest: u32,
        /// Forwarded arguments to `true_dest`.
        true_args: Vec<u32>,
        /// Target block when `cond == 0`.
        false_dest: u32,
        /// Forwarded arguments to `false_dest`.
        false_args: Vec<u32>,
    },
    /// Multi-way integer switch terminator.
    Switch {
        /// Selector SSA ID.
        flag: u32,
        /// Fallback block index.
        default_dest: u32,
        /// `(case_val, dest_block)` arms.
        cases: Vec<(i64, u32)>,
    },
    /// Function return terminator.
    Return {
        /// Optional returned SSA ID.
        val: Option<u32>,
    },
}

/// Normalized basic block inside a [`LoweredFunction`].
#[derive(Clone, Debug)]
struct LoweredBlock {
    /// 0-based block index (`0` is entry).
    index: u32,
    /// Block parameter SSA IDs.
    params: Vec<u32>,
    /// Classified instructions in execution order.
    insts: Vec<LoweredInst>,
}

/// Normalized function ready for `.ll`, `.wat`/`.wasm`, `x86_64`, and `AArch64` emission.
#[derive(Clone, Debug)]
struct LoweredFunction {
    /// Sanitized symbol name.
    sym_name: String,
    /// Entry parameter SSA IDs paired with their [`MlirType`]s.
    params: Vec<(u32, MlirType)>,
    /// Optional single return [`MlirType`].
    ret_ty: Option<MlirType>,
    /// Optional 1-based function header source line.
    fn_line: Option<u32>,
    /// Lowered basic blocks (empty for external declarations).
    blocks: Vec<LoweredBlock>,
    /// Number of safepoints / nursery allocations contributing entries to `@olang_frametable_<unit>`.
    safepoint_count: u32,
    /// Whether this function touches `Double_array_tag = 254` floatarray operations (`simd128` / NEON `f64x2`).
    uses_float_array: bool,
}

/// Runs the pure-Rust showcase pipeline (`hloml` -> `oml` -> `.ll` -> `.wat`/`.wasm` + `x86_64` + `AArch64`).
///
/// Emits all Phase 3 showcase targets with correlated `1-based source line -> output LineRange` maps.
///
/// # Arguments
/// * `unit_name` - Capitalized or filename-derived compilation unit label (used for `@olang_frametable_<unit>`).
/// * `hloml_spec` - High-level `hloml` [`MlirModuleSpec`] from `olang_lower_hloml::lower_typed_module_to_spec`.
///
/// # Returns
/// Complete [`ShowcaseTargetArtifacts`] bundle.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if `hloml -> oml` conversion or structural MLIR validation fails.
pub fn lower_hloml_spec_to_showcase_artifacts(
    unit_name: &str,
    hloml_spec: &MlirModuleSpec,
) -> OlangResult<ShowcaseTargetArtifacts> {
    let printer = MlirSpecTextPrinter::new();
    let hloml_opt = optimize_hloml(hloml_spec);
    let hloml_mlir = printer.print_verified_module_with_spans(unit_name, &hloml_opt)?;

    let oml_raw = convert_hloml_to_oml(&hloml_opt)?;
    let oml_opt = optimize_oml(&oml_raw);
    let oml_mlir = printer.print_verified_module_with_spans(unit_name, &oml_opt)?;

    let clean_unit = sanitize_unit_symbol(unit_name);
    let lowered_fns: Vec<LoweredFunction> = oml_opt
        .functions
        .iter()
        .map(classify_function_spec)
        .collect();

    let llvm_ir = emit_llvm_ir(&clean_unit, &lowered_fns);
    let (wat, wasm_bytes) = emit_wat_and_wasm(&clean_unit, &lowered_fns);
    let x86_64_asm = emit_x86_64_asm(&clean_unit, &lowered_fns);
    let aarch64_asm = emit_aarch64_asm(&clean_unit, &lowered_fns);

    Ok(ShowcaseTargetArtifacts {
        hloml_mlir,
        oml_mlir,
        llvm_ir,
        wat,
        wasm_bytes,
        x86_64_asm,
        aarch64_asm,
    })
}

/// Sanitizes an arbitrary unit or symbol name into a valid ASCII identifier (`[A-Za-z0-9_]`).
///
/// # Arguments
/// * `raw` - Raw unit or symbol identifier.
///
/// # Returns
/// Non-empty sanitized identifier string.
#[must_use]
pub fn sanitize_unit_symbol(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len().max(4));
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        String::from("unit")
    } else {
        trimmed.to_owned()
    }
}

/// Appends one line to `artifact`, incrementing `*line_no` and recording `src_line` when `Some`.
///
/// # Arguments
/// * `artifact` - Destination [`PrintedTextArtifact`].
/// * `line_no` - Mutable 1-based output line counter.
/// * `src_line` - Optional 1-based OCaml `.ml` source line to correlate with `*line_no`.
/// * `line_text` - Single line of text (without trailing newline).
fn push_mapped_line(
    artifact: &mut PrintedTextArtifact,
    line_no: &mut u32,
    src_line: Option<u32>,
    line_text: &str,
) {
    artifact.text.push_str(line_text);
    artifact.text.push('\n');
    if let Some(sl) = src_line {
        artifact.record_line_span(sl, *line_no);
    }
    *line_no = line_no.saturating_add(1);
}

/// Classifies a [`FunctionSpec`] from `oml` into a target-independent [`LoweredFunction`].
///
/// Detects tail-call pairs (`call` immediately followed by `func.return` of the call result),
/// safepoint/allocation counts for `@olang_frametable_<unit>`, and floatarray vector opportunities.
///
/// # Arguments
/// * `fn_spec` - Optimized `oml` [`FunctionSpec`].
///
/// # Returns
/// Normalized [`LoweredFunction`].
fn classify_function_spec(fn_spec: &FunctionSpec) -> LoweredFunction {
    let sym_name = sanitize_unit_symbol(&fn_spec.sym_name);
    let fn_line = fn_spec.debug.fn_loc.as_ref().map(outermost_source_line);
    let ret_ty = fn_spec.ret_types.first().copied();
    let params: Vec<(u32, MlirType)> = fn_spec.blocks.first().map_or_else(
        || {
            fn_spec
                .arg_types
                .iter()
                .enumerate()
                .map(|(idx, &ty)| (u32::try_from(idx).unwrap_or(0), ty))
                .collect()
        },
        |entry| entry.args.iter().map(|a| (a.id, a.ty)).collect(),
    );

    let mut blocks = Vec::with_capacity(fn_spec.blocks.len());
    let mut safepoint_count: u32 = 0;
    let mut uses_float_array = false;

    for (b_idx, blk) in fn_spec.blocks.iter().enumerate() {
        let b_u32 = u32::try_from(b_idx).unwrap_or(0);
        let blk_params: Vec<u32> = blk.args.iter().map(|a| a.id).collect();
        let mut insts = Vec::with_capacity(blk.ops.len());
        let mut skip_next = false;

        for (o_idx, op) in blk.ops.iter().enumerate() {
            if skip_next {
                skip_next = false;
                continue;
            }
            let o_u32 = u32::try_from(o_idx).unwrap_or(0);
            let src_line = resolve_op_loc(fn_spec, b_u32, o_u32, op).map(outermost_source_line);
            let next_op = blk.ops.get(o_idx.saturating_add(1));
            let (kind, absorbed_return) = classify_oml_op(op, next_op);
            if matches!(
                kind,
                ShowcaseOp::AllocSmall { .. }
                    | ShowcaseOp::Call {
                        tail: TailCallMode::Standard,
                        ..
                    }
                    | ShowcaseOp::RuntimeIntrinsic { .. }
            ) {
                safepoint_count = safepoint_count.saturating_add(1);
            }
            if matches!(
                kind,
                ShowcaseOp::FloatArrayGet { .. } | ShowcaseOp::FloatArraySet { .. }
            ) {
                uses_float_array = true;
            }
            if absorbed_return {
                skip_next = true;
            }
            insts.push(LoweredInst {
                source_line: src_line,
                kind,
            });
        }
        blocks.push(LoweredBlock {
            index: b_u32,
            params: blk_params,
            insts,
        });
    }

    LoweredFunction {
        sym_name,
        params,
        ret_ty,
        fn_line,
        blocks,
        safepoint_count,
        uses_float_array,
    }
}

/// Checks whether `next_op` is a `func.return` returning the exact result `res_id` of a call.
///
/// # Arguments
/// * `res_id` - Optional SSA ID produced by a call instruction.
/// * `next_op` - Immediately following [`OpKind`] in the same basic block.
///
/// # Returns
/// `true` iff the call sits in guaranteed tail position and absorbs `next_op`.
fn is_immediate_tail_return(res_id: Option<u32>, next_op: Option<&OpKind>) -> bool {
    match (res_id, next_op) {
        (Some(cid), Some(OpKind::FuncReturn { operands })) => {
            operands.first().is_some_and(|ret| ret.id == cid)
        }
        (None, Some(OpKind::FuncReturn { operands })) => operands.is_empty(),
        _ => false,
    }
}

/// Extracts the raw `u32` SSA IDs from a slice of [`olang_mlir::builder::SsaVal`] operands.
///
/// # Arguments
/// * `vals` - Operand slice.
///
/// # Returns
/// Vector of `u32` SSA value IDs.
fn ssa_ids(vals: &[olang_mlir::builder::SsaVal]) -> Vec<u32> {
    vals.iter().map(|v| v.id).collect()
}

/// Classifies a single `oml` [`OpKind`] (plus optional lookahead `next_op`) into `(ShowcaseOp, absorbed_return)`.
///
/// # Arguments
/// * `op` - Current [`OpKind`].
/// * `next_op` - Next [`OpKind`] in the basic block for tail-call fusion.
///
/// # Returns
/// Pair `(classified_op, absorbed_trailing_return)`.
fn classify_oml_op(op: &OpKind, next_op: Option<&OpKind>) -> (ShowcaseOp, bool) {
    match op {
        OpKind::CfBr { dest, args } => (
            ShowcaseOp::Br {
                dest: dest.raw(),
                args: ssa_ids(args),
            },
            false,
        ),
        OpKind::CfCondBr {
            cond,
            true_dest,
            true_args,
            false_dest,
            false_args,
        } => (
            ShowcaseOp::CondBr {
                cond: cond.id,
                true_dest: true_dest.raw(),
                true_args: ssa_ids(true_args),
                false_dest: false_dest.raw(),
                false_args: ssa_ids(false_args),
            },
            false,
        ),
        OpKind::CfSwitch {
            flag,
            default_dest,
            cases,
            ..
        } => (
            ShowcaseOp::Switch {
                flag: flag.id,
                default_dest: default_dest.raw(),
                cases: cases.iter().map(|(v, b, _)| (*v, b.raw())).collect(),
            },
            false,
        ),
        OpKind::FuncCall {
            callee,
            args,
            results,
        } => {
            let dst = results.first().map(|r| r.id);
            let is_tail = is_immediate_tail_return(dst, next_op);
            let tail = if is_tail {
                TailCallMode::TailCall
            } else {
                TailCallMode::Standard
            };
            (
                ShowcaseOp::Call {
                    dst,
                    callee: sanitize_unit_symbol(callee),
                    args: ssa_ids(args),
                    tail,
                },
                is_tail,
            )
        }
        OpKind::FuncReturn { operands } => (
            ShowcaseOp::Return {
                val: operands.first().map(|v| v.id),
            },
            false,
        ),
        OpKind::Generic {
            op_name,
            operands,
            results,
            attrs,
        } => classify_generic_oml_op(op_name, operands, results, attrs, next_op),
    }
}

/// Classifies an [`OpKind::Generic`] `oml.*` or `llvm.*` operation into `(ShowcaseOp, absorbed_return)`.
///
/// # Arguments
/// * `op_name` - Dialect operation name (`"oml.tag_int"`, `"oml.alloc_small"`, `"llvm.add"`, etc.).
/// * `operands` - Input SSA operands.
/// * `results` - Output SSA results.
/// * `attrs` - Operation attributes.
/// * `next_op` - Next operation in the block for `oml.direct_call` tail-call detection.
///
/// # Returns
/// Pair `(classified_op, absorbed_trailing_return)`.
fn classify_generic_oml_op(
    op_name: &str,
    operands: &[olang_mlir::builder::SsaVal],
    results: &[olang_mlir::builder::SsaVal],
    attrs: &[(String, MlirAttr)],
    next_op: Option<&OpKind>,
) -> (ShowcaseOp, bool) {
    let dst_opt = results.first().map(|r| r.id);
    let dst0 = dst_opt.unwrap_or(0);
    let op_id = |idx: usize| -> u32 { operands.get(idx).map_or(0, |v| v.id) };
    if op_name == "llvm.mlir.constant" {
        return (classify_llvm_const_op(dst0, attrs), false);
    }
    if let Some(bin) = match_int_bin_op(op_name) {
        return (
            ShowcaseOp::IntBin {
                dst: dst0,
                op: bin,
                lhs: op_id(0),
                rhs: op_id(1),
            },
            false,
        );
    }
    if op_name == "oml.direct_call" {
        return classify_direct_call_op(dst_opt, operands, attrs, next_op);
    }
    let op = match op_name {
        "oml.tag_int" => ShowcaseOp::TagInt {
            dst: dst0,
            src: op_id(0),
        },
        "oml.untag_int" => ShowcaseOp::UntagInt {
            dst: dst0,
            src: op_id(0),
        },
        "llvm.icmp" => classify_llvm_icmp_op(dst0, op_id(0), op_id(1), attrs),
        "oml.make_header" => ShowcaseOp::MakeHeader {
            dst: dst0,
            wosize: op_id(0),
            tag: op_id(1),
        },
        "oml.alloc_small" => ShowcaseOp::AllocSmall {
            dst: dst0,
            domain: op_id(0),
            header: op_id(1),
        },
        "oml.load_field" | "oml.atomic_field_load_acq" => ShowcaseOp::LoadField {
            dst: dst0,
            block: op_id(0),
            index: op_id(1),
        },
        "oml.store_init" => ShowcaseOp::StoreField {
            block: op_id(0),
            index: op_id(1),
            value: op_id(2),
        },
        "oml.caml_modify" | "oml.atomic_field_store_rel" => ShowcaseOp::StoreField {
            block: op_id(1),
            index: op_id(2),
            value: op_id(3),
        },
        "oml.float_array_get" => ShowcaseOp::FloatArrayGet {
            dst: dst0,
            array: op_id(0),
            index: op_id(1),
        },
        "oml.float_array_set" => ShowcaseOp::FloatArraySet {
            array: op_id(0),
            index: op_id(1),
            value: op_id(2),
        },
        other => ShowcaseOp::RuntimeIntrinsic {
            dst: dst_opt,
            helper: format!("olang_rt_{}", sanitize_unit_symbol(other)),
            operands: operands.iter().map(|v| v.id).collect(),
        },
    };
    (op, false)
}

/// Classifies an `llvm.mlir.constant` operation into [`ShowcaseOp::ConstF64`] or [`ShowcaseOp::ConstI64`].
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `attrs` - Operation attributes.
///
/// # Returns
/// Classified constant [`ShowcaseOp`].
fn classify_llvm_const_op(dst: u32, attrs: &[(String, MlirAttr)]) -> ShowcaseOp {
    if let Some(MlirAttr::F64Bits(bits)) = find_attr(attrs, "value") {
        return ShowcaseOp::ConstF64 { dst, bits: *bits };
    }
    let value = match find_attr(attrs, "value") {
        Some(MlirAttr::I64(v)) => *v,
        Some(MlirAttr::I32(v)) => i64::from(*v),
        Some(MlirAttr::I8(v)) => i64::from(*v),
        Some(MlirAttr::Flag(f)) => f.as_bit_i64(),
        _ => 0,
    };
    ShowcaseOp::ConstI64 { dst, value }
}

/// Classifies an `llvm.icmp` operation into [`ShowcaseOp::Icmp`].
///
/// # Arguments
/// * `dst` - Result SSA ID.
/// * `lhs` - Left operand SSA ID.
/// * `rhs` - Right operand SSA ID.
/// * `attrs` - Operation attributes.
///
/// # Returns
/// Classified [`ShowcaseOp::Icmp`].
fn classify_llvm_icmp_op(dst: u32, lhs: u32, rhs: u32, attrs: &[(String, MlirAttr)]) -> ShowcaseOp {
    let pred = match find_attr(attrs, "predicate") {
        Some(MlirAttr::I64(0)) => "eq",
        Some(MlirAttr::I64(1)) => "ne",
        Some(MlirAttr::I64(2)) => "slt",
        Some(MlirAttr::I64(3)) => "sle",
        Some(MlirAttr::I64(4)) => "sgt",
        _ => "sge",
    };
    ShowcaseOp::Icmp {
        dst,
        pred,
        lhs,
        rhs,
    }
}

/// Classifies an `oml.direct_call` operation into `(ShowcaseOp::Call, absorbed_tail_return)`.
///
/// # Arguments
/// * `dst_opt` - Optional result SSA ID.
/// * `operands` - Call operands.
/// * `attrs` - Operation attributes.
/// * `next_op` - Immediately following operation for tail-return detection.
///
/// # Returns
/// Pair `(ShowcaseOp::Call, is_tail)`.
fn classify_direct_call_op(
    dst_opt: Option<u32>,
    operands: &[olang_mlir::builder::SsaVal],
    attrs: &[(String, MlirAttr)],
    next_op: Option<&OpKind>,
) -> (ShowcaseOp, bool) {
    let callee = match find_attr(attrs, "callee") {
        Some(MlirAttr::SymRef(s) | MlirAttr::Str(s)) => sanitize_unit_symbol(s),
        _ => String::from("olang_direct_callee"),
    };
    let is_tail = is_immediate_tail_return(dst_opt, next_op);
    let tail = if is_tail {
        TailCallMode::TailCall
    } else {
        TailCallMode::Standard
    };
    (
        ShowcaseOp::Call {
            dst: dst_opt,
            callee,
            args: operands.iter().map(|v| v.id).collect(),
            tail,
        },
        is_tail,
    )
}

/// Maps an `llvm.*` integer binary op name to [`ShowcaseIntBin`], if applicable.
///
/// # Arguments
/// * `op_name` - MLIR operation name.
///
/// # Returns
/// `Some(ShowcaseIntBin)` for supported integer operations; `None` otherwise.
fn match_int_bin_op(op_name: &str) -> Option<ShowcaseIntBin> {
    match op_name {
        "llvm.add" => Some(ShowcaseIntBin::Add),
        "llvm.sub" => Some(ShowcaseIntBin::Sub),
        "llvm.mul" => Some(ShowcaseIntBin::Mul),
        "llvm.sdiv" | "llvm.srem" => Some(ShowcaseIntBin::Sdiv),
        "llvm.and" => Some(ShowcaseIntBin::And),
        "llvm.or" => Some(ShowcaseIntBin::Or),
        "llvm.xor" => Some(ShowcaseIntBin::Xor),
        "llvm.shl" => Some(ShowcaseIntBin::Shl),
        "llvm.ashr" | "llvm.lshr" => Some(ShowcaseIntBin::Ashr),
        _ => None,
    }
}

/// Maps an [`MlirType`] to its opaque-pointer LLVM 23 type token (`ptr`, `i1`, `double`, or `i64`).
///
/// # Arguments
/// * `ty` - Source [`MlirType`].
///
/// # Returns
/// Static LLVM IR type token (`ptr` for pointers/domain/fibers, `i64` for tagged `!oml.value`).
const fn llvm_ir_type_str(ty: MlirType) -> &'static str {
    match ty {
        MlirType::Oml(OmlType::DomainState | OmlType::Fiber | OmlType::CPtr)
        | MlirType::Builtin(BuiltinScalarType::LlvmPtr) => "ptr",
        MlirType::Builtin(BuiltinScalarType::F64) => "double",
        MlirType::Oml(OmlType::Value | OmlType::Header)
        | MlirType::Builtin(
            BuiltinScalarType::I1
            | BuiltinScalarType::I8
            | BuiltinScalarType::I32
            | BuiltinScalarType::I64,
        )
        | MlirType::Hloml(_) => "i64",
    }
}

/// Collects incoming `(pred_block_idx, forwarded_ssa_args)` edges per basic block for LLVM `phi` synthesis.
///
/// # Arguments
/// * `blocks` - Basic blocks of a [`LoweredFunction`].
///
/// # Returns
/// Map `target_block_idx -> Vec<(pred_block_idx, args)>`.
fn collect_block_incoming_edges(blocks: &[LoweredBlock]) -> BTreeMap<u32, Vec<(u32, Vec<u32>)>> {
    let mut incoming: BTreeMap<u32, Vec<(u32, Vec<u32>)>> = BTreeMap::new();
    for blk in blocks {
        for inst in &blk.insts {
            match &inst.kind {
                ShowcaseOp::Br { dest, args } => {
                    incoming
                        .entry(*dest)
                        .or_default()
                        .push((blk.index, args.clone()));
                }
                ShowcaseOp::CondBr {
                    true_dest,
                    true_args,
                    false_dest,
                    false_args,
                    ..
                } => {
                    incoming
                        .entry(*true_dest)
                        .or_default()
                        .push((blk.index, true_args.clone()));
                    incoming
                        .entry(*false_dest)
                        .or_default()
                        .push((blk.index, false_args.clone()));
                }
                ShowcaseOp::Switch {
                    default_dest,
                    cases,
                    ..
                } => {
                    incoming
                        .entry(*default_dest)
                        .or_default()
                        .push((blk.index, Vec::new()));
                    for (_, c_dest) in cases {
                        incoming
                            .entry(*c_dest)
                            .or_default()
                            .push((blk.index, Vec::new()));
                    }
                }
                ShowcaseOp::ConstI64 { .. }
                | ShowcaseOp::ConstF64 { .. }
                | ShowcaseOp::TagInt { .. }
                | ShowcaseOp::UntagInt { .. }
                | ShowcaseOp::IntBin { .. }
                | ShowcaseOp::Icmp { .. }
                | ShowcaseOp::MakeHeader { .. }
                | ShowcaseOp::AllocSmall { .. }
                | ShowcaseOp::LoadField { .. }
                | ShowcaseOp::StoreField { .. }
                | ShowcaseOp::FloatArrayGet { .. }
                | ShowcaseOp::FloatArraySet { .. }
                | ShowcaseOp::Call { .. }
                | ShowcaseOp::RuntimeIntrinsic { .. }
                | ShowcaseOp::Return { .. } => {}
            }
        }
    }
    incoming
}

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
fn emit_llvm_ir(clean_unit: &str, functions: &[LoweredFunction]) -> PrintedTextArtifact {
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
fn emit_llvm_function(func: &LoweredFunction, out: &mut PrintedTextArtifact, ln: &mut u32) {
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
fn emit_llvm_inst(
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
fn emit_llvm_const_f64(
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
fn emit_llvm_int_bin(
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
fn emit_llvm_tag_int(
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
fn emit_llvm_icmp(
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
fn emit_llvm_make_header(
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
fn emit_llvm_cond_br(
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
fn emit_llvm_switch(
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
fn emit_llvm_return(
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
fn emit_llvm_alloc_small(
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
fn emit_llvm_gep_load(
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
fn emit_llvm_gep_store(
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
fn emit_llvm_call(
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
fn emit_llvm_runtime_intrinsic(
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
fn emit_wat_and_wasm(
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
fn emit_wat_function(func: &LoweredFunction, wat: &mut PrintedTextArtifact, ln: &mut u32) {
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
fn emit_wat_inst(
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
fn emit_wat_const_i64(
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
fn emit_wat_const_f64(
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
fn emit_wat_tag_int(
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
fn emit_wat_untag_int(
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
fn emit_wat_int_bin(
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
fn emit_wat_switch(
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
fn emit_wat_icmp(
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
fn emit_wat_make_header(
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
fn emit_wat_alloc_small(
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
fn emit_wat_load_field(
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
fn emit_wat_store_field(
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
fn emit_wat_float_array_get(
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
fn emit_wat_float_array_set(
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
fn emit_wat_runtime_intrinsic(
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
fn emit_wat_cond_br(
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
fn emit_wat_return(val: Option<u32>, sl: Option<u32>, wat: &mut PrintedTextArtifact, ln: &mut u32) {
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
fn wat_icmp_mnemonic(pred: &str) -> &'static str {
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
fn emit_wat_call(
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
fn push_uleb128(buf: &mut Vec<u8>, mut val: u32) {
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
fn push_wasm_name(buf: &mut Vec<u8>, name: &str) {
    push_uleb128(buf, u32::try_from(name.len()).unwrap_or(0));
    buf.extend_from_slice(name.as_bytes());
}

/// Appends a WebAssembly binary section `(section_id, payload)` into `wasm`.
///
/// # Arguments
/// * `wasm` - Output `.wasm` module buffer.
/// * `section_id` - WebAssembly section tag (`1..=11`).
/// * `payload` - Encoded section body bytes.
fn push_wasm_section(wasm: &mut Vec<u8>, section_id: u8, payload: &[u8]) {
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
fn encode_standalone_showcase_wasm(clean_unit: &str, functions: &[LoweredFunction]) -> Vec<u8> {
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
fn append_showcase_wasm_code_section(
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
fn emit_x86_64_asm(clean_unit: &str, functions: &[LoweredFunction]) -> PrintedTextArtifact {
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
fn emit_x86_64_inst(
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
fn emit_x86_64_tag_int(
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
fn emit_x86_64_make_header(dst: u32, sl: Option<u32>, asm: &mut PrintedTextArtifact, ln: &mut u32) {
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
fn emit_x86_64_float_array_set(sl: Option<u32>, asm: &mut PrintedTextArtifact, ln: &mut u32) {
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
fn emit_x86_64_call(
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
fn emit_x86_64_cond_br(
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
fn emit_x86_64_alloc_small(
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
fn emit_aarch64_asm(clean_unit: &str, functions: &[LoweredFunction]) -> PrintedTextArtifact {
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
fn emit_aarch64_inst(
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
fn emit_aarch64_tag_int(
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
fn emit_aarch64_make_header(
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
fn emit_aarch64_float_array_set(sl: Option<u32>, asm: &mut PrintedTextArtifact, ln: &mut u32) {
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
fn emit_aarch64_call(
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
fn emit_aarch64_cond_br(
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
fn emit_aarch64_alloc_small(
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
