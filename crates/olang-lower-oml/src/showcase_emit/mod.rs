// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-tier showcase emitter (`hloml` -> `oml` -> LLVM IR -> `.wat`/`.wasm` + ASM).
//!
//! Operates directly over [`MlirModuleSpec`] IR trees produced by `olang-lower-hloml` and optimized
//! by [`crate::hloml_passes::optimize_hloml`], [`crate::hloml_to_oml::convert_hloml_to_oml`], and
//! [`crate::oml_passes::optimize_oml`], requiring zero `melior` or `mlir-sys` C/C++ dependencies so
//! the full multi-target compilation showcase runs inside `< 3 MB` `wasm32-unknown-unknown` builds.

/// Pure-Rust textual LLVM IR (`.ll`) showcase emitter with source-span correlation.
mod llvm_ir;
/// Pure-Rust `x86_64` SysV and `AArch64` AAPCS64 native assembly showcase emitters.
mod native_asm;
/// Pure-Rust WebAssembly `.wat` text emitter and standalone `.wasm` binary encoder.
mod wat_wasm;

use crate::hloml_passes::find_attr;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::hloml_passes::optimize_hloml;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
use crate::hloml_passes::optimize_hloml_showcase_wasm as optimize_hloml;
use crate::hloml_to_oml::convert_hloml_to_oml;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
use crate::oml_passes::optimize_oml;
#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
use crate::oml_passes::optimize_oml_showcase_wasm as optimize_oml;
use olang_error::OlangResult;
use olang_mlir::MlirSpecTextPrinter;
use olang_mlir::PrintedTextArtifact;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionSpec;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirModuleSpec;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::OpKind;
use olang_mlir::outermost_source_line;
use olang_mlir::resolve_op_loc;
use std::collections::BTreeMap;

use self::llvm_ir::emit_llvm_ir;
use self::native_asm::{emit_aarch64_asm, emit_x86_64_asm};
use self::wat_wasm::emit_wat_and_wasm;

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
