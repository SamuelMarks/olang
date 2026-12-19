// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! 100% function, line, and branch coverage suite for pure-Rust [`showcase_emit`].

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::lower_typed_module_to_spec;
use olang_lower_oml::showcase_emit::{
    lower_hloml_spec_to_showcase_artifacts, sanitize_unit_symbol,
};
use olang_mlir::builder::{
    AttrFlag, BlockId, BlockSpec, BuiltinScalarType, FunctionDebugInfo, FunctionSpec, HlomlType,
    MlirAttr, MlirModuleSpec, MlirOpLocation, MlirType, OmlType, OpKind, SsaVal, SymbolVisibility,
};
use olang_sema::{SemaConfig, check_implementation};

/// Non-panicking boolean assertion helper for `showcase_emit_coverage`.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `!cond`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "showcase_emit_coverage",
            message: msg.to_owned(),
        })
    }
}

/// End-to-end showcase lowering of real OCaml 5.5 tail recursion, heap allocations, float arrays,
/// and local effect handlers across `hloml`, `oml`, `.ll`, `.wat`/`.wasm`, `x86_64`, and `AArch64`.
///
/// # Errors
/// Returns [`OlangError`] if lowering or multi-target emission fails.
#[test]
fn end_to_end_ocaml_to_showcase_targets_emits_all_irs_assemblies_wasm_and_line_maps()
-> OlangResult<()> {
    ensure(ensure(false, "probe").is_err(), "probe must fail")?;
    ensure(
        sanitize_unit_symbol("___") == "unit",
        "empty sanitized unit",
    )?;
    ensure(
        sanitize_unit_symbol("demo-file.ml") == "demo_file_ml",
        "non-alnum sanitized unit",
    )?;

    let ocaml_src = concat!(
        "type _ Effect.t += Tick : int Effect.t\n",
        "let rec sum_tail n acc =\n",
        "  if n <= 0 then acc\n",
        "  else sum_tail (n - 1) (acc + n)\n",
        "let alloc_pair x = (x, x + 1)\n",
        "let float_vec (a : float array) =\n",
        "  a.(0) <- a.(0) +. 1.5;\n",
        "  a.(0)\n",
        "let with_eff () =\n",
        "  match Effect.perform Tick + 1 with\n",
        "  | v -> v\n",
        "  | effect Tick, k -> Effect.Deep.continue k 41\n",
        "let result = sum_tail 10 0 + fst (alloc_pair 5) + with_eff ()\n",
    );
    let typed = check_implementation(
        Path::new("showcase_demo.ml"),
        ocaml_src,
        &SemaConfig::default(),
        None,
    )?;
    let hloml_spec = lower_typed_module_to_spec(&typed)?;
    let bundle = lower_hloml_spec_to_showcase_artifacts("showcase_demo.ml", &hloml_spec)?;

    ensure(
        bundle.hloml_mlir.text.contains("loc(\"showcase_demo.ml\":")
            && !bundle.hloml_mlir.source_line_ranges.is_empty(),
        "hloml MLIR must include loc(...) suffixes and line ranges",
    )?;
    ensure(
        bundle.oml_mlir.text.contains("oml.") && !bundle.oml_mlir.source_line_ranges.is_empty(),
        "oml MLIR must include oml.* ops and line ranges",
    )?;
    ensure(
        bundle
            .llvm_ir
            .text
            .contains("@olang_frametable_showcase_demo_ml")
            && bundle.llvm_ir.text.contains("shl i64")
            && bundle.llvm_ir.text.contains("or disjoint i64")
            && bundle.llvm_ir.text.contains("@olang_rt_call_gc")
            && !bundle.llvm_ir.source_line_ranges.is_empty(),
        "LLVM IR must include frametable, 63-bit tagging, nursery bump GC check, and line ranges",
    )?;
    ensure(
        bundle.wat.text.contains("host_write_stdout")
            && bundle.wat.text.contains("f64x2.add")
            && bundle.wat.text.contains("$young_ptr")
            && !bundle.wat.source_line_ranges.is_empty(),
        "WAT must include host_write_stdout import, f64x2 SIMD loop, young_ptr, and line ranges",
    )?;
    ensure(
        bundle
            .wasm_bytes
            .starts_with(&[0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00])
            && bundle.wasm_bytes.windows(2).any(|w| w == [0x12, 0x02])
            && bundle.wasm_bytes.contains(&0xFD),
        "standalone .wasm binary must have valid header, 0x12 return_call, and 0xFD simd128 opcodes",
    )?;
    ensure(
        bundle.x86_64_asm.text.contains("%r15")
            && bundle.x86_64_asm.text.contains("shlq\t$1")
            && !bundle.x86_64_asm.source_line_ranges.is_empty(),
        "x86_64 assembly must include %r15 nursery bump, tagged shifts, and line ranges",
    )?;
    ensure(
        bundle.aarch64_asm.text.contains("x28")
            && bundle.aarch64_asm.text.contains("lsl\tx0, x0, #1")
            && bundle.aarch64_asm.text.contains("v0.2d")
            && !bundle.aarch64_asm.source_line_ranges.is_empty(),
        "AArch64 assembly must include x28 nursery bump, lsl/orr tagging, NEON v0.2d, and line ranges",
    )?;
    Ok(())
}

/// Exercises every remaining `oml` / `llvm` operation, attribute kind, predicate, call arity, and
/// Builds the scalar constant, arithmetic, and `llvm.icmp` prefix of `matrix_fn`'s entry block.
///
/// # Arguments
/// * `next_id` - Mutable SSA ID allocator.
/// * `p_x` - Entry block value parameter (`id = 1`).
///
/// # Returns
/// Triple `(ops, c_f64, last_cmp)` consumed by [`build_synthetic_entry_ops`].
fn build_synthetic_scalar_entry_ops(
    next_id: &mut u32,
    p_x: SsaVal,
) -> (Vec<OpKind>, SsaVal, SsaVal) {
    let f64_ty = MlirType::Builtin(BuiltinScalarType::F64);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let mut alloc_id = |ty: MlirType| -> SsaVal {
        let out = SsaVal { id: *next_id, ty };
        *next_id = next_id.saturating_add(1);
        out
    };
    let mut ops = Vec::new();
    let c_f64 = alloc_id(f64_ty);
    ops.push(OpKind::Generic {
        op_name: String::from("llvm.mlir.constant"),
        operands: Vec::new(),
        results: vec![c_f64],
        attrs: vec![(String::from("value"), MlirAttr::F64Bits(2.5_f64.to_bits()))],
    });
    for attr in [
        MlirAttr::I64(10),
        MlirAttr::I32(20),
        MlirAttr::I8(3),
        MlirAttr::Flag(AttrFlag::Enabled),
        MlirAttr::Str(String::from("fallback")),
    ] {
        let r = alloc_id(i64_ty);
        ops.push(OpKind::Generic {
            op_name: String::from("llvm.mlir.constant"),
            operands: Vec::new(),
            results: vec![r],
            attrs: vec![(String::from("value"), attr)],
        });
    }
    for bin_name in [
        "llvm.add",
        "llvm.sub",
        "llvm.mul",
        "llvm.sdiv",
        "llvm.srem",
        "llvm.and",
        "llvm.or",
        "llvm.xor",
        "llvm.shl",
        "llvm.ashr",
        "llvm.lshr",
    ] {
        let r = alloc_id(i64_ty);
        ops.push(OpKind::Generic {
            op_name: String::from(bin_name),
            operands: vec![p_x, p_x],
            results: vec![r],
            attrs: Vec::new(),
        });
    }
    let mut last_cmp = p_x;
    for pred_code in 0..=5_i64 {
        let r = alloc_id(i64_ty);
        ops.push(OpKind::Generic {
            op_name: String::from("llvm.icmp"),
            operands: vec![p_x, p_x],
            results: vec![r],
            attrs: vec![(String::from("predicate"), MlirAttr::I64(pred_code))],
        });
        last_cmp = r;
    }
    (ops, c_f64, last_cmp)
}

/// CFG merge shape in [`lower_hloml_spec_to_showcase_artifacts`] for 100% branch coverage.
///
/// Builds the entry block of `matrix_fn` covering all `llvm.*` and `oml.*` scalar/heap/call opcodes.
///
/// # Arguments
/// * `next_id` - Mutable SSA ID allocator.
///
/// # Returns
/// Pair `(entry_ops, tagged_ssa)`.
fn build_synthetic_entry_ops(next_id: &mut u32) -> (Vec<OpKind>, SsaVal) {
    let ds_ty = MlirType::Oml(OmlType::DomainState);
    let val_ty = MlirType::Oml(OmlType::Value);
    let hdr_ty = MlirType::Oml(OmlType::Header);
    let f64_ty = MlirType::Builtin(BuiltinScalarType::F64);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let p_ds = SsaVal { id: 0, ty: ds_ty };
    let p_x = SsaVal { id: 1, ty: val_ty };
    let (mut ops, c_f64, last_cmp) = build_synthetic_scalar_entry_ops(next_id, p_x);
    let mut alloc_id = |ty: MlirType| -> SsaVal {
        let out = SsaVal { id: *next_id, ty };
        *next_id = next_id.saturating_add(1);
        out
    };
    let tagged = alloc_id(val_ty);
    ops.push(OpKind::Generic {
        op_name: String::from("oml.tag_int"),
        operands: vec![p_x],
        results: vec![tagged],
        attrs: Vec::new(),
    });
    let untagged = alloc_id(i64_ty);
    ops.push(OpKind::Generic {
        op_name: String::from("oml.untag_int"),
        operands: vec![tagged],
        results: vec![untagged],
        attrs: Vec::new(),
    });
    let hdr = alloc_id(hdr_ty);
    ops.push(OpKind::Generic {
        op_name: String::from("oml.make_header"),
        operands: vec![untagged, untagged],
        results: vec![hdr],
        attrs: Vec::new(),
    });
    let blk = alloc_id(val_ty);
    ops.push(OpKind::Generic {
        op_name: String::from("oml.alloc_small"),
        operands: vec![p_ds, hdr],
        results: vec![blk],
        attrs: Vec::new(),
    });
    let lf1 = alloc_id(val_ty);
    ops.push(OpKind::Generic {
        op_name: String::from("oml.load_field"),
        operands: vec![blk, untagged],
        results: vec![lf1],
        attrs: Vec::new(),
    });
    let lf2 = alloc_id(val_ty);
    ops.push(OpKind::Generic {
        op_name: String::from("oml.atomic_field_load_acq"),
        operands: vec![blk, untagged],
        results: vec![lf2],
        attrs: Vec::new(),
    });
    for (st_op, st_args) in [
        ("oml.store_init", vec![blk, untagged, lf1]),
        ("oml.caml_modify", vec![p_ds, blk, untagged, lf2]),
        ("oml.atomic_field_store_rel", vec![p_ds, blk, untagged, lf2]),
    ] {
        ops.push(OpKind::Generic {
            op_name: String::from(st_op),
            operands: st_args,
            results: Vec::new(),
            attrs: Vec::new(),
        });
    }
    let fa_elem = alloc_id(f64_ty);
    ops.push(OpKind::Generic {
        op_name: String::from("oml.float_array_get"),
        operands: vec![blk, untagged],
        results: vec![fa_elem],
        attrs: Vec::new(),
    });
    ops.push(OpKind::Generic {
        op_name: String::from("oml.float_array_set"),
        operands: vec![blk, untagged, c_f64],
        results: Vec::new(),
        attrs: Vec::new(),
    });
    ops.push(OpKind::Generic {
        op_name: String::from("oml.poll_safepoint"),
        operands: vec![p_ds],
        results: Vec::new(),
        attrs: Vec::new(),
    });
    append_synthetic_call_and_branch_ops(&mut ops, next_id, (p_ds, last_cmp, tagged));
    (ops, tagged)
}

/// Appends intrinsic, direct-call, `func.call`, and `cf.cond_br` operations to `matrix_fn`'s entry block.
///
/// # Arguments
/// * `ops` - Mutable entry-block operation list.
/// * `next_id` - Mutable SSA ID allocator.
/// * `inputs` - `(p_ds, last_cmp, tagged)` SSA operands from earlier entry operations.
fn append_synthetic_call_and_branch_ops(
    ops: &mut Vec<OpKind>,
    next_id: &mut u32,
    inputs: (SsaVal, SsaVal, SsaVal),
) {
    let (p_ds, last_cmp, tagged) = inputs;
    let val_ty = MlirType::Oml(OmlType::Value);
    let mut alloc_val = || -> SsaVal {
        let out = SsaVal {
            id: *next_id,
            ty: val_ty,
        };
        *next_id = next_id.saturating_add(1);
        out
    };
    let intr_res = alloc_val();
    ops.push(OpKind::Generic {
        op_name: String::from("oml.caught_exn"),
        operands: vec![p_ds],
        results: vec![intr_res],
        attrs: Vec::new(),
    });
    for attrs in [
        vec![(
            String::from("callee"),
            MlirAttr::SymRef(String::from("ext_fn")),
        )],
        vec![(
            String::from("callee"),
            MlirAttr::Str(String::from("ext_fn")),
        )],
        Vec::new(),
    ] {
        let cr = alloc_val();
        ops.push(OpKind::Generic {
            op_name: String::from("oml.direct_call"),
            operands: vec![p_ds, intr_res],
            results: vec![cr],
            attrs,
        });
    }
    ops.push(OpKind::FuncCall {
        callee: String::from("void_helper"),
        args: Vec::new(),
        results: Vec::new(),
    });
    let std_call_res = alloc_val();
    ops.push(OpKind::FuncCall {
        callee: String::from("ext_fn"),
        args: vec![p_ds, intr_res],
        results: vec![std_call_res],
    });
    ops.push(OpKind::CfCondBr {
        cond: last_cmp,
        true_dest: BlockId::new(1),
        true_args: vec![std_call_res],
        false_dest: BlockId::new(2),
        false_args: vec![tagged],
    });
}

/// Builds auxiliary void/external declarations for [`synthetic_oml_matrix_covers_all_opcodes_predicates_calls_and_cfg_edges`].
///
/// # Returns
/// Triple `(ext_decl, void_tail_fn, void_ret_fn)`.
fn build_synthetic_aux_functions() -> (FunctionSpec, FunctionSpec, FunctionSpec) {
    let val_ty = MlirType::Oml(OmlType::Value);
    let f64_ty = MlirType::Builtin(BuiltinScalarType::F64);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let ptr_ty = MlirType::Builtin(BuiltinScalarType::LlvmPtr);
    let hl_ty = MlirType::Hloml(HlomlType::Int);
    let v0 = SsaVal { id: 0, ty: i64_ty };

    let ext_decl = FunctionSpec {
        sym_name: String::from("ext_fn"),
        visibility: SymbolVisibility::Private,
        arg_types: vec![ptr_ty, hl_ty, f64_ty],
        ret_types: vec![val_ty],
        blocks: Vec::new(),
        num_ssa_vals: 0,
        debug: FunctionDebugInfo::default(),
    };
    let ds_ty = MlirType::Oml(OmlType::DomainState);
    let v_ds = SsaVal { id: 0, ty: ds_ty };
    let v_c0 = SsaVal { id: 1, ty: i64_ty };
    let void_tail_fn = FunctionSpec {
        sym_name: String::from("void_tail"),
        visibility: SymbolVisibility::Public,
        arg_types: Vec::new(),
        ret_types: Vec::new(),
        blocks: vec![BlockSpec {
            args: Vec::new(),
            ops: vec![
                OpKind::Generic {
                    op_name: String::from("oml.c_call_noalloc"),
                    operands: Vec::new(),
                    results: vec![v_ds],
                    attrs: vec![(
                        String::from("wasm_export_name"),
                        MlirAttr::Str(String::from("void_tail")),
                    )],
                },
                OpKind::Generic {
                    op_name: String::from("arith.constant"),
                    operands: Vec::new(),
                    results: vec![v_c0],
                    attrs: vec![(String::from("value"), MlirAttr::I64(1))],
                },
                OpKind::FuncCall {
                    callee: String::from("void_tail"),
                    args: Vec::new(),
                    results: Vec::new(),
                },
                OpKind::FuncCall {
                    callee: String::from("void_helper"),
                    args: vec![v_c0],
                    results: Vec::new(),
                },
                OpKind::Generic {
                    op_name: String::from("oml.store_init"),
                    operands: vec![v_c0, v_c0, v_c0],
                    results: Vec::new(),
                    attrs: Vec::new(),
                },
                OpKind::FuncReturn {
                    operands: Vec::new(),
                },
            ],
        }],
        num_ssa_vals: 2,
        debug: FunctionDebugInfo::default(),
    };
    let void_ret_fn = FunctionSpec {
        sym_name: String::from("void_helper"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![i64_ty],
        ret_types: Vec::new(),
        blocks: vec![BlockSpec {
            args: vec![v0],
            ops: vec![
                OpKind::FuncCall {
                    callee: String::from("void_tail"),
                    args: vec![v0],
                    results: Vec::new(),
                },
                OpKind::Generic {
                    op_name: String::from("oml.poll_safepoint"),
                    operands: vec![v0],
                    results: Vec::new(),
                    attrs: Vec::new(),
                },
                OpKind::FuncReturn {
                    operands: Vec::new(),
                },
            ],
        }],
        num_ssa_vals: 1,
        debug: FunctionDebugInfo::default(),
    };
    (ext_decl, void_tail_fn, void_ret_fn)
}

/// Builds non-entry CFG blocks (`bb1..bb4`) for `matrix_fn` covering tail calls, switches, and branches.
///
/// # Arguments
/// * `next_id` - Mutable SSA ID allocator.
/// * `p_ds` - Domain-state SSA argument (`id = 0`).
/// * `tagged` - Tagged integer SSA value from entry block.
///
/// # Returns
/// Vector `[bb1, bb2, bb3, bb4]` of [`BlockSpec`]s.
fn build_synthetic_cfg_blocks(next_id: &mut u32, p_ds: SsaVal, tagged: SsaVal) -> Vec<BlockSpec> {
    let val_ty = MlirType::Oml(OmlType::Value);
    let mut alloc_val = || -> SsaVal {
        let out = SsaVal {
            id: *next_id,
            ty: val_ty,
        };
        *next_id = next_id.saturating_add(1);
        out
    };
    let bb1_arg = alloc_val();
    let tail_res = alloc_val();
    let bb1 = BlockSpec {
        args: vec![bb1_arg],
        ops: vec![
            OpKind::Generic {
                op_name: String::from("oml.direct_call"),
                operands: vec![p_ds, bb1_arg],
                results: vec![tail_res],
                attrs: vec![(
                    String::from("callee"),
                    MlirAttr::SymRef(String::from("ext_fn")),
                )],
            },
            OpKind::FuncReturn {
                operands: vec![tail_res],
            },
        ],
    };
    let bb2_arg = alloc_val();
    let bb2 = BlockSpec {
        args: vec![bb2_arg],
        ops: vec![OpKind::CfSwitch {
            flag: bb2_arg,
            default_dest: BlockId::new(3),
            default_args: Vec::new(),
            cases: vec![(0, BlockId::new(1), Vec::new())],
        }],
    };
    let bb3 = BlockSpec {
        args: Vec::new(),
        ops: vec![OpKind::CfBr {
            dest: BlockId::new(1),
            args: vec![tagged],
        }],
    };
    let bb4_arg = alloc_val();
    let non_tail_call = alloc_val();
    let bb4 = BlockSpec {
        args: vec![bb4_arg],
        ops: vec![
            OpKind::FuncCall {
                callee: String::from("ext_fn"),
                args: vec![p_ds, bb4_arg],
                results: vec![non_tail_call],
            },
            OpKind::FuncReturn {
                operands: vec![bb4_arg],
            },
        ],
    };
    vec![bb1, bb2, bb3, bb4]
}

/// Exercises every remaining `llvm.*` / `oml.*` opcode, `icmp` predicate, and CFG branch in `showcase_emit`.
///
/// # Errors
/// Returns [`OlangError`] if synthetic module emission fails.
#[test]
fn synthetic_oml_matrix_covers_all_opcodes_predicates_calls_and_cfg_edges() -> OlangResult<()> {
    let ds_ty = MlirType::Oml(OmlType::DomainState);
    let val_ty = MlirType::Oml(OmlType::Value);
    let p_ds = SsaVal { id: 0, ty: ds_ty };
    let p_x = SsaVal { id: 1, ty: val_ty };
    let mut next_id: u32 = 10;
    let (ops, tagged) = build_synthetic_entry_ops(&mut next_id);
    let mut blocks = vec![BlockSpec {
        args: vec![p_ds, p_x],
        ops,
    }];
    blocks.extend(build_synthetic_cfg_blocks(&mut next_id, p_ds, tagged));

    let main_fn = FunctionSpec {
        sym_name: String::from("matrix_fn"),
        visibility: SymbolVisibility::Public,
        arg_types: vec![ds_ty, val_ty],
        ret_types: vec![val_ty],
        blocks,
        num_ssa_vals: next_id,
        debug: FunctionDebugInfo {
            fn_loc: Some(MlirOpLocation::new("matrix.ml", 1, 1)),
            ..FunctionDebugInfo::default()
        },
    };
    let (ext_decl, void_tail_fn, void_ret_fn) = build_synthetic_aux_functions();
    let spec = MlirModuleSpec {
        functions: vec![ext_decl, main_fn, void_tail_fn, void_ret_fn],
    };
    let bundle = lower_hloml_spec_to_showcase_artifacts("matrix_unit", &spec)?;
    let bad_spec = MlirModuleSpec {
        functions: vec![FunctionSpec {
            sym_name: String::from("bad_undef"),
            visibility: SymbolVisibility::Public,
            arg_types: Vec::new(),
            ret_types: vec![val_ty],
            blocks: vec![BlockSpec {
                args: Vec::new(),
                ops: vec![OpKind::FuncReturn {
                    operands: vec![SsaVal {
                        id: 999,
                        ty: val_ty,
                    }],
                }],
            }],
            num_ssa_vals: 1,
            debug: FunctionDebugInfo::default(),
        }],
    };
    ensure(
        lower_hloml_spec_to_showcase_artifacts("bad_unit", &bad_spec).is_err(),
        "invalid SSA must return verification error",
    )?;
    ensure(
        bundle.llvm_ir.text.contains("musttail call tailcc")
            && bundle.llvm_ir.text.contains("switch i64")
            && bundle.wat.text.contains("return_call")
            && bundle.x86_64_asm.text.contains("# tail call")
            && bundle.aarch64_asm.text.contains("// tail call"),
        "synthetic matrix must emit musttail/return_call/jmp/b tail calls and switch dispatch",
    )
}
