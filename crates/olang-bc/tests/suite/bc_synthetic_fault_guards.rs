// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Synthetic AST lowering, `Bytes`/`Lazy` pattern guards, builtin arity/type errors, and continuation fault units.

use std::path::Path;

use olang_bc::{BcConst, BcFunction, BcPattern, BinaryOp, BytecodeUnit, Instr, Vm, VmValue};
use olang_error::OlangResult;
use olang_sema::SemaConfig;

use crate::{check, make_syn_unit};

/// Covers synthetic `TypedModule` AST lowering arms in `compiler.rs` (`Extension`, `ModPath::Apply`, `RefutationDot` in `effc`).
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn compiler_synthetic_ast_arms_and_reordered_unknown_ty() -> OlangResult<()> {
    let mut t_call = olang_bc::check_bc_implementation(
        Path::new("t_call.ml"),
        "let f x y = x + y\nlet r = f 1 2\n",
        &SemaConfig::default(),
        None,
    )?;
    t_call.expr_types.clear();
    let _ = olang_bc::compile_typed_module(&t_call, Path::new("t_call.ml"))?;

    let mut t_eff = olang_bc::check_bc_implementation(
        Path::new("t_eff.ml"),
        "let x = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    let mut eff_ast = olang_syntax::parser::parse_implementation(
        Path::new("t_eff.ml"),
        "let v = match 1 with effect E, _ -> .\n",
    )?;
    let sp = olang_types::span::SourceSpan::from_ordered(olang_types::span::ByteOffset::new(0), 0);
    let app_mp = olang_syntax::ast::ModPath::Apply(
        Box::new(olang_syntax::ast::ModPath::Ident(
            olang_types::compiler::UpperIdent::new("F")?,
        )),
        Box::new(olang_syntax::ast::ModPath::Ident(
            olang_types::compiler::UpperIdent::new("A")?,
        )),
    );
    let me_id = eff_ast
        .arena
        .alloc(olang_syntax::ast::ModExpr::Path(app_mp), sp);
    let si_id = eff_ast.arena.alloc(
        olang_syntax::ast::StructItem::Module(olang_syntax::ast::ModuleBinding {
            name: Some(olang_types::compiler::UpperIdent::new("AppAlias")?),
            params: Vec::new(),
            sig_ty: None,
            expr: me_id,
            attrs: Vec::new(),
            span: sp,
        }),
        sp,
    );
    eff_ast.items.push(si_id);
    t_eff.ast_unit = Some(eff_ast);
    let _ = olang_bc::compile_typed_module(&t_eff, Path::new("t_eff.ml"))?;

    for ext_src in ["[%%ext]\n", "let _ = [%ext]\n"] {
        let mut t_ext = olang_bc::check_bc_implementation(
            Path::new("e.ml"),
            "let x = 1\n",
            &SemaConfig::default(),
            None,
        )?;
        t_ext.ast_unit = Some(olang_syntax::parser::parse_implementation(
            Path::new("e.ml"),
            ext_src,
        )?);
        check(
            olang_bc::compile_typed_module(&t_ext, Path::new("e.ml")).is_err(),
            "uninterpreted AST extension rejected",
        )?;
    }
    Ok(())
}

/// Covers remaining `Vm` `Bytes` indexing, `ForceLazy`, pattern mismatch guards, `compare_values`, and `Printf` edges.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn vm_synthetic_bytes_lazy_pattern_and_compare_edges() -> OlangResult<()> {
    let mut vm = build_seeded_synthetic_vm()?;
    let (consts, pats) = synthetic_bytes_lazy_consts_and_pats();
    let mut code = synthetic_bytes_lazy_match_instrs();
    code.extend(synthetic_builtin_and_printf_instrs());
    let _ = vm.eval_unit(make_syn_unit(consts, pats, code))?;
    Ok(())
}

/// Builds a [`Vm`] pre-seeded with `Bytes`, `Lazy`, `Record`, and dangling `HeapId` globals.
///
/// # Returns
/// Seeded [`Vm`].
///
/// # Errors
/// Returns [`OlangError`] on VM initialization failure.
fn build_seeded_synthetic_vm() -> OlangResult<Vm> {
    let mut vm = Vm::new()?;
    let mut snap = vm.snapshot();
    let bh = u32::try_from(snap.heap.len()).unwrap_or(0);
    snap.heap.push(olang_bc::HeapCell::Bytes(b"ab".to_vec()));
    snap.heap.push(olang_bc::HeapCell::Lazy(
        olang_bc::vm::LazyState::Evaluated(VmValue::Int(42)),
    ));
    let mut r_a = std::collections::BTreeMap::new();
    r_a.insert(String::from("a"), VmValue::Int(1));
    let mut r_b = std::collections::BTreeMap::new();
    r_b.insert(String::from("b"), VmValue::Int(1));
    snap.heap.push(olang_bc::HeapCell::Record(r_a));
    snap.heap.push(olang_bc::HeapCell::Record(r_b));
    let mut non_int_ref = std::collections::BTreeMap::new();
    non_int_ref.insert(String::from("contents"), VmValue::Unit);
    snap.heap.push(olang_bc::HeapCell::Record(non_int_ref));
    for (gname, gval) in [
        ("__bs", VmValue::Bytes(olang_bc::HeapId(bh))),
        (
            "__ev_lz",
            VmValue::Lazy(olang_bc::HeapId(bh.saturating_add(1))),
        ),
        ("__bad_lz", VmValue::Lazy(olang_bc::HeapId(999))),
        (
            "__ra",
            VmValue::Record(olang_bc::HeapId(bh.saturating_add(2))),
        ),
        (
            "__rb",
            VmValue::Record(olang_bc::HeapId(bh.saturating_add(3))),
        ),
        ("__bad_rec1", VmValue::Record(olang_bc::HeapId(998))),
        ("__bad_rec2", VmValue::Record(olang_bc::HeapId(999))),
        ("__bad_arr1", VmValue::Array(olang_bc::HeapId(998))),
        ("__bad_arr2", VmValue::Array(olang_bc::HeapId(999))),
        (
            "__unit_ref",
            VmValue::Record(olang_bc::HeapId(bh.saturating_add(4))),
        ),
    ] {
        snap.shared_globals.insert(String::from(gname), gval);
    }
    vm.restore_snapshot(snap);
    Ok(vm)
}

/// Builds the constant and pattern pools for [`vm_synthetic_bytes_lazy_pattern_and_compare_edges`].
///
/// # Returns
/// Pair `(constants, patterns)`.
fn synthetic_bytes_lazy_consts_and_pats() -> (Vec<BcConst>, Vec<BcPattern>) {
    let consts = vec![
        BcConst::String(String::from("__bs")),
        BcConst::Int(0),
        BcConst::Char(b'Q'),
        BcConst::String(String::from("__ev_lz")),
        BcConst::String(String::from("__ra")),
        BcConst::String(String::from("__rb")),
        BcConst::String(String::from("__bad_rec1")),
        BcConst::String(String::from("__bad_rec2")),
        BcConst::String(String::from("__bad_arr1")),
        BcConst::String(String::from("__bad_arr2")),
        BcConst::String(String::from("__unit_ref")),
        BcConst::String(String::from("incr")),
        BcConst::String(String::from("Lazy")),
        BcConst::String(String::from("force")),
        BcConst::String(String::from("fst")),
        BcConst::String(String::from("snd")),
        BcConst::String(String::from("Printf")),
        BcConst::String(String::from("sprintf")),
        BcConst::String(String::from("trail%")),
        BcConst::String(String::from("%0")),
        BcConst::String(String::from("%5")),
        BcConst::String(String::from("%.")),
        BcConst::String(String::from("%z")),
    ];
    let pats = vec![
        BcPattern::Tuple(vec![BcPattern::Wildcard]),
        BcPattern::Variant {
            tag: String::from("T"),
            payload: None,
        },
        BcPattern::Array(vec![BcPattern::Wildcard]),
        BcPattern::Record(vec![(String::from("b"), BcPattern::Wildcard)]),
    ];
    (consts, pats)
}

/// Builds the `Bytes`, `ForceLazy`, `Compare`, and `TryMatch` prefix of the synthetic VM sequence.
///
/// # Returns
/// Instruction sequence (`43` instructions, `0..43`).
fn synthetic_bytes_lazy_match_instrs() -> Vec<Instr> {
    vec![
        Instr::LoadGlobal(0),
        Instr::Const(1),
        Instr::Const(2),
        Instr::ArraySet,
        Instr::Pop,
        Instr::LoadGlobal(0),
        Instr::Const(1),
        Instr::ArrayGet,
        Instr::Pop,
        Instr::Const(1),
        Instr::OpenModule,
        Instr::Const(1),
        Instr::ForceLazy,
        Instr::Pop,
        Instr::LoadGlobal(3),
        Instr::ForceLazy,
        Instr::Pop,
        Instr::LoadGlobal(4),
        Instr::LoadGlobal(5),
        Instr::BinaryOp(BinaryOp::Compare),
        Instr::Pop,
        Instr::LoadGlobal(6),
        Instr::LoadGlobal(7),
        Instr::BinaryOp(BinaryOp::Compare),
        Instr::Pop,
        Instr::LoadGlobal(8),
        Instr::LoadGlobal(9),
        Instr::BinaryOp(BinaryOp::Compare),
        Instr::Pop,
        Instr::Const(1),
        Instr::TryMatch {
            pat_idx: 0,
            fail_pc: 31,
        },
        Instr::Const(1),
        Instr::TryMatch {
            pat_idx: 1,
            fail_pc: 33,
        },
        Instr::Const(1),
        Instr::TryMatch {
            pat_idx: 2,
            fail_pc: 35,
        },
        Instr::LoadGlobal(8),
        Instr::TryMatch {
            pat_idx: 2,
            fail_pc: 37,
        },
        Instr::Const(1),
        Instr::TryMatch {
            pat_idx: 3,
            fail_pc: 39,
        },
        Instr::LoadGlobal(6),
        Instr::TryMatch {
            pat_idx: 3,
            fail_pc: 41,
        },
        Instr::LoadGlobal(4),
        Instr::TryMatch {
            pat_idx: 3,
            fail_pc: 43,
        },
    ]
}

/// Builds the builtin and `Printf.sprintf` suffix of the synthetic VM sequence.
///
/// # Returns
/// Instruction sequence starting at PC `43`.
fn synthetic_builtin_and_printf_instrs() -> Vec<Instr> {
    vec![
        Instr::LoadGlobal(11),
        Instr::LoadGlobal(10),
        Instr::Call(1),
        Instr::Pop,
        Instr::LoadGlobal(12),
        Instr::GetField(13),
        Instr::Const(1),
        Instr::Call(1),
        Instr::Pop,
        Instr::LoadGlobal(14),
        Instr::Const(1),
        Instr::Call(1),
        Instr::Pop,
        Instr::LoadGlobal(15),
        Instr::Const(1),
        Instr::Call(1),
        Instr::Pop,
        Instr::LoadGlobal(16),
        Instr::GetField(17),
        Instr::Const(18),
        Instr::Call(1),
        Instr::Pop,
        Instr::LoadGlobal(16),
        Instr::GetField(17),
        Instr::Const(19),
        Instr::Const(18),
        Instr::Call(2),
        Instr::Pop,
        Instr::LoadGlobal(16),
        Instr::GetField(17),
        Instr::Const(20),
        Instr::Const(18),
        Instr::Call(2),
        Instr::Pop,
        Instr::LoadGlobal(16),
        Instr::GetField(17),
        Instr::Const(21),
        Instr::Const(18),
        Instr::Call(2),
        Instr::Pop,
        Instr::LoadGlobal(16),
        Instr::GetField(17),
        Instr::Const(22),
        Instr::Const(1),
        Instr::Call(2),
        Instr::Return,
    ]
}

/// Covers remaining `Vm` builtin type-check error branches (`Bytes`, `Lazy`, `Effect.Deep`, `Printf` over-apply).
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn vm_synthetic_builtin_error_guards() -> OlangResult<()> {
    let mut base_vm = Vm::new()?;
    let mut bsnap = base_vm.snapshot();
    let bh = u32::try_from(bsnap.heap.len()).unwrap_or(0);
    bsnap.heap.push(olang_bc::HeapCell::Bytes(b"ab".to_vec()));
    bsnap
        .shared_globals
        .insert(String::from("__bs"), VmValue::Bytes(olang_bc::HeapId(bh)));
    bsnap.shared_globals.insert(
        String::from("__bad_lz"),
        VmValue::Lazy(olang_bc::HeapId(999)),
    );
    bsnap.shared_globals.insert(
        String::from("__unk_bi"),
        VmValue::Builtin {
            name: String::from("Unknown.prim"),
            arity: 1,
            applied_args: Vec::new(),
        },
    );
    base_vm.restore_snapshot(bsnap);
    let base_snap = base_vm.snapshot();

    for err_seq in [
        vec![
            Instr::LoadGlobal(0),
            Instr::Const(1),
            Instr::ArrayGet,
            Instr::Return,
        ],
        vec![
            Instr::LoadGlobal(0),
            Instr::Const(1),
            Instr::Const(1),
            Instr::ArraySet,
            Instr::Return,
        ],
        vec![
            Instr::LoadGlobal(0),
            Instr::Const(2),
            Instr::Const(3),
            Instr::ArraySet,
            Instr::Return,
        ],
        vec![Instr::LoadGlobal(4), Instr::ForceLazy, Instr::Return],
    ] {
        let mut tvm = Vm::new()?;
        tvm.restore_snapshot(base_snap.clone());
        let u = make_syn_unit(
            vec![
                BcConst::String(String::from("__bs")),
                BcConst::Int(9),
                BcConst::Int(9),
                BcConst::Char(b'a'),
                BcConst::String(String::from("__bad_lz")),
            ],
            Vec::new(),
            err_seq,
        );
        check(tvm.eval_unit(u).is_err(), "expected Bytes/Lazy fault")?;
    }

    verify_synthetic_builtin_call_guards(&base_snap)
}

/// Verifies VM builtin type-guard errors across `Effect.Deep`, `Lazy`, `Array`, `Bytes`, conversions, and unknown primitives.
///
/// # Arguments
/// * `base_snap` - Seeded [`olang_bc::VmState`].
///
/// # Errors
/// Returns [`OlangError`] if any invalid builtin call succeeds.
fn verify_synthetic_builtin_call_guards(base_snap: &olang_bc::VmState) -> OlangResult<()> {
    for (mod_opt, fn_name, arity) in [
        (None, "raise_notrace", 1_usize),
        (Some("Effect.Deep"), "continue", 2),
        (Some("Effect.Deep"), "discontinue", 2),
        (Some("Effect.Deep"), "match_with", 3),
        (Some("Effect.Deep"), "try_with", 3),
        (Some("Lazy"), "force", 1),
        (None, "!", 1),
        (None, ":=", 2),
        (None, "incr", 1),
        (Some("Array"), "length", 1),
        (Some("Bytes"), "length", 1),
        (Some("Bytes"), "to_string", 1),
        (None, "int_of_string", 1),
        (None, "float_of_int", 1),
        (None, "int_of_float", 1),
        (None, "int_of_char", 1),
        (None, "__unk_bi", 1),
    ] {
        let mut tvm = Vm::new()?;
        tvm.restore_snapshot(base_snap.clone());
        let bad_arg = if fn_name == "float_of_int" {
            BcConst::String(String::from("not_int"))
        } else if mod_opt == Some("Lazy") {
            BcConst::String(String::from("__bad_lz"))
        } else {
            BcConst::Int(0)
        };
        let mut consts = vec![bad_arg];
        let mut code = Vec::new();
        if let Some(mp) = mod_opt {
            for (mi, part) in mp.split('.').enumerate() {
                let ci = u32::try_from(consts.len()).unwrap_or(0);
                consts.push(BcConst::String(part.to_owned()));
                code.push(if mi == 0 {
                    Instr::LoadGlobal(ci)
                } else {
                    Instr::GetField(ci)
                });
            }
            let fi = u32::try_from(consts.len()).unwrap_or(0);
            consts.push(BcConst::String(fn_name.to_owned()));
            code.push(Instr::GetField(fi));
        } else {
            let fi = u32::try_from(consts.len()).unwrap_or(0);
            consts.push(BcConst::String(fn_name.to_owned()));
            code.push(Instr::LoadGlobal(fi));
        }
        for _ in 0..arity {
            code.push(if mod_opt == Some("Lazy") {
                Instr::LoadGlobal(0)
            } else {
                Instr::Const(0)
            });
        }
        code.push(Instr::Call(u16::try_from(arity).unwrap_or(1)));
        code.push(Instr::Return);
        check(
            tvm.eval_unit(make_syn_unit(consts, Vec::new(), code))
                .is_err(),
            "expected builtin guard error",
        )?;
    }
    Ok(())
}

/// Covers wrong-heap-cell mutation guards, `PrintfAccum` over-application, `Variant` compare/match edges, and non-`Some` `effc` results.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn vm_synthetic_variant_compare_and_effc_edges() -> OlangResult<()> {
    let mut base_vm = Vm::new()?;
    let weird_list1 = VmValue::Variant {
        tag: String::from("::"),
        payload: Some(Box::new(VmValue::Tuple(vec![
            VmValue::Int(1),
            VmValue::Variant {
                tag: String::from("[]"),
                payload: Some(Box::new(VmValue::Int(0))),
            },
        ]))),
    };
    let weird_list2 = VmValue::Variant {
        tag: String::from("::"),
        payload: Some(Box::new(VmValue::Tuple(vec![
            VmValue::Int(1),
            VmValue::Variant {
                tag: String::from("::"),
                payload: Some(Box::new(VmValue::Int(9))),
            },
        ]))),
    };
    let _ = base_vm.format_value(&weird_list1);
    let _ = base_vm.format_value(&weird_list2);

    let mut bsnap = base_vm.snapshot();
    let bh = u32::try_from(bsnap.heap.len()).unwrap_or(0);
    bsnap.heap.push(olang_bc::HeapCell::Bytes(b"ab".to_vec()));
    bsnap
        .heap
        .push(olang_bc::HeapCell::Record(std::collections::BTreeMap::new()));
    bsnap.shared_globals.insert(
        String::from("__wrong_rec"),
        VmValue::Record(olang_bc::HeapId(bh)),
    );
    bsnap.shared_globals.insert(
        String::from("__wrong_arr"),
        VmValue::Array(olang_bc::HeapId(bh + 1)),
    );
    bsnap.shared_globals.insert(
        String::from("__wrong_bs"),
        VmValue::Bytes(olang_bc::HeapId(bh + 1)),
    );
    bsnap.shared_globals.insert(
        String::from("__wrong_cont"),
        VmValue::Continuation(olang_bc::HeapId(bh)),
    );
    bsnap.shared_globals.insert(
        String::from("__bad_cont"),
        VmValue::Continuation(olang_bc::HeapId(999)),
    );
    bsnap.shared_globals.insert(
        String::from("__t_none"),
        VmValue::Variant {
            tag: String::from("T"),
            payload: None,
        },
    );
    bsnap.shared_globals.insert(
        String::from("__t_some"),
        VmValue::Variant {
            tag: String::from("T"),
            payload: Some(Box::new(VmValue::Int(1))),
        },
    );
    base_vm.restore_snapshot(bsnap);
    let base_snap = base_vm.snapshot();

    let mut rvm = Vm::new()?;
    rvm.restore_snapshot(base_snap.clone());
    let _ = rvm.eval_unit(make_syn_unit(
        vec![
            BcConst::String(String::from("__wrong_rec")),
            BcConst::String(String::from("f")),
            BcConst::Int(1),
        ],
        Vec::new(),
        vec![
            Instr::LoadGlobal(0),
            Instr::Const(2),
            Instr::SetField(1),
            Instr::Return,
        ],
    ))?;

    verify_printf_and_cont_fault_units(&base_snap)?;
    verify_wrong_cell_fault_units(&base_snap)
}

/// Verifies `Printf.sprintf` over-application and invalid `Effect.Deep.continue` continuation handle faults.
///
/// # Arguments
/// * `base_snap` - Seeded [`olang_bc::VmState`].
///
/// # Errors
/// Returns [`OlangError`] if any invalid unit succeeds.
fn verify_printf_and_cont_fault_units(base_snap: &olang_bc::VmState) -> OlangResult<()> {
    for extra_err in [
        make_syn_unit(
            vec![
                BcConst::String(String::from("Printf")),
                BcConst::String(String::from("sprintf")),
                BcConst::String(String::from("ok")),
                BcConst::Int(1),
            ],
            Vec::new(),
            vec![
                Instr::LoadGlobal(0),
                Instr::GetField(1),
                Instr::Const(2),
                Instr::Const(3),
                Instr::Call(2),
                Instr::Return,
            ],
        ),
        make_syn_unit(
            vec![
                BcConst::String(String::from("Printf")),
                BcConst::String(String::from("sprintf")),
                BcConst::String(String::from("%d")),
                BcConst::Int(1),
            ],
            Vec::new(),
            vec![
                Instr::LoadGlobal(0),
                Instr::GetField(1),
                Instr::Const(2),
                Instr::Call(1),
                Instr::Const(3),
                Instr::Const(3),
                Instr::Call(2),
                Instr::Return,
            ],
        ),
        make_syn_unit(
            vec![
                BcConst::String(String::from("Effect")),
                BcConst::String(String::from("Deep")),
                BcConst::String(String::from("continue")),
                BcConst::String(String::from("__bad_cont")),
                BcConst::Int(1),
            ],
            Vec::new(),
            vec![
                Instr::LoadGlobal(0),
                Instr::GetField(1),
                Instr::GetField(2),
                Instr::LoadGlobal(3),
                Instr::Const(4),
                Instr::Call(2),
                Instr::Return,
            ],
        ),
    ] {
        let mut tvm = Vm::new()?;
        tvm.restore_snapshot(base_snap.clone());
        check(
            tvm.eval_unit(extra_err).is_err(),
            "over-applied sprintf / bad cont rejected",
        )?;
    }
    Ok(())
}

/// Verifies wrong-cell-kind guards for `Effect.Deep.continue`, `ArraySet` on `Array`, and `ArraySet` on `Bytes`.
///
/// # Arguments
/// * `base_snap` - Seeded [`olang_bc::VmState`].
///
/// # Errors
/// Returns [`OlangError`] if any invalid unit succeeds.
fn verify_wrong_cell_fault_units(base_snap: &olang_bc::VmState) -> OlangResult<()> {
    for extra_err in [
        make_syn_unit(
            vec![
                BcConst::String(String::from("Effect")),
                BcConst::String(String::from("Deep")),
                BcConst::String(String::from("continue")),
                BcConst::String(String::from("__wrong_cont")),
                BcConst::Int(1),
            ],
            Vec::new(),
            vec![
                Instr::LoadGlobal(0),
                Instr::GetField(1),
                Instr::GetField(2),
                Instr::LoadGlobal(3),
                Instr::Const(4),
                Instr::Call(2),
                Instr::Return,
            ],
        ),
        make_syn_unit(
            vec![
                BcConst::String(String::from("__wrong_arr")),
                BcConst::Int(0),
            ],
            Vec::new(),
            vec![
                Instr::LoadGlobal(0),
                Instr::Const(1),
                Instr::Const(1),
                Instr::ArraySet,
                Instr::Return,
            ],
        ),
        make_syn_unit(
            vec![
                BcConst::String(String::from("__wrong_bs")),
                BcConst::Int(0),
                BcConst::Char(b'x'),
            ],
            Vec::new(),
            vec![
                Instr::LoadGlobal(0),
                Instr::Const(1),
                Instr::Const(2),
                Instr::ArraySet,
                Instr::Return,
            ],
        ),
    ] {
        let mut tvm = Vm::new()?;
        tvm.restore_snapshot(base_snap.clone());
        check(
            tvm.eval_unit(extra_err).is_err(),
            "wrong heap cell rejected",
        )?;
    }
    Ok(())
}

/// Covers same-tag `None`-vs-`Some` `Variant` comparison, `Variant` pattern arity mismatch, and non-`Some` `effc` results.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn vm_synthetic_same_tag_variant_and_effc_non_some() -> OlangResult<()> {
    let mut cvm = Vm::new()?;
    let mut bsnap = cvm.snapshot();
    bsnap.shared_globals.insert(
        String::from("__t_none"),
        VmValue::Variant {
            tag: String::from("T"),
            payload: None,
        },
    );
    bsnap.shared_globals.insert(
        String::from("__t_some"),
        VmValue::Variant {
            tag: String::from("T"),
            payload: Some(Box::new(VmValue::Int(1))),
        },
    );
    cvm.restore_snapshot(bsnap);
    let mut fns = vec![BcFunction {
        name: String::from("__init"),
        arity: 0,
        local_names: Vec::new(),
        patterns: vec![BcPattern::Variant {
            tag: String::from("T"),
            payload: None,
        }],
        line_table: vec![1; 16],
        code: vec![
            Instr::LoadGlobal(0),
            Instr::LoadGlobal(1),
            Instr::BinaryOp(BinaryOp::Compare),
            Instr::Pop,
            Instr::LoadGlobal(1),
            Instr::LoadGlobal(0),
            Instr::BinaryOp(BinaryOp::Compare),
            Instr::Pop,
            Instr::LoadGlobal(1),
            Instr::TryMatch {
                pat_idx: 0,
                fail_pc: 10,
            },
            Instr::MakeClosure {
                func_id: 1,
                capture_count: 0,
            },
            Instr::MakeClosure {
                func_id: 2,
                capture_count: 0,
            },
            Instr::MakeClosure {
                func_id: 2,
                capture_count: 0,
            },
            Instr::MakeClosure {
                func_id: 3,
                capture_count: 0,
            },
            Instr::HandleEffects,
            Instr::Return,
        ],
    }];
    fns.extend(synthetic_effc_helper_fns());
    let cmp_and_eff_unit = BytecodeUnit {
        unit_name: String::from("CmpEff"),
        source_file: String::from("cmpeff.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![
            BcConst::String(String::from("__t_none")),
            BcConst::String(String::from("__t_some")),
            BcConst::String(String::from("Other")),
            BcConst::Int(1),
        ],
        functions: fns,
    };
    check(
        cvm.eval_unit(cmp_and_eff_unit).is_err(),
        "unhandled effect after non-Some effc return",
    )
}

/// Builds helper [`BcFunction`]s `(b, r, e)` for testing non-`Some` `effc` handler forwarding.
///
/// # Returns
/// Three-element [`BcFunction`] list.
fn synthetic_effc_helper_fns() -> Vec<BcFunction> {
    vec![
        BcFunction {
            name: String::from("b"),
            arity: 1,
            local_names: Vec::new(),
            patterns: Vec::new(),
            line_table: vec![1; 3],
            code: vec![Instr::Const(3), Instr::PerformEffect, Instr::Return],
        },
        BcFunction {
            name: String::from("r"),
            arity: 1,
            local_names: Vec::new(),
            patterns: Vec::new(),
            line_table: vec![1; 2],
            code: vec![Instr::LoadLocal(0), Instr::Return],
        },
        BcFunction {
            name: String::from("e"),
            arity: 2,
            local_names: Vec::new(),
            patterns: Vec::new(),
            line_table: vec![1; 3],
            code: vec![Instr::Const(3), Instr::MakeVariantUnary(2), Instr::Return],
        },
    ]
}
