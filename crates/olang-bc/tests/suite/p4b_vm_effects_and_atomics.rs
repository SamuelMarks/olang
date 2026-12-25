// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 4B VM APIs, structural comparison/hashing, synthetic opcodes, `Effect.Shallow`, and `Atomic.Loc`.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use olang_bc::{
    BcConst, BcFunction, BcPattern, BigarrayCell, BytecodeUnit, CowHeap, ExtCtorId, GcCycleKind,
    HeapCell, HeapId, Instr, ReplSession, Vm, VmIoConfig, VmValue, compile_source_to_unit,
    phys_equal_values, seeded_structural_hash, structural_compare,
    vm::{EffcStyle, HandlerEntry, LazyState, PostReturnHook},
};
use olang_error::OlangResult;
use olang_ports::{
    dynlib::{InMemoryDynlinkDouble, LoadedSectionRange, PluginLoadedSections, VirtualDynlibImage},
    fs::{FsPort, InMemoryFs},
};
use olang_rt::compare::{FloatNanPolicy, StructuralOrdering};
use olang_sema::SemaConfig;

use crate::{FailingFsDouble, check, run_snippet};

/// Covers `gc.rs` `structural_compare`, `phys_equal_values`, and `seeded_structural_hash` edges.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn gc_structural_compare_phys_eq_and_hash_edges() -> OlangResult<()> {
    let mut ch = CowHeap::new();
    let b1 = ch.alloc(HeapCell::Bytes(b"a".to_vec()));
    let b2 = ch.alloc(HeapCell::Bytes(b"b".to_vec()));
    let lz1 = ch.alloc(HeapCell::Lazy(LazyState::Evaluated(VmValue::Int(1))));
    let lz2 = ch.alloc(HeapCell::Lazy(LazyState::Evaluated(VmValue::Int(2))));
    let lz_u = ch.alloc(HeapCell::Lazy(LazyState::Unevaluated(VmValue::Unit)));
    let ba1 = ch.alloc(HeapCell::Bigarray(BigarrayCell {
        dims: vec![1],
        fortran_layout: false,
        data: vec![VmValue::Int(1)],
    }));
    let ba2 = ch.alloc(HeapCell::Bigarray(BigarrayCell {
        dims: vec![2],
        fortran_layout: false,
        data: vec![VmValue::Int(1), VmValue::Int(2)],
    }));
    let ec1 = VmValue::ExtCtor {
        tag: String::from("E"),
        id: ExtCtorId(1),
    };
    let ec2 = VmValue::ExtCtor {
        tag: String::from("E"),
        id: ExtCtorId(2),
    };
    let ev1 = VmValue::ExtVariant {
        tag: String::from("E"),
        id: ExtCtorId(1),
        payload: None,
    };
    check(
        matches!(
            structural_compare(
                &VmValue::Unit,
                &VmValue::Int(1),
                &ch,
                FloatNanPolicy::TotalOrder,
            ),
            Ok(StructuralOrdering::Less)
        ),
        "distinct rank compare",
    )?;
    for (lhs, rhs) in [
        (&ec1, &ec2),
        (&ev1, &ev1),
        (&ec1, &ev1),
        (&VmValue::Bytes(b1), &VmValue::Bytes(b2)),
        (&VmValue::Bytes(b1), &VmValue::Bytes(HeapId(999))),
        (&VmValue::Array(ba1), &VmValue::Array(ba2)),
        (&VmValue::Array(ba1), &VmValue::Array(ba1)),
        (&VmValue::Lazy(lz1), &VmValue::Lazy(lz2)),
        (&VmValue::Lazy(lz1), &VmValue::Lazy(HeapId(999))),
        (
            &VmValue::Module(BTreeMap::new()),
            &VmValue::Module(BTreeMap::new()),
        ),
    ] {
        let _ = structural_compare(lhs, rhs, &ch, FloatNanPolicy::TotalOrder);
    }
    check(
        structural_compare(
            &VmValue::Lazy(lz_u),
            &VmValue::Lazy(lz1),
            &ch,
            FloatNanPolicy::TotalOrder,
        )
        .is_err(),
        "unevaluated lazy compare fails",
    )?;
    check(
        phys_equal_values(&ec1, &ec1) && phys_equal_values(&ev1, &ev1),
        "ExtCtor phys_eq",
    )?;

    let mut deep = VmValue::Bytes(b1);
    for _ in 0..10 {
        deep = VmValue::Tuple(vec![
            deep,
            VmValue::Bytes(HeapId(999)),
            VmValue::Variant {
                tag: String::from("Some"),
                payload: Some(Box::new(VmValue::Int(1))),
            },
            VmValue::Variant {
                tag: String::from("None"),
                payload: None,
            },
            VmValue::Module(BTreeMap::new()),
        ]);
    }
    let _ = seeded_structural_hash(1, &deep, &ch);
    Ok(())
}

/// Covers remaining `vm.rs` public APIs, `StdFs` fallback, `FsPort` errors, FFI/dllib edges, and `Effect.Shallow` forwarding.
///
/// # Errors
/// Returns [`OlangError`] on failure.
#[test]
fn vm_apis_stdfs_dllib_and_shallow_forwarding() -> OlangResult<()> {
    let mut vm = Vm::new()?;
    check(!format!("{vm:?}").is_empty(), "Vm Debug format")?;
    vm.set_io_config(VmIoConfig::default());
    vm.set_argv(Vec::new());
    check(
        vm.mount_units_for_execution(Vec::new()).1 == 0,
        "mount 0 units",
    )?;

    let tmp_file =
        std::env::temp_dir().join(format!("olang_bc_stdfs_probe_{}.txt", std::process::id()));
    let tmp_path = tmp_file.to_string_lossy().replace('\\', "/");
    let stdfs_src = format!(
        r#"
Out_channel.with_open_text "{tmp_path}" (fun oc -> Out_channel.output_string oc "ok"; Out_channel.close oc);
let c = In_channel.with_open_text "{tmp_path}" In_channel.input_all in
let ex = Sys.file_exists "{tmp_path}" and d = Sys.is_directory "{tmp_path}" in
Sys.remove "{tmp_path}"; (c, ex, d)
"#
    );
    let u_stdfs = compile_source_to_unit(
        Path::new("stdfs.ml"),
        &stdfs_src,
        &SemaConfig::default(),
        None,
    )?;
    let _ = vm.eval_unit(u_stdfs)?;

    let u_simple = compile_source_to_unit(
        Path::new("s.ml"),
        r#"Sys.is_directory "dir_only""#,
        &SemaConfig::default(),
        None,
    )?;
    let _ = vm.eval_unit_with_fs(
        u_simple.clone(),
        &FailingFsDouble {
            list_unreadable: false,
        },
    )?;
    let _ = vm.eval_unit_with_fs(
        u_simple.clone(),
        &FailingFsDouble {
            list_unreadable: true,
        },
    )?;
    vm.set_fs_port(Arc::new(FailingFsDouble {
        list_unreadable: false,
    }));
    check(!format!("{vm:?}").is_empty(), "Vm Debug with FsPort")?;
    let _ = vm.eval_unit_with_fs(
        u_simple,
        &FailingFsDouble {
            list_unreadable: false,
        },
    )?;
    exercise_vm_ffi_dllib_and_shallow_forwarding()
}

/// Exercises `Vm` dynamic library port, 0-arity FFI registration, and shallow-to-deep effect forwarding.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_vm_ffi_dllib_and_shallow_forwarding() -> OlangResult<()> {
    let mut vm_ffi = Vm::new()?;
    check(
        vm_ffi.load_dllib(Path::new("libnone.so")).is_err(),
        "load_dllib without port",
    )?;
    let dyn_double = Arc::new(InMemoryDynlinkDouble::new());
    dyn_double.register_plugin(
        "libempty.so",
        VirtualDynlibImage {
            symbols: BTreeMap::new(),
            sections: PluginLoadedSections {
                text: LoadedSectionRange {
                    virtual_addr: 0x1000,
                    byte_len: 16,
                },
                stackmaps: None,
                eh_frame: None,
            },
        },
    );
    vm_ffi.set_dynlib_port(dyn_double);
    check(!format!("{vm_ffi:?}").is_empty(), "DynlibHolder Debug fmt")?;
    let _ = vm_ffi.load_dllib(Path::new("libempty.so"))?;
    vm_ffi.register_ffi_primitive("zero_cb", 0, |args| {
        Ok(args.first().cloned().unwrap_or(VmValue::Int(77)))
    });
    let u_ffi0 = compile_source_to_unit(
        Path::new("ffi0.ml"),
        r#"external zc : int -> int = "zero_cb" let r = zc 5"#,
        &SemaConfig::default(),
        None,
    )?;
    let _ = vm_ffi.eval_unit(u_ffi0)?;
    let u_unres = compile_source_to_unit(
        Path::new("unres.ml"),
        r#"external nope : int -> int = "missing_c_sym" let r = nope 1"#,
        &SemaConfig::default(),
        None,
    )?;
    check(vm_ffi.eval_unit(u_unres).is_err(), "unresolved C external")?;

    let edge_src = r"
type _ Effect.t += E2 : int Effect.t
let app_fn = ( @ )
let l_res = (app_fn [] [1], app_fn [1; 2] [3])
let fn_min = try ignore (min (fun x -> x) (fun x -> x)); 0 with Invalid_argument _ -> 1
let fn_max = try ignore (max (fun x -> x) (fun x -> x)); 0 with Invalid_argument _ -> 1
let rec tco_with_trap n = if n <= 0 then 0 else try tco_with_trap (n - 1) with Not_found -> -1
let shallow_edges () =
  let k0 = Effect.Shallow.fiber (fun () -> 99) in
  let disc0 = Effect.Shallow.discontinue_with k0 Not_found {
    Effect.Shallow.retc = (fun x -> x); exnc = (fun _ -> 123);
    effc = (fun (type a) (_ : a Effect.t) -> None) } in
  let outer = Effect.Deep.try_with (fun () ->
    let k1 = Effect.Shallow.fiber (fun () -> try Effect.perform E2 with Division_by_zero -> 0) in
    Effect.Shallow.continue_with k1 () {
      Effect.Shallow.retc = (fun x -> x); exnc = raise;
      effc = (fun (type a) (_ : a Effect.t) -> None) }
  ) () {
    Effect.Deep.effc = (fun (type a) (e : a Effect.t) ->
      match e with E2 -> Some (fun (k : (a, _) Effect.Deep.continuation) -> Effect.Deep.continue k 44) | _ -> None) } in
  (disc0, outer)
;;
(l_res, fn_min, fn_max, tco_with_trap 3, shallow_edges ())
";
    let u_edge =
        compile_source_to_unit(Path::new("edge.ml"), edge_src, &SemaConfig::default(), None)?;
    let mut vm_edge = Vm::new()?;
    vm_edge.trace_function("tco_with_trap");
    let _ = vm_edge.eval_unit(u_edge)?;
    Ok(())
}

/// Covers synthetic Phase 4B opcode fault guards and cross-variant pattern matching in `vm.rs`.
///
/// Runs a synthetic 0-arg `"__init"` [`BytecodeUnit`] and returns `Ok(true)` if execution errored.
///
/// # Arguments
/// * `code` - Instruction sequence.
/// * `patterns` - Pattern pool.
///
/// # Returns
/// `Ok(true)` when `eval_unit` returns `Err`.
///
/// # Errors
/// Returns [`OlangError`] only if `Vm::new` fails.
fn run_synthetic_init_unit(code: Vec<Instr>, patterns: Vec<BcPattern>) -> OlangResult<bool> {
    let len = code.len();
    let unit = BytecodeUnit {
        unit_name: String::from("Syn"),
        source_file: String::from("syn.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![BcConst::String(String::from("Not_found")), BcConst::Int(1)],
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            code,
            line_table: vec![1; len],
            patterns,
            local_names: Vec::new(),
        }],
    };
    let mut vm = Vm::new()?;
    Ok(vm.eval_unit(unit).is_err())
}

/// Covers synthetic Phase 4B opcode fault guards and cross-variant pattern matching in `vm.rs`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn vm_synthetic_phase4b_opcode_and_pattern_guards() -> OlangResult<()> {
    for bad_seq in [
        vec![
            Instr::Const(1),
            Instr::SendMethod {
                method_const: 0,
                arg_count: 0,
            },
            Instr::Return,
        ],
        vec![
            Instr::MakeObject(1),
            Instr::SendMethod {
                method_const: 0,
                arg_count: 0,
            },
            Instr::Return,
        ],
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::SuperSendMethod {
                method_const: 0,
                arg_count: 0,
            },
            Instr::Return,
        ],
        vec![
            Instr::MakeObject(1),
            Instr::MakeObject(1),
            Instr::SuperSendMethod {
                method_const: 0,
                arg_count: 0,
            },
            Instr::Return,
        ],
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::MergeParentObject,
            Instr::Return,
        ],
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::MakeSuperView,
            Instr::Return,
        ],
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::SetObjMethod(0),
            Instr::Return,
        ],
        vec![Instr::Const(1), Instr::GetObjField(0), Instr::Return],
        vec![Instr::MakeObject(1), Instr::GetObjField(0), Instr::Return],
    ] {
        check(
            run_synthetic_init_unit(bad_seq, Vec::new())?,
            "Phase 4B OOP opcode guard errored",
        )?;
    }
    verify_synthetic_module_and_cross_variant_guards()
}

/// Verifies remaining synthetic module/ext-variant opcode guards and canonical `Variant` <-> `ExtVariant` cross-matching.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn verify_synthetic_module_and_cross_variant_guards() -> OlangResult<()> {
    for bad_seq in [
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::SetObjField(0),
            Instr::Return,
        ],
        vec![Instr::Const(1), Instr::CloneObject(0), Instr::Return],
        vec![Instr::Const(1), Instr::InstantiateClass, Instr::Return],
        vec![
            Instr::Const(1),
            Instr::LoadExtCtorFromModule(0),
            Instr::Return,
        ],
        vec![
            Instr::MakeModule(0),
            Instr::LoadExtCtorFromModule(1),
            Instr::Return,
        ],
        vec![Instr::Const(1), Instr::MakeExtVariantNullary, Instr::Return],
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::MergeModules,
            Instr::Return,
        ],
        vec![
            Instr::Const(1),
            Instr::Const(1),
            Instr::SealModule(1),
            Instr::Return,
        ],
        vec![
            Instr::Const(1),
            Instr::Const(0),
            Instr::SealModule(1),
            Instr::Return,
        ],
    ] {
        check(
            run_synthetic_init_unit(bad_seq, Vec::new())?,
            "Phase 4B module opcode guard errored",
        )?;
    }

    let cross_ok = !run_synthetic_init_unit(
        vec![
            Instr::LoadExtCtor(0),
            Instr::MakeExtVariantNullary,
            Instr::TryMatch {
                pat_idx: 0,
                fail_pc: 4,
            },
            Instr::MakeVariantNullary(0),
            Instr::TryMatch {
                pat_idx: 1,
                fail_pc: 6,
            },
            Instr::Const(1),
            Instr::Return,
        ],
        vec![
            BcPattern::Variant {
                tag: String::from("Not_found"),
                payload: None,
            },
            BcPattern::ExtVariant {
                tag: String::from("Not_found"),
                ctor_slot: 99,
                payload: None,
            },
        ],
    )?;
    check(
        cross_ok,
        "canonical Variant <-> ExtVariant cross-match succeeded",
    )?;
    verify_invalid_effect_handler_records()
}

/// Verifies that `Effect.{Shallow.continue_with, Deep.match_with, Deep.try_with}` reject invalid handler records.
///
/// # Errors
/// Returns [`OlangError`] on unexpected success.
fn verify_invalid_effect_handler_records() -> OlangResult<()> {
    let mut vm = Vm::new()?;
    let sh_f = vm.invoke_callable_value(
        VmValue::Builtin {
            name: String::from("Effect.Shallow.fiber"),
            arity: 1,
            applied_args: Vec::new(),
        },
        vec![VmValue::Unit],
    )?;
    for (bname, arg0) in [
        ("Effect.Shallow.continue_with", sh_f),
        ("Effect.Deep.match_with", VmValue::Unit),
        ("Effect.Deep.try_with", VmValue::Unit),
    ] {
        for third in [VmValue::Unit, VmValue::Record(HeapId(99999))] {
            check(
                vm.invoke_callable_value(
                    VmValue::Builtin {
                        name: String::from(bname),
                        arity: 3,
                        applied_args: Vec::new(),
                    },
                    vec![arg0.clone(), VmValue::Unit, third],
                )
                .is_err(),
                "invalid effect handler record rejected",
            )?;
        }
    }
    Ok(())
}

/// Covers remaining `gc.rs` and `vm.rs` branches (`Lazy` GC mark, `seeded_structural_hash` depth 0, `StdFs` errors,
/// `"Stdlib"` `publish_completed_unit`, `eval_units_with_fs` remove/error, `GetField` on `Object`, `apply_tail_callable` local trap/trace/invalid, and pattern mismatches).
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn gc_and_vm_remaining_edges() -> OlangResult<()> {
    let mut ch = CowHeap::new();
    let b_ok = ch.alloc(HeapCell::Bytes(b"xyz".to_vec()));
    let mut rm = BTreeMap::new();
    rm.insert(String::from("f"), VmValue::Int(5));
    let r_ok = ch.alloc(HeapCell::Record(rm));
    let a_ok = ch.alloc(HeapCell::Array(vec![VmValue::Int(9)]));
    for v in [
        VmValue::Bytes(b_ok),
        VmValue::Bytes(HeapId(9999)),
        VmValue::Record(r_ok),
        VmValue::Record(HeapId(9999)),
        VmValue::Array(a_ok),
        VmValue::Array(HeapId(9999)),
    ] {
        let _ = seeded_structural_hash(42, &v, &ch);
    }
    let vn = VmValue::Variant {
        tag: String::from("None"),
        payload: None,
    };
    check(phys_equal_values(&vn, &vn), "nullary Variant phys_eq")?;

    let mut vm = Vm::new()?;
    let mut snap = vm.snapshot();
    let lz_id = snap
        .heap
        .alloc(HeapCell::Lazy(LazyState::Evaluated(VmValue::Int(11))));
    let ba_id = snap.heap.alloc(HeapCell::Bigarray(BigarrayCell {
        dims: vec![1],
        fortran_layout: false,
        data: vec![VmValue::Int(3)],
    }));
    let rec_id = snap.heap.alloc(HeapCell::Record(BTreeMap::from([(
        String::from("x"),
        VmValue::Int(8),
    )])));
    snap.stack.extend([
        VmValue::Lazy(lz_id),
        VmValue::Array(ba_id),
        VmValue::Record(rec_id),
    ]);
    vm.restore_snapshot(snap);
    vm.collect_garbage(GcCycleKind::FullMajor);

    check(
        !vm.format_value(&VmValue::ExtCtor {
            tag: String::from("E"),
            id: ExtCtorId(1),
        })
        .is_empty(),
        "fmt ExtCtor",
    )?;
    check(
        vm.format_value(&VmValue::Object {
            class_id: 1,
            oid: 1,
            fields: rec_id,
            methods: BTreeMap::new(),
        }) == "<obj>",
        "fmt Object",
    )?;
    check(
        vm.format_value(&VmValue::Builtin {
            name: String::from("+"),
            arity: 2,
            applied_args: Vec::new(),
        }) == "<fun>",
        "fmt Builtin",
    )?;
    check(
        vm.format_value(&VmValue::Array(ba_id)) == "[|3|]",
        "fmt Bigarray via heap_array",
    )?;
    check(
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("%identity"),
                arity: 1,
                applied_args: Vec::new(),
            },
            vec![VmValue::Int(77)],
        )? == VmValue::Int(77),
        "synchronous %identity invoke_callable_value",
    )?;
    exercise_vm_synthetic_units_and_effects(&mut vm, rec_id)
}

/// Exercises synthetic `"Stdlib"` publishing, `StdFs` errors, `eval_units_with_fs` remove/partial-read, effect/TCO/external/pattern edges on `vm`.
///
/// # Arguments
/// * `vm` - Active [`Vm`].
/// * `rec_id` - Live record [`HeapId`] on `vm`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_vm_synthetic_units_and_effects(vm: &mut Vm, rec_id: HeapId) -> OlangResult<()> {
    let mut s = vm.snapshot();
    s.shared_globals
        .insert(String::from("NonModSlot"), VmValue::Int(0));
    vm.restore_snapshot(s);
    let stdlib_extra = BytecodeUnit {
        unit_name: String::from("Stdlib"),
        source_file: String::from("stdlib/extra_cov.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![
            BcConst::String(String::from("__cov_scalar")),
            BcConst::Int(505),
            BcConst::String(String::from("NonModSlot")),
        ],
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            code: vec![
                Instr::Const(1),
                Instr::StoreGlobal(0),
                Instr::MakeModule(0),
                Instr::StoreGlobal(2),
                Instr::Const(1),
                Instr::Return,
            ],
            line_table: vec![1; 6],
            patterns: Vec::new(),
            local_names: Vec::new(),
        }],
    };
    let _ = vm.eval_unit(stdlib_extra)?;

    let bad_stdfs = compile_source_to_unit(
        Path::new("bad_stdfs.ml"),
        r#"
let _ = try let oc = Out_channel.open_text "/nonexistent_olang_bc_test_dir_zzz/o" in Out_channel.flush oc with Sys_error _ -> ()
let _ = try Sys.remove "/nonexistent_olang_bc_test_dir_zzz/o" with Sys_error _ -> ()
let s = Printf.sprintf "%lx %lX %lo" 255l 255l 255l
"#,
        &SemaConfig::default(),
        None,
    )?;
    let _ = vm.eval_unit(bad_stdfs)?;

    let mem_fs = InMemoryFs::new();
    mem_fs.write_bytes(Path::new("victim.txt"), b"bye")?;
    let rm_u = compile_source_to_unit(
        Path::new("rm.ml"),
        r#"Out_channel.with_open_text "ephem.txt" Out_channel.close; Sys.remove "ephem.txt"; (Sys.is_directory "missing", Sys.is_directory "victim.txt", Sys.remove "victim.txt")"#,
        &SemaConfig::default(),
        None,
    )?;
    let _ = vm.eval_unit_with_fs(rm_u, &mem_fs)?;
    check(
        !mem_fs.exists(Path::new("victim.txt")),
        "journaled remove_file replayed",
    )?;

    let mut vm_no_dl = Vm::new()?;
    vm_no_dl.register_ffi_primitive("c_val_sym", 1, |_| Ok(VmValue::Int(9)));
    let u_val_ext = BytecodeUnit {
        unit_name: String::from("Ext0"),
        source_file: String::from("ext0.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![
            BcConst::String(String::from("c_val_sym")),
            BcConst::String(String::from("missing_no_dl")),
        ],
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            code: vec![
                Instr::ResolveExternal {
                    sym_const: 0,
                    arity: 0,
                },
                Instr::Pop,
                Instr::ResolveExternal {
                    sym_const: 1,
                    arity: 1,
                },
                Instr::Return,
            ],
            line_table: vec![1; 4],
            patterns: Vec::new(),
            local_names: Vec::new(),
        }],
    };
    check(
        vm_no_dl.eval_unit(u_val_ext).is_err(),
        "no dynlib_port unresolved external",
    )?;
    exercise_vm_tail_effect_and_pattern_edges(vm, rec_id)
}

/// Exercises `GetField` on `Object`, `apply_tail_callable` trap/invalid/trace, `Effect` handler mismatches, `Shallow` inner handlers, and pattern mismatches.
///
/// # Arguments
/// * `vm` - Active [`Vm`].
/// * `rec_id` - Live record [`HeapId`] on `vm`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_vm_tail_effect_and_pattern_edges(vm: &mut Vm, rec_id: HeapId) -> OlangResult<()> {
    check(
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("Effect.Shallow.continue_with"),
                arity: 3,
                applied_args: Vec::new(),
            },
            vec![VmValue::Int(0), VmValue::Unit, VmValue::Unit],
        )
        .is_err(),
        "continue_with non-ShallowCont",
    )?;
    let mut h_rec = BTreeMap::new();
    let id_fn = VmValue::Builtin {
        name: String::from("%identity"),
        arity: 1,
        applied_args: Vec::new(),
    };
    h_rec.insert(String::from("retc"), id_fn.clone());
    h_rec.insert(String::from("exnc"), id_fn.clone());
    h_rec.insert(String::from("effc"), id_fn.clone());
    let mut s = vm.snapshot();
    let h_hid = s.heap.alloc(HeapCell::Record(h_rec));
    vm.restore_snapshot(s);
    check(
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("Effect.Shallow.continue_with"),
                arity: 3,
                applied_args: Vec::new(),
            },
            vec![
                VmValue::ShallowCont(rec_id),
                VmValue::Unit,
                VmValue::Record(h_hid),
            ],
        )
        .is_err(),
        "continue_with ShallowCont pointing to Record",
    )?;
    check(
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("+"),
                arity: 2,
                applied_args: Vec::new(),
            },
            vec![VmValue::String(String::from("a")), VmValue::Int(1)],
        )
        .is_err(),
        "binary_op_builtin type error",
    )?;
    check(
        vm.invoke_callable_value(
            VmValue::Builtin {
                name: String::from("="),
                arity: 2,
                applied_args: Vec::new(),
            },
            vec![id_fn.clone(), id_fn],
        )
        .is_err(),
        "binary_op_builtin functional compare",
    )?;
    exercise_vm_ocaml_shallow_and_pattern_mismatches()
}

/// Exercises shallow inner handler capture, traced tail-call target, `BinaryOp::AddInt` fault, and cross-variant mismatches.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_vm_ocaml_shallow_and_pattern_mismatches() -> OlangResult<()> {
    let ocaml_edges = r"
type _ Effect.t += AskS : int Effect.t
exception LocalGenExn
let rec traced_tail n = if n <= 0 then 0 else traced_tail (n - 1)
let untraced_caller x = traced_tail x
let k1 = Effect.Shallow.fiber (fun () -> try Effect.perform AskS + 1 with Exit -> -1)
let h1 = {
  Effect.Shallow.retc = (fun x -> x);
  exnc = raise;
  effc = (fun (type a) (e : a Effect.t) ->
    match e with AskS -> Some (fun (k : (a, _) Effect.Shallow.continuation) ->
      Effect.Shallow.continue_with k 41 {
        Effect.Shallow.retc = (fun x -> x); exnc = raise;
        effc = (fun (type b) (_ : b Effect.t) -> None) }) | _ -> None)
}
let v1 = Effect.Shallow.continue_with k1 () h1
let m1 = match (Obj.magic LocalGenExn : int option) with Some x -> x | _ -> 0
let m2 = match (Obj.magic Not_found : int option) with Some x -> x | _ -> 0
let m3 = match (Obj.magic 0 : exn) with Not_found -> 1 | _ -> 2
let m4 = match (Obj.magic None : exn) with LocalGenExn -> 1 | Not_found -> 2 | _ -> 3
let t_res = untraced_caller 2
;;
(v1, m1, m2, m3, m4, t_res)
";
    let u_ed = compile_source_to_unit(
        Path::new("vm_ed.ml"),
        ocaml_edges,
        &SemaConfig::default(),
        None,
    )?;
    let mut vm2 = Vm::new()?;
    vm2.trace_function("traced_tail");
    let _ = vm2.eval_unit(u_ed)?;

    let u_bad_add = compile_source_to_unit(
        Path::new("bad_add.ml"),
        r#"(Obj.magic "s" : int) + 1"#,
        &SemaConfig::default(),
        None,
    )?;
    check(
        vm2.eval_unit(u_bad_add).is_err(),
        "non-int BinaryOp AddInt faults",
    )?;

    let u_sh_other = compile_source_to_unit(
        Path::new("sh_other.ml"),
        r"
type _ Effect.t += AskO : int Effect.t
let k = Effect.Shallow.fiber (fun () -> Effect.perform AskO)
let _ = Effect.Shallow.continue_with k () {
  Effect.Shallow.retc = (fun x -> x); exnc = raise;
  effc = (fun (type a) (_ : a Effect.t) -> Obj.magic (Ok 1)) }
",
        &SemaConfig::default(),
        None,
    )?;
    let _ = vm2.eval_unit(u_sh_other);
    exercise_vm_low_level_instr_and_hook_guards()
}

/// Exercises low-level synthetic instructions (`GetField` on `Object`, `PushTrap` + `TailCall`, invalid closure `TailCall`,
/// `LoadObjFieldOrGlobal`/`LoadScoped*` non-object/non-module fallbacks, unknown `ExtVariant` pattern, and mismatched effect hooks).
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn exercise_vm_low_level_instr_and_hook_guards() -> OlangResult<()> {
    let syn_ok = BytecodeUnit {
        unit_name: String::from("LowOk"),
        source_file: String::from("low_ok.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![
            BcConst::String(String::from("f")),
            BcConst::Int(12),
            BcConst::String(String::from("Not_found")),
        ],
        functions: vec![
            BcFunction {
                name: String::from("__init"),
                arity: 0,
                code: vec![
                    Instr::Const(1),
                    Instr::StoreGlobal(0),
                    Instr::MakeObject(1),
                    Instr::Dup,
                    Instr::Const(1),
                    Instr::SetObjField(0),
                    Instr::Pop,
                    Instr::GetField(0),
                    Instr::Pop,
                    Instr::Const(1),
                    Instr::LoadObjFieldOrGlobal(0),
                    Instr::Pop,
                    Instr::Const(1),
                    Instr::LoadScopedGlobal(0),
                    Instr::Pop,
                    Instr::Const(1),
                    Instr::LoadScopedExtCtor(2),
                    Instr::Pop,
                    Instr::Const(1),
                    Instr::TryMatch {
                        pat_idx: 0,
                        fail_pc: 21,
                    },
                    Instr::Const(1),
                    Instr::PushTrap(26),
                    Instr::MakeClosure {
                        func_id: 1,
                        capture_count: 0,
                    },
                    Instr::Const(1),
                    Instr::TailCall(1),
                    Instr::PopTrap,
                    Instr::Return,
                ],
                line_table: vec![1; 27],
                patterns: vec![BcPattern::ExtVariant {
                    tag: String::from("UnknownCustomExn"),
                    ctor_slot: 99,
                    payload: None,
                }],
                local_names: Vec::new(),
            },
            BcFunction {
                name: String::from("id1"),
                arity: 1,
                code: vec![Instr::LoadLocal(0), Instr::Return],
                line_table: vec![1, 1],
                patterns: Vec::new(),
                local_names: Vec::new(),
            },
        ],
    };
    let mut vm = Vm::new()?;
    let _ = vm.eval_unit(syn_ok)?;
    exercise_mismatched_effect_hooks_and_bad_tco()
}

/// Exercises mismatched `CompleteShallowBody` / `CompleteEffectBody` hooks and out-of-range `func_id` `TailCall`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected success.
fn exercise_mismatched_effect_hooks_and_bad_tco() -> OlangResult<()> {
    for want_shallow in [true, false] {
        let ret_u = BytecodeUnit {
            unit_name: String::from("H"),
            source_file: String::from("h.ml"),
            canonical_signature: String::new(),
            assumptions: Vec::new(),
            exports: Vec::new(),
            constants: vec![BcConst::Unit],
            functions: vec![BcFunction {
                name: String::from("__init"),
                arity: 0,
                code: vec![Instr::Return],
                line_table: vec![1],
                patterns: Vec::new(),
                local_names: Vec::new(),
            }],
        };
        let mut vm_ret = Vm::new()?;
        let uidx = vm_ret.mount_unit_for_execution(ret_u);
        let mut s2 = vm_ret.snapshot();
        s2.handlers.push(if want_shallow {
            HandlerEntry::Effect {
                frame_depth: 0,
                stack_depth: 0,
                retc: VmValue::Unit,
                exnc: VmValue::Unit,
                effc: VmValue::Unit,
                style: EffcStyle::Direct2Arg,
            }
        } else {
            HandlerEntry::ShallowEffect {
                frame_depth: 0,
                stack_depth: 0,
                retc: VmValue::Unit,
                exnc: VmValue::Unit,
                effc: VmValue::Unit,
            }
        });
        if let Some(f0) = s2.frames.first_mut() {
            f0.unit_idx = uidx;
            f0.post_return.push(if want_shallow {
                PostReturnHook::CompleteShallowBody
            } else {
                PostReturnHook::CompleteEffectBody
            });
        }
        s2.stack.push(VmValue::Unit);
        vm_ret.restore_snapshot(s2);
        check(
            vm_ret.step_once().is_err(),
            "missing matching effect handler errors",
        )?;
    }

    let bad_tco = BytecodeUnit {
        unit_name: String::from("BadTco"),
        source_file: String::from("bt.ml"),
        canonical_signature: String::new(),
        assumptions: Vec::new(),
        exports: Vec::new(),
        constants: vec![BcConst::Unit],
        functions: vec![BcFunction {
            name: String::from("__init"),
            arity: 0,
            code: vec![Instr::LoadLocal(0), Instr::Const(0), Instr::TailCall(1)],
            line_table: vec![1, 1, 1],
            patterns: Vec::new(),
            local_names: Vec::new(),
        }],
    };
    let mut vm_bt = Vm::new()?;
    let _ = vm_bt.mount_unit_for_execution(bad_tco);
    let mut sb = vm_bt.snapshot();
    if let Some(f0) = sb.frames.first_mut() {
        f0.locals.push(VmValue::Closure {
            unit_idx: 9999,
            func_id: 9999,
            captures: Vec::new(),
            applied_args: Vec::new(),
        });
    }
    vm_bt.restore_snapshot(sb);
    let _ = vm_bt.step_once()?;
    let _ = vm_bt.step_once()?;
    check(
        vm_bt.step_once().is_err(),
        "invalid func_id TailCall errors",
    )
}

/// Covers `Gc.major_slice`, `Atomic.{exchange,compare_and_set,fetch_and_add}`, `Atomic.Loc.*`,
/// invalid `Obj.magic` cell error paths, and `Domain.spawn` transient GC root pinning.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn atomic_loc_gc_major_slice_and_domain_spawn_rooting_cover_all_branches() -> OlangResult<()> {
    let src = r#"
type box_rec = { mutable v : int; mutable atom_n : int [@atomic]; mutable atom_s : string [@atomic] }
let run () =
  let live = { v = 10; atom_n = 20; atom_s = "a" } in
  let a = Atomic.make_contended 5 in
  let old_a = Atomic.exchange a 7 in
  let cas_hit = Atomic.compare_and_set a 7 9 in
  let cas_miss = Atomic.compare_and_set a 7 99 in
  let prev_add = Atomic.fetch_and_add a 4 in
  let prev_loc = Atomic.Loc.fetch_and_add [%atomic.loc live.atom_n] 3 in
  let old_loc = Atomic.Loc.exchange [%atomic.loc live.atom_n] 30 in
  let loc_hit = Atomic.Loc.compare_and_set [%atomic.loc live.atom_n] 30 40 in
  let loc_miss = Atomic.Loc.compare_and_set [%atomic.loc live.atom_n] 30 50 in
  Atomic.Loc.incr [%atomic.loc live.atom_n];
  Atomic.Loc.decr [%atomic.loc live.atom_n];
  Atomic.Loc.set [%atomic.loc live.atom_s] "b";
  let str_loc = Atomic.Loc.get [%atomic.loc live.atom_s] in
  let total =
    try
      let f x y = x + y in
      f live.v
        (let h = Domain.spawn (fun () -> ignore (Gc.major_slice 8); Gc.compact (); Atomic.get a) in
         Domain.join h)
    with Sys_error _ -> 0
  in
  if cas_hit && (not cas_miss) && loc_hit && (not loc_miss) && str_loc = "b" then
    old_a + prev_add + prev_loc + old_loc + Atomic.Loc.get [%atomic.loc live.atom_n] + total
  else -1
let () = print_int (run ())
"#;
    let (_, stdout, _) = run_snippet(src)?;
    check(
        stdout == "120",
        "Atomic/Atomic.Loc/Domain.spawn/Gc.major_slice parity",
    )?;
    for bad_src in [
        "let _ = Atomic.exchange (Obj.magic (1, 2)) 3",
        "let _ = Atomic.compare_and_set (Obj.magic 0) 1 2",
        "let _ = Atomic.fetch_and_add (Obj.magic (1, 2)) 3",
        "let _ : int = Atomic.fetch_and_add (Obj.magic (Atomic.make \"s\")) 1",
        "let _ = incr (Obj.magic (Atomic.make \"s\"))",
    ] {
        let _ = run_snippet(bad_src);
    }
    Ok(())
}

/// Covers higher-order optional-parameter erasure in both `TailPos::NonTail` and `TailPos::Tail`
/// bytecode compilation as well as `ReplSession::eval_phrase`.
///
/// # Errors
/// Returns [`OlangError`] on compilation or runtime mismatch.
#[test]
fn bytecode_and_repl_higher_order_optional_erasure_tail_and_nontail() -> OlangResult<()> {
    let src = concat!(
        "type 'a shr = 'a -> int\n",
        "let f ?(k = 1) ?(m = 2) x = x + k + m\n",
        "let use_shr (h : int shr) = h 39\n",
        "let mk_tail () : int shr = f\n",
        "let () = print_int ((use_shr f) + ((mk_tail ()) 39))\n",
    );
    let (_, stdout, _) = run_snippet(src)?;
    check(
        stdout == "84",
        "bytecode NonTail Call and Tail TailCall optional-erasure parity",
    )?;

    let vfs = InMemoryFs::new();
    let mut repl = ReplSession::new()?;
    let out = repl.eval_phrase(
        "type 'a shr = 'a -> int;; let f ?(k = 1) x = x + k;; let use_shr (h : int shr) = h 41;; use_shr f;;",
        &vfs,
    )?;
    check(
        format!("{out:?}").contains("42"),
        "REPL phrase evaluation preserves erased_optional_args",
    )
}
