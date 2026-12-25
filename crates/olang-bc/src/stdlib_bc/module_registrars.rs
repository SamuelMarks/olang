// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Runtime VM global module registrars for all 80 OCaml 5.5 `Stdlib` and companion units.

use std::collections::BTreeMap;

use crate::vm::VmValue;

use super::{STDLIB_80_UNITS, make_stdlib_builtin};

/// Inserts a table of `(field_name, builtin_key, arity)` builtins into `m`.
///
/// # Arguments
/// * `m` - Target module binding map.
/// * `entries` - Slice of `(export_name, builtin_id, arity)` descriptors.
fn insert_builtins(m: &mut BTreeMap<String, VmValue>, entries: &[(&str, &str, u16)]) {
    for &(export, bname, arity) in entries {
        m.insert(export.to_owned(), make_stdlib_builtin(bname, arity));
    }
}

/// Registers all 80 OCaml 5.5 standard and companion runtime module structures into `globals`.
///
/// # Arguments
/// * `globals` - Shared global symbol map of [`crate::vm::VmState`].
pub fn register_all_80_stdlib_modules(globals: &mut BTreeMap<String, VmValue>) {
    register_scalar_and_boxed_int_modules(globals);
    register_container_and_io_modules(globals);
    register_runtime_system_and_companion_modules(globals);

    for (_, mod_name) in STDLIB_80_UNITS {
        if mod_name != "Stdlib" && !globals.contains_key(mod_name) {
            globals.insert(mod_name.to_owned(), VmValue::Module(BTreeMap::new()));
        }
    }
    let mut stdlib_root = BTreeMap::new();
    for (k, v) in globals.iter() {
        stdlib_root.insert(k.clone(), v.clone());
    }
    globals.insert(String::from("Stdlib"), VmValue::Module(stdlib_root));
}

/// Registers `Unit`, `Bool`, `Char`, `Uchar`, `Int`, `Int32`, `Int64`, `Nativeint`, and `Float`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_scalar_and_boxed_int_modules(globals: &mut BTreeMap<String, VmValue>) {
    globals.insert(String::from("stdin"), VmValue::Int(0));
    globals.insert(String::from("stdout"), VmValue::Int(1));
    globals.insert(String::from("stderr"), VmValue::Int(2));
    globals.insert(String::from("nan"), VmValue::Float(f64::NAN));
    globals.insert(String::from("infinity"), VmValue::Float(f64::INFINITY));
    globals.insert(
        String::from("neg_infinity"),
        VmValue::Float(f64::NEG_INFINITY),
    );
    globals.insert(String::from("max_int"), VmValue::Int(i64::MAX));
    globals.insert(String::from("min_int"), VmValue::Int(i64::MIN));
    insert_builtins(
        globals,
        &[
            ("prerr_int", "prerr_int", 1),
            ("prerr_newline", "prerr_newline", 1),
            ("read_line", "read_line", 1),
            ("open_out", "Out_channel.open_text", 1),
            ("open_out_bin", "Out_channel.open_bin", 1),
            ("output_string", "Out_channel.output_string", 2),
            ("output_char", "Out_channel.output_char", 2),
            ("flush", "Out_channel.flush", 1),
            ("close_out", "Out_channel.close", 1),
            ("close_out_noerr", "Out_channel.close", 1),
            ("open_in", "In_channel.open_text", 1),
            ("open_in_bin", "In_channel.open_bin", 1),
            ("input_line", "Stdlib.input_line", 1),
            ("close_in", "In_channel.close", 1),
            ("close_in_noerr", "In_channel.close", 1),
            ("float_of_string", "float_of_string", 1),
            ("float_of_string_opt", "float_of_string_opt", 1),
            ("bool_of_string_opt", "bool_of_string_opt", 1),
            ("abs_float", "Float.abs", 1),
            ("sin", "Float.sin", 1),
            ("cos", "Float.cos", 1),
            ("sqrt", "Float.sqrt", 1),
            ("floor", "Float.floor", 1),
            ("ceil", "Float.ceil", 1),
            ("exit", "exit", 1),
        ],
    );

    let mut unit_m = BTreeMap::new();
    insert_builtins(
        &mut unit_m,
        &[
            ("equal", "=", 2),
            ("compare", "compare", 2),
            ("to_string", "Unit.to_string", 1),
        ],
    );
    globals.insert(String::from("Unit"), VmValue::Module(unit_m));

    let mut bool_m = BTreeMap::new();
    insert_builtins(
        &mut bool_m,
        &[
            ("not", "not", 1),
            ("equal", "=", 2),
            ("compare", "compare", 2),
            ("to_int", "Bool.to_int", 1),
            ("to_string", "string_of_bool", 1),
        ],
    );
    globals.insert(String::from("Bool"), VmValue::Module(bool_m));

    let mut uchar_m = BTreeMap::new();
    insert_builtins(
        &mut uchar_m,
        &[
            ("of_int", "Uchar.of_int", 1),
            ("to_int", "%identity", 1),
            ("of_char", "int_of_char", 1),
            ("is_valid", "Uchar.is_valid", 1),
            ("equal", "=", 2),
            ("compare", "compare", 2),
        ],
    );
    globals.insert(String::from("Uchar"), VmValue::Module(uchar_m));

    register_int_and_float_family(globals);
}

/// Registers `Int`, `Int32`, `Int64`, `Nativeint`, and `Float` (+ `Float.Array`) modules.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_int_and_float_family(globals: &mut BTreeMap<String, VmValue>) {
    let mut i32_m = BTreeMap::new();
    i32_m.insert(String::from("zero"), VmValue::Int32(0));
    i32_m.insert(String::from("one"), VmValue::Int32(1));
    i32_m.insert(String::from("minus_one"), VmValue::Int32(-1));
    i32_m.insert(String::from("max_int"), VmValue::Int32(i32::MAX));
    i32_m.insert(String::from("min_int"), VmValue::Int32(i32::MIN));
    insert_builtins(
        &mut i32_m,
        &[
            ("add", "Int32.add", 2),
            ("sub", "Int32.sub", 2),
            ("mul", "Int32.mul", 2),
            ("div", "Int32.div", 2),
            ("rem", "Int32.rem", 2),
            ("neg", "Int32.neg", 1),
            ("abs", "Int32.abs", 1),
            ("succ", "Int32.succ", 1),
            ("pred", "Int32.pred", 1),
            ("logand", "Int32.logand", 2),
            ("logor", "Int32.logor", 2),
            ("logxor", "Int32.logxor", 2),
            ("shift_left", "Int32.shift_left", 2),
            ("shift_right", "Int32.shift_right", 2),
            ("shift_right_logical", "Int32.shift_right_logical", 2),
            ("of_int", "Int32.of_int", 1),
            ("to_int", "Int32.to_int", 1),
            ("of_float", "Int32.of_float", 1),
            ("to_float", "Int32.to_float", 1),
            ("of_string", "Int32.of_string", 1),
            ("of_string_opt", "Int32.of_string_opt", 1),
            ("to_string", "Int32.to_string", 1),
            ("equal", "=", 2),
            ("compare", "compare", 2),
        ],
    );
    globals.insert(String::from("Int32"), VmValue::Module(i32_m));

    let mut i64_m = BTreeMap::new();
    i64_m.insert(String::from("zero"), VmValue::Int64(0));
    i64_m.insert(String::from("one"), VmValue::Int64(1));
    i64_m.insert(String::from("minus_one"), VmValue::Int64(-1));
    i64_m.insert(String::from("max_int"), VmValue::Int64(i64::MAX));
    i64_m.insert(String::from("min_int"), VmValue::Int64(i64::MIN));
    insert_builtins(
        &mut i64_m,
        &[
            ("add", "Int64.add", 2),
            ("sub", "Int64.sub", 2),
            ("mul", "Int64.mul", 2),
            ("div", "Int64.div", 2),
            ("rem", "Int64.rem", 2),
            ("neg", "Int64.neg", 1),
            ("abs", "Int64.abs", 1),
            ("succ", "Int64.succ", 1),
            ("pred", "Int64.pred", 1),
            ("logand", "Int64.logand", 2),
            ("logor", "Int64.logor", 2),
            ("logxor", "Int64.logxor", 2),
            ("shift_left", "Int64.shift_left", 2),
            ("shift_right", "Int64.shift_right", 2),
            ("shift_right_logical", "Int64.shift_right_logical", 2),
            ("of_int", "Int64.of_int", 1),
            ("to_int", "Int64.to_int", 1),
            ("of_int32", "Int64.of_int32", 1),
            ("to_int32", "Int64.to_int32", 1),
            ("of_float", "Int64.of_float", 1),
            ("to_float", "Int64.to_float", 1),
            ("of_string", "Int64.of_string", 1),
            ("of_string_opt", "Int64.of_string_opt", 1),
            ("to_string", "Int64.to_string", 1),
            ("equal", "=", 2),
            ("compare", "compare", 2),
        ],
    );
    globals.insert(String::from("Int64"), VmValue::Module(i64_m));

    register_nativeint_and_float(globals);
}

/// Registers `Nativeint` and `Float` modules into `globals`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_nativeint_and_float(globals: &mut BTreeMap<String, VmValue>) {
    let mut ni_m = BTreeMap::new();
    ni_m.insert(String::from("zero"), VmValue::Nativeint(0));
    ni_m.insert(String::from("one"), VmValue::Nativeint(1));
    ni_m.insert(String::from("minus_one"), VmValue::Nativeint(-1));
    ni_m.insert(String::from("size"), VmValue::Int(64));
    insert_builtins(
        &mut ni_m,
        &[
            ("add", "Nativeint.add", 2),
            ("sub", "Nativeint.sub", 2),
            ("mul", "Nativeint.mul", 2),
            ("div", "Nativeint.div", 2),
            ("rem", "Nativeint.rem", 2),
            ("neg", "Nativeint.neg", 1),
            ("abs", "Nativeint.abs", 1),
            ("succ", "Nativeint.succ", 1),
            ("pred", "Nativeint.pred", 1),
            ("logand", "Nativeint.logand", 2),
            ("logor", "Nativeint.logor", 2),
            ("logxor", "Nativeint.logxor", 2),
            ("shift_left", "Nativeint.shift_left", 2),
            ("shift_right", "Nativeint.shift_right", 2),
            ("shift_right_logical", "Nativeint.shift_right_logical", 2),
            ("of_int", "Nativeint.of_int", 1),
            ("to_int", "Nativeint.to_int", 1),
            ("of_int32", "Nativeint.of_int32", 1),
            ("to_int32", "Nativeint.to_int32", 1),
            ("of_float", "Nativeint.of_float", 1),
            ("to_float", "Nativeint.to_float", 1),
            ("of_string", "Nativeint.of_string", 1),
            ("of_string_opt", "Nativeint.of_string_opt", 1),
            ("to_string", "Nativeint.to_string", 1),
            ("equal", "=", 2),
            ("compare", "compare", 2),
        ],
    );
    globals.insert(String::from("Nativeint"), VmValue::Module(ni_m));

    let mut fa_m = BTreeMap::new();
    insert_builtins(
        &mut fa_m,
        &[
            ("length", "Array.length", 1),
            ("make", "Array.make", 2),
            ("create", "Float.Array.create", 1),
            ("get", "Array.get", 2),
            ("set", "Array.set", 3),
            ("unsafe_get", "Array.get", 2),
            ("unsafe_set", "Array.set", 3),
        ],
    );
    let mut flt_m = BTreeMap::new();
    flt_m.insert(String::from("zero"), VmValue::Float(0.0));
    flt_m.insert(String::from("one"), VmValue::Float(1.0));
    flt_m.insert(String::from("minus_one"), VmValue::Float(-1.0));
    flt_m.insert(String::from("nan"), VmValue::Float(f64::NAN));
    flt_m.insert(String::from("infinity"), VmValue::Float(f64::INFINITY));
    flt_m.insert(
        String::from("neg_infinity"),
        VmValue::Float(f64::NEG_INFINITY),
    );
    flt_m.insert(String::from("pi"), VmValue::Float(std::f64::consts::PI));
    flt_m.insert(String::from("Array"), VmValue::Module(fa_m));
    insert_builtins(
        &mut flt_m,
        &[
            ("add", "+.", 2),
            ("sub", "-.", 2),
            ("mul", "*.", 2),
            ("div", "/.", 2),
            ("neg", "Float.neg", 1),
            ("abs", "Float.abs", 1),
            ("sin", "Float.sin", 1),
            ("cos", "Float.cos", 1),
            ("sqrt", "Float.sqrt", 1),
            ("floor", "Float.floor", 1),
            ("ceil", "Float.ceil", 1),
            ("trunc", "Float.trunc", 1),
            ("round", "Float.round", 1),
            ("is_nan", "Float.is_nan", 1),
            ("is_infinite", "Float.is_infinite", 1),
            ("is_finite", "Float.is_finite", 1),
            ("of_int", "float_of_int", 1),
            ("to_int", "int_of_float", 1),
            ("of_string", "float_of_string", 1),
            ("of_string_opt", "float_of_string_opt", 1),
            ("to_string", "string_of_float", 1),
            ("equal", "Float.equal", 2),
            ("compare", "compare", 2),
        ],
    );
    globals.insert(String::from("Float"), VmValue::Module(flt_m));
}

/// Registers `Iarray`, `Dynarray`, `Buffer`, `Queue`, `Stack`, `Hashtbl`, `Bigarray`, `In_channel`, `Out_channel`, `Format`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_container_and_io_modules(globals: &mut BTreeMap<String, VmValue>) {
    let mut arr_m = BTreeMap::new();
    insert_builtins(
        &mut arr_m,
        &[
            ("length", "Array.length", 1),
            ("make", "Array.make", 2),
            ("get", "Array.get", 2),
            ("set", "Array.set", 3),
            ("unsafe_get", "Array.get", 2),
            ("unsafe_set", "Array.set", 3),
            ("copy", "Array.copy", 1),
            ("sub", "Array.sub", 3),
            ("append", "Array.append", 2),
            ("to_list", "Array.to_list", 1),
            ("of_list", "Array.of_list", 1),
        ],
    );
    globals.insert(String::from("Array"), VmValue::Module(arr_m));

    let mut iarr_m = BTreeMap::new();
    insert_builtins(
        &mut iarr_m,
        &[
            ("length", "Array.length", 1),
            ("get", "Array.get", 2),
            ("unsafe_get", "Array.get", 2),
            ("of_array", "Array.copy", 1),
            ("to_array", "Array.copy", 1),
            ("of_list", "Array.of_list", 1),
            ("to_list", "Array.to_list", 1),
        ],
    );
    globals.insert(String::from("Iarray"), VmValue::Module(iarr_m));

    let mut dyn_m = BTreeMap::new();
    insert_builtins(
        &mut dyn_m,
        &[
            ("create", "Dynarray.create", 1),
            ("make", "Array.make", 2),
            ("length", "Array.length", 1),
            ("is_empty", "Dynarray.is_empty", 1),
            ("get", "Array.get", 2),
            ("set", "Array.set", 3),
            ("add_last", "Dynarray.add_last", 2),
            ("pop_last", "Dynarray.pop_last", 1),
            ("pop_last_opt", "Dynarray.pop_last_opt", 1),
            ("clear", "Dynarray.clear", 1),
            ("to_list", "Array.to_list", 1),
            ("of_list", "Array.of_list", 1),
            ("to_array", "Array.copy", 1),
        ],
    );
    globals.insert(String::from("Dynarray"), VmValue::Module(dyn_m));

    let mut buf_m = BTreeMap::new();
    insert_builtins(
        &mut buf_m,
        &[
            ("create", "Buffer.create", 1),
            ("contents", "Buffer.contents", 1),
            ("to_bytes", "Buffer.to_bytes", 1),
            ("length", "Bytes.length", 1),
            ("clear", "Buffer.clear", 1),
            ("reset", "Buffer.clear", 1),
            ("add_char", "Buffer.add_char", 2),
            ("add_string", "Buffer.add_string", 2),
            ("add_bytes", "Buffer.add_bytes", 2),
            ("add_buffer", "Buffer.add_buffer", 2),
        ],
    );
    globals.insert(String::from("Buffer"), VmValue::Module(buf_m));

    register_queue_stack_hashtbl_bigarray(globals);
    register_channels_and_format(globals);
}

/// Registers `Queue`, `Stack`, `Hashtbl`, and `Bigarray` modules.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_queue_stack_hashtbl_bigarray(globals: &mut BTreeMap<String, VmValue>) {
    let mut q_m = BTreeMap::new();
    insert_builtins(
        &mut q_m,
        &[
            ("create", "Dynarray.create", 1),
            ("add", "Queue.add", 2),
            ("push", "Queue.add", 2),
            ("take", "Queue.take", 1),
            ("pop", "Queue.take", 1),
            ("take_opt", "Queue.take_opt", 1),
            ("peek", "Queue.peek", 1),
            ("peek_opt", "Queue.peek_opt", 1),
            ("clear", "Dynarray.clear", 1),
            ("is_empty", "Dynarray.is_empty", 1),
            ("length", "Array.length", 1),
        ],
    );
    globals.insert(String::from("Queue"), VmValue::Module(q_m));

    let mut st_m = BTreeMap::new();
    insert_builtins(
        &mut st_m,
        &[
            ("create", "Dynarray.create", 1),
            ("push", "Stack.push", 2),
            ("pop", "Dynarray.pop_last", 1),
            ("pop_opt", "Dynarray.pop_last_opt", 1),
            ("top", "Stack.top", 1),
            ("top_opt", "Stack.top_opt", 1),
            ("clear", "Dynarray.clear", 1),
            ("is_empty", "Dynarray.is_empty", 1),
            ("length", "Array.length", 1),
        ],
    );
    globals.insert(String::from("Stack"), VmValue::Module(st_m));

    let mut h_m = BTreeMap::new();
    insert_builtins(
        &mut h_m,
        &[
            ("create", "Hashtbl.create", 2),
            ("clear", "Hashtbl.clear", 1),
            ("reset", "Hashtbl.clear", 1),
            ("add", "Hashtbl.add", 3),
            ("replace", "Hashtbl.replace", 3),
            ("find", "Hashtbl.find", 2),
            ("find_opt", "Hashtbl.find_opt", 2),
            ("find_all", "Hashtbl.find_all", 2),
            ("mem", "Hashtbl.mem", 2),
            ("remove", "Hashtbl.remove", 2),
            ("length", "Hashtbl.length", 1),
            ("to_seq_keys", "Hashtbl.to_seq_keys", 1),
            ("hash", "Hashtbl.hash", 1),
            ("seeded_hash", "Hashtbl.seeded_hash", 2),
        ],
    );
    globals.insert(String::from("Hashtbl"), VmValue::Module(h_m));

    register_bigarray_runtime_module(globals);
}

/// Registers `Bigarray` (`Array0`, `Array1`, `Array2`, `Array3`, `Genarray`) runtime module.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_bigarray_runtime_module(globals: &mut BTreeMap<String, VmValue>) {
    let mut gen_m = BTreeMap::new();
    insert_builtins(
        &mut gen_m,
        &[
            ("create", "Bigarray.Genarray.create", 3),
            ("num_dims", "Bigarray.Genarray.num_dims", 1),
            ("dims", "Bigarray.Genarray.dims", 1),
            ("nth_dim", "Bigarray.Genarray.nth_dim", 2),
            ("get", "Bigarray.Genarray.get", 2),
            ("set", "Bigarray.Genarray.set", 3),
            ("fill", "Bigarray.fill", 2),
        ],
    );
    let mut a0_m = BTreeMap::new();
    insert_builtins(
        &mut a0_m,
        &[
            ("create", "Bigarray.Array0.create", 2),
            ("get", "Bigarray.Array0.get", 1),
            ("set", "Bigarray.Array0.set", 2),
        ],
    );
    let mut a1_m = BTreeMap::new();
    insert_builtins(
        &mut a1_m,
        &[
            ("create", "Bigarray.Array1.create", 3),
            ("dim", "Bigarray.Array1.dim", 1),
            ("get", "Bigarray.Array1.get", 2),
            ("set", "Bigarray.Array1.set", 3),
            ("unsafe_get", "Bigarray.Array1.get", 2),
            ("unsafe_set", "Bigarray.Array1.set", 3),
            ("fill", "Bigarray.fill", 2),
        ],
    );
    let mut a2_m = BTreeMap::new();
    insert_builtins(
        &mut a2_m,
        &[
            ("create", "Bigarray.Array2.create", 4),
            ("dim1", "Bigarray.Array2.dim1", 1),
            ("dim2", "Bigarray.Array2.dim2", 1),
            ("get", "Bigarray.Array2.get", 3),
            ("set", "Bigarray.Array2.set", 4),
            ("unsafe_get", "Bigarray.Array2.get", 3),
            ("unsafe_set", "Bigarray.Array2.set", 4),
            ("fill", "Bigarray.fill", 2),
        ],
    );
    let mut a3_m = BTreeMap::new();
    insert_builtins(
        &mut a3_m,
        &[
            ("create", "Bigarray.Array3.create", 5),
            ("dim1", "Bigarray.Array2.dim1", 1),
            ("dim2", "Bigarray.Array2.dim2", 1),
            ("dim3", "Bigarray.Array3.dim3", 1),
            ("get", "Bigarray.Array3.get", 4),
            ("set", "Bigarray.Array3.set", 5),
            ("unsafe_get", "Bigarray.Array3.get", 4),
            ("unsafe_set", "Bigarray.Array3.set", 5),
            ("fill", "Bigarray.fill", 2),
        ],
    );
    let mut ba_m = BTreeMap::new();
    ba_m.insert(String::from("float64"), VmValue::Int(0));
    ba_m.insert(String::from("int"), VmValue::Int(1));
    ba_m.insert(String::from("char"), VmValue::Int(2));
    ba_m.insert(String::from("c_layout"), VmValue::Int(0));
    ba_m.insert(String::from("fortran_layout"), VmValue::Int(1));
    ba_m.insert(String::from("Genarray"), VmValue::Module(gen_m));
    ba_m.insert(String::from("Array0"), VmValue::Module(a0_m));
    ba_m.insert(String::from("Array1"), VmValue::Module(a1_m));
    ba_m.insert(String::from("Array2"), VmValue::Module(a2_m));
    ba_m.insert(String::from("Array3"), VmValue::Module(a3_m));
    globals.insert(String::from("Bigarray"), VmValue::Module(ba_m));
}

/// Registers `In_channel`, `Out_channel`, and extended `Format` / `Printf` modules.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_channels_and_format(globals: &mut BTreeMap<String, VmValue>) {
    let mut ic_m = BTreeMap::new();
    ic_m.insert(String::from("stdin"), VmValue::Int(0));
    insert_builtins(
        &mut ic_m,
        &[
            ("open_bin", "In_channel.open_bin", 1),
            ("open_text", "In_channel.open_text", 1),
            ("input_all", "In_channel.input_all", 1),
            ("input_line", "In_channel.input_line", 1),
            ("close", "In_channel.close", 1),
            ("with_open_text", "In_channel.with_open_text", 2),
            ("with_open_bin", "In_channel.with_open_text", 2),
        ],
    );
    globals.insert(String::from("In_channel"), VmValue::Module(ic_m));

    let mut oc_m = BTreeMap::new();
    oc_m.insert(String::from("stdout"), VmValue::Int(1));
    oc_m.insert(String::from("stderr"), VmValue::Int(2));
    insert_builtins(
        &mut oc_m,
        &[
            ("open_bin", "Out_channel.open_bin", 1),
            ("open_text", "Out_channel.open_text", 1),
            ("output_string", "Out_channel.output_string", 2),
            ("output_bytes", "Out_channel.output_bytes", 2),
            ("output_char", "Out_channel.output_char", 2),
            ("flush", "Out_channel.flush", 1),
            ("close", "Out_channel.close", 1),
            ("with_open_text", "Out_channel.with_open_text", 2),
            ("with_open_bin", "Out_channel.with_open_text", 2),
        ],
    );
    globals.insert(String::from("Out_channel"), VmValue::Module(oc_m));

    let mut pf_m = BTreeMap::new();
    insert_builtins(
        &mut pf_m,
        &[
            ("sprintf", "Printf.sprintf", 1),
            ("printf", "Printf.printf", 1),
            ("eprintf", "Printf.eprintf", 1),
            ("fprintf", "Printf.fprintf", 2),
            ("bprintf", "Printf.bprintf", 2),
        ],
    );
    globals.insert(String::from("Printf"), VmValue::Module(pf_m));

    let mut fmt_m = BTreeMap::new();
    fmt_m.insert(String::from("std_formatter"), VmValue::Int(-1));
    fmt_m.insert(String::from("err_formatter"), VmValue::Int(-2));
    fmt_m.insert(String::from("str_formatter"), VmValue::Int(-3));
    insert_builtins(
        &mut fmt_m,
        &[
            ("formatter_of_buffer", "%identity", 1),
            ("flush_str_formatter", "Format.flush_str_formatter", 1),
            ("pp_print_string", "Format.pp_print_string", 2),
            ("pp_print_int", "Format.pp_print_int", 2),
            ("pp_print_float", "Format.pp_print_float", 2),
            ("pp_print_char", "Format.pp_print_char", 2),
            ("pp_print_bool", "Format.pp_print_bool", 2),
            ("pp_print_newline", "Format.pp_print_newline", 2),
            ("pp_print_space", "Format.pp_print_space", 2),
            ("pp_print_cut", "Format.pp_print_cut", 2),
            ("pp_print_flush", "Format.pp_print_cut", 2),
            ("sprintf", "Printf.sprintf", 1),
            ("asprintf", "Printf.sprintf", 1),
            ("printf", "Printf.printf", 1),
            ("eprintf", "Printf.eprintf", 1),
            ("fprintf", "Format.fprintf", 2),
        ],
    );
    globals.insert(String::from("Format"), VmValue::Module(fmt_m));
}

/// Registers `Gc`, `Oo`, `Obj`, `Sys`, `Filename`, `Lexing`, `Marshal`, `Domain`, `Unix`, `Str`, `Weak`, and `Dynlink`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_runtime_system_and_companion_modules(globals: &mut BTreeMap<String, VmValue>) {
    let mut gc_m = BTreeMap::new();
    insert_builtins(
        &mut gc_m,
        &[
            ("minor", "Gc.minor", 1),
            ("major", "Gc.major", 1),
            ("major_slice", "Gc.major_slice", 1),
            ("full_major", "Gc.full_major", 1),
            ("compact", "Gc.compact", 1),
            ("stat", "Gc.stat", 1),
            ("quick_stat", "Gc.quick_stat", 1),
            ("counters", "Gc.counters", 1),
            ("minor_words", "Gc.minor_words", 1),
            ("allocated_bytes", "Gc.allocated_bytes", 1),
            ("get", "Gc.get", 1),
            ("set", "Gc.set", 1),
        ],
    );
    globals.insert(String::from("Gc"), VmValue::Module(gc_m));

    let mut oo_m = BTreeMap::new();
    insert_builtins(&mut oo_m, &[("id", "Oo.id", 1), ("copy", "Oo.copy", 1)]);
    globals.insert(String::from("Oo"), VmValue::Module(oo_m));

    let mut ext_c_m = BTreeMap::new();
    insert_builtins(
        &mut ext_c_m,
        &[
            ("of_val", "Obj.ext_of_val", 1),
            ("name", "Obj.ext_name", 1),
            ("id", "Obj.ext_id", 1),
        ],
    );
    let mut obj_m = BTreeMap::new();
    obj_m.insert(
        String::from("Extension_constructor"),
        VmValue::Module(ext_c_m),
    );
    insert_builtins(
        &mut obj_m,
        &[
            ("repr", "%identity", 1),
            ("obj", "%identity", 1),
            ("magic", "%identity", 1),
            ("is_int", "Obj.is_int", 1),
            ("is_block", "Obj.is_block", 1),
            ("tag", "Obj.tag", 1),
            ("size", "Obj.size", 1),
        ],
    );
    globals.insert(String::from("Obj"), VmValue::Module(obj_m));

    register_sys_filename_lexing_marshal_domain_unix(globals);
}

/// Registers `Sys`, `Filename`, `Lexing`, `Marshal`, `Domain`, `Unix`, `Str`, `Weak`, `Printexc`, `Digest`, and `Dynlink`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_sys_filename_lexing_marshal_domain_unix(globals: &mut BTreeMap<String, VmValue>) {
    let mut sys_m = BTreeMap::new();
    sys_m.insert(
        String::from("executable_name"),
        VmValue::String(String::from("olangrun")),
    );
    sys_m.insert(
        String::from("os_type"),
        VmValue::String(String::from("Unix")),
    );
    sys_m.insert(String::from("word_size"), VmValue::Int(64));
    sys_m.insert(String::from("int_size"), VmValue::Int(63));
    sys_m.insert(String::from("big_endian"), VmValue::Bool(false));
    sys_m.insert(
        String::from("ocaml_version"),
        VmValue::String(String::from("5.5.2")),
    );
    insert_builtins(
        &mut sys_m,
        &[
            ("file_exists", "Sys.file_exists", 1),
            ("is_directory", "Sys.is_directory", 1),
            ("remove", "Sys.remove", 1),
            ("getenv", "Sys.getenv", 1),
            ("getenv_opt", "Sys.getenv_opt", 1),
            ("getcwd", "Sys.getcwd", 1),
        ],
    );
    globals.insert(String::from("Sys"), VmValue::Module(sys_m));

    let mut fn_m = BTreeMap::new();
    fn_m.insert(
        String::from("current_dir_name"),
        VmValue::String(String::from(".")),
    );
    fn_m.insert(
        String::from("parent_dir_name"),
        VmValue::String(String::from("..")),
    );
    fn_m.insert(String::from("dir_sep"), VmValue::String(String::from("/")));
    insert_builtins(
        &mut fn_m,
        &[
            ("is_relative", "Filename.is_relative", 1),
            ("check_suffix", "Filename.check_suffix", 2),
            ("chop_suffix", "Filename.chop_suffix", 2),
            ("chop_suffix_opt", "Filename.chop_suffix_opt", 2),
            ("extension", "Filename.extension", 1),
            ("remove_extension", "Filename.remove_extension", 1),
            ("chop_extension", "Filename.chop_extension", 1),
            ("basename", "Filename.basename", 1),
            ("dirname", "Filename.dirname", 1),
            ("concat", "Filename.concat", 2),
            ("quote", "Filename.quote", 1),
        ],
    );
    globals.insert(String::from("Filename"), VmValue::Module(fn_m));

    register_lexing_marshal_domain_unix_companions(globals);
}

/// Registers `Lexing`, `Marshal`, `Domain`, `Unix`, and `UnixLabels` into `globals`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_lexing_marshal_domain_unix_companions(globals: &mut BTreeMap<String, VmValue>) {
    let mut lex_m = BTreeMap::new();
    insert_builtins(
        &mut lex_m,
        &[
            ("from_string", "Lexing.from_string", 1),
            ("lexeme", "Lexing.lexeme", 1),
            ("lexeme_char", "Lexing.lexeme_char", 2),
            ("lexeme_start", "Lexing.lexeme_start", 1),
            ("lexeme_end", "Lexing.lexeme_end", 1),
            ("new_line", "Lexing.new_line", 1),
        ],
    );
    globals.insert(String::from("Lexing"), VmValue::Module(lex_m));

    let mut mar_m = BTreeMap::new();
    mar_m.insert(String::from("header_size"), VmValue::Int(20));
    insert_builtins(
        &mut mar_m,
        &[
            ("to_string", "Marshal.to_string", 2),
            ("to_bytes", "Marshal.to_bytes", 2),
            ("from_string", "Marshal.from_string", 2),
            ("from_bytes", "Marshal.from_bytes", 2),
        ],
    );
    globals.insert(String::from("Marshal"), VmValue::Module(mar_m));

    let mut dls_m = BTreeMap::new();
    insert_builtins(
        &mut dls_m,
        &[
            ("new_key", "Domain.DLS.new_key", 2),
            ("get", "Atomic.get", 1),
            ("set", "Atomic.set", 2),
        ],
    );
    let mut dom_m = BTreeMap::new();
    dom_m.insert(String::from("DLS"), VmValue::Module(dls_m));
    insert_builtins(
        &mut dom_m,
        &[
            ("spawn", "Domain.spawn", 1),
            ("join", "Atomic.get", 1),
            ("self_index", "Domain.self_index", 1),
            ("count", "Domain.count", 1),
            ("recommended_domain_count", "Domain.count", 1),
        ],
    );
    globals.insert(String::from("Domain"), VmValue::Module(dom_m));

    let mut unix_m = BTreeMap::new();
    unix_m.insert(String::from("stdin"), VmValue::Int(0));
    unix_m.insert(String::from("stdout"), VmValue::Int(1));
    unix_m.insert(String::from("stderr"), VmValue::Int(2));
    insert_builtins(
        &mut unix_m,
        &[
            ("gettimeofday", "Unix.gettimeofday", 1),
            ("getpid", "Unix.getpid", 1),
            ("getenv", "Sys.getenv", 1),
            ("putenv", "Unix.putenv", 2),
            ("getcwd", "Sys.getcwd", 1),
            ("openfile", "Unix.openfile", 3),
            ("close", "In_channel.close", 1),
            ("unlink", "Sys.remove", 1),
        ],
    );
    globals.insert(String::from("UnixLabels"), VmValue::Module(unix_m.clone()));
    globals.insert(String::from("Unix"), VmValue::Module(unix_m));

    register_weak_printexc_digest_str_dynlink(globals);
}

/// Registers `Weak`, `Printexc`, `Digest`, `Str`, and `Dynlink` into `globals`.
///
/// # Arguments
/// * `globals` - Shared global symbol map.
fn register_weak_printexc_digest_str_dynlink(globals: &mut BTreeMap<String, VmValue>) {
    let mut weak_m = BTreeMap::new();
    insert_builtins(
        &mut weak_m,
        &[
            ("create", "Weak.create", 1),
            ("length", "Weak.length", 1),
            ("set", "Weak.set", 3),
            ("get", "Weak.get", 2),
            ("check", "Weak.check", 2),
        ],
    );
    globals.insert(String::from("Weak"), VmValue::Module(weak_m));

    let mut pexc_m = BTreeMap::new();
    insert_builtins(
        &mut pexc_m,
        &[
            ("to_string", "Printexc.to_string", 1),
            ("record_backtrace", "ignore", 1),
            ("backtrace_status", "Printexc.backtrace_status", 1),
            ("get_backtrace", "Printexc.get_backtrace", 1),
        ],
    );
    globals.insert(String::from("Printexc"), VmValue::Module(pexc_m));

    let mut dig_m = BTreeMap::new();
    insert_builtins(
        &mut dig_m,
        &[
            ("string", "Digest.string", 1),
            ("bytes", "Digest.bytes", 1),
            ("to_hex", "Digest.to_hex", 1),
            ("equal", "=", 2),
        ],
    );
    globals.insert(String::from("Digest"), VmValue::Module(dig_m));

    let mut str_rx_m = BTreeMap::new();
    insert_builtins(
        &mut str_rx_m,
        &[
            ("regexp", "%identity", 1),
            ("regexp_string", "%identity", 1),
            ("string_match", "Str.string_match", 3),
            ("global_replace", "Str.global_replace", 3),
            ("split", "Str.split", 2),
        ],
    );
    globals.insert(String::from("Str"), VmValue::Module(str_rx_m));

    let mut dynl_m = BTreeMap::new();
    dynl_m.insert(String::from("is_native"), VmValue::Bool(false));
    insert_builtins(
        &mut dynl_m,
        &[
            ("loadfile", "Dynlink.loadfile", 1),
            ("loadfile_private", "Dynlink.loadfile", 1),
            ("adapt_filename", "%identity", 1),
        ],
    );
    globals.insert(String::from("Dynlink"), VmValue::Module(dynl_m));
}
