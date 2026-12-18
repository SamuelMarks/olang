// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
/**
 * @file phase5_ffi_contracts.c
 * @brief Phase 5 C FFI regression stub testing `<caml/globroots.h>`, `<caml/memory.h>`, and `<caml/fail.h>`.
 */

#include <caml/alloc.h>
#include <caml/callback.h>
#include <caml/fail.h>
#include <caml/globroots.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

/**
 * @brief Registers a generational global root across mid-stub GC callbacks, mutates it, and unregisters it.
 * @param v_pair Input OCaml tuple `(int * string)`.
 * @param v_cb OCaml callback `int -> int` forcing `Gc.minor`, `Gc.major_slice`, and `Gc.full_major`.
 * @return Allocated 3-tuple `(cb_first + cb_second, updated_int, updated_string)`.
 */
CAMLprim value olang_phase5_globroot_roundtrip(value v_pair, value v_cb) {
    CAMLparam2(v_pair, v_cb);
    CAMLlocal4(v_fresh_str, v_next_pair, v_res1, v_out);

    value glob_slot = v_pair;
    caml_register_generational_global_root(&glob_slot);

    v_res1 = caml_callback(v_cb, Field(glob_slot, 0));

    v_fresh_str = caml_copy_string("globroot_updated_after_gc");
    v_next_pair = caml_alloc_tuple(2);
    Store_field(v_next_pair, 0, Val_long(Long_val(Field(glob_slot, 0)) + Long_val(v_res1)));
    Store_field(v_next_pair, 1, v_fresh_str);
    caml_modify_generational_global_root(&glob_slot, v_next_pair);

    value v_res2 = caml_callback(v_cb, Val_long(5));

    v_out = caml_alloc_tuple(3);
    Store_field(v_out, 0, Val_long(Long_val(v_res1) + Long_val(v_res2)));
    Store_field(v_out, 1, Field(glob_slot, 0));
    Store_field(v_out, 2, Field(glob_slot, 1));

    caml_remove_generational_global_root(&glob_slot);
    CAMLreturn(v_out);
}

/**
 * @brief Exercises `<caml/fail.h>` exception raising (`Stack_overflow`, `Invalid_argument`, `Not_found`).
 * @param v_kind Tagged selector (`0` = `Stack_overflow`, `1` = `Invalid_argument`, `2` = `Not_found`, else returns `Val_long(77)`).
 * @return `Val_long(77)` when `Long_val(v_kind) >= 3`.
 */
CAMLprim value olang_phase5_raise_by_kind(value v_kind) {
    CAMLparam1(v_kind);
    long kind = Long_val(v_kind);
    if (kind == 0) {
        caml_raise_stack_overflow();
    } else if (kind == 1) {
        caml_invalid_argument("ffi_bad_arg");
    } else if (kind == 2) {
        caml_raise_not_found();
    }
    CAMLreturn(Val_long(77));
}
