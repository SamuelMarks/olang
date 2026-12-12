// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
/**
 * @file wasm_c_stub.c
 * @brief Header-only `<caml/*.h>` WebAssembly C FFI stub verifying `CAMLparam2`, `CAMLlocal2`,
 *        `caml_alloc_tuple`, `caml_callback_exn`, and mid-stub GC root relocation under Wasmtime.
 */

#include <caml/alloc.h>
#include <caml/callback.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

/**
 * @brief Allocates a young 2-tuple, invokes an OCaml callback that triggers minor/major GC,
 *        and packs the relocated roots and callback outcome into a 3-tuple.
 * @param v_pair Input OCaml tuple `(int * string)` rooted across GC via `CAMLparam2`.
 * @param v_cb OCaml closure `int -> int` invoked via `caml_callback_exn`.
 * @return Allocated OCaml 3-tuple `(sum_int, callback_int, preserved_string)`.
 */
CAMLprim value olang_wasm_c_stub_pair_and_callback(value v_pair, value v_cb) {
    CAMLparam2(v_pair, v_cb);
    CAMLlocal2(v_box, v_out);

    v_box = caml_alloc_tuple(2);
    Store_field(v_box, 0, Field(v_pair, 0));
    Store_field(v_box, 1, Field(v_pair, 1));

    value cb_res = caml_callback_exn(v_cb, Field(v_box, 0));
    int decoded_cb = Is_exception_result(cb_res) ? -999 : Int_val(cb_res);
    int str_len = (int)caml_string_length(Field(v_box, 1));
    int combined = Int_val(Field(v_pair, 0)) + str_len;

    v_out = caml_alloc_tuple(3);
    Store_field(v_out, 0, Val_int(combined));
    Store_field(v_out, 1, Val_int(decoded_cb));
    Store_field(v_out, 2, Field(v_box, 1));

    CAMLreturn(v_out);
}
