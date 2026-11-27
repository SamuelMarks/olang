// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
/**
 * @file ffi_alloc.c
 * @brief Clean-room C FFI stub testing `CAMLparam`/`CAMLlocal`, `caml_alloc`, and mid-stub GC callbacks.
 */

#include <caml/alloc.h>
#include <caml/callback.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

/**
 * @brief Allocates two OCaml blocks, invokes an OCaml callback that forces minor/major GC, and pairs them.
 * @param v_seed Input OCaml tuple `(int * string)` kept live across GC via `CAMLparam2`.
 * @param v_cb OCaml closure `int -> int` invoked mid-stub to trigger GC relocation.
 * @return Allocated 3-tuple `(first_box, callback_res, seed_copy)`.
 */
CAMLprim value olang_alloc_and_callback_gc(value v_seed, value v_cb) {
    CAMLparam2(v_seed, v_cb);
    CAMLlocal3(v_box, v_cb_res, v_out);

    /* Allocate a young 2-field block before triggering GC via callback! */
    v_box = caml_alloc(2, 0);
    Store_field(v_box, 0, Field(v_seed, 0));
    Store_field(v_box, 1, Field(v_seed, 1));

    /* Callback into OCaml runs `Gc.minor ()` and `Gc.full_major ()`, relocating `v_box` and `v_seed`! */
    v_cb_res = caml_callback(v_cb, Field(v_box, 0));

    v_out = caml_alloc(3, 0);
    Store_field(v_out, 0, v_box);
    Store_field(v_out, 1, v_cb_res);
    Store_field(v_out, 2, Field(v_seed, 1));

    CAMLreturn(v_out);
}
