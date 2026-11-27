// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
/**
 * @file ffi_stubs.c
 * @brief Clean-room C FFI stubs for `[@@noalloc]`, `Val_long`/`Long_val`, and >5-argument ABI.
 */

#include <caml/mlvalues.h>

/**
 * @brief Computes `(2 * a) - b + 7` on tagged 63-bit OCaml immediates without allocating.
 * @param va First tagged OCaml `int` (`value`).
 * @param vb Second tagged OCaml `int` (`value`).
 * @return Tagged OCaml `int` result (`value`).
 */
CAMLprim value olang_affine_noalloc(value va, value vb) {
    intnat a = Long_val(va);
    intnat b = Long_val(vb);
    return Val_long((2 * a) - b + 7);
}

/**
 * @brief Native 7-argument weighted sum testing register + stack overflow calling convention.
 * @param v1 Argument 1 (`value`).
 * @param v2 Argument 2 (`value`).
 * @param v3 Argument 3 (`value`).
 * @param v4 Argument 4 (`value`).
 * @param v5 Argument 5 (`value`).
 * @param v6 Argument 6 (`value`).
 * @param v7 Argument 7 (`value`).
 * @return Tagged weighted sum (`value`).
 */
CAMLprim value olang_sum7_native(
    value v1,
    value v2,
    value v3,
    value v4,
    value v5,
    value v6,
    value v7
) {
    intnat total = (1 * Long_val(v1)) + (2 * Long_val(v2)) + (3 * Long_val(v3))
                 + (4 * Long_val(v4)) + (5 * Long_val(v5)) + (6 * Long_val(v6))
                 + (7 * Long_val(v7));
    return Val_long(total);
}

/**
 * @brief Bytecode `argv`/`argn` wrapper for `olang_sum7_native` (>5 arguments).
 * @param argv Pointer to array of `argn` uniform `value` arguments.
 * @param argn Argument count (`7`).
 * @return Tagged weighted sum (`value`).
 */
CAMLprim value olang_sum7_bytecode(value *argv, int argn) {
    (void)argn;
    return olang_sum7_native(
        argv[0], argv[1], argv[2], argv[3], argv[4], argv[5], argv[6]
    );
}
