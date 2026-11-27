// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
/**
 * @file ffi_unboxed.c
 * @brief Clean-room C FFI stubs for `[@unboxed]` float/int32/int64/nativeint and `[@untagged]` int.
 */

#include <stdint.h>
#include <caml/alloc.h>
#include <caml/mlvalues.h>

/**
 * @brief Direct unboxed/untagged native entry combining scalar C register types.
 * @param f Unboxed IEEE-754 `double`.
 * @param i32 Unboxed signed 32-bit integer.
 * @param i64 Unboxed signed 64-bit integer.
 * @param nat Unboxed word-sized `intnat`.
 * @param untagged Raw untagged `intnat` from OCaml `int`.
 * @return Combined IEEE-754 `double`.
 */
double olang_mix_unboxed_native(
    double f,
    int32_t i32,
    int64_t i64,
    intnat nat,
    intnat untagged
) {
    return (f * 2.0) + (double)i32 + (double)i64 + (double)nat + (double)untagged;
}

/**
 * @brief Boxed bytecode counterpart for `olang_mix_unboxed_native`.
 * @param vf Boxed OCaml `float`.
 * @param vi32 Boxed OCaml `int32`.
 * @param vi64 Boxed OCaml `int64`.
 * @param vnat Boxed OCaml `nativeint`.
 * @param vuntagged Tagged OCaml `int`.
 * @return Newly boxed OCaml `float`.
 */
CAMLprim value olang_mix_unboxed_bytecode(
    value vf,
    value vi32,
    value vi64,
    value vnat,
    value vuntagged
) {
    double res = olang_mix_unboxed_native(
        Double_val(vf),
        Int32_val(vi32),
        Int64_val(vi64),
        Nativeint_val(vnat),
        Long_val(vuntagged)
    );
    return caml_copy_double(res);
}
