// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- finalise.h - Clean-Room OCaml 5.5.2 Heap Finaliser Registration --===//
/**
 * @file finalise.h
 * @brief OCaml `Gc.finalise`, `Gc.finalise_last`, and `Gc.finalise_release` C ABI declarations.
 */

#ifndef OLANG_CAML_FINALISE_H
#define OLANG_CAML_FINALISE_H

#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Attaches OCaml finaliser closure `f` to heap value `v` (`Gc.finalise f v`).
 * @param f Unary OCaml closure `v -> unit`.
 * @param v Target heap block `value`.
 * @return `Val_unit`.
 */
CAMLextern value caml_final_register(value f, value v);

/**
 * @brief Attaches value-independent finaliser closure `f` (`unit -> unit`) to heap block `v` (`Gc.finalise_last f v`).
 * @param f Unary OCaml closure `unit -> unit`.
 * @param v Target heap block `value`.
 * @return `Val_unit`.
 */
CAMLextern value caml_final_register_called_without_value(value f, value v);

/**
 * @brief Signals that a running finaliser may safely allow subsequent queued finalisers to run (`Gc.finalise_release`).
 * @param unit `Val_unit`.
 * @return `Val_unit`.
 */
CAMLextern value caml_final_release(value unit);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_FINALISE_H */
