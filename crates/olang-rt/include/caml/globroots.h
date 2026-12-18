// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- globroots.h - Clean-Room OCaml 5.5.2 Global & Generational Roots -===//
/**
 * @file globroots.h
 * @brief Global and generational C root registration (`caml_register_*_global_root`).
 */

#ifndef OLANG_CAML_GLOBROOTS_H
#define OLANG_CAML_GLOBROOTS_H

#include <caml/memory.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Registers a generational global C `value *` root scanned during minor GC only when modified to young.
 * @param r Non-null pointer to a long-lived `value` variable initialized to a valid OCaml `value`.
 */
CAMLextern void caml_register_generational_global_root(value *r);

/**
 * @brief Unregisters a generational global C `value *` root previously registered via `caml_register_generational_global_root`.
 * @param r Non-null pointer to the registered `value` variable.
 */
CAMLextern void caml_remove_generational_global_root(value *r);

/**
 * @brief Updates generational global root `*r` to `newval`, recording `r` in the minor root set if `newval` is young.
 * @param r Non-null pointer to a registered generational global `value` root.
 * @param newval New OCaml `value` to store into `*r`.
 */
CAMLextern void caml_modify_generational_global_root(value *r, value newval);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_GLOBROOTS_H */
