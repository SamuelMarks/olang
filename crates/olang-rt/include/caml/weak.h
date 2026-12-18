// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- weak.h - Clean-Room OCaml 5.5.2 Weak Array & Ephemeron C ABI -----===//
/**
 * @file weak.h
 * @brief Inline lock-free `Weak.t` and `Ephemeron.Kn` creation, key/data access, and `caml_ephe_none`.
 */

#ifndef OLANG_CAML_WEAK_H
#define OLANG_CAML_WEAK_H

#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Word offset of the data slot inside an inline ephemeron block (`Field(ephe, CAML_EPHE_DATA_OFFSET)`). */
#define CAML_EPHE_DATA_OFFSET 1
/** Word offset of the first key slot inside an inline ephemeron block (`Field(ephe, CAML_EPHE_FIRST_KEY)`). */
#define CAML_EPHE_FIRST_KEY 2

/**
 * @brief Returns the collision-free sentinel `value` stored in cleared weak/ephemeron slots (`caml_ephe_none`).
 * @return Static empty-slot sentinel `value`.
 */
CAMLextern value caml_ephe_none_value(void);

/** Evaluates to the runtime's collision-free empty ephemeron/weak slot sentinel `value`. */
#define caml_ephe_none (caml_ephe_none_value())

/**
 * @brief Allocates a weak array / `k`-key ephemeron holding `len` key slots (`Weak.create` / `Ephemeron.K1.make`).
 * @param len Tagged OCaml `int` key count (`>= 0`).
 * @return Newly allocated ephemeron `value`.
 */
CAMLextern value caml_weak_create(value len);

/**
 * @brief Alias for `caml_weak_create` allocating a `num_keys`-key ephemeron block.
 * @param num_keys Tagged OCaml `int` key count (`>= 0`).
 * @return Newly allocated ephemeron `value`.
 */
CAMLextern value caml_ephe_create(value num_keys);

/**
 * @brief Sets or clears key slot `n` on weak array `ar` from `el` (`Some v` or `None`).
 * @param ar Weak array `value`.
 * @param n Tagged `0`-based slot index.
 * @param el `Val_none` or `Some v`.
 * @return `Val_unit`.
 */
CAMLextern value caml_weak_set(value ar, value n, value el);

/**
 * @brief Reads key slot `n` of weak array `ar` as `Some v` or `None`.
 * @param ar Weak array `value`.
 * @param n Tagged `0`-based slot index.
 * @return `Some v` if live, else `Val_none`.
 */
CAMLextern value caml_weak_get(value ar, value n);

/**
 * @brief Shallow-copies live block in key slot `n` of weak array `ar` as `Some copy` or `None`.
 * @param ar Weak array `value`.
 * @param n Tagged `0`-based slot index.
 * @return `Some copy` if live, else `Val_none`.
 */
CAMLextern value caml_weak_get_copy(value ar, value n);

/**
 * @brief Checks whether key slot `n` of weak array `ar` currently holds a live value.
 * @param ar Weak array `value`.
 * @param n Tagged `0`-based slot index.
 * @return `Val_true` if live, else `Val_false`.
 */
CAMLextern value caml_weak_check(value ar, value n);

/**
 * @brief Copies `len` weak key slots from `ars` at `ofs` into `ard` at `ofd`.
 * @param ars Source weak array.
 * @param ofs Tagged source start index.
 * @param ard Destination weak array.
 * @param ofd Tagged destination start index.
 * @param len Tagged slot count.
 * @return `Val_unit`.
 */
CAMLextern value caml_weak_blit(value ars, value ofs, value ard, value ofd, value len);

/**
 * @brief Reads key `idx` of ephemeron `ephe` as `Some k` or `None`.
 * @param ephe Ephemeron `value`.
 * @param idx Tagged `0`-based key index.
 * @return `Some k` or `Val_none`.
 */
CAMLextern value caml_ephe_get_key(value ephe, value idx);

/**
 * @brief Stores key `k` at key slot `idx` of ephemeron `ephe`.
 * @param ephe Ephemeron `value`.
 * @param idx Tagged `0`-based key index.
 * @param k Key `value` to store.
 * @return `Val_unit`.
 */
CAMLextern value caml_ephe_set_key(value ephe, value idx, value k);

/**
 * @brief Clears key slot `idx` of ephemeron `ephe` to `caml_ephe_none`.
 * @param ephe Ephemeron `value`.
 * @param idx Tagged `0`-based key index.
 * @return `Val_unit`.
 */
CAMLextern value caml_ephe_unset_key(value ephe, value idx);

/**
 * @brief Tests whether key slot `idx` of ephemeron `ephe` holds a live key.
 * @param ephe Ephemeron `value`.
 * @param idx Tagged `0`-based key index.
 * @return `Val_true` or `Val_false`.
 */
CAMLextern value caml_ephe_check_key(value ephe, value idx);

/**
 * @brief Reads the data slot of ephemeron `ephe` as `Some d` or `None`.
 * @param ephe Ephemeron `value`.
 * @return `Some d` or `Val_none`.
 */
CAMLextern value caml_ephe_get_data(value ephe);

/**
 * @brief Sets the data slot of ephemeron `ephe` to `d`.
 * @param ephe Ephemeron `value`.
 * @param d Data `value`.
 * @return `Val_unit`.
 */
CAMLextern value caml_ephe_set_data(value ephe, value d);

/**
 * @brief Clears the data slot of ephemeron `ephe`.
 * @param ephe Ephemeron `value`.
 * @return `Val_unit`.
 */
CAMLextern value caml_ephe_unset_data(value ephe);

/**
 * @brief Tests whether ephemeron `ephe` currently holds a live data value.
 * @param ephe Ephemeron `value`.
 * @return `Val_true` or `Val_false`.
 */
CAMLextern value caml_ephe_check_data(value ephe);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_WEAK_H */
