// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- address_class.h - Clean-Room OCaml 5.5.2 Address Classification --===//
/**
 * @file address_class.h
 * @brief Classification of runtime `value` words into immediate, young nursery, major heap, or foreign C pointers.
 */

#ifndef OLANG_CAML_ADDRESS_CLASS_H
#define OLANG_CAML_ADDRESS_CLASS_H

#include <caml/domain_state.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Bitflag classification returned by `caml_classify_address` for tagged immediates (`Is_long`). */
#define CAML_ADDR_IMMEDIATE 0
/** Bitflag classification returned by `caml_classify_address` for minor-nursery heap blocks. */
#define CAML_ADDR_YOUNG 1
/** Bitflag classification returned by `caml_classify_address` for shared major-heap blocks or static atoms. */
#define CAML_ADDR_MAJOR 2
/** Bitflag classification returned by `caml_classify_address` for external unmanaged C pointers. */
#define CAML_ADDR_EXTERNAL 3

/**
 * @brief Classifies runtime word `v` into `CAML_ADDR_IMMEDIATE`, `CAML_ADDR_YOUNG`, `CAML_ADDR_MAJOR`, or `CAML_ADDR_EXTERNAL`.
 * @param v Candidate OCaml `value` or raw pointer word.
 * @return Integer address-class constant (`0..=3`).
 */
CAMLextern int caml_classify_address(value v);

/** Tests whether `v` points to a managed OCaml minor or major heap block (`Is_in_value_area`). */
#define Is_in_value_area(v) \
    (Is_block(v) && (caml_classify_address(v) == CAML_ADDR_YOUNG || caml_classify_address(v) == CAML_ADDR_MAJOR))

/** Legacy OCaml 4 compatibility macro evaluating to `1` when `v` points inside the minor or major heap. */
#define Is_in_heap_or_young(v) Is_in_value_area(v)

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_ADDRESS_CLASS_H */
