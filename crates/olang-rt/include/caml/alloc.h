// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- alloc.h - Clean-Room OCaml 5.5.2 Heap Allocation C ABI ----------===//
/**
 * @file alloc.h
 * @brief Heap block, string, boxed float, and boxed integer allocation functions for `olang-rt`.
 */

#ifndef OLANG_CAML_ALLOC_H
#define OLANG_CAML_ALLOC_H

#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Allocates a heap block with `wosize` words and 8-bit `tag` (minor or major heap).
 * @param wosize Payload word count (`0` returns preallocated atom).
 * @param tag 8-bit block header tag (`0..=255`).
 * @return Allocated OCaml `value`.
 */
CAMLextern value caml_alloc(mlsize_t wosize, tag_t tag);

/**
 * @brief Allocates a small block in the minor heap (`wosize <= Max_young_wosize`).
 * @param wosize Payload word count (`>= 1`).
 * @param tag 8-bit block header tag.
 * @return Newly allocated minor-heap `value`.
 */
CAMLextern value caml_alloc_small(mlsize_t wosize, tag_t tag);

/**
 * @brief Allocates a block directly in the shared major heap.
 * @param wosize Payload word count.
 * @param tag 8-bit block header tag.
 * @return Newly allocated major-heap `value`.
 */
CAMLextern value caml_alloc_shr(mlsize_t wosize, tag_t tag);

/**
 * @brief Allocates a tag-0 product tuple of `wosize` elements.
 * @param wosize Tuple arity (`>= 1`).
 * @return Allocated tuple `value`.
 */
CAMLextern value caml_alloc_tuple(mlsize_t wosize);

/**
 * @brief Allocates an uninitialized `String_tag` block of `len_bytes` bytes.
 * @param len_bytes Exact byte length.
 * @return Allocated string/bytes `value`.
 */
CAMLextern value caml_alloc_string(mlsize_t len_bytes);

/**
 * @brief Allocates an immutable OCaml `string` copied from NUL-terminated `c_str`.
 * @param c_str NUL-terminated UTF-8/byte string.
 * @return Newly allocated OCaml `string`.
 */
CAMLextern value caml_copy_string(const char *c_str);

/**
 * @brief Allocates an OCaml `string` of `len_bytes` initialized from `bytes`.
 * @param len_bytes Number of bytes to copy.
 * @param bytes Source byte buffer.
 * @return Newly allocated OCaml `string`.
 */
CAMLextern value caml_alloc_initialized_string(mlsize_t len_bytes, const char *bytes);

/**
 * @brief Boxes an IEEE-754 `double` into a 1-word `Double_tag` block.
 * @param d Scalar `double`.
 * @return Boxed OCaml `float` `value`.
 */
CAMLextern value caml_copy_double(double d);

/**
 * @brief Boxes a signed 32-bit integer into a `Custom_tag` OCaml `int32` block.
 * @param i Signed 32-bit integer.
 * @return Boxed OCaml `int32` `value`.
 */
CAMLextern value caml_copy_int32(int32_t i);

/**
 * @brief Boxes a signed 64-bit integer into a `Custom_tag` OCaml `int64` block.
 * @param i Signed 64-bit integer.
 * @return Boxed OCaml `int64` `value`.
 */
CAMLextern value caml_copy_int64(int64_t i);

/**
 * @brief Boxes a pointer-sized `intnat` into a `Custom_tag` OCaml `nativeint` block.
 * @param i Signed word-sized integer.
 * @return Boxed OCaml `nativeint` `value`.
 */
CAMLextern value caml_copy_nativeint(intnat i);

/**
 * @brief Allocates an unboxed flat `Double_array_tag` array of `len` doubles.
 * @param len Element count.
 * @return Allocated `floatarray` `value`.
 */
CAMLextern value caml_alloc_float_array(mlsize_t len);

/**
 * @brief Wraps `v` in `Some v` (1-word tag-0 block).
 * @param v Inner `value`.
 * @return Allocated `Some v` block.
 */
CAMLextern value caml_alloc_some(value v);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_ALLOC_H */
