// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- alloc.h - Clean-Room OCaml 5.5.2 Heap Allocation C ABI ----------===//
/**
 * @file alloc.h
 * @brief Heap block, string, boxed float, and boxed integer allocation functions for `olang-rt`.
 */

#ifndef OLANG_CAML_ALLOC_H
#define OLANG_CAML_ALLOC_H

#include <stdarg.h>
#include <stdio.h>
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

/**
 * @brief Allocates and initializes a 1-field heap block with `tag` and field `a`.
 * @param tag 8-bit block header tag (`0..=255`).
 * @param a Field `0` `value`.
 * @return Allocated 1-word `value`.
 */
CAMLextern value caml_alloc_1(tag_t tag, value a);

/**
 * @brief Allocates and initializes a 2-field heap block with `tag` and fields `a`, `b`.
 * @param tag 8-bit block header tag.
 * @param a Field `0` `value`.
 * @param b Field `1` `value`.
 * @return Allocated 2-word `value`.
 */
CAMLextern value caml_alloc_2(tag_t tag, value a, value b);

/**
 * @brief Allocates and initializes a 3-field heap block with `tag` and fields `a`, `b`, `c`.
 * @param tag 8-bit block header tag.
 * @param a Field `0` `value`.
 * @param b Field `1` `value`.
 * @param c Field `2` `value`.
 * @return Allocated 3-word `value`.
 */
CAMLextern value caml_alloc_3(tag_t tag, value a, value b, value c);

/**
 * @brief Allocates and initializes a 4-field heap block with `tag` and fields `a`..`d`.
 * @param tag 8-bit block header tag.
 * @param a Field `0` `value`.
 * @param b Field `1` `value`.
 * @param c Field `2` `value`.
 * @param d Field `3` `value`.
 * @return Allocated 4-word `value`.
 */
CAMLextern value caml_alloc_4(tag_t tag, value a, value b, value c, value d);

/**
 * @brief Allocates and initializes a 5-field heap block with `tag` and fields `a`..`e`.
 * @param tag 8-bit block header tag.
 * @param a Field `0` `value`.
 * @param b Field `1` `value`.
 * @param c Field `2` `value`.
 * @param d Field `3` `value`.
 * @param e Field `4` `value`.
 * @return Allocated 5-word `value`.
 */
CAMLextern value caml_alloc_5(tag_t tag, value a, value b, value c, value d, value e);

/**
 * @brief Allocates and initializes a 6-field heap block with `tag` and fields `a`..`f`.
 * @param tag 8-bit block header tag.
 * @param a Field `0` `value`.
 * @param b Field `1` `value`.
 * @param c Field `2` `value`.
 * @param d Field `3` `value`.
 * @param e Field `4` `value`.
 * @param f Field `5` `value`.
 * @return Allocated 6-word `value`.
 */
CAMLextern value caml_alloc_6(tag_t tag, value a, value b, value c, value d, value e, value f);

/**
 * @brief Allocates and initializes a 7-field heap block with `tag` and fields `a`..`g`.
 * @param tag 8-bit block header tag.
 * @param a Field `0` `value`.
 * @param b Field `1` `value`.
 * @param c Field `2` `value`.
 * @param d Field `3` `value`.
 * @param e Field `4` `value`.
 * @param f Field `5` `value`.
 * @param g Field `6` `value`.
 * @return Allocated 7-word `value`.
 */
CAMLextern value caml_alloc_7(
    tag_t tag,
    value a,
    value b,
    value c,
    value d,
    value e,
    value f,
    value g
);

/**
 * @brief Allocates and initializes an 8-field heap block with `tag` and fields `a`..`h`.
 * @param tag 8-bit block header tag.
 * @param a Field `0` `value`.
 * @param b Field `1` `value`.
 * @param c Field `2` `value`.
 * @param d Field `3` `value`.
 * @param e Field `4` `value`.
 * @param f Field `5` `value`.
 * @param g Field `6` `value`.
 * @param h Field `7` `value`.
 * @return Allocated 8-word `value`.
 */
CAMLextern value caml_alloc_8(
    tag_t tag,
    value a,
    value b,
    value c,
    value d,
    value e,
    value f,
    value g,
    value h
);

/**
 * @brief Allocates and initializes a 9-field heap block with `tag` and fields `a`..`i`.
 * @param tag 8-bit block header tag.
 * @param a Field `0` `value`.
 * @param b Field `1` `value`.
 * @param c Field `2` `value`.
 * @param d Field `3` `value`.
 * @param e Field `4` `value`.
 * @param f Field `5` `value`.
 * @param g Field `6` `value`.
 * @param h Field `7` `value`.
 * @param i Field `8` `value`.
 * @return Allocated 9-word `value`.
 */
CAMLextern value caml_alloc_9(
    tag_t tag,
    value a,
    value b,
    value c,
    value d,
    value e,
    value f,
    value g,
    value h,
    value i
);

/**
 * @brief Allocates an OCaml `string array` from a `NULL`-terminated `const char * const *` vector `arr`.
 * @param arr `NULL`-pointer-terminated array of NUL-terminated C strings.
 * @return Newly allocated OCaml `string array` (`Atom(0)` if empty).
 */
CAMLextern value caml_copy_string_array(const char *const *arr);

/**
 * @brief Allocates an OCaml array by applying `funct` to each element of `NULL`-terminated `array`.
 * @param funct Element conversion callback (`const char * -> value`).
 * @param array `NULL`-pointer-terminated array of pointers passed to `funct`.
 * @return Newly allocated OCaml `'a array` (`Atom(0)` if empty).
 */
CAMLextern value caml_alloc_array(value (*funct)(const char *), const char *const *array);

/**
 * @brief Legacy custom-block allocator attaching sweep finalizer `final_fn` to a `wosize`-word block.
 * @param wosize Total word count (`>= 2`, including word `0` custom-ops pointer).
 * @param final_fn Finalizer callback invoked with the block `value` upon major-GC sweep.
 * @param consumed Off-heap resource consumption units for GC pacing.
 * @param max Off-heap resource threshold for GC pacing.
 * @return Newly allocated `Custom_tag` `value`.
 */
CAMLextern value caml_alloc_final(
    mlsize_t wosize,
    void (*final_fn)(value),
    mlsize_t consumed,
    mlsize_t max
);

/**
 * @brief Folds an OCaml `'a list` of constant constructors `Val_int(idx)` into a bitwise OR of `flags[idx]`.
 * @param list OCaml list of constant variant constructors.
 * @param flags C integer flag lookup table indexed by `Int_val(head)`.
 * @return Bitwise OR of all matched C flag integers.
 */
CAMLextern int caml_convert_flag_list(value list, const int *flags);

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
/**
 * @brief Formats `format` with `printf`-style arguments into a freshly allocated OCaml `String_tag` block.
 * @param format NUL-terminated `printf` format specification string.
 * @return Newly allocated OCaml `string` `value`.
 */
static inline value caml_alloc_sprintf(const char *format, ...) {
    va_list ap1;
    va_list ap2;
    int needed;
    value res;
    if (format == NULL) {
        return caml_alloc_string((mlsize_t)0);
    }
    va_start(ap1, format);
    va_copy(ap2, ap1);
    needed = vsnprintf(NULL, (size_t)0, format, ap1);
    va_end(ap1);
    if (needed <= 0) {
        va_end(ap2);
        return caml_alloc_string((mlsize_t)0);
    }
    res = caml_alloc_string((mlsize_t)needed);
    (void)vsnprintf((char *)Bytes_val(res), (size_t)needed + (size_t)1, format, ap2);
    va_end(ap2);
    return res;
}
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_ALLOC_H */
