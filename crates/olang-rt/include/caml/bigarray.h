// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- bigarray.h - Clean-Room OCaml 5.5.2 Bigarray C/Fortran ABI ------===//
/**
 * @file bigarray.h
 * @brief Multi-dimensional unboxed numerical array (`Bigarray`) descriptors, flags, and C ABI.
 */

#ifndef OLANG_CAML_BIGARRAY_H
#define OLANG_CAML_BIGARRAY_H

#include <stdarg.h>
#include <caml/custom.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Maximum number of dimensions supported by `Bigarray.Genarray` (`16`). */
#define CAML_BA_MAX_NUM_DIMS 16

/** Element scalar storage kind bitfield (`flags & CAML_BA_KIND_MASK`). */
enum caml_ba_kind {
    /** 32-bit IEEE-754 `float` (`float32_elt`). */
    CAML_BA_FLOAT32 = 0x00,
    /** 64-bit IEEE-754 `double` (`float64_elt`). */
    CAML_BA_FLOAT64 = 0x01,
    /** Signed 8-bit integer (`int8_signed_elt`). */
    CAML_BA_SINT8 = 0x02,
    /** Unsigned 8-bit integer (`int8_unsigned_elt`). */
    CAML_BA_UINT8 = 0x03,
    /** Signed 16-bit integer (`int16_signed_elt`). */
    CAML_BA_SINT16 = 0x04,
    /** Unsigned 16-bit integer (`int16_unsigned_elt`). */
    CAML_BA_UINT16 = 0x05,
    /** Signed 32-bit integer (`int32_elt`). */
    CAML_BA_INT32 = 0x06,
    /** Signed 64-bit integer (`int64_elt`). */
    CAML_BA_INT64 = 0x07,
    /** Tagged 63-bit OCaml `int` (`int_elt`). */
    CAML_BA_CAML_INT = 0x08,
    /** Word-sized `intnat` (`nativeint_elt`). */
    CAML_BA_NATIVE_INT = 0x09,
    /** Pair of 32-bit floats (`complex32_elt`). */
    CAML_BA_COMPLEX32 = 0x0A,
    /** Pair of 64-bit doubles (`complex64_elt`). */
    CAML_BA_COMPLEX64 = 0x0B,
    /** Unsigned byte character (`char` / `int8_unsigned_elt`). */
    CAML_BA_CHAR = 0x0C,
    /** 16-bit IEEE-754 half-precision float (`float16_elt`). */
    CAML_BA_FLOAT16 = 0x0D,
    /** Bitmask isolating element kind bits. */
    CAML_BA_KIND_MASK = 0xFF
};

/** Array indexing and memory layout bitfield (`flags & CAML_BA_LAYOUT_MASK`). */
enum caml_ba_layout {
    /** 0-based row-major C layout (`c_layout`). */
    CAML_BA_C_LAYOUT = 0x000,
    /** 1-based column-major Fortran layout (`fortran_layout`). */
    CAML_BA_FORTRAN_LAYOUT = 0x100,
    /** Bitmask isolating layout bit. */
    CAML_BA_LAYOUT_MASK = 0x100
};

/** Backing buffer ownership mode (`flags & CAML_BA_MANAGED_MASK`). */
enum caml_ba_managed {
    /** Externally owned C pointer not freed by GC. */
    CAML_BA_EXTERNAL = 0x000,
    /** `malloc`-allocated buffer freed upon finalization. */
    CAML_BA_MANAGED = 0x200,
    /** `mmap`-backed buffer (`Unix.map_file`) unmapped upon finalization. */
    CAML_BA_MAPPED_FILE = 0x400,
    /** Bitmask isolating buffer ownership mode. */
    CAML_BA_MANAGED_MASK = 0x600
};

/** Reference-counted sharing proxy keeping backing `data` alive across `sub`/`slice`/`reshape` views. */
struct caml_ba_proxy {
    /** Atomic reference count across sharing `Bigarray` views. */
    intnat refcount;
    /** Base backing buffer pointer (`free`d or `munmap`ped when `refcount` reaches `0`). */
    void *data;
    /** Total byte length (used by `munmap` for `CAML_BA_MAPPED_FILE`). */
    uintnat size;
};

/** Inline payload of a `Custom_tag` `Bigarray` heap block (`Data_custom_val(v)`). */
struct caml_ba_array {
    /** Pointer to element 0 of this array or sub-array view. */
    void *data;
    /** Number of dimensions (`0..=CAML_BA_MAX_NUM_DIMS`). */
    intnat num_dims;
    /** Bitwise OR of `caml_ba_kind`, `caml_ba_layout`, and `caml_ba_managed`. */
    intnat flags;
    /** Optional sharing proxy when `sub` / `slice` / `reshape` aliases exist (`NULL` otherwise). */
    struct caml_ba_proxy *proxy;
    /** Flexible dimension extent array of length `num_dims`. */
    intnat dim[CAML_BA_MAX_NUM_DIMS];
};

/** Extracts `struct caml_ba_array *` from `Bigarray` `value` `v`. */
#define Caml_ba_array_val(v) ((struct caml_ba_array *)Data_custom_val(v))
/** Extracts raw `void *` element data pointer from `Bigarray` `value` `v`. */
#define Caml_ba_data_val(v) (Caml_ba_array_val(v)->data)

/**
 * @brief Allocates a `Bigarray` descriptor wrapping or allocating `dim[0..num_dims]` elements.
 * @param flags Bitwise OR of `caml_ba_kind`, `caml_ba_layout`, and `caml_ba_managed`.
 * @param num_dims Dimension count (`0..=CAML_BA_MAX_NUM_DIMS`).
 * @param data Existing C buffer, or `NULL` to allocate a fresh `CAML_BA_MANAGED` buffer.
 * @param dim Dimension extent array of length `num_dims`.
 * @return Allocated `Bigarray` `value`.
 */
CAMLextern value caml_ba_alloc(int flags, int num_dims, void *data, const intnat *dim);

/**
 * @brief Variadic convenience wrapper around `caml_ba_alloc` taking `num_dims` `intnat` extents.
 * @param flags Bitwise OR of kind, layout, and ownership flags.
 * @param num_dims Dimension count (`0..=CAML_BA_MAX_NUM_DIMS`).
 * @param data Existing C buffer or `NULL`.
 * @return Allocated `Bigarray` `value`.
 */
static inline value caml_ba_alloc_dims(int flags, int num_dims, void *data, ...) {
    intnat dim[CAML_BA_MAX_NUM_DIMS];
    int count = num_dims;
    int i;
    va_list ap;
    if (count < 0) {
        count = 0;
    } else if (count > CAML_BA_MAX_NUM_DIMS) {
        count = CAML_BA_MAX_NUM_DIMS;
    }
    va_start(ap, data);
    for (i = 0; i < count; ++i) {
        dim[i] = va_arg(ap, intnat);
    }
    va_end(ap);
    return caml_ba_alloc(flags, num_dims, data, dim);
}

/**
 * @brief Computes checked total byte size of `b` (enforcing `OSEC-2026-22` overflow safety).
 * @param b Non-null `caml_ba_array` descriptor.
 * @return Total byte size of the array payload.
 */
CAMLextern uintnat caml_ba_byte_size(const struct caml_ba_array *b);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_BIGARRAY_H */
