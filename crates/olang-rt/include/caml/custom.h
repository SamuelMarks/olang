// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- custom.h - Clean-Room OCaml 5.5.2 Custom Block Operations ABI ---===//
/**
 * @file custom.h
 * @brief Virtual method table (`custom_operations`) and allocation routines for `Custom_tag` blocks.
 */

#ifndef OLANG_CAML_CUSTOM_H
#define OLANG_CAML_CUSTOM_H

#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Fixed serialized byte lengths on architecture-neutral `Marshal` custom blocks. */
struct custom_fixed_length {
    /** Serialized byte size on 32-bit targets. */
    intnat bsize_32;
    /** Serialized byte size on 64-bit targets. */
    intnat bsize_64;
};

/** Operations vtable stored in `Field(v, 0)` of every `Custom_tag = 255` heap block. */
struct custom_operations {
    /** Unique NUL-terminated custom type identifier (e.g. `"_i"`, `"_j"`, `"_n"`). */
    const char *identifier;
    /** Optional finalizer invoked when the block is swept by major GC. */
    void (*finalize)(value v);
    /** Optional structural comparison hook (`<0`, `0`, `>0`, or `UNORDERED`). */
    int (*compare)(value v1, value v2);
    /** Optional structural hash hook returning a signed integer hash. */
    intnat (*hash)(value v);
    /** Optional `Marshal` serialization hook writing `bsize_32` and `bsize_64`. */
    void (*serialize)(value v, uintnat *bsize_32, uintnat *bsize_64);
    /** Optional `Marshal` deserialization hook returning payload byte count read. */
    uintnat (*deserialize)(void *dst);
    /** Optional cross-type scalar comparison hook (e.g. `Int64` vs `float`). */
    int (*compare_ext)(value v1, value v2);
    /** Optional fixed serialized byte-length descriptor. */
    const struct custom_fixed_length *fixed_length;
};

/** Unordered comparison sentinel returned when comparing `NaN` values. */
#define caml_custom_unordered ((int)0x80000000U)

/** Accesses the `struct custom_operations *` pointer stored at word 0 of `v`. */
#define Custom_ops_val(v) (*((const struct custom_operations *const *)(uintptr_t)(v)))

/**
 * @brief Allocates a `Custom_tag` block with `size` inline payload bytes and GC pacing `mem`/`max`.
 * @param ops Non-null custom operations table.
 * @param size Payload byte size following the `ops` pointer.
 * @param mem Off-heap dependent memory bytes for GC pacing.
 * @param max Threshold off-heap bytes triggering major GC slices.
 * @return Newly allocated `Custom_tag` `value`.
 */
CAMLextern value caml_alloc_custom(
    const struct custom_operations *ops,
    uintnat size,
    mlsize_t mem,
    mlsize_t max
);

/**
 * @brief Allocates a `Custom_tag` block tracking `mem` bytes of dependent off-heap memory.
 * @param ops Non-null custom operations table.
 * @param size Inline payload byte size.
 * @param mem Off-heap memory size in bytes.
 * @return Newly allocated `Custom_tag` `value`.
 */
CAMLextern value caml_alloc_custom_mem(
    const struct custom_operations *ops,
    uintnat size,
    mlsize_t mem
);

/**
 * @brief Registers `ops` for `Marshal` custom block deserialization lookup by `ops->identifier`.
 * @param ops Custom operations table with non-null `identifier`.
 */
CAMLextern void caml_register_custom_operations(const struct custom_operations *ops);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_CUSTOM_H */
