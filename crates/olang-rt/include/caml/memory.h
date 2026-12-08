// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- memory.h - Clean-Room OCaml 5.5.2 GC Root & Write-Barrier ABI ---===//
/**
 * @file memory.h
 * @brief Shadow-stack GC root registration (`CAMLparam*`/`CAMLlocal*`/`CAMLreturn*`) and `Store_field`.
 */

#ifndef OLANG_CAML_MEMORY_H
#define OLANG_CAML_MEMORY_H

#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Linked shadow-stack frame registering up to 5 tables of local `value` roots on the current domain. */
struct caml__roots_block {
    /** Previous caller frame in the domain's local-roots linked list. */
    struct caml__roots_block *next;
    /** Number of active pointer tables (`0..=5`). */
    intnat ntables;
    /** Number of `value` elements per table (`1` for scalar `CAMLparam*`/`CAMLlocal*`, `N` for `N` forms). */
    intnat nitems;
    /** Pointers to stack-allocated `value` variables or arrays scanned/updated by GC. */
    value *tables[5];
};

/**
 * @brief Returns a pointer to the current domain's `local_roots` head pointer.
 * @return Non-null `struct caml__roots_block **` slot for the executing domain.
 */
CAMLextern struct caml__roots_block **caml_local_roots_ptr(void);

/**
 * @brief Generational GC write barrier storing `val` into `*fp`.
 * @param fp Address of heap block field `&Field(block, offset)`.
 * @param val Uniform OCaml `value` to store.
 */
CAMLextern void caml_modify(value *fp, value val);

/**
 * @brief Initializing store into a freshly allocated heap block slot without write-barrier overhead.
 * @param fp Address of uninitialized young/major block slot `&Field(block, offset)`.
 * @param val Initial OCaml `value`.
 */
CAMLextern void caml_initialize(value *fp, value val);

/**
 * @brief Registers a C global/static `value` address with the GC root set.
 * @param root_addr Address of global `value` variable.
 */
CAMLextern void caml_register_global_root(value *root_addr);

/**
 * @brief Unregisters a previously registered C global/static `value` root.
 * @param root_addr Address of global `value` variable.
 */
CAMLextern void caml_remove_global_root(value *root_addr);

/** Stores `val` into mutable/initialized `Field(block, offset)` via the generational write barrier. */
#define Store_field(block, offset, val) caml_modify(&Field((block), (offset)), (val))

/** Opens a C stub root scope with zero `value` parameters. */
#define CAMLparam0() \
    struct caml__roots_block **caml__roots_head = caml_local_roots_ptr(); \
    struct caml__roots_block caml__frame; \
    caml__frame.next = *caml__roots_head; \
    caml__frame.ntables = 0; \
    caml__frame.nitems = 1; \
    *caml__roots_head = &caml__frame

/** Opens a C stub root scope registering 1 `value` parameter. */
#define CAMLparam1(x) \
    CAMLparam0(); \
    caml__frame.ntables = 1; \
    caml__frame.tables[0] = &(x)

/** Opens a C stub root scope registering 2 `value` parameters. */
#define CAMLparam2(x, y) \
    CAMLparam0(); \
    caml__frame.ntables = 2; \
    caml__frame.tables[0] = &(x); \
    caml__frame.tables[1] = &(y)

/** Opens a C stub root scope registering 3 `value` parameters. */
#define CAMLparam3(x, y, z) \
    CAMLparam0(); \
    caml__frame.ntables = 3; \
    caml__frame.tables[0] = &(x); \
    caml__frame.tables[1] = &(y); \
    caml__frame.tables[2] = &(z)

/** Opens a C stub root scope registering 4 `value` parameters. */
#define CAMLparam4(x, y, z, w) \
    CAMLparam0(); \
    caml__frame.ntables = 4; \
    caml__frame.tables[0] = &(x); \
    caml__frame.tables[1] = &(y); \
    caml__frame.tables[2] = &(z); \
    caml__frame.tables[3] = &(w)

/** Opens a C stub root scope registering 5 `value` parameters. */
#define CAMLparam5(x, y, z, w, u) \
    CAMLparam0(); \
    caml__frame.ntables = 5; \
    caml__frame.tables[0] = &(x); \
    caml__frame.tables[1] = &(y); \
    caml__frame.tables[2] = &(z); \
    caml__frame.tables[3] = &(w); \
    caml__frame.tables[4] = &(u)

/** Appends 1 additional `value` parameter to an active `CAMLparam*` scope. */
#define CAMLxparam1(x) \
    struct caml__roots_block caml__xframe_##x; \
    caml__xframe_##x.next = *caml__roots_head; \
    caml__xframe_##x.ntables = 1; \
    caml__xframe_##x.nitems = 1; \
    caml__xframe_##x.tables[0] = &(x); \
    *caml__roots_head = &caml__xframe_##x

/** Declares and zero-initializes (`Val_unit`) 1 GC-rooted local `value` variable. */
#define CAMLlocal1(x) \
    value x = Val_unit; \
    struct caml__roots_block caml__lframe_##x; \
    caml__lframe_##x.next = *caml__roots_head; \
    caml__lframe_##x.ntables = 1; \
    caml__lframe_##x.nitems = 1; \
    caml__lframe_##x.tables[0] = &(x); \
    *caml__roots_head = &caml__lframe_##x

/** Declares and roots 2 local `value` variables. */
#define CAMLlocal2(x, y) \
    value x = Val_unit, y = Val_unit; \
    struct caml__roots_block caml__lframe_##x; \
    caml__lframe_##x.next = *caml__roots_head; \
    caml__lframe_##x.ntables = 2; \
    caml__lframe_##x.nitems = 1; \
    caml__lframe_##x.tables[0] = &(x); \
    caml__lframe_##x.tables[1] = &(y); \
    *caml__roots_head = &caml__lframe_##x

/** Declares and roots 3 local `value` variables. */
#define CAMLlocal3(x, y, z) \
    value x = Val_unit, y = Val_unit, z = Val_unit; \
    struct caml__roots_block caml__lframe_##x; \
    caml__lframe_##x.next = *caml__roots_head; \
    caml__lframe_##x.ntables = 3; \
    caml__lframe_##x.nitems = 1; \
    caml__lframe_##x.tables[0] = &(x); \
    caml__lframe_##x.tables[1] = &(y); \
    caml__lframe_##x.tables[2] = &(z); \
    *caml__roots_head = &caml__lframe_##x

/** Declares and roots 4 local `value` variables. */
#define CAMLlocal4(x, y, z, w) \
    value x = Val_unit, y = Val_unit, z = Val_unit, w = Val_unit; \
    struct caml__roots_block caml__lframe_##x; \
    caml__lframe_##x.next = *caml__roots_head; \
    caml__lframe_##x.ntables = 4; \
    caml__lframe_##x.nitems = 1; \
    caml__lframe_##x.tables[0] = &(x); \
    caml__lframe_##x.tables[1] = &(y); \
    caml__lframe_##x.tables[2] = &(z); \
    caml__lframe_##x.tables[3] = &(w); \
    *caml__roots_head = &caml__lframe_##x

/** Declares and roots 5 local `value` variables. */
#define CAMLlocal5(x, y, z, w, u) \
    value x = Val_unit, y = Val_unit, z = Val_unit, w = Val_unit, u = Val_unit; \
    struct caml__roots_block caml__lframe_##x; \
    caml__lframe_##x.next = *caml__roots_head; \
    caml__lframe_##x.ntables = 5; \
    caml__lframe_##x.nitems = 1; \
    caml__lframe_##x.tables[0] = &(x); \
    caml__lframe_##x.tables[1] = &(y); \
    caml__lframe_##x.tables[2] = &(z); \
    caml__lframe_##x.tables[3] = &(w); \
    caml__lframe_##x.tables[4] = &(u); \
    *caml__roots_head = &caml__lframe_##x

/**
 * @brief Declares and roots a fixed-length local `value` array `x[size]`.
 *
 * Under ISO C17 and MSVC `cl.exe` (`/TC`, where C99 variable-length arrays are not supported),
 * `size` must be a positive integer constant expression (`size >= 1`).
 */
#define CAMLlocalN(x, size) \
    value x[(size)]; \
    struct caml__roots_block caml__lnframe_##x; \
    do { \
        intnat caml__i; \
        for (caml__i = 0; caml__i < (intnat)(size); ++caml__i) { \
            x[caml__i] = Val_unit; \
        } \
        caml__lnframe_##x.next = *caml__roots_head; \
        caml__lnframe_##x.ntables = 1; \
        caml__lnframe_##x.nitems = (intnat)(size); \
        caml__lnframe_##x.tables[0] = &(x[0]); \
        *caml__roots_head = &caml__lnframe_##x; \
    } while (0)

/** Restores the caller's `local_roots` pointer and returns from a `void` C stub. */
#define CAMLreturn0 \
    do { \
        *caml__roots_head = caml__frame.next; \
        return; \
    } while (0)

/** Restores the caller's `local_roots` pointer and returns a typed `result`. */
#define CAMLreturnT(type, result) \
    do { \
        type caml__temp_result = (result); \
        *caml__roots_head = caml__frame.next; \
        return caml__temp_result; \
    } while (0)

/** Restores the caller's `local_roots` pointer and returns OCaml `value` `result`. */
#define CAMLreturn(result) CAMLreturnT(value, (result))

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_MEMORY_H */
