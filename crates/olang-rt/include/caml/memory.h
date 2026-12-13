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

#if defined(__wasm32__)
/** 8-byte-padded root-table pointer slot matching `AbiPtr64<u64>` on little-endian `wasm32`. */
struct caml__roots_table_slot {
    /** 32-bit linear-memory pointer to stack-allocated `value` variable or array. */
    value *ptr;
    /** High 32-bit zero-extension padding word keeping each table entry 8 bytes wide. */
    uint32_t _pad_ptr;
};
#endif

/** Linked shadow-stack frame registering up to 5 tables of local `value` roots on the current domain. */
struct caml__roots_block {
    /** Previous caller frame in the domain's local-roots linked list. */
    struct caml__roots_block *next;
#if defined(__wasm32__)
    /** Little-endian high 32-bit zero-extension padding aligning `next` to `AbiPtr64` (`8` bytes). */
    uint32_t _pad_next;
#endif
    /** Number of active pointer tables (`0..=5`). */
    intnat ntables;
    /** Number of `value` elements per table (`1` for scalar `CAMLparam*`/`CAMLlocal*`, `N` for `N` forms). */
    intnat nitems;
#if defined(__wasm32__)
    /** Padded 8-byte pointer entries to stack-allocated `value` variables or arrays scanned/updated by GC. */
    struct caml__roots_table_slot tables[5];
#else
    /** Pointers to stack-allocated `value` variables or arrays scanned/updated by GC. */
    value *tables[5];
#endif
};

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && (defined(__wasm__) || INTPTR_MAX == INT64_MAX)
_Static_assert(sizeof(struct caml__roots_block) == 64, "sizeof(caml__roots_block) == 64");
_Static_assert(offsetof(struct caml__roots_block, ntables) == 8, "offsetof(ntables) == 8");
_Static_assert(offsetof(struct caml__roots_block, nitems) == 16, "offsetof(nitems) == 16");
_Static_assert(offsetof(struct caml__roots_block, tables) == 24, "offsetof(tables) == 24");
#endif

#if defined(__wasm32__)
/** Links `(frame).next` to `nxt` while zeroing the high 32-bit `AbiPtr64` padding word on `wasm32`. */
#define CAML__SET_ROOT_NEXT(frame, nxt) \
    do { \
        (frame).next = (nxt); \
        (frame)._pad_next = 0U; \
    } while (0)
/** Populates `(frame).tables[idx]` with `slot_ptr` while zeroing the high 32-bit `AbiPtr64` padding word. */
#define CAML__SET_ROOT_TABLE(frame, idx, slot_ptr) \
    do { \
        (frame).tables[(idx)].ptr = (slot_ptr); \
        (frame).tables[(idx)]._pad_ptr = 0U; \
    } while (0)
/** Stores `ptr` into `*head` while zeroing the adjacent high 32-bit `AbiPtr64` padding word on `wasm32`. */
#define CAML__STORE_ROOTS_HEAD(head, ptr) \
    do { \
        *(head) = (ptr); \
        ((uint32_t *)(void *)(head))[1] = 0U; \
    } while (0)
#else
/** Links `(frame).next` to `nxt` on native 64-bit targets. */
#define CAML__SET_ROOT_NEXT(frame, nxt) \
    do { \
        (frame).next = (nxt); \
    } while (0)
/** Populates `(frame).tables[idx]` with `slot_ptr` on native 64-bit targets. */
#define CAML__SET_ROOT_TABLE(frame, idx, slot_ptr) \
    do { \
        (frame).tables[(idx)] = (slot_ptr); \
    } while (0)
/** Stores `ptr` into `*head` on native 64-bit targets. */
#define CAML__STORE_ROOTS_HEAD(head, ptr) \
    do { \
        *(head) = (ptr); \
    } while (0)
#endif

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
    CAML__SET_ROOT_NEXT(caml__frame, *caml__roots_head); \
    caml__frame.ntables = 0; \
    caml__frame.nitems = 1; \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__frame)

/** Opens a C stub root scope registering 1 `value` parameter. */
#define CAMLparam1(x) \
    CAMLparam0(); \
    caml__frame.ntables = 1; \
    CAML__SET_ROOT_TABLE(caml__frame, 0, &(x))

/** Opens a C stub root scope registering 2 `value` parameters. */
#define CAMLparam2(x, y) \
    CAMLparam0(); \
    caml__frame.ntables = 2; \
    CAML__SET_ROOT_TABLE(caml__frame, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__frame, 1, &(y))

/** Opens a C stub root scope registering 3 `value` parameters. */
#define CAMLparam3(x, y, z) \
    CAMLparam0(); \
    caml__frame.ntables = 3; \
    CAML__SET_ROOT_TABLE(caml__frame, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__frame, 1, &(y)); \
    CAML__SET_ROOT_TABLE(caml__frame, 2, &(z))

/** Opens a C stub root scope registering 4 `value` parameters. */
#define CAMLparam4(x, y, z, w) \
    CAMLparam0(); \
    caml__frame.ntables = 4; \
    CAML__SET_ROOT_TABLE(caml__frame, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__frame, 1, &(y)); \
    CAML__SET_ROOT_TABLE(caml__frame, 2, &(z)); \
    CAML__SET_ROOT_TABLE(caml__frame, 3, &(w))

/** Opens a C stub root scope registering 5 `value` parameters. */
#define CAMLparam5(x, y, z, w, u) \
    CAMLparam0(); \
    caml__frame.ntables = 5; \
    CAML__SET_ROOT_TABLE(caml__frame, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__frame, 1, &(y)); \
    CAML__SET_ROOT_TABLE(caml__frame, 2, &(z)); \
    CAML__SET_ROOT_TABLE(caml__frame, 3, &(w)); \
    CAML__SET_ROOT_TABLE(caml__frame, 4, &(u))

/** Appends 1 additional `value` parameter to an active `CAMLparam*` scope. */
#define CAMLxparam1(x) \
    struct caml__roots_block caml__xframe_##x; \
    CAML__SET_ROOT_NEXT(caml__xframe_##x, *caml__roots_head); \
    caml__xframe_##x.ntables = 1; \
    caml__xframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 0, &(x)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__xframe_##x)

/** Appends 2 additional `value` parameters to an active `CAMLparam*` scope. */
#define CAMLxparam2(x, y) \
    struct caml__roots_block caml__xframe_##x; \
    CAML__SET_ROOT_NEXT(caml__xframe_##x, *caml__roots_head); \
    caml__xframe_##x.ntables = 2; \
    caml__xframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 1, &(y)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__xframe_##x)

/** Appends 3 additional `value` parameters to an active `CAMLparam*` scope. */
#define CAMLxparam3(x, y, z) \
    struct caml__roots_block caml__xframe_##x; \
    CAML__SET_ROOT_NEXT(caml__xframe_##x, *caml__roots_head); \
    caml__xframe_##x.ntables = 3; \
    caml__xframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 1, &(y)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 2, &(z)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__xframe_##x)

/** Appends 4 additional `value` parameters to an active `CAMLparam*` scope. */
#define CAMLxparam4(x, y, z, w) \
    struct caml__roots_block caml__xframe_##x; \
    CAML__SET_ROOT_NEXT(caml__xframe_##x, *caml__roots_head); \
    caml__xframe_##x.ntables = 4; \
    caml__xframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 1, &(y)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 2, &(z)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 3, &(w)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__xframe_##x)

/** Appends 5 additional `value` parameters to an active `CAMLparam*` scope. */
#define CAMLxparam5(x, y, z, w, u) \
    struct caml__roots_block caml__xframe_##x; \
    CAML__SET_ROOT_NEXT(caml__xframe_##x, *caml__roots_head); \
    caml__xframe_##x.ntables = 5; \
    caml__xframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 1, &(y)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 2, &(z)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 3, &(w)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 4, &(u)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__xframe_##x)

/** Opens a C stub root scope registering an existing `value` array `x[0..size)` (`size` elements). */
#define CAMLparamN(x, size) \
    CAMLparam0(); \
    caml__frame.ntables = ((size) > 0) ? 1 : 0; \
    caml__frame.nitems = (intnat)(size); \
    CAML__SET_ROOT_TABLE(caml__frame, 0, &((x)[0]))

/** Appends an existing `value` array `x[0..size)` to an active `CAMLparam*` scope. */
#define CAMLxparamN(x, size) \
    struct caml__roots_block caml__xnframe_##x; \
    CAML__SET_ROOT_NEXT(caml__xnframe_##x, *caml__roots_head); \
    caml__xnframe_##x.ntables = ((size) > 0) ? 1 : 0; \
    caml__xnframe_##x.nitems = (intnat)(size); \
    CAML__SET_ROOT_TABLE(caml__xnframe_##x, 0, &((x)[0])); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__xnframe_##x)

/** Declares and zero-initializes (`Val_unit`) 1 GC-rooted local `value` variable. */
#define CAMLlocal1(x) \
    value x = Val_unit; \
    struct caml__roots_block caml__lframe_##x; \
    CAML__SET_ROOT_NEXT(caml__lframe_##x, *caml__roots_head); \
    caml__lframe_##x.ntables = 1; \
    caml__lframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 0, &(x)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__lframe_##x)

/** Declares and roots 2 local `value` variables. */
#define CAMLlocal2(x, y) \
    value x = Val_unit, y = Val_unit; \
    struct caml__roots_block caml__lframe_##x; \
    CAML__SET_ROOT_NEXT(caml__lframe_##x, *caml__roots_head); \
    caml__lframe_##x.ntables = 2; \
    caml__lframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 1, &(y)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__lframe_##x)

/** Declares and roots 3 local `value` variables. */
#define CAMLlocal3(x, y, z) \
    value x = Val_unit, y = Val_unit, z = Val_unit; \
    struct caml__roots_block caml__lframe_##x; \
    CAML__SET_ROOT_NEXT(caml__lframe_##x, *caml__roots_head); \
    caml__lframe_##x.ntables = 3; \
    caml__lframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 1, &(y)); \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 2, &(z)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__lframe_##x)

/** Declares and roots 4 local `value` variables. */
#define CAMLlocal4(x, y, z, w) \
    value x = Val_unit, y = Val_unit, z = Val_unit, w = Val_unit; \
    struct caml__roots_block caml__lframe_##x; \
    CAML__SET_ROOT_NEXT(caml__lframe_##x, *caml__roots_head); \
    caml__lframe_##x.ntables = 4; \
    caml__lframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 1, &(y)); \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 2, &(z)); \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 3, &(w)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__lframe_##x)

/** Declares and roots 5 local `value` variables. */
#define CAMLlocal5(x, y, z, w, u) \
    value x = Val_unit, y = Val_unit, z = Val_unit, w = Val_unit, u = Val_unit; \
    struct caml__roots_block caml__lframe_##x; \
    CAML__SET_ROOT_NEXT(caml__lframe_##x, *caml__roots_head); \
    caml__lframe_##x.ntables = 5; \
    caml__lframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 1, &(y)); \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 2, &(z)); \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 3, &(w)); \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 4, &(u)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__lframe_##x)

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
        CAML__SET_ROOT_NEXT(caml__lnframe_##x, *caml__roots_head); \
        caml__lnframe_##x.ntables = 1; \
        caml__lnframe_##x.nitems = (intnat)(size); \
        CAML__SET_ROOT_TABLE(caml__lnframe_##x, 0, &(x[0])); \
        CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__lnframe_##x); \
    } while (0)

/** Restores the caller's `local_roots` pointer and returns from a `void` C stub. */
#define CAMLreturn0 \
    do { \
        CAML__STORE_ROOTS_HEAD(caml__roots_head, caml__frame.next); \
        return; \
    } while (0)

/** Restores the caller's `local_roots` pointer and returns a typed `result`. */
#define CAMLreturnT(type, result) \
    do { \
        type caml__temp_result = (result); \
        CAML__STORE_ROOTS_HEAD(caml__roots_head, caml__frame.next); \
        return caml__temp_result; \
    } while (0)

/** Restores the caller's `local_roots` pointer and returns OCaml `value` `result`. */
#define CAMLreturn(result) CAMLreturnT(value, (result))

/** Opaque pointer to an off-heap C runtime block allocated by `caml_stat_alloc*`. */
typedef void *caml_stat_block;

/**
 * @brief Allocates `sz` bytes on the off-heap C allocator, raising `Out_of_memory` on failure.
 * @param sz Requested byte count.
 * @return Non-null off-heap pointer.
 */
CAMLextern caml_stat_block caml_stat_alloc(mlsize_t sz);

/**
 * @brief Allocates `sz` bytes on the off-heap C allocator, returning `NULL` on failure.
 * @param sz Requested byte count.
 * @return Allocated off-heap pointer or `NULL`.
 */
CAMLextern caml_stat_block caml_stat_alloc_noexc(mlsize_t sz);

/**
 * @brief Releases an off-heap C block allocated by `caml_stat_alloc*` / `caml_stat_strdup`.
 * @param b Block pointer (`NULL` is a safe no-op).
 */
CAMLextern void caml_stat_free(caml_stat_block b);

/**
 * @brief Resizes off-heap C block `b` to `sz` bytes, raising `Out_of_memory` on failure.
 * @param b Existing block pointer (or `NULL`).
 * @param sz New byte count.
 * @return Resized off-heap pointer.
 */
CAMLextern caml_stat_block caml_stat_resize(caml_stat_block b, mlsize_t sz);

/**
 * @brief Resizes off-heap C block `b` to `sz` bytes, returning `NULL` on failure.
 * @param b Existing block pointer (or `NULL`).
 * @param sz New byte count.
 * @return Resized off-heap pointer or `NULL`.
 */
CAMLextern caml_stat_block caml_stat_resize_noexc(caml_stat_block b, mlsize_t sz);

/**
 * @brief Duplicates NUL-terminated C string `s` on the `caml_stat_*` allocator (`Out_of_memory` on failure).
 * @param s Source NUL-terminated C string.
 * @return Newly allocated NUL-terminated C string copy.
 */
CAMLextern char *caml_stat_strdup(const char *s);

#ifdef __cplusplus
}
#endif

#include <caml/domain_state.h>

#endif /* OLANG_CAML_MEMORY_H */
