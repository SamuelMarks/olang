// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- memory.h - Clean-Room OCaml 5.5.2 GC Root & Write-Barrier ABI ---===//
/**
 * @file memory.h
 * @brief Shadow-stack GC root registration (`CAMLparam*`/`CAMLlocal*`/`CAMLreturn*`) and `Store_field`.
 */

#ifndef OLANG_CAML_MEMORY_H
#define OLANG_CAML_MEMORY_H

#include <stdarg.h>
#include <caml/domain_state.h>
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

/**
 * @brief Registers a generational global C `value *` root scanned during minor GC only when modified to young.
 * @param r Non-null pointer to a long-lived `value` variable.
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

/** Stores `val` into mutable/initialized `Field(block, offset)` via the generational write barrier. */
#define Store_field(block, offset, val) caml_modify(&Field((block), (offset)), (val))

/** Opens a zero-call C stub root scope by snapshotting `Caml_state->local_roots` (`boxroot`-compatible). */
#define CAMLparam0() \
    struct caml__roots_block **caml__roots_head = &(Caml_state->local_roots); \
    struct caml__roots_block *caml__frame = *caml__roots_head; \
    (void)caml__frame

/** Appends 1 additional `value` parameter (`x`) to an active `CAMLparam*` scope. */
#define CAMLxparam1(x) \
    struct caml__roots_block caml__xframe_##x; \
    CAML__SET_ROOT_NEXT(caml__xframe_##x, *caml__roots_head); \
    caml__xframe_##x.ntables = 1; \
    caml__xframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 0, &(x)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__xframe_##x)

/** Appends 2 additional `value` parameters (`x`, `y`) to an active `CAMLparam*` scope. */
#define CAMLxparam2(x, y) \
    struct caml__roots_block caml__xframe_##x; \
    CAML__SET_ROOT_NEXT(caml__xframe_##x, *caml__roots_head); \
    caml__xframe_##x.ntables = 2; \
    caml__xframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 1, &(y)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__xframe_##x)

/** Appends 3 additional `value` parameters (`x`, `y`, `z`) to an active `CAMLparam*` scope. */
#define CAMLxparam3(x, y, z) \
    struct caml__roots_block caml__xframe_##x; \
    CAML__SET_ROOT_NEXT(caml__xframe_##x, *caml__roots_head); \
    caml__xframe_##x.ntables = 3; \
    caml__xframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 1, &(y)); \
    CAML__SET_ROOT_TABLE(caml__xframe_##x, 2, &(z)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__xframe_##x)

/** Appends 4 additional `value` parameters (`x`, `y`, `z`, `w`) to an active `CAMLparam*` scope. */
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

/** Appends 5 additional `value` parameters (`x`, `y`, `z`, `w`, `u`) to an active `CAMLparam*` scope. */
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

/** Appends an existing `value` array `x[0..size)` to an active `CAMLparam*` scope. */
#define CAMLxparamN(x, size) \
    struct caml__roots_block caml__xnframe_##x; \
    CAML__SET_ROOT_NEXT(caml__xnframe_##x, *caml__roots_head); \
    caml__xnframe_##x.ntables = ((size) > 0) ? 1 : 0; \
    caml__xnframe_##x.nitems = (intnat)(size); \
    CAML__SET_ROOT_TABLE(caml__xnframe_##x, 0, &((x)[0])); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__xnframe_##x)

/** Opens a C stub root scope registering 1 `value` parameter (`x`). */
#define CAMLparam1(x) \
    CAMLparam0(); \
    CAMLxparam1(x)

/** Opens a C stub root scope registering 2 `value` parameters (`x`, `y`). */
#define CAMLparam2(x, y) \
    CAMLparam0(); \
    CAMLxparam2(x, y)

/** Opens a C stub root scope registering 3 `value` parameters (`x`, `y`, `z`). */
#define CAMLparam3(x, y, z) \
    CAMLparam0(); \
    CAMLxparam3(x, y, z)

/** Opens a C stub root scope registering 4 `value` parameters (`x`, `y`, `z`, `w`). */
#define CAMLparam4(x, y, z, w) \
    CAMLparam0(); \
    CAMLxparam4(x, y, z, w)

/** Opens a C stub root scope registering 5 `value` parameters (`x`, `y`, `z`, `w`, `u`). */
#define CAMLparam5(x, y, z, w, u) \
    CAMLparam0(); \
    CAMLxparam5(x, y, z, w, u)

/** Opens a C stub root scope registering an existing `value` array `x[0..size)` (`size` elements). */
#define CAMLparamN(x, size) \
    CAMLparam0(); \
    CAMLxparamN(x, size)

/** Declares and zero-initializes (`Val_unit`) 1 GC-rooted local `value` variable (`x`). */
#define CAMLlocal1(x) \
    value x = Val_unit; \
    struct caml__roots_block caml__lframe_##x; \
    CAML__SET_ROOT_NEXT(caml__lframe_##x, *caml__roots_head); \
    caml__lframe_##x.ntables = 1; \
    caml__lframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 0, &(x)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__lframe_##x)

/** Declares and roots 2 local `value` variables (`x`, `y`). */
#define CAMLlocal2(x, y) \
    value x = Val_unit, y = Val_unit; \
    struct caml__roots_block caml__lframe_##x; \
    CAML__SET_ROOT_NEXT(caml__lframe_##x, *caml__roots_head); \
    caml__lframe_##x.ntables = 2; \
    caml__lframe_##x.nitems = 1; \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 0, &(x)); \
    CAML__SET_ROOT_TABLE(caml__lframe_##x, 1, &(y)); \
    CAML__STORE_ROOTS_HEAD(caml__roots_head, &caml__lframe_##x)

/** Declares and roots 3 local `value` variables (`x`, `y`, `z`). */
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

/** Declares and roots 4 local `value` variables (`x`, `y`, `z`, `w`). */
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

/** Declares and roots 5 local `value` variables (`x`, `y`, `z`, `w`, `u`). */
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

/** Restores `Caml_state->local_roots` to `caml__frame` without returning from the enclosing C function (`CAMLdrop`). */
#define CAMLdrop CAML__STORE_ROOTS_HEAD(caml__roots_head, caml__frame)

/** Restores the caller's `local_roots` pointer and returns from a `void` C stub. */
#define CAMLreturn0 \
    do { \
        CAMLdrop; \
        return; \
    } while (0)

/** Restores the caller's `local_roots` pointer and returns `result` of C type `type`. */
#define CAMLreturnT(type, result) \
    do { \
        type caml__temp_result = (result); \
        CAMLdrop; \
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
 * @brief Allocates zero-initialized `num * size` off-heap bytes without raising, returning `NULL` on overflow/OOM.
 * @param num Element count.
 * @param size Element byte size.
 * @return Zeroed off-heap pointer or `NULL`.
 */
CAMLextern caml_stat_block caml_stat_calloc_noexc(mlsize_t num, mlsize_t size);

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

/**
 * @brief Duplicates NUL-terminated C string `s` on the `caml_stat_*` allocator without raising (`NULL` on OOM).
 * @param s Source NUL-terminated C string (`NULL` returns `NULL`).
 * @return Newly allocated NUL-terminated C string copy or `NULL`.
 */
CAMLextern char *caml_stat_strdup_noexc(const char *s);

/**
 * @brief Concatenates `nargs` NUL-terminated strings in `strs` into a single `caml_stat_alloc` buffer.
 * @param nargs Number of strings (`>= 0`).
 * @param strs Array of `nargs` `const char *` pointers (`NULL` entries treated as `""`).
 * @return Newly allocated NUL-terminated concatenated string freeable with `caml_stat_free`.
 */
CAMLextern char *caml_stat_strconcat_array(int nargs, const char *const *strs);

/**
 * @brief Variadic `<caml/memory.h>` string concatenator joining `nargs` `const char *` arguments onto `caml_stat_alloc`.
 * @param nargs Number of variadic `const char *` arguments (`>= 0`).
 * @return Newly allocated NUL-terminated C string freeable with `caml_stat_free`.
 */
static inline char *caml_stat_strconcat(int nargs, ...) {
    const char *stack_ptrs[16];
    const char **ptrs;
    va_list ap;
    int i;
    char *out;
    if (nargs <= 0) {
        return caml_stat_strconcat_array(0, NULL);
    }
    if (nargs <= 16) {
        ptrs = stack_ptrs;
    } else {
        ptrs = (const char **)caml_stat_alloc((mlsize_t)nargs * (mlsize_t)sizeof(const char *));
    }
    va_start(ap, nargs);
    for (i = 0; i < nargs; ++i) {
        ptrs[i] = va_arg(ap, const char *);
    }
    va_end(ap);
    out = caml_stat_strconcat_array(nargs, ptrs);
    if (ptrs != stack_ptrs) {
        caml_stat_free((caml_stat_block)ptrs);
    }
    return out;
}

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_MEMORY_H */
