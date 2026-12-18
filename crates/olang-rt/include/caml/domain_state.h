// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- domain_state.h - Clean-Room OCaml 5.5.2 Domain State Layout ---===//
/**
 * @file domain_state.h
 * @brief Exact pointer offsets and fields of `caml_domain_state` lowered by `olang-lower-oml`.
 */

#ifndef OLANG_CAML_DOMAIN_STATE_H
#define OLANG_CAML_DOMAIN_STATE_H

#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Forward declaration of `<caml/memory.h>` local shadow-stack root frame node. */
struct caml__roots_block;

/** Sentinel `young_limit` value (`UINT64_MAX`) signaling a pending STW or minor-GC interrupt. */
#define OLANG_STW_INTERRUPT_LIMIT (~(uintnat)0)

/**
 * @brief Per-domain execution state structure (`#[repr(C)] CamlDomainState` in `olang-rt`).
 *
 * Byte offsets `0..80` match the SSA GEP offsets lowered by `olang-lower-oml`.
 */
struct caml_domain_state {
    /** Offset `0`: Bump-allocation cursor moving downward from `young_end` toward `young_start`. */
    uintnat *young_ptr;
#if defined(__wasm32__)
    /** Little-endian high 32-bit zero-extension padding aligning `young_ptr` to `AbiPtr64` (`8` bytes). */
    uint32_t _pad_young_ptr;
#endif
    /** Offset `8`: Lower allocation bound (`young_start` normally, `UINT64_MAX` on STW interrupt). */
    volatile uintnat young_limit;
    /** Offset `16`: Lowest word address of the domain's minor heap arena. */
    uintnat *young_start;
#if defined(__wasm32__)
    /** Little-endian high 32-bit zero-extension padding aligning `young_start` to `AbiPtr64` (`8` bytes). */
    uint32_t _pad_young_start;
#endif
    /** Offset `24`: One-past-end word address of the domain's minor heap arena. */
    uintnat *young_end;
#if defined(__wasm32__)
    /** Little-endian high 32-bit zero-extension padding aligning `young_end` to `AbiPtr64` (`8` bytes). */
    uint32_t _pad_young_end;
#endif
    /** Offset `32`: Active continuation fiber stack descriptor pointer. */
    void *current_stack;
#if defined(__wasm32__)
    /** Little-endian high 32-bit zero-extension padding aligning `current_stack` to `AbiPtr64` (`8` bytes). */
    uint32_t _pad_current_stack;
#endif
    /** Offset `40`: Saved C call-stack descriptor across OCaml-to-C transitions. */
    void *c_stack;
#if defined(__wasm32__)
    /** Little-endian high 32-bit zero-extension padding aligning `c_stack` to `AbiPtr64` (`8` bytes). */
    uint32_t _pad_c_stack;
#endif
    /** Offset `48`: Top exception trap / C `caml_callback*_exn` handler frame pointer. */
    void *exn_handler;
#if defined(__wasm32__)
    /** Little-endian high 32-bit zero-extension padding aligning `exn_handler` to `AbiPtr64` (`8` bytes). */
    uint32_t _pad_exn_handler;
#endif
    /** Offset `56`: Per-domain `Domain.DLS` storage array root word. */
    value dls_root;
    /** Offset `64`: Major-to-minor generational `caml_modify` remembered-set buffer pointer. */
    void *remembered_set;
#if defined(__wasm32__)
    /** Little-endian high 32-bit zero-extension padding aligning `remembered_set` to `AbiPtr64` (`8` bytes). */
    uint32_t _pad_remembered_set;
#endif
    /** Offset `72`: Head of the `CAMLparam*` / `CAMLlocal*` shadow-stack root chain. */
    struct caml__roots_block *local_roots;
#if defined(__wasm32__)
    /** Little-endian high 32-bit zero-extension padding aligning `local_roots` to `AbiPtr64` (`8` bytes). */
    uint32_t _pad_local_roots;
#endif
    /** Offset `80`: Unique non-negative integer identifier of this domain (`0` for main domain). */
    uintnat domain_id;
    /** Offset `88`: Dense reusable domain slot index in `0..Max_domains - 1` (`boxroot` compatibility). */
    uintnat domain_index;
};

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && (defined(__wasm__) || INTPTR_MAX == INT64_MAX)
_Static_assert(offsetof(struct caml_domain_state, young_ptr) == 0, "OFFSET_YOUNG_PTR == 0");
_Static_assert(offsetof(struct caml_domain_state, young_limit) == 8, "OFFSET_YOUNG_LIMIT == 8");
_Static_assert(offsetof(struct caml_domain_state, young_start) == 16, "OFFSET_YOUNG_START == 16");
_Static_assert(offsetof(struct caml_domain_state, young_end) == 24, "OFFSET_YOUNG_END == 24");
_Static_assert(offsetof(struct caml_domain_state, current_stack) == 32, "OFFSET_CURRENT_STACK == 32");
_Static_assert(offsetof(struct caml_domain_state, c_stack) == 40, "OFFSET_C_STACK == 40");
_Static_assert(offsetof(struct caml_domain_state, exn_handler) == 48, "OFFSET_EXN_HANDLER == 48");
_Static_assert(offsetof(struct caml_domain_state, dls_root) == 56, "OFFSET_DLS_ROOT == 56");
_Static_assert(offsetof(struct caml_domain_state, remembered_set) == 64, "OFFSET_REMEMBERED_SET == 64");
_Static_assert(offsetof(struct caml_domain_state, local_roots) == 72, "OFFSET_LOCAL_ROOTS == 72");
_Static_assert(offsetof(struct caml_domain_state, domain_id) == 80, "OFFSET_DOMAIN_ID == 80");
_Static_assert(offsetof(struct caml_domain_state, domain_index) == 88, "OFFSET_DOMAIN_INDEX == 88");
#endif

/**
 * @brief Returns a pointer to the calling OS thread's active `caml_domain_state`.
 * @return Non-null `struct caml_domain_state *` (lazily attaching the main domain if needed).
 */
CAMLextern struct caml_domain_state *caml_domain_state_ptr(void);

/**
 * @brief Returns the calling OS thread's `caml_domain_state *`, or `NULL` on unattached foreign C threads.
 * @return Active `struct caml_domain_state *` or `NULL` without lazily attaching a domain.
 */
CAMLextern struct caml_domain_state *caml_domain_state_opt_ptr(void);

/** Evaluates to the calling OS thread's active `struct caml_domain_state *` pointer. */
#define Caml_state (caml_domain_state_ptr())

/** Evaluates to the calling OS thread's `struct caml_domain_state *`, or `NULL` if unattached (`boxroot`). */
#define Caml_state_opt (caml_domain_state_opt_ptr())

/** Accesses `field` on the calling OS thread's active `Caml_state`. */
#define Caml_state_field(field) (Caml_state->field)

/** Tests whether `v` is a heap block residing in the calling domain's minor (`young`) arena. */
#define Is_young(v) \
    (Is_block(v) && \
     (const uintnat *)(uintptr_t)(v) >= (const uintnat *)Caml_state->young_start && \
     (const uintnat *)(uintptr_t)(v) < (const uintnat *)Caml_state->young_end)

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_DOMAIN_STATE_H */
