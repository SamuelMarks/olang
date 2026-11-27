// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- domain_state.h - Clean-Room OCaml 5.5.2 Domain State Layout ---===//
/**
 * @file domain_state.h
 * @brief Exact pointer offsets and fields of `caml_domain_state` lowered by `olang-lower-oml`.
 */

#ifndef OLANG_CAML_DOMAIN_STATE_H
#define OLANG_CAML_DOMAIN_STATE_H

#include <caml/memory.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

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
    /** Offset `8`: Lower allocation bound (`young_start` normally, `UINT64_MAX` on STW interrupt). */
    volatile uintnat young_limit;
    /** Offset `16`: Lowest word address of the domain's minor heap arena. */
    uintnat *young_start;
    /** Offset `24`: One-past-end word address of the domain's minor heap arena. */
    uintnat *young_end;
    /** Offset `32`: Active continuation fiber stack descriptor pointer. */
    void *current_stack;
    /** Offset `40`: Saved C call-stack descriptor across OCaml-to-C transitions. */
    void *c_stack;
    /** Offset `48`: Top exception trap / C `caml_callback*_exn` handler frame pointer. */
    void *exn_handler;
    /** Offset `56`: Per-domain `Domain.DLS` storage array root word. */
    value dls_root;
    /** Offset `64`: Major-to-minor generational `caml_modify` remembered-set buffer pointer. */
    void *remembered_set;
    /** Offset `72`: Head of the `CAMLparam*` / `CAMLlocal*` shadow-stack root chain. */
    struct caml__roots_block *local_roots;
    /** Offset `80`: Unique non-negative integer identifier of this domain (`0` for main domain). */
    uintnat domain_id;
};

/**
 * @brief Returns a pointer to the calling OS thread's active `caml_domain_state`.
 * @return Non-null `struct caml_domain_state *` (lazily attaching the main domain if needed).
 */
CAMLextern struct caml_domain_state *caml_domain_state_ptr(void);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_DOMAIN_STATE_H */
