// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- minor_gc.h - Clean-Room OCaml 5.5.2 Minor Nursery & Barrier ABI --===//
/**
 * @file minor_gc.h
 * @brief Minor-heap allocation threshold (`Max_young_wosize`), minor collection triggers, and write barriers.
 */

#ifndef OLANG_CAML_MINOR_GC_H
#define OLANG_CAML_MINOR_GC_H

#include <caml/domain_state.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Maximum payload word count eligible for minor-nursery bump allocation (`256` words = `2 KiB`). */
#define Max_young_wosize 256

/**
 * @brief Synchronously promotes all live blocks from the calling domain's minor nursery.
 */
CAMLextern void caml_minor_collection(void);

/**
 * @brief Polls pending signals/GC interrupts while keeping `v` rooted across any triggered minor GC.
 * @param v Live OCaml `value` preserved and returned after polling.
 * @return Updated `v` after any minor promotion.
 */
CAMLextern value caml_check_urgent_gc(value v);

/**
 * @brief Slow-path minor-nursery refill and allocation helper called when `young_ptr` crosses `young_limit`.
 * @param dom_st Active `struct caml_domain_state *` for the calling domain.
 * @param wosize Requested payload word count (`1..=Max_young_wosize`).
 * @param flags Allocation dispatch flags (`0` for standard `caml_alloc_small`).
 */
CAMLextern void caml_alloc_small_dispatch(
    struct caml_domain_state *dom_st,
    intnat wosize,
    int flags
);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_MINOR_GC_H */
