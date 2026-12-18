// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- major_gc.h - Clean-Room OCaml 5.5.2 Concurrent Major GC ABI ------===//
/**
 * @file major_gc.h
 * @brief Concurrent SATB major-GC phase constants, slice drivers, and shade/darken hooks.
 */

#ifndef OLANG_CAML_MAJOR_GC_H
#define OLANG_CAML_MAJOR_GC_H

#include <caml/gc.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Major GC cycle phase: idle between cycles (`0`). */
#define Phase_idle 0
/** Major GC cycle phase: concurrent SATB marking active (`1`). */
#define Phase_marking 1
/** Major GC cycle phase: per-domain BiBOP bitmap sweeping active (`2`). */
#define Phase_sweeping 2
/** Major GC cycle phase: evacuating BiBOP slab compaction active (`3`). */
#define Phase_compacting 3

/**
 * @brief Advances the major GC by `howmuch` work units (`0` uses automatic mutator pacing).
 * @param howmuch Requested work budget (`<= 0` for automatic pacing).
 * @return Computed slice work budget (`intnat`).
 */
CAMLextern intnat caml_major_collection_slice(intnat howmuch);

/**
 * @brief Drives the active major GC cycle (`mark` + `ephemeron` + `sweep`) to completion.
 */
CAMLextern void caml_finish_major_cycle(void);

/**
 * @brief Shades/darkens `v` during an active SATB major-marking phase (`scanning_action`-compatible).
 * @param state Ignored opaque scanning state (`NULL` allowed).
 * @param v Live OCaml `value` to shade if pointing into the major heap.
 * @param ignored Optional slot address (`NULL` allowed).
 */
CAMLextern void caml_darken(void *state, value v, volatile value *ignored);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_MAJOR_GC_H */
