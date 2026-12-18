// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- shared_heap.h - Clean-Room OCaml 5.5.2 Shared Major Heap ABI -----===//
/**
 * @file shared_heap.h
 * @brief Non-throwing shared major-heap allocation and off-heap dependent-memory pacing hooks.
 */

#ifndef OLANG_CAML_SHARED_HEAP_H
#define OLANG_CAML_SHARED_HEAP_H

#include <caml/gc.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Allocates a `wosize`-word block with `tag` in the shared major heap without raising on failure.
 * @param wosize Payload word count.
 * @param tag Block header tag (`0..=255`).
 * @return Allocated major-heap `value`, or `(value)0` (`NULL`) on invalid tag or out-of-memory.
 */
CAMLextern value caml_alloc_shr_noexc(mlsize_t wosize, tag_t tag);

/**
 * @brief Adjusts major-GC pacing proportional to off-heap resource consumption `res` against threshold `max`.
 * @param res Newly consumed off-heap resource units/bytes.
 * @param max Full-cycle threshold for off-heap resource units/bytes.
 */
CAMLextern void caml_adjust_gc_speed(mlsize_t res, mlsize_t max);

/**
 * @brief Credits `bsz` bytes of newly allocated dependent off-heap memory toward major-GC pacing.
 * @param bsz Off-heap byte count allocated by a custom block.
 */
CAMLextern void caml_alloc_dependent_memory(mlsize_t bsz);

/**
 * @brief Debits `bsz` bytes of released dependent off-heap memory from the domain's off-heap counter.
 * @param bsz Off-heap byte count freed by a custom block finalizer.
 */
CAMLextern void caml_free_dependent_memory(mlsize_t bsz);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_SHARED_HEAP_H */
