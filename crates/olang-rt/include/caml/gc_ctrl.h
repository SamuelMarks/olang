// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- gc_ctrl.h - Clean-Room OCaml 5.5.2 GC Control & Statistics ABI ---===//
/**
 * @file gc_ctrl.h
 * @brief Programmatic minor/major GC triggers, incremental slices, and `Gc.stat`/`Gc.set` primitives.
 */

#ifndef OLANG_CAML_GC_CTRL_H
#define OLANG_CAML_GC_CTRL_H

#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Promotes all live objects from the calling domain's minor arena (`Gc.minor`).
 * @param unit `Val_unit`.
 * @return `Val_unit`.
 */
CAMLextern value caml_gc_minor(value unit);

/**
 * @brief Completes the current major GC cycle across active domains (`Gc.major`).
 * @param unit `Val_unit`.
 * @return `Val_unit`.
 */
CAMLextern value caml_gc_major(value unit);

/**
 * @brief Runs a complete major GC cycle (`Gc.full_major`).
 * @param unit `Val_unit`.
 * @return `Val_unit`.
 */
CAMLextern value caml_gc_full_major(value unit);

/**
 * @brief Runs a full major GC + empty-slab reclamation pass (`Gc.compact`).
 * @param unit `Val_unit`.
 * @return `Val_unit`.
 */
CAMLextern value caml_gc_compaction(value unit);

/**
 * @brief Executes an incremental major GC slice with work budget `work` (`Gc.major_slice`).
 * @param work Tagged work budget (`<= 0` selects automatic pacing slice budget).
 * @return Tagged remaining budget (`Val_int(0)`).
 */
CAMLextern value caml_gc_major_slice(value work);

/**
 * @brief Returns `(minor_words, promoted_words, major_words)` float triple (`Gc.counters`).
 * @param unit `Val_unit`.
 * @return 3-field tuple of boxed `Double_tag` floats.
 */
CAMLextern value caml_gc_counters(value unit);

/**
 * @brief Allocates and returns a `Gc.stat` record (`Gc.stat`).
 * @param unit `Val_unit`.
 * @return 17-field `Gc.stat` record `value`.
 */
CAMLextern value caml_gc_stat(value unit);

/**
 * @brief Allocates and returns a `Gc.stat` record without forcing heap traversal (`Gc.quick_stat`).
 * @param unit `Val_unit`.
 * @return 17-field `Gc.stat` record `value`.
 */
CAMLextern value caml_gc_quick_stat(value unit);

/**
 * @brief Returns the active 11-field `Gc.control` parameter record (`Gc.get`).
 * @param unit `Val_unit`.
 * @return 11-field `Gc.control` record `value`.
 */
CAMLextern value caml_gc_get(value unit);

/**
 * @brief Applies updated `Gc.control` pacing/sizing parameters (`Gc.set`).
 * @param ctrl 11-field `Gc.control` record `value`.
 * @return `Val_unit`.
 */
CAMLextern value caml_gc_set(value ctrl);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_GC_CTRL_H */
