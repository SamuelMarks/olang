// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- memprof.h - Clean-Room OCaml 5.5.2 Statistical Memory Profiler ---===//
/**
 * @file memprof.h
 * @brief Per-domain Bernoulli statistical allocation profiler (`Gc.Memprof`) C ABI declarations.
 */

#ifndef OLANG_CAML_MEMPROF_H
#define OLANG_CAML_MEMPROF_H

#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Starts statistical allocation sampling on the calling domain (`Gc.Memprof.start`).
 * @param rate Boxed `Double_tag` sampling rate per word in `[0.0, 1.0]`.
 * @param callstack_size Tagged `int` maximum callstack capture depth (`>= 0`).
 * @param tracker 3-field `(alloc_minor, alloc_major, promote, dealloc_minor, dealloc_major)` tracker record.
 * @return Opaque `Gc.Memprof.t` profile handle `value`.
 */
CAMLextern value caml_memprof_start(value rate, value callstack_size, value tracker);

/**
 * @brief Stops the active `Gc.Memprof` profile on the calling domain (`Gc.Memprof.stop`).
 * @param unit `Val_unit`.
 * @return `Val_unit`.
 */
CAMLextern value caml_memprof_stop(value unit);

/**
 * @brief Discards all pending callbacks for a stopped `Gc.Memprof.t` handle (`Gc.Memprof.discard`).
 * @param profile Stopped `Gc.Memprof.t` handle `value`.
 * @return `Val_unit`.
 */
CAMLextern value caml_memprof_discard(value profile);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_MEMPROF_H */
