// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- printexc.h - Clean-Room OCaml 5.5.2 Exception & Backtrace ABI ----===//
/**
 * @file printexc.h
 * @brief Exception backtrace recording, call-stack capture, and status queries.
 */

#ifndef OLANG_CAML_PRINTEXC_H
#define OLANG_CAML_PRINTEXC_H

#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Enables (`Val_true`) or disables (`Val_false`) automatic exception backtrace capture.
 * @param flag Tagged boolean `Val_true` or `Val_false`.
 * @return `Val_unit`.
 */
CAMLextern value caml_record_backtrace(value flag);

/**
 * @brief Queries whether automatic exception backtrace recording is enabled.
 * @param unit `Val_unit`.
 * @return `Val_true` if enabled, else `Val_false`.
 */
CAMLextern value caml_backtrace_status(value unit);

/**
 * @brief Returns a snapshot of the calling domain's most recently captured raw exception backtrace.
 * @param unit `Val_unit`.
 * @return OCaml `raw_backtrace` array of tagged return-PC slots.
 */
CAMLextern value caml_get_exception_raw_backtrace(value unit);

/**
 * @brief Captures up to `Long_val(max_frames)` active call-stack return PCs from the calling thread/fiber.
 * @param max_frames Tagged maximum frame depth.
 * @return OCaml `raw_backtrace` array of tagged return-PC slots.
 */
CAMLextern value caml_get_current_callstack(value max_frames);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_PRINTEXC_H */
