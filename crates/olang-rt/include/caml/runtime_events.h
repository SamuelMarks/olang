// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- runtime_events.h - Clean-Room OCaml 5.5.2 Runtime Events C ABI ---===//
/**
 * @file runtime_events.h
 * @brief Shared-memory `Runtime_events` lifecycle controls and monotonic nanosecond timestamps.
 */

#ifndef OLANG_CAML_RUNTIME_EVENTS_H
#define OLANG_CAML_RUNTIME_EVENTS_H

#include <stdint.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Starts `Runtime_events` ring-buffer recording (`Runtime_events.start`).
 * @return `Val_unit`.
 */
CAMLextern value caml_runtime_events_start(void);

/**
 * @brief Pauses active `Runtime_events` emission (`Runtime_events.pause`).
 * @return `Val_unit`.
 */
CAMLextern value caml_runtime_events_pause(void);

/**
 * @brief Resumes paused `Runtime_events` emission (`Runtime_events.resume`).
 * @return `Val_unit`.
 */
CAMLextern value caml_runtime_events_resume(void);

/**
 * @brief Reports whether `Runtime_events` ring emission is currently active (`1` active, `0` inactive).
 * @return `1` when active and unpaused, `0` otherwise.
 */
CAMLextern int caml_runtime_events_are_active(void);

/**
 * @brief Reads the runtime's monotonic nanosecond clock used to timestamp ring events.
 * @return Monotonic timestamp in nanoseconds (`uint64_t`).
 */
CAMLextern uint64_t caml_runtime_events_current_timestamp(void);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_RUNTIME_EVENTS_H */
