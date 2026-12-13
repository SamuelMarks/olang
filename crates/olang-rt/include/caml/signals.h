// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- signals.h - Clean-Room OCaml 5.5.2 Blocking Sections & Signals ---===//
/**
 * @file signals.h
 * @brief Runtime lock release/acquisition (`caml_enter_blocking_section`) and async signal polling.
 */

#ifndef OLANG_CAML_SIGNALS_H
#define OLANG_CAML_SIGNALS_H

#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Enters a blocking C section, allowing concurrent domains to perform STW/Major GC.
 */
CAMLextern void caml_enter_blocking_section(void);

/**
 * @brief Exits a blocking C section and re-acquires mutator participation on the calling domain.
 */
CAMLextern void caml_leave_blocking_section(void);

/**
 * @brief Alias for `caml_enter_blocking_section` (`<caml/threads.h>`).
 */
CAMLextern void caml_release_runtime_system(void);

/**
 * @brief Alias for `caml_leave_blocking_section` (`<caml/threads.h>`).
 */
CAMLextern void caml_acquire_runtime_system(void);

/**
 * @brief Records POSIX/OCaml signal `signal_number` in the lock-free pending signal mask.
 * @param signal_number Signal number to enqueue for safepoint delivery.
 */
CAMLextern void caml_record_signal(int signal_number);

/**
 * @brief Arms the calling domain's `young_limit` interrupt so pending async actions run at the next safepoint.
 */
CAMLextern void caml_set_action_pending(void);

/**
 * @brief Polls and delivers any pending asynchronous OCaml signal callbacks on the calling domain.
 * @return `Val_unit`.
 */
CAMLextern value caml_process_pending_signals(void);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_SIGNALS_H */
