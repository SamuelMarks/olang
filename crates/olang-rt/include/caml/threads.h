// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- threads.h - Clean-Room OCaml 5.5.2 Domain & Blocking Section ABI ===//
/**
 * @file threads.h
 * @brief Runtime lock release/acquisition hooks for blocking C calls and foreign OS threads.
 */

#ifndef OLANG_CAML_THREADS_H
#define OLANG_CAML_THREADS_H

#include <caml/domain_state.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Releases the current domain's mutator lock before entering a potentially blocking C syscall. */
CAMLextern void caml_release_runtime_system(void);
/** Re-acquires the current domain's mutator lock (cooperating with any active STW GC handshake). */
CAMLextern void caml_acquire_runtime_system(void);

/** Legacy alias for `caml_release_runtime_system`. */
CAMLextern void caml_enter_blocking_section(void);
/** Legacy alias for `caml_acquire_runtime_system`. */
CAMLextern void caml_leave_blocking_section(void);

/** Registers a foreign C thread with the current OCaml domain (`1` on success, `0` on failure). */
CAMLextern int caml_c_thread_register(void);
/** Unregisters a foreign C thread previously attached via `caml_c_thread_register`. */
CAMLextern int caml_c_thread_unregister(void);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_THREADS_H */
