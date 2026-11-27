// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- callback.h - Clean-Room OCaml 5.5.2 Closure Callback C ABI ------===//
/**
 * @file callback.h
 * @brief C-to-OCaml closure invocation, exception-encoded callbacks, and `Callback.register` lookup.
 */

#ifndef OLANG_CAML_CALLBACK_H
#define OLANG_CAML_CALLBACK_H

#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Bitmask distinguishing an encoded uncaught-exception return (`LSB == 0b10`) from normal values. */
#define Make_exception_result(v) ((v) | (intnat)2)
/** Tests whether `v` returned by `caml_callback*_exn` encodes an uncaught exception. */
#define Is_exception_result(v) (((v) & (intnat)3) == (intnat)2)
/** Extracts the underlying OCaml exception packet from an `Is_exception_result(v)` word. */
#define Extract_exception(v) ((v) & ~(intnat)3)

/** Applies `closure` to 1 argument `arg` (unwinding on uncaught exception). */
CAMLextern value caml_callback(value closure, value arg);
/** Applies `closure` to 2 arguments `arg1`, `arg2`. */
CAMLextern value caml_callback2(value closure, value arg1, value arg2);
/** Applies `closure` to 3 arguments `arg1`, `arg2`, `arg3`. */
CAMLextern value caml_callback3(value closure, value arg1, value arg2, value arg3);
/** Applies `closure` to `narg` arguments stored in `args`. */
CAMLextern value caml_callbackN(value closure, int narg, value args[]);

/** Applies `closure` to `arg`, catching uncaught OCaml exceptions as `Is_exception_result`. */
CAMLextern value caml_callback_exn(value closure, value arg);
/** Applies `closure` to 2 arguments, catching uncaught exceptions. */
CAMLextern value caml_callback2_exn(value closure, value arg1, value arg2);
/** Applies `closure` to 3 arguments, catching uncaught exceptions. */
CAMLextern value caml_callback3_exn(value closure, value arg1, value arg2, value arg3);
/** Applies `closure` to `narg` arguments, catching uncaught exceptions. */
CAMLextern value caml_callbackN_exn(value closure, int narg, value args[]);

/**
 * @brief Looks up a value or exception registered via OCaml `Callback.register name v`.
 * @param name NUL-terminated registration key.
 * @return Pointer to the GC-rooted `value` slot, or `NULL` if unregistered.
 */
CAMLextern const value *caml_named_value(const char *name);

/** Initializes the `olang-rt` runtime and executes top-level module initializers. */
CAMLextern void caml_startup(char **argv);
/** Legacy alias for `caml_startup`. */
CAMLextern void caml_main(char **argv);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_CALLBACK_H */
