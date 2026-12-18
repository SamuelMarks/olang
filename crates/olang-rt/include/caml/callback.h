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

/** Encodes exception packet `v` as an uncaught-exception return (`LSB == 0b10`). */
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
/** Applies `closure` to 2 arguments `arg1`, `arg2`, catching uncaught exceptions. */
CAMLextern value caml_callback2_exn(value closure, value arg1, value arg2);
/** Applies `closure` to 3 arguments `arg1`, `arg2`, `arg3`, catching uncaught exceptions. */
CAMLextern value caml_callback3_exn(value closure, value arg1, value arg2, value arg3);
/** Applies `closure` to `narg` arguments in `args`, catching uncaught exceptions. */
CAMLextern value caml_callbackN_exn(value closure, int narg, value args[]);

/**
 * @brief Looks up a value or exception registered via OCaml `Callback.register name v`.
 * @param name NUL-terminated registration key.
 * @return Pointer to the GC-rooted `value` slot, or `NULL` if unregistered.
 */
CAMLextern const value *caml_named_value(const char *name);

/** Initializes the `olang-rt` runtime from `argv` and executes top-level module initializers. */
CAMLextern void caml_startup(char **argv);
/** Legacy alias for `caml_startup` accepting `argv`. */
CAMLextern void caml_main(char **argv);
/** Initializes the runtime from `argv`, returning normal `Val_unit` or `Make_exception_result(exn)`. */
CAMLextern value caml_startup_exn(char **argv);

/** Structured value-or-exception outcome returned by OCaml 5.3+ `caml_callback*_res` C APIs. */
typedef struct caml_result {
    /** Returned OCaml `value` when `is_exception == 0`, or raised exception packet when `is_exception != 0`. */
    value data;
    /** Non-zero (`1`) when `data` holds an uncaught OCaml exception packet, `0` on normal return. */
    int is_exception;
} caml_result;

/** Tests whether `caml_result` `res` carries an uncaught OCaml exception (`(res).is_exception != 0`). */
#define Caml_result_is_exception(res) ((res).is_exception != 0)
/** Extracts the underlying normal `value` or exception packet from `caml_result` `res`. */
#define Caml_result_value(res) ((res).data)

/** Constructs a normal-return `caml_result` wrapping OCaml `value` `v`. */
static inline caml_result Result_value(value v) {
    caml_result r;
    r.data = v;
    r.is_exception = 0;
    return r;
}

/** Constructs an exception-carrying `caml_result` wrapping exception packet `exn`. */
static inline caml_result Result_exception(value exn) {
    caml_result r;
    r.data = exn;
    r.is_exception = 1;
    return r;
}

/** Applies `closure` to `arg`, returning a structured `caml_result` without C stack unwinding. */
CAMLextern caml_result caml_callback_res(value closure, value arg);
/** Applies `closure` to `arg1`, `arg2`, returning a structured `caml_result`. */
CAMLextern caml_result caml_callback2_res(value closure, value arg1, value arg2);
/** Applies `closure` to `arg1`, `arg2`, `arg3`, returning a structured `caml_result`. */
CAMLextern caml_result caml_callback3_res(value closure, value arg1, value arg2, value arg3);
/** Applies `closure` to `narg` arguments in `args`, returning a structured `caml_result`. */
CAMLextern caml_result caml_callbackN_res(value closure, int narg, value args[]);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_CALLBACK_H */
