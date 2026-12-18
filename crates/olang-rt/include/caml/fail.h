// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- fail.h - Clean-Room OCaml 5.5.2 Exception Raising C ABI ---------===//
/**
 * @file fail.h
 * @brief C FFI exception raising routines for standard and user-defined OCaml exceptions.
 */

#ifndef OLANG_CAML_FAIL_H
#define OLANG_CAML_FAIL_H

#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
/** Non-returning function attribute for ISO C11 and later. */
#define OLANG_NORETURN _Noreturn
#elif defined(_MSC_VER)
/** Non-returning function attribute for MSVC `cl.exe` in C and C++ modes. */
#define OLANG_NORETURN __declspec(noreturn)
#elif defined(__GNUC__) || defined(__clang__)
/** Non-returning function attribute for GCC and Clang. */
#define OLANG_NORETURN __attribute__((noreturn))
#else
/** Fallback empty non-returning function attribute. */
#define OLANG_NORETURN
#endif

#ifndef CAMLnoreturn
/** Unified `<caml/fail.h>` non-returning function attribute alias (`CAMLnoreturn`). */
#define CAMLnoreturn OLANG_NORETURN
#endif

/** Raises an arbitrary pre-constructed OCaml exception packet `bucket`. */
CAMLextern OLANG_NORETURN void caml_raise(value bucket);
/** Raises a nullary exception constructor `tag`. */
CAMLextern OLANG_NORETURN void caml_raise_constant(value tag);
/** Raises a unary exception constructor `tag` carrying `arg`. */
CAMLextern OLANG_NORETURN void caml_raise_with_arg(value tag, value arg);
/** Raises an `nargs`-argument exception constructor `tag` carrying `arg[0..nargs)`. */
CAMLextern OLANG_NORETURN void caml_raise_with_args(value tag, int nargs, value arg[]);
/** Raises a unary exception constructor `tag` carrying a fresh OCaml string copied from `msg`. */
CAMLextern OLANG_NORETURN void caml_raise_with_string(value tag, const char *msg);
/** Raises `Failure msg`. */
CAMLextern OLANG_NORETURN void caml_failwith(const char *msg);
/** Raises `Invalid_argument msg`. */
CAMLextern OLANG_NORETURN void caml_invalid_argument(const char *msg);
/** Raises `Out_of_memory`. */
CAMLextern OLANG_NORETURN void caml_raise_out_of_memory(void);
/** Raises `Stack_overflow`. */
CAMLextern OLANG_NORETURN void caml_raise_stack_overflow(void);
/** Raises `Sys_error msg`. */
CAMLextern OLANG_NORETURN void caml_raise_sys_error(value msg);
/** Raises `End_of_file`. */
CAMLextern OLANG_NORETURN void caml_raise_end_of_file(void);
/** Raises `Division_by_zero`. */
CAMLextern OLANG_NORETURN void caml_raise_zero_divide(void);
/** Raises `Not_found`. */
CAMLextern OLANG_NORETURN void caml_raise_not_found(void);
/** Raises `Invalid_argument "index out of bounds"`. */
CAMLextern OLANG_NORETURN void caml_array_bound_error(void);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_FAIL_H */
