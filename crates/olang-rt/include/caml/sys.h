// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- sys.h - Clean-Room OCaml 5.5.2 System, Argv & Exit C ABI ---------===//
/**
 * @file sys.h
 * @brief Process exit, `Sys.argv` / `Sys.getenv` accessors, and `Sys_error` C FFI helpers.
 */

#ifndef OLANG_CAML_SYS_H
#define OLANG_CAML_SYS_H

#include <caml/misc.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Sentinel `Val_int(0)` argument passed to `caml_sys_error` when no filename argument applies. */
#define NO_ARG Val_int(0)

/**
 * @brief Raises `Sys_error` formatted with `errno` message and optional `arg` filename (`NO_ARG` if none).
 * @param arg Optional OCaml `String_tag` path or `NO_ARG`.
 */
CAMLextern CAMLnoreturn_start void caml_sys_error(value arg) CAMLnoreturn_end;

/**
 * @brief Terminates the OCaml program with exit status `retcode_v` (`Sys.exit`).
 * @param retcode_v Tagged OCaml `int` exit code.
 */
CAMLextern CAMLnoreturn_start void caml_sys_exit(value retcode_v) CAMLnoreturn_end;

/**
 * @brief Returns `(executable_name, argv_string_array)` recorded at `caml_startup` / `olang_rt_run_main`.
 * @param unit `Val_unit`.
 * @return 2-element tuple `(exe_string, argv_array)`.
 */
CAMLextern value caml_sys_get_argv(value unit);

/**
 * @brief Looks up process environment variable `var_name` (`Sys.getenv`, raising `Not_found` if absent).
 * @param var_name OCaml `String_tag` environment key.
 * @return Newly allocated OCaml `string` value.
 */
CAMLextern value caml_sys_getenv(value var_name);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_SYS_H */
