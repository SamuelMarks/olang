// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- unixsupport.h - Clean-Room OCaml 5.5.2 Unix File Descriptor ABI --===//
/**
 * @file unixsupport.h
 * @brief Portable `Unix.file_descr` conversions and I/O staging buffer constants.
 */

#ifndef OLANG_CAML_UNIXSUPPORT_H
#define OLANG_CAML_UNIXSUPPORT_H

#include <caml/alloc.h>
#include <caml/fail.h>
#include <caml/misc.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Empty string sentinel used when an optional `Unix.Unix_error` argument is absent (`""`). */
#define Nothing ((value)0)

/** Staging buffer byte size used across blocking `Unix` read/write C stubs (`65536` bytes). */
#define UNIX_BUFFER_SIZE 65536

#if defined(_WIN32)
/** Encodes integer/handle descriptor `fd` into an OCaml `Unix.file_descr` `value`. */
#define Val_fd(fd) Val_long((intnat)(fd))
/** Extracts the integer/handle descriptor from an OCaml `Unix.file_descr` `value`. */
#define Fd_val(v) ((intnat)Long_val(v))
#else
/** Encodes POSIX `int` file descriptor `fd` into an OCaml `Unix.file_descr` `value`. */
#define Val_fd(fd) Val_int((int)(fd))
/** Extracts POSIX `int` file descriptor from an OCaml `Unix.file_descr` `value`. */
#define Fd_val(v) Int_val(v)
#endif

/**
 * @brief Raises `Sys_error` with message `cmdname` as a portable C stub error helper.
 * @param cmdname NUL-terminated system-call or error description.
 */
static inline CAMLnoreturn_start void olang_unix_sys_error(const char *cmdname) CAMLnoreturn_end;
static inline void olang_unix_sys_error(const char *cmdname) {
    caml_raise_sys_error(caml_copy_string(cmdname != NULL ? cmdname : "unix error"));
}

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_UNIXSUPPORT_H */
