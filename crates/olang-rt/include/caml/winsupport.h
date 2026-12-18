// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- winsupport.h - Clean-Room OCaml 5.5.2 Windows UTF-16 & Error ABI -===//
/**
 * @file winsupport.h
 * @brief UTF-8 <-> UTF-16 (`uint16_t` / `wchar_t`) conversions and Win32 error-code mapping helpers.
 */

#ifndef OLANG_CAML_WINSUPPORT_H
#define OLANG_CAML_WINSUPPORT_H

#include <stdint.h>
#include <wchar.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Portable 16-bit code-unit alias matching Win32 `WCHAR` across POSIX and Windows hosts. */
typedef uint16_t caml_wchar_u16;

/**
 * @brief Transcodes NUL-terminated UTF-8 C string `s` into a `caml_stat_alloc`-allocated NUL-terminated UTF-16 buffer.
 * @param s NUL-terminated UTF-8 string (`NULL` encodes `""`).
 * @return Newly allocated UTF-16 buffer freeable via `caml_stat_free`.
 */
CAMLextern caml_wchar_u16 *caml_stat_strdup_to_utf16(const char *s);

/**
 * @brief Transcodes NUL-terminated UTF-16 buffer `ws` into a freshly allocated UTF-8 OCaml `string`.
 * @param ws NUL-terminated UTF-16 code-unit pointer (`NULL` returns `""`).
 * @return Newly allocated OCaml `String_tag` `value`.
 */
CAMLextern value caml_copy_string_of_utf16(const caml_wchar_u16 *ws);

/**
 * @brief Maps a Win32 `GetLastError()` code `win_err` into a negative POSIX-compatible `errno` for `uerror`.
 * @param win_err Unsigned 32-bit Win32 system error code.
 * @return Mapped POSIX `errno` integer (`0` when `win_err == 0`).
 */
CAMLextern int caml_win32_maperr(uint32_t win_err);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_WINSUPPORT_H */
