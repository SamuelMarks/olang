// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- osdeps.h - Clean-Room OCaml 5.5.2 OS String & Path Helpers -------===//
/**
 * @file osdeps.h
 * @brief Portable OS-native string typedefs (`char_os`), `caml_string_is_c_safe`, and OS path conversions.
 */

#ifndef OLANG_CAML_OSDEPS_H
#define OLANG_CAML_OSDEPS_H

#include <stddef.h>
#include <caml/memory.h>
#include <caml/misc.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#include <wchar.h>
/** Wide UTF-16 character unit used by Win32 Unicode filesystem and environment APIs. */
typedef wchar_t char_os;
/** Expands string or character literal `x` to wide `L##x` on Windows. */
#define _T(x) L##x
#else
/** Narrow UTF-8 / byte character unit used by POSIX filesystem and environment APIs. */
typedef char char_os;
/** Identity OS literal wrapper for `x` on POSIX targets. */
#define _T(x) x
#endif

/**
 * @brief Tests whether OCaml `String_tag` block `s` contains no interior NUL (`'\0'`) byte before `caml_string_length(s)`.
 * @param s OCaml `String_tag` `value`.
 * @return `1` if `String_val(s)` is NUL-free across its full OCaml length, `0` otherwise.
 */
CAMLextern int caml_string_is_c_safe(value s);

/**
 * @brief Allocates an OCaml `string` from NUL-terminated OS string `s_os` (UTF-16 on Windows, byte string on POSIX).
 * @param s_os Non-null NUL-terminated `char_os *`.
 * @return Newly allocated OCaml `String_tag` `value`.
 */
CAMLextern value caml_copy_string_of_os(const char_os *s_os);

/**
 * @brief Duplicates NUL-terminated OS string `s_os` onto the `caml_stat_*` off-heap allocator.
 * @param s_os Non-null NUL-terminated `char_os *`.
 * @return Newly allocated `char_os *` buffer freeable with `caml_stat_free`.
 */
CAMLextern char_os *caml_stat_strdup_os(const char_os *s_os);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_OSDEPS_H */
