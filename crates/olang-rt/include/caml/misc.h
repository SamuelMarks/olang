// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- misc.h - Clean-Room OCaml 5.5.2 C Compiler Attributes & Helpers --===//
/**
 * @file misc.h
 * @brief Portable C/C++ compiler attributes (`CAMLnoreturn_*`, `CAMLunused`) and size typedefs.
 */

#ifndef OLANG_CAML_MISC_H
#define OLANG_CAML_MISC_H

#include <assert.h>
#include <stddef.h>
#include <caml/config.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Byte-size type for off-heap runtime allocations (`size_t`). */
typedef size_t asize_t;

#if defined(__cplusplus) && __cplusplus >= 201103L
/** Prefix noreturn attribute in C++11+. */
#define CAMLnoreturn_start [[noreturn]]
/** Postfix noreturn attribute (empty under C++11+). */
#define CAMLnoreturn_end
#elif defined(_MSC_VER)
/** Prefix noreturn attribute on MSVC. */
#define CAMLnoreturn_start __declspec(noreturn)
/** Postfix noreturn attribute (empty on MSVC). */
#define CAMLnoreturn_end
#elif defined(__GNUC__) || defined(__clang__)
/** Prefix noreturn attribute (empty under GCC/Clang postfix style). */
#define CAMLnoreturn_start
/** Postfix noreturn attribute on GCC/Clang. */
#define CAMLnoreturn_end __attribute__((noreturn))
#else
/** Fallback empty prefix noreturn attribute. */
#define CAMLnoreturn_start
/** Fallback empty postfix noreturn attribute. */
#define CAMLnoreturn_end
#endif

#if defined(__GNUC__) || defined(__clang__)
/** Marks an intentionally unused variable or function parameter. */
#define CAMLunused __attribute__((unused))
/** Marks a deprecated C ABI symbol. */
#define CAMLdeprecated __attribute__((deprecated))
#else
/** Fallback unused attribute. */
#define CAMLunused
/** Fallback deprecated attribute. */
#define CAMLdeprecated
#endif

/** Debug assertion wrapper matching `<caml/misc.h>`. */
#define CAMLassert(cond) assert(cond)

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_MISC_H */
