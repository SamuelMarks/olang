// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- m.h - Clean-Room OCaml 5.5.2 Machine & Architecture Constants ----===//
/**
 * @file m.h
 * @brief Target machine word width, integer sizes, alignment, and float-array layout macros.
 */

#ifndef OLANG_CAML_M_H
#define OLANG_CAML_M_H

#include <caml/config.h>

/** Byte width of C `short` (`2` bytes across all supported ABIs). */
#define SIZEOF_SHORT 2

/** Byte width of C `int` (`4` bytes across LP64, LLP64, and WebAssembly ABIs). */
#define SIZEOF_INT 4

#if defined(_WIN64) || defined(__wasm32__)
/** Byte width of C `long` (`4` bytes on Windows LLP64 and `wasm32`). */
#define SIZEOF_LONG 4
#else
/** Byte width of C `long` (`8` bytes on POSIX LP64 and `wasm64`). */
#define SIZEOF_LONG 8
#endif

#if defined(_WIN32)
/** `printf` length modifier for 64-bit integers (`ARCH_INT64_TYPE`) on Windows CRT. */
#define ARCH_INT64_PRINTF_FORMAT "ll"
#elif SIZEOF_LONG == 8
/** `printf` length modifier for 64-bit integers (`ARCH_INT64_TYPE`) on LP64 targets. */
#define ARCH_INT64_PRINTF_FORMAT "l"
#else
/** `printf` length modifier for 64-bit integers (`ARCH_INT64_TYPE`) on ILP32 targets. */
#define ARCH_INT64_PRINTF_FORMAT "ll"
#endif

/** Unboxed flat `Double_array_tag` float-array optimization enabled (`1`). */
#define FLAT_FLOAT_ARRAY 1

#if defined(__riscv) || defined(__s390x__)
/** Strict 8-byte alignment required for `double` loads and stores on this target. */
#define ARCH_ALIGN_DOUBLE 1
/** Strict 8-byte alignment required for 64-bit integer loads and stores on this target. */
#define ARCH_ALIGN_INT64 1
#endif

#endif /* OLANG_CAML_M_H */
