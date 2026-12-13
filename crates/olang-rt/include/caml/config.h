// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- config.h - Clean-Room OCaml 5.5.2 Architecture & Word Width ------===//
/**
 * @file config.h
 * @brief Target word-size, endianness, and fixed-width integer definitions for `olang-rt`.
 */

#ifndef OLANG_CAML_CONFIG_H
#define OLANG_CAML_CONFIG_H

#include <stddef.h>
#include <stdint.h>

/** Uniform 64-bit OCaml runtime word model across native 64-bit and WebAssembly targets. */
#define ARCH_SIXTYFOUR 1

/** Byte width of an OCaml runtime `value` word (`8` bytes). */
#define SIZEOF_VALUE 8

#if defined(__wasm32__)
/** Host C pointer byte width (`4` bytes on `wasm32`, while `value`/`intnat` remain `8` bytes). */
#define SIZEOF_PTR 4
#else
/** Host C pointer byte width (`8` bytes on 64-bit native and `wasm64` targets). */
#define SIZEOF_PTR 8
#endif

/** Byte width of C `long long` (`8` bytes). */
#define SIZEOF_LONGLONG 8

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
/** Defined on big-endian architectures (`s390x`). */
#define ARCH_BIG_ENDIAN 1
#endif

/** Signed 64-bit integer type macro. */
#define ARCH_INT64_TYPE int64_t
/** Unsigned 64-bit integer type macro. */
#define ARCH_UINT64_TYPE uint64_t

/** Legacy signed 32-bit integer alias. */
typedef int32_t caml_int32_t;
/** Legacy unsigned 32-bit integer alias. */
typedef uint32_t caml_uint32_t;

#endif /* OLANG_CAML_CONFIG_H */
