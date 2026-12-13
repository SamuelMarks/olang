// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- camlatomic.h - Clean-Room OCaml 5.5.2 Portable C11/C++ Atomics ---===//
/**
 * @file camlatomic.h
 * @brief Portable C11 `<stdatomic.h>` and C++ `<atomic>` atomic integer and `value` wrappers.
 */

#ifndef OLANG_CAML_CAMLATOMIC_H
#define OLANG_CAML_CAMLATOMIC_H

#include <caml/mlvalues.h>

#if defined(__cplusplus)
#include <atomic>
/** Atomic OCaml `value` cell in C++ translation units. */
typedef std::atomic<value> atomic_value;
/** Atomic unsigned word cell in C++ translation units. */
typedef std::atomic<uintnat> atomic_uintnat;
/** Atomic signed word cell in C++ translation units. */
typedef std::atomic<intnat> atomic_intnat;
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L) && !defined(__STDC_NO_ATOMICS__)
#include <stdatomic.h>
/** Atomic OCaml `value` cell in C11+ translation units. */
typedef _Atomic value atomic_value;
/** Atomic unsigned word cell in C11+ translation units. */
typedef _Atomic uintnat atomic_uintnat;
/** Atomic signed word cell in C11+ translation units. */
typedef _Atomic intnat atomic_intnat;
#else
/** Volatile fallback `value` cell when C11 `<stdatomic.h>` is unavailable. */
typedef volatile value atomic_value;
/** Volatile fallback `uintnat` cell when C11 `<stdatomic.h>` is unavailable. */
typedef volatile uintnat atomic_uintnat;
/** Volatile fallback `intnat` cell when C11 `<stdatomic.h>` is unavailable. */
typedef volatile intnat atomic_intnat;
#endif

#endif /* OLANG_CAML_CAMLATOMIC_H */
