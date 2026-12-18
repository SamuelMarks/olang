// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- atomic_refcount.h - Clean-Room OCaml 5.5.2 Atomic Refcount ABI ---===//
/**
 * @file atomic_refcount.h
 * @brief Portable atomic reference-count helpers used by `Bigarray` proxies and off-heap resources.
 */

#ifndef OLANG_CAML_ATOMIC_REFCOUNT_H
#define OLANG_CAML_ATOMIC_REFCOUNT_H

#include <caml/mlvalues.h>

#if defined(__cplusplus)
#include <atomic>
/** Atomic word-sized reference counter (`std::atomic<uintnat>` under C++). */
typedef std::atomic<uintnat> atomic_refcount;
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_ATOMICS__)
#include <stdatomic.h>
/** Atomic word-sized reference counter (`_Atomic uintnat` under ISO C11+). */
typedef _Atomic uintnat atomic_refcount;
#else
/** Volatile word-sized reference counter fallback for pre-C11 compilers. */
typedef volatile uintnat atomic_refcount;
#endif

/**
 * @brief Initializes atomic reference counter `*refc` to `n`.
 * @param refc Non-null pointer to `atomic_refcount`.
 * @param n Initial reference count (`>= 1`).
 */
static inline void caml_atomic_refcount_init(atomic_refcount *refc, uintnat n) {
#if defined(__cplusplus)
    refc->store(n, std::memory_order_relaxed);
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_ATOMICS__)
    atomic_init(refc, n);
#else
    *refc = n;
#endif
}

/**
 * @brief Atomically increments `*refc` by `1`.
 * @param refc Non-null pointer to `atomic_refcount`.
 */
static inline void caml_atomic_refcount_incr(atomic_refcount *refc) {
#if defined(__cplusplus)
    refc->fetch_add((uintnat)1, std::memory_order_relaxed);
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_ATOMICS__)
    atomic_fetch_add_explicit(refc, (uintnat)1, memory_order_relaxed);
#elif defined(__GNUC__) || defined(__clang__)
    __atomic_fetch_add(refc, (uintnat)1, __ATOMIC_RELAXED);
#else
    *refc += (uintnat)1;
#endif
}

/**
 * @brief Atomically decrements `*refc` by `1` with acquire-release ordering and returns the new count.
 * @param refc Non-null pointer to `atomic_refcount`.
 * @return Remaining reference count after decrement (`0` when the last owner drops).
 */
static inline uintnat caml_atomic_refcount_decr(atomic_refcount *refc) {
#if defined(__cplusplus)
    return refc->fetch_sub((uintnat)1, std::memory_order_acq_rel) - (uintnat)1;
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L && !defined(__STDC_NO_ATOMICS__)
    return atomic_fetch_sub_explicit(refc, (uintnat)1, memory_order_acq_rel) - (uintnat)1;
#elif defined(__GNUC__) || defined(__clang__)
    return __atomic_sub_fetch(refc, (uintnat)1, __ATOMIC_ACQ_REL);
#else
    *refc -= (uintnat)1;
    return *refc;
#endif
}

#endif /* OLANG_CAML_ATOMIC_REFCOUNT_H */
