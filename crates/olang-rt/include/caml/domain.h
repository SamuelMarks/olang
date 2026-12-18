// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- domain.h - Clean-Room OCaml 5.5.2 Multicore Domain & Lock ABI ----===//
/**
 * @file domain.h
 * @brief Multicore domain limits, dense `domain_index`, `Caml_state_opt`, and external domain-lock hooks.
 */

#ifndef OLANG_CAML_DOMAIN_H
#define OLANG_CAML_DOMAIN_H

#include <caml/domain_state.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Maximum concurrent OCaml domains (`128`, matching OCaml 5 `Max_domains` / `boxroot` slot table). */
#define Max_domains 128

/** Callback hook signature invoked when a domain acquires or releases its mutator runtime lock. */
typedef void (*caml_domain_lock_hook_fn)(void);

/**
 * @brief Optional external hook invoked whenever a domain acquires its mutator lock.
 */
CAMLextern caml_domain_lock_hook_fn caml_domain_external_lock_hook;

/**
 * @brief Optional external hook invoked before a domain releases its mutator lock (`boxroot` / `systhreads`).
 */
CAMLextern caml_domain_lock_hook_fn caml_domain_external_unlock_hook;

/**
 * @brief Returns the calling domain's dense reusable slot index (`0..Max_domains - 1`), or `-1` if unattached.
 * @return Dense domain index in `0..Max_domains - 1`, or `-1`.
 */
CAMLextern int caml_domain_index(void);

/**
 * @brief Reports whether at most one domain is currently active in the process (`boxroot` fast path).
 * @return `1` when single-domain, `0` when multiple domains are attached.
 */
CAMLextern int caml_domain_alone(void);

/**
 * @brief Reports whether the calling OS thread currently holds an active mutator domain lock.
 * @return `1` if attached in mutator mode, `0` if unattached or inside a blocking section.
 */
CAMLextern int caml_domain_is_holding_lock(void);

/**
 * @brief Acquires the calling thread's domain runtime lock (invoking `caml_domain_external_lock_hook` if set).
 */
CAMLextern void caml_domain_lock(void);

/**
 * @brief Releases the calling thread's domain runtime lock (invoking `caml_domain_external_unlock_hook` if set).
 */
CAMLextern void caml_domain_unlock(void);

/**
 * @brief Resets external domain lock hooks (`caml_domain_external_lock_hook` / `unlock_hook`) after `fork`.
 */
CAMLextern void caml_reset_domain_lock(void);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_DOMAIN_H */
