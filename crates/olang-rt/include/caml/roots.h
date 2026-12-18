// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- roots.h - Clean-Room OCaml 5.5.2 Custom GC Root Scanning Hook ----===//
/**
 * @file roots.h
 * @brief Custom C root-scanning callback (`caml_scan_roots_hook`) invoked during minor and major GC.
 */

#ifndef OLANG_CAML_ROOTS_H
#define OLANG_CAML_ROOTS_H

#include <caml/domain_state.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Flag bit passed to `caml_scan_roots_hook` when scanning young roots only during minor GC. */
#define SCANNING_ONLY_YOUNG_VALUES 1
/** Flag bit passed to `caml_scan_roots_hook` when only recently active stack frames require scanning (`boxroot`). */
#define SCANNING_ONLY_RECENT_FRAMES 2

/** Root-visitor callback signature invoked by `caml_scan_roots_hook` (`void (*)(void *, value, value *)`). */
typedef void (*scanning_action)(void *opaque, value v, value *slot);

/** Chainable custom root-scanning hook signature (`prev_hook` is chained by multi-library extensions). */
typedef void (*scan_roots_hook)(
    scanning_action action,
    int flags,
    void *closure,
    struct caml_domain_state *domain_state
);

/**
 * @brief Process-wide custom GC root-scanning hook invoked on every minor and major GC root pass.
 */
CAMLextern scan_roots_hook caml_scan_roots_hook;

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_ROOTS_H */
