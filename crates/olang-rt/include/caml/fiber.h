// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- fiber.h - Clean-Room OCaml 5.5.2 Continuation & Effect Stack ABI -===//
/**
 * @file fiber.h
 * @brief Algebraic effect continuation tags (`Cont_tag`) and `@olang_rt_*` fiber switching entrypoints.
 */

#ifndef OLANG_CAML_FIBER_H
#define OLANG_CAML_FIBER_H

#include <caml/domain_state.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Structured heap block tag reserved for one-shot algebraic effect continuations (`245`). */
#define Cont_tag 245U

/** Extracts the atomic continuation/fiber handle slot (`Field(k, 0)`) of a `Cont_tag` block. */
#define Cont_val(k) Field((k), 0)

/** Opaque continuation fiber stack handle managed by `olang-rt`. */
struct stack_info;

/**
 * @brief Allocates a fresh effect-handler fiber stack bound to `(hv, hx, hf)`.
 * @param hv Value-return handler closure `value`.
 * @param hx Exception handler closure `value`.
 * @param hf Effect handler closure `value`.
 * @return Non-null `void *` stack descriptor token.
 */
CAMLextern void *olang_rt_alloc_stack(value hv, value hx, value hf);

/**
 * @brief Runs `fn(arg)` on newly allocated fiber stack `stack`.
 * @param stack Fiber stack token returned by `olang_rt_alloc_stack`.
 * @param fn Closure `value` to execute on `stack`.
 * @param arg Argument `value` passed to `fn`.
 * @return Result `value` produced when `stack` completes or suspends via `perform`.
 */
CAMLextern value olang_rt_runstack(void *stack, value fn, value arg);

/**
 * @brief Performs algebraic effect `eff` on domain state `ds`, suspending the active fiber chain into a one-shot continuation.
 * @param ds Active `struct caml_domain_state *` (or `NULL` to resolve via TLS).
 * @param eff Effect `value`.
 * @return Resumed `value` supplied when the continuation is later continued.
 */
CAMLextern value olang_rt_perform(void *ds, value eff);

/**
 * @brief Forwards unhandled effect `eff` and existing continuation `cont` to the parent handler.
 * @param cont Continuation `Cont_tag` token (`void *`).
 * @param eff Effect `value`.
 * @return Resumed `value`.
 */
CAMLextern value olang_rt_reperform(void *cont, value eff);

/**
 * @brief Resumes a suspended fiber `stack_or_cont` by applying `fn(arg)` on the resumed stack.
 * @param stack_or_cont Claimed fiber/continuation handle (`void *`).
 * @param fn Resumption closure `value` (`Fun.id` for `continue`, raiser for `discontinue`).
 * @param arg Argument `value` passed to `fn`.
 * @return Result `value` when the resumed fiber finishes or performs another effect.
 */
CAMLextern value olang_rt_resume(void *stack_or_cont, value fn, value arg);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_FIBER_H */
