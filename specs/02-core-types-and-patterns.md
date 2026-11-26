<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# 02 — Core Types, Algebraic Data Types & Pattern Matching

## Scalar and Arithmetic Semantics

1. `int` arithmetic (`+`, `-`, `*`, `~-`) wraps modulo `2^63` in two's-complement representation; `/` and `mod` truncate toward zero and raise `Division_by_zero` when the divisor is `0`.
2. Bitwise shifts `lsl`, `lsr` (logical 63-bit unsigned), and `asr` (arithmetic sign-extending) operate on 63-bit words.
3. `&&` evaluates its left operand first and skips the right operand if `false`; `||` skips the right operand if `true`.
4. Structural equality (`=`, `<>`) traverses immutable and mutable value graphs (diverging on cycles unless physical shortcut applies, returning `false` on `nan = nan`), whereas physical equality (`==`, `!=`) compares runtime words directly.

## Algebraic Data Types and Records

1. Variant declarations partition constructors into constant (nullary) and non-constant (payload-carrying) groups, each numbered independently starting from `0` in declaration order.
2. Constructors may carry positional tuple arguments or inline named records (`C of { mutable x : int; y : float }`).
3. Single-field variants and single-field immutable records annotated with `[@@unboxed]` erase their heap wrapper at runtime and share the underlying representation of their sole field.
4. Functional record update `{ base with f1 = e1; f2 = e2 }` allocates a fresh record copying unmentioned fields from `base`.

## Polymorphism and Value Restriction

1. `let`-bound expressions that are syntactically non-expansive generalize all free type variables into universally quantified type schemes.
2. Expansive expressions (such as function applications or mutable `ref` allocations) only generalize type variables that appear strictly in covariant positions (relaxed value restriction); invariant variables remain monomorphic weak variables.
3. Explicit universal annotations on `let rec f : 'a. 'a tree -> int = ...` enable polymorphic recursion over non-regular types, and explicit `'a. ...` record/object fields support higher-rank polymorphism.
4. Recursive value definitions (`let rec ones = 1 :: ones`) are permitted when statically constructive (guarded by contractive constructors without intermediate function calls).

## Pattern Matching Compilation and Exhaustiveness

1. Pattern matrices match top-to-bottom and left-to-right per row semantics, compiling into decision trees over constructor tags, literal ranges (`'a'..'z'`), array lengths (`[| p1; p2 |]`), tuple/record fields, and lazy forcing.
2. Or-patterns `(p1 | p2)` require both alternatives to bind the exact same set of identifier names at identical types.
3. `when` guard expressions execute after structural pattern bindings succeed; if the guard evaluates to `false`, matching resumes at the next matrix row.
4. `match expr with v -> ... | exception ex -> ...` catches exceptions raised SOLELY during evaluation of `expr`, leaving the value arm in tail position.
5. Static matrix analysis emits exhaustiveness warnings when uncovered value witnesses exist and redundancy warnings when a row is subsumed by prior unguarded rows.
