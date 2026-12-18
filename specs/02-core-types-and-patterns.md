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

## Labeled Tuples

1. A labeled tuple type `l1:t1 * ... * ln:tn` (where each `li` is either `Some label` or `None`) unifies only with a tuple type of identical arity and identical per-slot label presence and names (OCaml 5.4+).
2. When the expected type of a labeled tuple pattern is statically known prior to pattern checking, fields may be matched in any order and omitted trailing/unmentioned components may be elided with `..`.

## Immutable Arrays (iarray)

1. `'a iarray` (`'a Iarray.t`) is a covariant (`+'a iarray`) read-only contiguous array sharing the runtime block representation of uniform and flat arrays while statically forbidding mutation (OCaml 5.4+).
2. Array literal expressions `[| e1; ...; en |]` and array patterns `[| p1; ...; pn |]` are type-directed: when the expected type has head constructor `iarray`, they elaborate as `'a iarray`; when unconstrained, they default to mutable `'a array`.

## Polymorphic Function Parameters

1. Function parameters may carry explicit universal type schemes `fun (f : 'a. 'a -> 'a) -> (f 1, f true)`, introducing a higher-rank polymorphic value into the function body without requiring a wrapper record or object (OCaml 5.5+).
2. When a call site applies a function whose formal parameter carries an explicit `'a. ...` polytype scheme to an unannotated function literal, bidirectional typing generalizes the argument against the expected universal scheme.


## Commuting Labeled Partial Applications Custom Indexing and Format6 GADTs

1. Calling a function of unlabeled parameter type `t1 -> t2` with a labeled (`~lbl:e`) or optional (`?lbl:e`) argument is a static type error; conversely, supplying a later `~lbl:e` (or a positional argument when non-optional labeled parameters precede a positional slot) performs commuting partial application, returning the residual function type over the unconsumed leading labeled parameters.
2. Indexing `base.(i)` on an `'a iarray` unifies `base` with `'elem iarray` and forbids `<-` assignment; multi-dimensional brace indexing `base.{i1, ..., iN}` resolves against `Bigarray.{Array1, Array2, Array3, Genarray}` or in-scope `( .%{} )` / `( .%{;..} )` custom indexing operators rather than leaving the result type unconstrained.
3. Under the relaxed value restriction, `lazy expr` is non-expansive if and only if `expr` is non-expansive, while record literals whose fields are all immutable and local module opens `M.(v)` are non-expansive whenever their sub-expressions are non-expansive; `[@@unboxed]` single-field wrappers are transparent (non-contractive) for `let rec` static constructiveness checks.
4. Unused phantom type parameters whose occurrences are unconstrained infer `Bivariant` variance; format string literals elaborate at compile time into recursive `CamlinternalFormatBasics` (`fmt`, `fmtty_rel`, `format6`, and OCaml 5.5 `Printf.Args` / `Format.Args`) GADT AST witnesses covering `Printf`, `Format`, and `Scanf` (`%r`, `%N`, `%(...%)`, `%{...%}`, `%1$d`).
