<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# 04 — Modules, Signatures, Functors & Separate Compilation

## Structures and Signatures

1. Module structures (`struct ... end`) package runtime values, exceptions, nested modules, functors, and static types/classes into a runtime block containing the dynamic components in signature slot order.
2. Signature ascription (`(M : S)` or `.mli` interface files) hides unexported components, seals abstract types, and constructs a thinned runtime block when exported value slot indices change.
3. `include M` splices both static declarations and dynamic runtime components of `M` into the enclosing structure or signature; `open M` brings identifiers into lexical scope without re-exporting them.

## Applicative and Generative Functors

1. Applicative functors (`module F (X : S) = ...`) preserve type sharing across syntactically equal module paths: `F(A).t` is type-equal to `F(A).t`.
2. Generative functors (`module F () = ...` or `(val ...)` unpacking) mint fresh abstract types and generative exception identities at every application.
3. Signature constraints refine abstract types (`S with type t = int` and `with module N = M`) or destructively substitute components (`S with type t := int` and `with module N := M`, removing the declaration from the resulting signature).
4. `module type of M` recovers the principal signature of module expression `M`.

## Recursive and First-Class Modules

1. Recursive modules (`module rec A : SA = ... and B : SB = ...`) require explicit signatures and safe initialization categories (functions, lazy values, or modules); dereferencing an uninitialized cycle raises `Undefined_recursive_module`.
2. First-class modules pack a module matching signature `S` into a core-language value `(module M : S)` and unpack it via `(val expr : S)` or pattern `(module X : S)`.

## Compiled Module Interfaces

1. Separate compilation serializes canonical module signatures, variance/unboxed/arity metadata, and dependency digests into `.ocmi` interface artifacts so downstream units type-check without inspecting upstream `.ml` implementations.
