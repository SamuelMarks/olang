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

## Module-Dependent Functions (Modular Explicits)

1. Functions may accept unpacked module parameters directly via `fun (module M : S) (x : M.t) -> ...` with dependent function type `(module M : S) -> M.t -> M.u` (OCaml 5.5+).
2. Applying a module-dependent function to `(module A)` checks `A : S` and substitutes path `A` for `M` across all remaining parameter and result types (`A.t -> A.u`), preserving applicative path equalities when `A` is a pure module path.

## Generalized Local Definitions

1. Local type, module-type, class, and class-type bindings (`let type t = ... in body`) introduce fresh local constructors scoped strictly to `body`; static escape checking rejects `body` if its inferred result type references any locally bound generative type constructor (OCaml 5.5+).


## Alpha-Equivalent Dependent Modular Explicits and Two-Pass Recursive Signatures

1. Two dependent modular-explicit function types `(module M : S1) -> T1(M)` and `(module N : S2) -> T2(N)` unify by checking contravariant/mutual signature equivalence between `S1` and `S2` and alpha-substituting `M`'s bound module parameter stamp with `N`'s stamp across `T1` before unifying codomains.
2. Unannotated first-class module packing `(module M)` checked against expected `(module S)` skolemizes universally quantified value schemes in `S` and verifies nested submodules, module types, exceptions, classes, and type variances/manifests.
3. Functor applications inside type and module paths (`F(A).t`) check `A` against `F`'s formal parameter signature, and functor result substitution / generative stamp freshening recurses through arbitrarily nested submodules (`X.Sub.t`).
4. Mutually recursive module signatures (`module rec A : SA and B : SB`) pre-register peer type skeletons in a first pass before elaborating full member signatures in a second pass, enforcing static initialization-degree checks that reject eager top-level dereferences or function calls across recursive peers; `with module type S = MT`, `with module type S := MT`, and variant/record-re-exporting `with type` constraints are supported.
