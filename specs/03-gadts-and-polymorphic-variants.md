<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# 03 — GADTs, Existentials & Polymorphic Variants

## Generalized Algebraic Data Types

1. GADT constructors specify refined result type indices (`| Pair : 'a expr * 'b expr -> ('a * 'b) expr`), introducing local type equations exclusively within matching pattern branches.
2. Type variables appearing in constructor arguments but absent from the constructor's return type act as existential witnesses skolemized per match arm.
3. Existential skolem constants MUST NOT escape the lexical scope of their introducing pattern branch in the result type or via mutable state (`existential-escape`).
4. Locally abstract type parameters `(type a)` introduce rigid type constructors usable in GADT match annotations and local module signatures.
5. Uninhabited GADT match arms whose return index equations are inconsistent (`int = bool`) may be discharged explicitly with a refutation clause (`| _ -> .`).

## Polymorphic Variants and Row Polymorphism

1. Polymorphic variant constructors `` `Ident `` are not pre-declared; each constructor name maps deterministically to a 31-bit integer tag via `acc = (acc * 223 + byte) & 0x7fff_ffff`.
2. Nullary polymorphic variants are represented as tagged immediates `(hash << 1) | 1`; payload-carrying polymorphic variants allocate a 2-word tag-`0` block `[tagged_hash; payload]`.
3. Open row types `` [> `A | `B of int ] `` include a row variable permitting additional constructors, whereas closed row types `` [< `A | `B of int > `A ] `` bound allowed constructors above and required constructors below.
4. Type abbreviations over closed polymorphic variant unions support `#type_name` dispatch patterns expanding to an or-pattern of all member tags.
5. Conjunctive payload types (`` [< `Tag of int & string ] ``) arise when a closed variant pattern expects distinct payload types at unifiable call sites.
6. Explicit subtyping coercions `(e : sub :> super)` witness width and depth variance across polymorphic variants, objects, and covariant containers.
