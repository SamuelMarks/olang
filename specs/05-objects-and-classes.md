<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# 05 — Objects, Structural Row Types & Classes

## Objects and Method Dispatch

1. Object types `< m1 : t1; m2 : t2; .. >` are structural row-polymorphic types independent of nominal class hierarchies; two objects from unrelated definitions unify whenever their public method rows unify.
2. Immediate objects (`object (self) val mutable x = e method m = ... end`) construct standalone object instances without defining a class.
3. At runtime, an object (`Object_tag = 248`) stores a pointer to its shared method dispatch table in field `0`, a unique object ID in field `1`, and instance variables in fields `2..n`.
4. Public method names hash via the 31-bit variant hash function; method invocation (`obj#m`) probes a per-call-site inline cache and falls back to binary search over the sorted `(tag, closure)` method table.

## Classes Inheritance and Functional Copy

1. Class definitions (`class c args = object ... end`) act as extensible object constructors supporting `val`, `method`, `method private`, `method virtual`, and sequential `initializer` blocks run after field allocation.
2. Multiple inheritance (`inherit c1 as super1`, `inherit c2 as super2`) merges instance variables and binds late-bound `self` across all inherited methods, resolving conflicting method definitions in favour of the latest definition or explicit override.
3. Functional object updates `{< f1 = v1; f2 = v2 >}` shallow-clone the receiver object, assign a fresh unique object ID, and overwrite the specified instance variables.
4. Open self-types (`'self`) enable binary methods (`method eq : 'self -> bool`), sealed upon object instantiation while permitting subclass width/depth coercions `(obj :> super_obj_type)`.


## Two-Pass Mutually Recursive Classes Variance and Shared Dispatch Tables

1. Mutually recursive `class c1 = ... and c2 = ...` and `class type ct1 = ... and ct2 = ...` declarations pre-register all peer class headers in pass 1 before elaborating bodies in pass 2, binding `object ('self)` self-type variables in both `class` and `class type` definitions and checking/inferring `[+'a, -'b]` class type parameter variances.
2. Explicit override markers (`inherit!`, `val!`, `method!`) verify that an inherited ancestor member is actually overridden (emitting Warning 7 / Warning 13 or an error when absent) and unify overridden `val` types with inherited instance variables; single coercions `(x :> < m : t >)` on an unconstrained variable refine `x`'s type to open `< m : t; .. >`.
3. Every compiled class shares a single static method dispatch table across all instances (storing unbound method code pointers taking `self` as parameter 0) so `new cls` allocates only the `Object_tag` instance block, per-call-site 2-word inline method caches hit in `O(1)` across distinct instances of the same class, and cross-module `inherit OtherMod.cls` resolves inherited layouts via compiled interface/summary artifacts.
