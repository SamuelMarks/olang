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
