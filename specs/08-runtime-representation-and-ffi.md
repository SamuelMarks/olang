<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# 08 — Runtime Value Representation, GC & C FFI

## Tagged Immediates and Heap Headers

1. Every uniform OCaml runtime value occupies one 64-bit word: if bit `0 == 1`, it encodes a 63-bit signed integer or nullary constructor `(n << 1) | 1`; if bit `0 == 0`, it is a word-aligned pointer to field `0` of a heap block.
2. Immediately preceding field `0` (`ptr[-1]`) sits a 64-bit header word packing `[wosize : 54 | color : 2 | tag : 8]`.
3. Tags `0..=245` denote GC-scanned structured blocks; tags `>= 251` (`No_scan_tag`) contain raw bytes not traversed as pointers (`String_tag = 252`, `Double_tag = 253`, `Double_array_tag = 254`, `Custom_tag = 255`).

## Flat Float Arrays and Generational Write Barriers

1. Arrays whose dynamic elements are `float` use `Double_array_tag = 254` storing unboxed 64-bit IEEE-754 doubles contiguously; polymorphic `Array.get` and `Array.set` inspect the block tag at runtime to box/unbox floats transparently.
2. Initializing stores into newly allocated minor-heap blocks require no barrier; mutating an existing block field (`caml_modify`) records major-to-minor pointers in the remembered set so minor GC updates roots accurately.

## Lazy Weak Ephemerons and Finalisers

1. `Lazy.t` blocks begin with `Lazy_tag = 246`; forcing transitions the block to `Forward_tag = 250` (short-circuited by GC to the target value), raising `Lazy.Undefined` on single-domain re-entrant forcing and `CamlinternalLazy.RacyLazy` on concurrent unsynchronized forcing.
2. `Weak` arrays clear pointers when targets become unreachable across major GC; `Ephemeron.K1`/`K2`/`Kn` retain their data slot iff all key slots remain reachable.
3. `Gc.finalise` and `Gc.finalise_last` enqueue finalization callbacks when target heap blocks become unreachable.

## C Foreign Function Interface

1. `external` declarations call C functions using uniform `value` arguments by default (passing `> 5` arguments via an `argv`/`argn` wrapper in bytecode while passing native arguments directly).
2. `[@@noalloc]` promises the C callee performs zero OCaml heap allocations and raises no exceptions, permitting direct register calls without frame-descriptor root registration.
3. `[@unboxed]` passes raw `double`, `int32_t`, `int64_t`, or `intnat` registers without heap boxing; `[@untagged]` passes untagged `intnat` integers directly.
4. Allocating C stubs register parameter and local `value` roots (`CAMLparam*`, `CAMLlocal*`, `CAMLreturn*`) so concurrent or minor GC updates stack pointers safely.
