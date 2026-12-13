<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# Clean-Room OCaml 5.5.2 `stdlib/` Deterministic Topological Build Order

This document specifies the canonical, strictly acyclic 80-unit compilation order for `stdlib/*.{mli,ml}` (including `Stdlib` and the hardened companion libraries `Unix`, `UnixLabels`, `Str`, `Runtime_events`, `Thread`, `Event`, `Dynlink`, and `Std_exit`). Every unit's `.mli` interface depends exclusively on compiler built-in prelude primitives and `.ocmi` interfaces from strictly preceding tiers/units.

---

## Tiered Acyclic Compilation Sequence (80 Units)

### Tier 1 — Leaf Compiler-Internal Modules (`01`–`06`)
1. `camlinternalFormatBasics` — Format-string GADT/phantom witnesses, padding/precision ASTs, Oppen box literals (`0` external module dependencies)
2. `camlinternalAtomic` — Sequentially consistent atomic heap cells and OCaml 5.4 `Atomic.Loc` interior field primitives
3. `camlinternalLazy` — `Lazy_tag` / `Forward_tag` forcing state machine, `Undefined` and `RacyLazy` traps
4. `camlinternalMod` — Safe recursive module (`module rec`) placeholder initialization and in-place patching
5. `camlinternalOO` — Object method tables, label hashing, inheritance slot layout, and object instantiation
6. `oo` — User-level object cloning (`Oo.copy`), unique object IDs (`Oo.id`), and method tags (`Oo.new_method`)

### Tier 2 — Pervasive Root Module (`07`)
7. `stdlib` — Core operators, exceptions, references, `in_channel` / `out_channel`, `format6`, `at_exit`, and prelude module aliases

### Tier 3 — Core Scalars, Combinators & Sequences (`08`–`31`)
8. `unit` — Unit value combinators and total comparison
9. `bool` — Boolean predicates, eager logical combinators (`logand`/`logor`/`logxor`), branchless conversion, and total ordering
10. `char` — Byte characters (`0x00..0xFF`), ASCII classification (`Char.Ascii`), and escaping
11. `uchar` — 21-bit Unicode scalar values (`U+0000..U+10FFFF` excluding surrogates) and UTF-8/UTF-16 codecs
12. `sys` — Process arguments, environment, 64-bit word geometry (`word_size = 64`, `int_size = 63`), signals, and `%opaque`
13. `obj` — Uniform 64-bit value representation, heap header tag constants (`specs/08`), closures, and extension slots
14. `int` — 63-bit tagged signed integer arithmetic, division modes (`ediv`/`fdiv`/`cdiv`), and bit manipulation
15. `int32` — 32-bit two's-complement integers
16. `int64` — 64-bit two's-complement integers
17. `nativeint` — Target-word signed integers (`64`-bit)
18. `float` — IEEE-754 binary64 arithmetic, total NaN-canonical ordering, and flat `Float.Array`
19. `complex` — Cartesian double-precision complex numbers (`re + i * im`), overflow-safe division/sqrt, and polar transcendentals
20. `bytes` — Mutable byte sequences, binary integer codecs, UTF-8/UTF-16 validation, and Two-Way search
21. `bytesLabels` — Labeled-argument view of `Bytes`
22. `string` — Immutable byte strings, Two-Way `O(n + m)` substring search (`specs/09`), slicing, and `edit_distance`/`spellcheck`
23. `stringLabels` — Labeled-argument view of `String`
24. `fun` — Function combinators (`id`, `const`, `flip`, `negate`, `compose`) and exception-safe `protect`
25. `option` — `'a option` monadic/applicative combinators, `Option.Syntax`, and sequence conversions
26. `result` — `('a, 'e) result` error-handling combinators, `Result.Syntax`, and sequence conversions
27. `either` — `('a, 'b) Either.t` disjoint sum type
28. `pair` — OCaml 5.4 2-tuple projections, mapping, folding, and lexicographic comparison
29. `list` — Tail-recursive (`[@tail_mod_cons]`-safe) immutable list operations and stable merge sort
30. `listLabels` — Labeled-argument view of `List`
31. `seq` — Nominal `Nil | Cons` lazy sequences, memoization, transposition, product, and zip/unzip combinators

### Tier 4 — Containers, Hashing, PRNG & Lexer/Parser Runtime (`32`–`49`)
32. `array` — Mutable arrays, dynamic `Double_array_tag = 254` dispatch, `Floatarray`, and `O(n log n)` sorting
33. `arrayLabels` — Labeled-argument view of `Array`
34. `iarray` — OCaml 5.4 covariant immutable arrays (`+'a iarray`)
35. `dynarray` — OCaml 5.2–5.5 amortized dynamic arrays backed by explicit-length backing storage
36. `pqueue` — OCaml 5.4 functorial min/max monomorphic and polymorphic binary-heap priority queues
37. `repr` — OCaml 5.4 physical/structural equality and SipHash-seeded structural hashing (`Repr.phys_equal`, `Repr.compare`)
38. `queue` — Mutable FIFO queues
39. `stack` — Mutable LIFO stacks
40. `hashtbl` — Randomized SipHash-1-3 hash tables (`Make`, `MakeSeeded`, `find_and_replace`/`find_and_remove`)
41. `map` — Height-balanced AVL ordered maps (`Map.Make`, `is_singleton`)
42. `set` — Height-balanced AVL ordered sets (`Set.Make`, `is_singleton`)
43. `moreLabels` — Labeled-argument views and functors for `Hashtbl`, `Map`, and `Set`
44. `stdLabels` — Labeled-argument module aliases for `Array`, `Bytes`, `List`, and `String`
45. `buffer` — Extensible amortized-doubling byte buffers with UTF and endian binary encoders
46. `digest` — MD5 128-bit message digests plus `BLAKE2b` (`Digest.BLAKE128`/`256`/`512`)
47. `random` — LXM (`L64X128Mix`) splittable PRNG with `Domain.DLS` automatic child-domain splitting
48. `lexing` — Source positions, sliding-window `lexbuf`, and DFA table drivers
49. `parsing` — LALR(1) shift/reduce automaton driver (`yyparse`) and location inspection

### Tier 5 — Effects, Multicore, GC, Formatting, Channels, CLI & `Bigarray` (`50`–`72`)
50. `effect` — Algebraic effects (`Effect.t`), linear one-shot continuations, and `Deep` / `Shallow` fiber handlers
51. `atomic` — Sequentially consistent `Atomic.t`, `Contended`, and OCaml 5.4 `Atomic.Loc` interior field references
52. `type` — OCaml 5.1+ Leibniz GADT equality `('a, 'b) Type.eq` and unique runtime type witnesses `Type.Id`
53. `mutex` — Error-checking mutual-exclusion locks and `Mutex.protect`
54. `condition` — Inter-domain condition variables paired with `Mutex.t`
55. `semaphore` — `Semaphore.Counting` and `Semaphore.Binary`
56. `domain` — Parallel OS domains (`spawn`/`join`/`count`/`self_index`) and isolated `Domain.DLS` storage
57. `lazy` — `Lazy_tag`/`Forward_tag` memoized thunks and OCaml 5.5 `Lazy.Mutexed` domain-safe thunks
58. `weak` — Weak pointer arrays and `Weak.Make` weak hash sets
59. `ephemeron` — `K1`, `K2`, and `Kn` chained ephemerons and weak-key hash tables
60. `gc` — Generational/major GC control, `sweep-only`/`idle` slices, finalisers, alarms, and `Gc.Memprof`
61. `callback` — Named OCaml value/exception registration for `<caml/callback.h>` C FFI lookup
62. `marshal` — Binary value serialization and `OSEC-2026-23` bounds/sharing/arity-hardened deserialization
63. `printexc` — Exception printers, raw callstack capture, and symbolic backtrace formatting
64. `camlinternalFormat` — Formatting accumulator engine and format-directive tokenizer
65. `printf` — Typed `fprintf` / `printf` / `sprintf` / `bprintf` / `kfprintf` / `kprintf` formatters
66. `format` — Oppen structural box/break/tab pretty-printing engine, symbolic `dprintf`, and `Domain.DLS` synchronized formatters
67. `scanf` — Lookahead `Scanning.in_channel` streams and `bscanf` / `sscanf` / `ksscanf` scanners
68. `in_channel` — Buffered input channels and `with_open_*` scoped helpers
69. `out_channel` — Buffered output channels and `with_open_*` scoped helpers
70. `filename` — Portable path manipulation, atomic temp files, and `OSEC-2026-24`-hardened `quote_command`
71. `arg` — Declarative CLI flag parsing, `--help` formatting, and response-file expansion
72. `bigarray` — Multi-dimensional unboxed numerical arrays (`Genarray`, `Array0`–`Array3`, `float16`–`complex64`)

### Tier 6 — Hardened Companion System Libraries & Program Epilogue (`73`–`80`)
73. `unix` — POSIX descriptors, processes, sockets, signals, `LargeFile`, and `OSEC-2026-22`-hardened `map_file`
74. `unixLabels` — Labeled-argument POSIX interface over `Unix`
75. `str` — Stack-backtracking regular expressions with `OSEC-2026-21` partial-match suffix bounds validation
76. `runtime_events` — Per-domain ring-buffer tracing with `OSEC-2026-25` / `OSEC-2026-26` cursor bounds validation
77. `thread` — System threads, timed descriptor waits, signal masks, and uncaught exception handlers
78. `event` — Reppy's Concurrent ML first-class synchronous rendezvous channels and composable events
79. `dynlink` — Dynamic plugin loading (`.cmxs`/`.cmo`/`.cma`), filename adaptation, and unit sandboxing
80. `std_exit` — Program epilogue invoking `Stdlib.do_at_exit ()`

---

## Machine-Readable Ordered Unit List

```text
camlinternalFormatBasics
camlinternalAtomic
camlinternalLazy
camlinternalMod
camlinternalOO
oo
stdlib
unit
bool
char
uchar
sys
obj
int
int32
int64
nativeint
float
complex
bytes
bytesLabels
string
stringLabels
fun
option
result
either
pair
list
listLabels
seq
array
arrayLabels
iarray
dynarray
pqueue
repr
queue
stack
hashtbl
map
set
moreLabels
stdLabels
buffer
digest
random
lexing
parsing
effect
atomic
type
mutex
condition
semaphore
domain
lazy
weak
ephemeron
gc
callback
marshal
printexc
camlinternalFormat
printf
format
scanf
in_channel
out_channel
filename
arg
bigarray
unix
unixLabels
str
runtime_events
thread
event
dynlink
std_exit
```

---

## Verification Pipeline

```sh
mkdir -p target/stdlib-cmi
for unit in $(sed -n '/^```text$/,/^```$/{ /^```/d; p; }' stdlib/BUILD_ORDER.md); do
  olang-fc1 -emit-cmi -I target/stdlib-cmi -o "target/stdlib-cmi/${unit}.ocmi" "stdlib/${unit}.mli"
done
for unit in $(sed -n '/^```text$/,/^```$/{ /^```/d; p; }' stdlib/BUILD_ORDER.md); do
  olang-fc1 -fsyntax-only -I target/stdlib-cmi "stdlib/${unit}.ml"
  olang-fc1 -emit-hloml -I target/stdlib-cmi "stdlib/${unit}.mli" >/dev/null
  olang-fc1 -emit-hloml -I target/stdlib-cmi "stdlib/${unit}.ml" >/dev/null
done
```
