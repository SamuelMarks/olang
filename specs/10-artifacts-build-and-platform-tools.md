<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# 10 — Separate-Compilation Artifacts, Build-System CLI, PIE/DWARF & Platform Tooling

## Binary Interface Digests and Assumption Verification

1. Compiled module interfaces (`.ocmi`) record a cryptographic SHA-256 self-digest over the canonical exported module signature together with an explicit table of `(ModuleName, InterfaceSha256)` assumption digests for every external unit referenced during interface elaboration.
2. Separate compilation and final linking verify that every imported unit's resolved `.ocmi` / `.ocmx` digest matches all recorded assumptions across dependent units and archives, rejecting stale or mismatched compilation artifacts with an `inconsistent assumptions over interface` diagnostic.
3. Interface lookup across `-I <dir>` (visible) and `-H <dir>` (OCaml 5.2+ hidden transitive) search directories resolves module units lazily on demand when referenced by name or type equality rather than eagerly re-typechecking unreferenced files.

## Static Library Archives and Dynamic Shared Plugins

1. Passing `-a -o <lib>.cmxa` packages one or more compiled native object units and their `.ocmx` cross-module summaries into a static archive (`lib<name>.a` / `<name>.lib`) paired with a `<lib>.cmxa` link manifest recording topological `@<Unit>__init` initialization order, assumption digests, and required C linker flags (`-cclib`, `-ccopt`).
2. Program startup initialization (`@olang_program_entry`) derives OCaml module initializer calls strictly from explicit `.ocmx` and `.cmxa` manifests rather than guessing module names from raw `.o` / `.a` filenames, ensuring C FFI stub objects (`stubs.o`) link without spurious `@Stubs__init` references and archived OCaml libraries execute all top-level initializersunless unreferenced and omitted without `-linkall`.
3. Passing `-shared -o <plugin>.cmxs` emits a position-independent native shared library exporting a plugin descriptor with interface assumption digests, stackmap slices, and unit initializers loadable at runtime via `Dynlink.loadfile` and `Dynlink.loadfile_private`.

## Dune and Opam Compiler Driver Contract

1. `olang -vnum` prints only the target OCaml language version line (`5.5.2`), `olang -where` prints the resolved standard library directory path, and `olang -config` / `olang -config-var <key>` print standard key-value toolchain metadata (`version`, `standard_library`, `architecture`, `system`, `os_type`, `ext_obj`, `ext_lib`, `ext_dll`, `natdynlink`, `flat_float_array`).
2. `olang` supports `-open <Module>` implicit module opening, `-no-alias-deps` dependency-free module aliases (`module M = Lib__M`), `-opaque` opaque interface compilation, `-H <dir>` hidden transitive include directories, `-I +<lib>` standard-library-relative search paths, `-impl <file>` / `-intf <file>` explicit unit kinds, `-cmi-file <path>`, `-pack` / `-for-pack <Mod>`, `-linkall`, `-output-obj` / `-output-complete-obj` / `-output-complete-exe`, built-in `[@@deriving ...]` expansion, and external `-ppx <cmd>` AST rewriters.
3. Numbered OCaml warnings (`1..=74`) obey `-w <spec>` and `-warn-error <spec>` enable, disable, range (`lo..hi`), mnemonic, and fatal-promotion (`@`) clauses.

## Source-Accurate DWARF Debug Info and PIE ASLR Relocation

1. When `-g`, `-gdwarf-4`, or `-gcodeview` is enabled, instructions lowered from `.ml` expressions carry their originating `.ml` logical file, 1-based line, and column coordinates in DWARF `.debug_line` / CodeView line tables, enabling source-line debugger breakpoints and symbolized `Printexc` exception backtraces.
2. Position-independent executables (PIE) are emitted by default on ELF, Mach-O, and PE targets without `-no-pie`; `FrametableRegistry` applies the runtime virtual-address load slide (`dl_iterate_phdr` / dyld image slide) when indexing `.llvm_stackmaps` return-PC descriptors.

## Bytecode VM Interactive Toplevel Generators and LSP

1. The fast bytecode compiler (`olangc`) and portable register virtual machine (`olangrun`) execute OCaml 5.5 programs, `.ocmo` / `.ocma` artifacts, and `#!/usr/bin/env` scripts directly over `olang-rt` values, domains, fibers, and C FFI primitives.
2. The interactive toplevel (`olang-repl`) evaluates phrases incrementally with inferred signature printing and `#use`, `#load`, `#show`, `#trace`, and `#install_printer` directives, paired with deterministic checkpoint replay debugging (`olang-debug`).
3. `olang-lex` compiles `.mll` regular-expression rules into DFA tables for `Stdlib.Lexing`, `olang-yacc` compiles `.mly` grammars into LALR(1) parse tables for `Stdlib.Parsing`, `olang-dep` emits AST-scoped module dependency graphs, `olang-objinfo` inspects compiled interface/object/archive descriptors, `olang-fmt` formats OCaml 5.5 sources preserving comments, `olang-doc` renders API documentation from `(** ... *)` docstrings, and `olang-lsp` serves JSON-RPC 2.0 hover, go-to-definition, completion, formatting, and live diagnostics.

## Binary CMI CMT v2 Schemas Drop-In Dune Personas PPX Bridge and Error-Recovering LSP

1. Compiled module interfaces (`.cmi` / `.ocmi` v2, magic `OLANGCMI\x02`) serialize the canonical `SemSig` and minimal `TypeArena` subgraph directly in binary form—preserving mutually recursive `type ... and ...`, `module rec`, and `class ... and ...` groups, extensible `type +=` / `Effect.t +=` constructors, OCaml 5.5 `Ty::ModArrow` dependent functor arrows, cyclic polymorphic-variant and object rows, external C ABI attributes, alerts, and docstrings—loaded lazily in `O(1)` on first module reference via `PersistentSigLoader`, paired with span-indexed binary `.cmt` / `.ocmt` v2 typed trees recording expression/pattern types, cross-unit `DEF`/`REF` spans, and lexical scope snapshots.
2. Drop-in toolchain personas (`ocamlc`, `ocamlc.opt`, `ocamlopt`, `ocamlopt.opt`, `ocamlmklib`, `ocamldep`, `ocamllex`, `ocamlyacc`, `ocamlobjinfo`, `ocaml`, `ocamlrun`) emit the complete 54-key `-config` table, honor standard `.cmi`/`.cmx`/`.cmxa`/`.cmo`/`.cma`/`.cmxs`/`.cmt`/`.cmti` extensions alongside explicit `.ocmi`/`.ocmx`, implement `-for-pack` prefix symbol mangling plus `-pack` artifact merging, and execute out-of-process `-ppx` rewriters over an OCaml binary-AST `Parsetree` wire bridge alongside built-in `[@@deriving show, eq, ord, hash, iter, map, fold, make, yojson, sexp]`.
3. Every diagnostic code (`W1`..`W74`) maps bijectively to its official kebab-case mnemonic and single-letter warning group (`a`..`z`), pairing `[@@ocaml.alert]` / `-alert` filtering with multi-span `TypeDiffStep` unification errortraces under `-error-style {contextual|short}` and `-color {auto|always|never}`.
4. `olangrun` executes unbounded bytecode programs with generational GC, `TailCall` constant-stack frames, boxed `Int32`/`Int64`/`Nativeint`, generative exceptions/effects, C FFI dispatch, and the full 80-unit `stdlib.ocma`; `olang-repl` provides an interactive multi-line TTY session via `TtyReadlinePort`; `olang-debug` records structural-sharing `Arc`-COW periodic snapshots for scalable reverse time-travel stepping; `olang-fmt` layouts AST-attached interior comments via a width-aware Wadler/Oppen `DocIR` engine without spurious `;;`; and `olang-lsp` performs error-recovering multi-file UTF-16 analysis with Dune / `.merlin` project discovery.
