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
