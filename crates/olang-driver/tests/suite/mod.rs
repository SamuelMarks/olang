// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Partitioned integration test submodules for `olang-driver`.

/// Direct Mach-O `ld`, live native executable E2E, `stdlib-stat-index.bin`, and OCaml 5.5.2 Phase 3A E2E tests.
mod driver_e2e_native;
/// CLI flag parsing, ELF LTO/platform linker flags, AST dependency scanner, and startup wrapper tests.
mod driver_flags_and_dep_graph;
/// Mocked driver phases, `LazyMeliorBackend`, in-memory export wrappers, and startup object mode tests.
mod driver_mocked_link_modes;
/// Windows MSVC (`vswhere` / Windows 11 SDK) discovery, COFF `cl.exe`/`lld-link` `.rsp`, and Phase M5 tests.
mod driver_msvc_coff;
/// Single-unit Dune modes, `-ppx`, `.cmxa`/`.cmxs`/`-pack`/`-output-obj`, scoped `let module`, and linker tails.
mod dune_archives_pack_and_scopes;
/// 80-unit `STDLIB_BUILD_ORDER`, Dune probes/config tables, virtual `.mli` overlay, ELF PIE, and `.cmxa`/`.ocmt` codecs.
mod dune_probes_flags_and_codecs;
/// `ocamlopt`/`ocamlmklib` personas, Dune flags, COFF/Mach-O linker tails, and mixed `.ml`/`.mli` staging errors.
mod phase4a_coff_and_staging_errors;
/// 58+-key `-config` magic styles, `-for-pack` IR/OCMX rewriters, `olang-mklib`, `.cma` failsafe, and opam aliases.
mod phase4a_config_pack_mklib;
/// Parallel Kahn wave builds, early `-stop-after`/`-i` stages, SCC `--asyncify-onlylist`, and dual `-for-pack` E2E.
mod phase4a_parallel_and_onlylist;
/// `WebAssembly` CLI flags, memory bounds, toolchain discovery, and `.mjs`/`.d.ts`/`.wit` bindings tests.
mod wasm_cli_and_bindings;
/// `WebAssembly` driver link modes, C stubs, Harvard extern stub normalization, and remaining Wasm branch edges.
mod wasm_link_modes_and_stubs;
/// `wasm-ld` / `wasm-opt` specs, WAT Asyncify rewriting, Split-DWARF, binary validation, and SPDX/hygiene audit.
mod wasm_postlink_and_dwarf;
