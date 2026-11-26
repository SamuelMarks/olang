<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# Clean-Room Governance & Specification Protocol

## Information Firewall

1. Contributors MUST NEVER inspect, copy, translate, or paraphrase compiler source files or `testsuite/` files from upstream `ocaml/ocaml`.
2. Contributors MUST NEVER copy verbatim prose or verbatim example blocks from documentation distributed under ShareAlike licenses.
3. Uncopyrightable mathematical typing rules, EBNF syntax grammars, bit-level ABI tag encodings, and black-box subprocess observations against installed OCaml 5 binaries are recorded in original prose under `specs/`.

## Provenance Requirements

1. Every tracked file in this repository MUST declare `SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception` within its first 5 lines.
2. Every first-party `.ml`, `.mli`, and `.mlir` test file under `tests/lit/` and `tests/conformance/` (excluding `Inputs/` fixtures) MUST cite `SPEC: specs/<doc>.md#<anchor>` within its first 10 lines.
3. External permissively licensed test corpora (`MIT`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Unlicense`, `0BSD`, `CC0-1.0`, `Apache-2.0`) MUST be staged exclusively outside the Git worktree under `target/corpus/`.

## Black-Box Oracle Probing

1. Installed `ocamlc.opt` and `ocamlopt.opt` 5.x executables may be invoked strictly as external black-box subprocesses via `ProcessPort`.
2. Calibration runs compile each test with both `ocamlc.opt` and `ocamlopt.opt` in isolated temporary sandboxes and assert matching exit status, stdout, and normalized stderr.
