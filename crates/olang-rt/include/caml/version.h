// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- version.h - Clean-Room OCaml 5.5.2 Compatibility Version ---------===//
/**
 * @file version.h
 * @brief Compile-time OCaml 5.5.2 C ABI version constants exposed by `olang-rt`.
 */

#ifndef OLANG_CAML_VERSION_H
#define OLANG_CAML_VERSION_H

/** Major version number (`5`). */
#define OCAML_VERSION_MAJOR 5
/** Minor version number (`5`). */
#define OCAML_VERSION_MINOR 5
/** Patchlevel version number (`2`). */
#define OCAML_VERSION_PATCHLEVEL 2
/** Packed decimal version integer (`M * 10000 + m * 100 + p` = `50502`). */
#define OCAML_VERSION 50502
/** Human-readable OCaml runtime compatibility string. */
#define OCAML_VERSION_STRING "5.5.2"

#endif /* OLANG_CAML_VERSION_H */
