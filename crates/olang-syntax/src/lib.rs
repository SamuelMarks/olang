// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5.2 preprocessor, UTF-8 lexer, AST, parser, and unparser.
//!
//! Provides `#line`-aware source mapping, `-pp` preprocessing (`-E`), tokenization
//! (`-dump-tokens`), arena-allocated surface ASTs, recursive-descent/Pratt parsing, and
//! deterministic canonical pretty-printing (`-fdebug-unparse`).

/// Arena-allocated OCaml 5.5.2 surface AST nodes (`AstArena`, `Expr`, `Pattern`, `TypeExpr`, `StructItem`, `SigItem`).
pub mod ast;
/// Clean-room Wadler/Oppen `DocIR` layout engine and `.ocamlformat` `FormatStyleConfig`.
pub mod doc_ir;
/// Comment- and `#!` shebang-preserving width-aware OCaml 5.5.2 source formatter.
pub mod format;
/// Lossless UTF-8 OCaml 5.5.2 lexical analyzer and `-dump-tokens` formatter.
pub mod lexer;
/// Recursive-descent and Pratt parser entrypoints (`parse_implementation`, `parse_interface`).
pub mod parser;
/// Expression, Pratt operator loop, `let`/`match`/`try`, and `object` body parser helpers.
mod parser_exprs;
/// Module, signature, class, structure-item, and signature-item parser helpers.
mod parser_mods;
/// Pattern, formal parameter, and let-constraint parser helpers.
mod parser_pats;
/// Type-expression, `type`/`external`/`exception` declaration, and `with` constraint parser helpers.
mod parser_types;
/// Source normalization, `#line` directive scanner, and `-pp` filter runner.
pub mod preprocess;
/// Physical byte-offset to logical `(file, line, column)` resolver.
pub mod source_map;
/// Deterministic canonical pretty-printer (`unparse_implementation`, `unparse_interface`).
pub mod unparse;

/// Re-exported comment- and `#!` shebang-preserving canonical OCaml 5.5.2 formatter.
pub use format::format_ocaml_source_preserving_comments;
