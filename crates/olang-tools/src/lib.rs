// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Clean-room OCaml 5.5 platform tools: `olang-lex`, `olang-yacc`, `olang-dep`, `olang-objinfo`,
//! `olang-fmt`, `olang-doc`, and `olang-lsp`.

/// Unified CLI parser and subcommand/`argv[0]` dispatcher for `olang-tools`.
///
pub mod cli;
/// AST-scoped `ocamldep`-compatible module dependency analyzer (`olang-dep`).
///
pub mod dep_tool;
/// Clean-room `(** ... *)` docstring HTML and Markdown API documentation generator (`olang-doc`).
///
pub mod doc_gen;
/// Comment-preserving canonical OCaml 5.5 formatter CLI (`olang-fmt`).
///
pub mod fmt_tool;
/// `.mll` regular-expression lexer generator targeting `Stdlib.Lexing` (`olang-lex`).
///
pub mod lex_gen;
/// Clean-room JSON-RPC 2.0 Language Server Protocol implementation (`olang-lsp`).
///
pub mod lsp;
/// Compiled interface, summary, bytecode, and archive inspector (`olang-objinfo`).
///
pub mod objinfo;
/// `.mly` LR(0)/SLR(1) parser generator targeting `Stdlib.Parsing` (`olang-yacc`).
///
pub mod yacc_gen;

pub use cli::{
    OLANG_TOOLS_VERSION, ObjInfoOutputFormat, ToolsCliExecution, ToolsCommand, YaccReportMode,
    execute_tools_command, execute_tools_from_env_args, execute_tools_from_env_args_with_stdio,
    parse_tools_env_args,
};
pub use dep_tool::{
    DepAliasDepsPolicy, DepAllMode, DepAsMapMode, DepConfig, DepFileKind, DepLineStyle,
    DepOutputMode, DepSharedMode, DepSlashStyle, DepTargetFilter, analyze_dependencies,
    extract_module_alias_map, extract_unit_dependencies, module_name_of_file,
};
pub use doc_gen::{
    DocFormat, DocItem, DocItemKind, DocModule, ParsedOcamlDoc, extract_hover_docstrings_by_name,
    extract_module_docs, generate_docs_for_source,
};
pub use fmt_tool::{
    FmtGrammarKind, FmtMode, FmtOptions, FmtOutsideProjectPolicy, FmtProfile,
    JANESTREET_FMT_MARGIN, MIN_FMT_MARGIN, execute_fmt, execute_fmt_with_options,
    format_ocaml_buffer, format_ocaml_buffer_with_options,
};
pub use lex_gen::{
    LexClause, LexRegex, LexRule, LexRuleMode, LexSpec, compile_mll_to_ocaml, generate_ocaml_lexer,
    parse_mll_spec,
};
pub use lsp::{
    ContentLengthTransport, InMemoryLspTransport, LspDiagnostic, LspLifecycle, LspPosition,
    LspRange, LspServer, LspTransport,
};
pub use objinfo::{
    CMXA_MAGIC, CMXS_PLUGIN_MAGIC, OCMO_MAGIC, OCMT_V1_MAGIC, ObjInfoSummary,
    format_objinfo_summary, inspect_artifact_file, summarize_artifact_bytes,
    summarize_artifact_file, summarize_artifact_units_bytes, summarize_artifact_units_file,
};
pub use yacc_gen::{
    AssocKind, ProductionRule, TokenDecl, YaccGenerated, YaccSpec, compile_mly_grammar,
    parse_mly_spec,
};
