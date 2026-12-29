// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! End-to-end generator, dependency, objinfo, formatter, doc, LSP, and CLI subprocess tests.

use olang_codegen::ExactArity;
use olang_codegen::InlineableFunctionSummary;
use olang_codegen::OcmxExportSymbol;
use olang_codegen::OcmxSummary;
use olang_codegen::PurityFlag;
use olang_codegen::UncurriedSymbolName;
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::SemaConfig;
use olang_sema::check_implementation;
use olang_sema::check_interface;
use olang_sema::emit_verified_cmi;
use olang_syntax::parser::parse_implementation;
use olang_syntax::parser::parse_interface;
use olang_tools::AssocKind;
use olang_tools::CMXA_MAGIC;
use olang_tools::ContentLengthTransport;
use olang_tools::DepConfig;
use olang_tools::DepLineStyle;
use olang_tools::DepOutputMode;
use olang_tools::DepTargetFilter;
use olang_tools::DocFormat;
use olang_tools::DocItemKind;
use olang_tools::FmtMode;
use olang_tools::InMemoryLspTransport;
use olang_tools::LexRuleMode;
use olang_tools::LspLifecycle;
use olang_tools::LspPosition;
use olang_tools::LspRange;
use olang_tools::LspServer;
use olang_tools::LspTransport;
use olang_tools::OCMO_MAGIC;
use olang_tools::OLANG_TOOLS_VERSION;
use olang_tools::ObjInfoOutputFormat;
use olang_tools::ToolsCommand;
use olang_tools::YaccReportMode;
use olang_tools::analyze_dependencies;
use olang_tools::compile_mll_to_ocaml;
use olang_tools::compile_mly_grammar;
use olang_tools::execute_fmt;
use olang_tools::execute_tools_command;
use olang_tools::execute_tools_from_env_args;
use olang_tools::extract_hover_docstrings_by_name;
use olang_tools::extract_module_docs;
use olang_tools::extract_unit_dependencies;
use olang_tools::format_ocaml_buffer;
use olang_tools::generate_docs_for_source;
use olang_tools::inspect_artifact_file;
use olang_tools::module_name_of_file;
use olang_tools::parse_mll_spec;
use olang_tools::parse_mly_spec;
use olang_tools::parse_tools_env_args;
use olang_tools::summarize_artifact_bytes;
use olang_tools::summarize_artifact_file;
use olang_types::compiler::OptimizationLevel;
use olang_types::compiler::TargetTriple;
use olang_types::compiler::UpperIdent;
use olang_types::paths::NonEmptyText;
use serde_json::Value;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::io::Cursor;
use std::path::Path;
use std::path::PathBuf;
use std::process::Command;

/// Non-panicking boolean assertion helper for `olang-tools` tests.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
pub(super) fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "tools_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Typechecks `mli_src` and writes a verified `.ocmi` artifact to `cmi_path` on `fs`.
///
/// # Arguments
/// * `fs` - Target [`InMemoryFs`].
/// * `mli_path` - Logical `.mli` path.
/// * `cmi_path` - Output `.ocmi` path.
/// * `mli_src` - OCaml `.mli` source text.
///
/// # Errors
/// Returns [`OlangError`] on typecheck or serialization failure.
pub(super) fn write_test_cmi(
    fs: &InMemoryFs,
    mli_path: &Path,
    cmi_path: &Path,
    mli_src: &str,
) -> OlangResult<()> {
    let cfg = SemaConfig {
        include_dirs: mli_path
            .parent()
            .map(Path::to_path_buf)
            .into_iter()
            .collect(),
        emit_ocmi_output: Some(cmi_path.to_path_buf()),
        ..SemaConfig::default()
    };
    let typed = check_interface(mli_path, mli_src, &cfg, Some(fs))?;
    let _ = emit_verified_cmi(&typed, mli_path, &cfg, Some(fs))?;
    Ok(())
}

/// Writes a length-prefixed (`u32` little-endian) UTF-8 string into `buf`.
///
/// # Arguments
/// * `buf` - Destination byte vector.
/// * `s` - UTF-8 text.
pub(super) fn push_len_str(buf: &mut Vec<u8>, s: &str) {
    let len = u32::try_from(s.len()).unwrap_or(0);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// Tests `olang-lex` `.mll` parsing, longest/shortest DFA compilation, `as` captures, and `#line` directives.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn lex_generator_longest_shortest_captures_and_errors() -> OlangResult<()> {
    let mll = r#"{
(* Header comment *)
type tok = INT of string | SIGNED of char * string | IDENT of string | COMMENT of string | EOF
}
let digit = ['0'-'9']
let alpha = ['a'-'z' 'A'-'Z' '_']
let hex_a = ['\x41' '\065' '\n' '\r' '\t' '\b' '\\' '\'' '\"']

rule token depth = parse
  | [' ' '\t' '\n']+ { token depth lexbuf }
  | (['+' '-'] as sign) (digit+ as digits) { SIGNED (sign, digits) }
  | digit+ as raw_num { INT raw_num }
  | "let" | 'x' | _? "" { IDENT (Lexing.lexeme lexbuf) }
  | alpha (alpha | digit)* { IDENT (Lexing.lexeme lexbuf) }
  | "(*" { comment (depth + 1) lexbuf }
  | eof { EOF }
and comment depth = shortest
  | ([^ '*']* "*)") as body { let _ = depth in COMMENT body }
{
let entry buf = token 0 buf
}
"#;
    let path = Path::new("scanner.mll");
    let spec = parse_mll_spec(path, mll)?;
    check(
        spec.header.is_some() && spec.trailer.is_some(),
        "header & trailer",
    )?;
    check(spec.definitions.len() == 3, "three let definitions")?;
    check(spec.rules.len() == 2, "two mutually recursive rules")?;
    check(
        spec.rules
            .first()
            .is_some_and(|r| r.mode == LexRuleMode::Longest)
            && spec
                .rules
                .get(1)
                .is_some_and(|r| r.mode == LexRuleMode::Shortest),
        "longest and shortest modes",
    )?;

    let generated = compile_mll_to_ocaml(path, mll)?;
    check(
        generated.contains("# 1 \"scanner.mll\"") && generated.contains("Lexing.lexbuf"),
        "#line directives and Lexing.lexbuf",
    )?;
    let _ast = parse_implementation(Path::new("scanner.ml"), &generated)?;

    // Error diagnostics on malformed .mll specs.
    for bad in [
        "{ unclosed header",
        "let x = unknown_macro\nrule r = parse | 'a' { () }",
        "let 123 = 'a'",
        "rule r = parse",
        "rule r = invalid_mode | 'a' { () }",
        "rule r = parse | ['z'-'a' { () }",
        "rule r = parse | \"unclosed { () }",
        "rule r = parse | 'a' { \"unclosed action string }",
        "(* unclosed comment",
    ] {
        check(
            compile_mll_to_ocaml(path, bad).is_err(),
            "expected .mll error",
        )?;
    }
    Ok(())
}

/// Tests `olang-yacc` `.mly` parsing, LALR(1) table generation, precedence/conflicts, and OCaml typechecking.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn yacc_generator_lalr_typechecked_output_and_conflicts() -> OlangResult<()> {
    let calc_mly = r"%{
(* Calculator header *)
let apply_neg x = 0 - x
%}
%token EOF PLUS MINUS STAR POW UMINUS LPAREN RPAREN
%token <int> INT
%left PLUS MINUS
%left STAR
%right POW
%nonassoc UMINUS
%start main
%type <int> main
%%
main:
  | opt_prefix expr EOF { $1 + $2 }
;
opt_prefix:
  | /* empty epsilon production */ { 0 }
;
expr:
  | INT { $1 }
  | expr PLUS expr { $1 + $3 }
  | expr MINUS expr { $1 - $3 }
  | expr STAR expr { $1 * $3 }
  | expr POW expr { $1 + $3 }
  | MINUS expr %prec UMINUS { apply_neg $2 }
  | LPAREN expr RPAREN { $2 }
;
%%
let version_tag = 55
";
    let mly_path = Path::new("calc.mly");
    let spec = parse_mly_spec(mly_path, calc_mly)?;
    check(
        spec.precedences
            .first()
            .is_some_and(|(a, _)| *a == AssocKind::Left),
        "%left assoc parsed",
    )?;
    let out = compile_mly_grammar(mly_path, calc_mly)?;
    check(
        out.shift_reduce_conflicts == 0 && out.reduce_reduce_conflicts == 0,
        "precedence resolves all calc conflicts",
    )?;
    check(
        out.report_output.contains("State 0:") && out.ml_source.contains("# 1 \"calc.mly\""),
        "report states and #line directive",
    )?;

    let fs = InMemoryFs::new();
    write_test_cmi(
        &fs,
        Path::new("inc/lexing.mli"),
        Path::new("inc/lexing.ocmi"),
        "type position = { pos_fname : string; pos_lnum : int; pos_bol : int; pos_cnum : int }\nval dummy_pos : position\ntype lexbuf = { mutable lex_abs_pos : int; mutable lex_curr_pos : int; mutable lex_start_p : position; mutable lex_curr_p : position }\n",
    )?;
    write_test_cmi(
        &fs,
        Path::new("inc/parsing.mli"),
        Path::new("inc/parsing.ocmi"),
        "exception Parse_error\nval symbol_start_pos : unit -> Lexing.position\nval symbol_end_pos : unit -> Lexing.position\nval rhs_start_pos : int -> Lexing.position\nval rhs_end_pos : int -> Lexing.position\nval symbol_start : unit -> int\nval symbol_end : unit -> int\nval rhs_start : int -> int\nval rhs_end : int -> int\n",
    )?;
    let sema_cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("inc")],
        emit_ocmi_output: None,
        ..SemaConfig::default()
    };
    let _ = parse_interface(Path::new("calc.mli"), &out.mli_source)?;
    let _ = check_interface(Path::new("calc.mli"), &out.mli_source, &sema_cfg, Some(&fs))?;
    let _ = parse_implementation(Path::new("calc.ml"), &out.ml_source)?;
    let _ = check_implementation(Path::new("calc.ml"), &out.ml_source, &sema_cfg, Some(&fs))?;

    let ambig = "%token A EOF\n%start s\n%type <int> s\n%%\ns: a EOF { $1 } | b EOF { $1 } ;\na: A { 1 } | a A { $1 } ;\nb: A { 2 } ;\n";
    let ambig_out = compile_mly_grammar(Path::new("ambig.mly"), ambig)?;
    check(
        ambig_out.reduce_reduce_conflicts >= 1 || ambig_out.shift_reduce_conflicts >= 1,
        "ambiguous grammar reports conflicts",
    )?;

    for bad in [
        "%token A",
        "%unknown_dir\n%%\ns: A { 1 };",
        "%token A\n%%\ns: A { 1 };",
        "%token A\n%start s\n%%\ns: A { 1 };",
        "%token A\n%start missing\n%type <int> missing\n%%\ns: A { 1 };",
    ] {
        check(
            compile_mly_grammar(mly_path, bad).is_err(),
            "expected .mly error",
        )?;
    }
    Ok(())
}

/// Tests `olang-dep` across `.ml` / `.mli` AST constructs, Makefile modes, `-modules`, `-sort`, and cycle errors.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn dep_analyzer_ast_scoping_makefile_and_toposort() -> OlangResult<()> {
    check(
        module_name_of_file(Path::new("dir/foo_bar.ml")) == "Foo_bar",
        "module stem",
    )?;
    let rich_ml = r"
open Alpha
module LocalShadow = struct let v = 1 end
type t = LocalShadow.t * Beta.item
let f (x : Gamma.arg) =
  let module Inner = Delta in
  let open Epsilon in
  let r = { Zeta.field = Eta.make x } in
  let a = [| r.Theta.sub |] in
  if a.(0) = Iota.zero then
    match Kappa.run () with
    | Lambda.Ok v -> v
    | effect Mu.Eff, k -> Nu.resume k
    | exception Xi.Boom -> Omicron.fallback
  else
    let obj = new Pi.cls in
    let m = (module Rho : Sigma.S) in
    let _ = (obj :> Tau.base) in
    let _ = m in
    Upsilon.finish
";
    let deps =
        extract_unit_dependencies(Path::new("main.ml"), rich_ml, &[String::from("Std_open")])?;
    check(
        deps.contains("Alpha")
            && deps.contains("Beta")
            && deps.contains("Upsilon")
            && deps.contains("Std_open")
            && !deps.contains("LocalShadow")
            && !deps.contains("Inner")
            && !deps.contains("Main"),
        "external modules extracted and local modules shadowed",
    )?;

    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("lib/alpha.mli"), b"type t = int\n")?;
    fs.write_bytes(Path::new("lib/alpha.ml"), b"type t = int\nlet x = 1\n")?;
    fs.write_bytes(Path::new("app.mli"), b"val ans : Alpha.t\n")?;
    fs.write_bytes(Path::new("app.ml"), b"let ans = Alpha.x\n")?;

    let files = vec![
        PathBuf::from("app.ml"),
        PathBuf::from("lib/alpha.ml"),
        PathBuf::from("lib/alpha.mli"),
        PathBuf::from("app.mli"),
    ];
    let sorted = analyze_dependencies(
        &files,
        &DepConfig {
            mode: DepOutputMode::TopologicalSort,
            include_dirs: vec![PathBuf::from("lib")],
            implicit_opens: Vec::new(),
            ..DepConfig::default()
        },
        &fs,
    )?;
    let toks: Vec<&str> = sorted.split_whitespace().collect();
    let pos_of = |name: &str| toks.iter().position(|&s| s == name);
    check(
        pos_of("lib/alpha.mli") < pos_of("lib/alpha.ml")
            && pos_of("lib/alpha.mli") < pos_of("app.mli")
            && pos_of("lib/alpha.ml") < pos_of("app.ml"),
        "topological sort respects .mli -> .ml and cross-unit edges",
    )?;

    let mk_one = analyze_dependencies(
        &files,
        &DepConfig {
            mode: DepOutputMode::Makefile {
                targets: DepTargetFilter::Both,
                line_style: DepLineStyle::OneLine,
            },
            include_dirs: vec![PathBuf::from("lib")],
            implicit_opens: Vec::new(),
            ..DepConfig::default()
        },
        &fs,
    )?;
    let mk_one_norm = mk_one.replace('\\', "/");
    check(
        mk_one_norm.contains("app.cmo : lib/alpha.cmi app.cmi")
            && mk_one_norm.contains("app.cmx : lib/alpha.cmx app.cmi"),
        "Makefile cmo/cmx dependency lines",
    )?;
    verify_dep_cycle_rejected(&fs)
}

/// Verifies that `analyze_dependencies` in topological-sort mode rejects circular module dependencies.
///
/// # Arguments
/// * `fs` - Shared [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn verify_dep_cycle_rejected(fs: &InMemoryFs) -> OlangResult<()> {
    fs.write_bytes(Path::new("cyc_a.ml"), b"let x = Cyc_b.y\n")?;
    fs.write_bytes(Path::new("cyc_b.ml"), b"let y = Cyc_a.x\n")?;
    let sort_cfg = DepConfig {
        mode: DepOutputMode::TopologicalSort,
        ..DepConfig::default()
    };
    let cyc_res = analyze_dependencies(
        &[PathBuf::from("cyc_a.ml"), PathBuf::from("cyc_b.ml")],
        &sort_cfg,
        fs,
    );
    check(cyc_res.is_err(), "dependency cycle rejected in -sort")
}

/// Builds synthetic `.ocmo` and `.cmxa` binary artifacts and tests `olang-objinfo` across all 4 formats.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn objinfo_inspects_ocmi_ocmx_ocmo_and_cmxa() -> OlangResult<()> {
    let fs = InMemoryFs::new();

    // 1. Real .ocmi via olang-sema.
    write_test_cmi(
        &fs,
        Path::new("math.mli"),
        Path::new("math.ocmi"),
        "val add : int -> int -> int\nval zero : int\n",
    )?;
    let cmi_sum = summarize_artifact_file(Path::new("math.ocmi"), &fs)?;
    check(
        cmi_sum.format == "ocmi"
            && cmi_sum.unit_name == "Math"
            && cmi_sum
                .exported_functions
                .contains(&(String::from("add"), 2)),
        ".ocmi summary exports and arity",
    )?;

    // 2. Real .ocmx via olang-codegen OcmxSummary.
    let ocmx = OcmxSummary {
        unit_name: UpperIdent::new("Math")?,
        target_triple: TargetTriple::new("aarch64-apple-darwin")?,
        opt_level: OptimizationLevel::O2,
        exported_symbols: vec![
            OcmxExportSymbol::new(
                NonEmptyText::new("add")?,
                ExactArity::new(2)?,
                UncurriedSymbolName::new("Math__add")?,
            )
            .with_purity(PurityFlag::PureNoEffects),
        ],
        constant_closures: Vec::new(),
        inlineable_functions: vec![InlineableFunctionSummary {
            direct_entry_symbol: NonEmptyText::new("Math__add")?,
            arity: ExactArity::new(2)?,
            instruction_cost: 3,
            ir_body: NonEmptyText::new("ret i64 %0")?,
        }],
    };
    let ocmx_raw = ocmx.encode_bytes();
    fs.write_bytes(Path::new("math.ocmx"), &ocmx_raw)?;
    let ocmx_txt = inspect_artifact_file(Path::new("math.ocmx"), &fs)?;
    check(
        ocmx_txt.contains("Unit name: Math") && ocmx_txt.contains("Math__add (cost=3)"),
        ".ocmx summary and inlineable symbols",
    )?;

    // 3. OLANGBC\x01 .ocmo payload with 1 assumption and 1 export.
    let mut bc_payload = vec![1_u8]; // kind = 1 (.ocmo)
    push_len_str(&mut bc_payload, "Runner");
    push_len_str(&mut bc_payload, "runner.ml");
    push_len_str(&mut bc_payload, "val run : int -> unit");
    bc_payload.extend_from_slice(&1_u32.to_le_bytes()); // 1 assumption
    push_len_str(&mut bc_payload, "Math");
    bc_payload.extend_from_slice(&[0xAB_u8; 32]);
    bc_payload.extend_from_slice(&1_u32.to_le_bytes()); // 1 export
    push_len_str(&mut bc_payload, "run");
    bc_payload.extend_from_slice(&1_u16.to_le_bytes());
    bc_payload.extend_from_slice(&0_u32.to_le_bytes()); // 0 constants
    bc_payload.extend_from_slice(&0_u32.to_le_bytes()); // 0 functions
    let bc_sha: [u8; 32] = Sha256::digest(&bc_payload).into();
    let mut bc_file_bytes = b"#!/usr/bin/env olangrun\n".to_vec();
    bc_file_bytes.extend_from_slice(OCMO_MAGIC);
    bc_file_bytes.extend_from_slice(&bc_sha);
    bc_file_bytes.extend_from_slice(&bc_payload);
    fs.write_bytes(Path::new("runner.ocmo"), &bc_file_bytes)?;
    let ocmo_sum = summarize_artifact_file(Path::new("runner.ocmo"), &fs)?;
    check(
        ocmo_sum.unit_name == "Runner" && ocmo_sum.assumptions.len() == 1,
        ".ocmo summary with shebang",
    )?;
    verify_cmxa_and_unknown_magic(&fs)
}

/// Verifies `.cmxa` companion `.ocmx` inspection and unknown magic rejection.
///
/// # Arguments
/// * `fs` - Shared [`InMemoryFs`] containing `math.ocmx`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
fn verify_cmxa_and_unknown_magic(fs: &InMemoryFs) -> OlangResult<()> {
    // 4. OLANGCMXA\x01 .cmxa referencing companion math.ocmx on fs.
    let mut cmxa_payload = Vec::new();
    push_len_str(&mut cmxa_payload, "libmath.a");
    cmxa_payload.extend_from_slice(&1_u32.to_le_bytes()); // 1 unit
    push_len_str(&mut cmxa_payload, "Math");
    push_len_str(&mut cmxa_payload, "camlMath__entry");
    push_len_str(&mut cmxa_payload, "math.ocmx");
    push_len_str(&mut cmxa_payload, &"cd".repeat(32));
    cmxa_payload.extend_from_slice(&0_u32.to_le_bytes()); // ccopts
    cmxa_payload.extend_from_slice(&0_u32.to_le_bytes()); // cclibs
    let cmxa_sha: [u8; 32] = Sha256::digest(&cmxa_payload).into();
    let mut cmxa_bytes = CMXA_MAGIC.to_vec();
    cmxa_bytes.extend_from_slice(&cmxa_sha);
    cmxa_bytes.extend_from_slice(&cmxa_payload);
    fs.write_bytes(Path::new("libmath.cmxa"), &cmxa_bytes)?;
    let cmxa_sum = summarize_artifact_file(Path::new("libmath.cmxa"), fs)?;
    check(
        cmxa_sum.format == "cmxa"
            && !cmxa_sum.exported_functions.is_empty()
            && !cmxa_sum.inlineable_symbols.is_empty(),
        ".cmxa inspects companion .ocmx",
    )?;
    check(
        summarize_artifact_bytes(Path::new("bad.bin"), b"UNKNOWN_MAGIC", None).is_err(),
        "unknown magic rejected",
    )
}

/// Tests `olang-fmt` and `olang-doc` (Markdown and HTML5 rendering with `@param`/`@return`/`@raise` and `{!ref}`).
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn fmt_and_doc_generators_preserve_comments_and_render_html_md() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let messy = "(* header *)\nlet   add   x   y =   x+y\n";
    let clean = format_ocaml_buffer(Path::new("messy.ml"), messy)?;
    check(
        clean.contains("(* header *)") && clean != messy,
        "comment-preserving format",
    )?;

    fs.write_bytes(Path::new("a.ml"), messy.as_bytes())?;
    check(
        execute_fmt(FmtMode::CheckFormatted, &[PathBuf::from("a.ml")], "", &fs).is_err(),
        "--check fails on unformatted file",
    )?;
    let _ = execute_fmt(FmtMode::WriteInPlace, &[PathBuf::from("a.ml")], "", &fs)?;
    let _ = execute_fmt(FmtMode::CheckFormatted, &[PathBuf::from("a.ml")], "", &fs)?;
    check(
        execute_fmt(FmtMode::CheckFormatted, &[], "", &fs).is_err(),
        "--check requires file",
    )?;

    let documented_mli = r"(** Arithmetic helpers for [olang] see {!Math.clamp} and {!clamp}. *)

(** Primary numeric alias. *)
type t = int

(** Out-of-bounds error. *)
exception Out_of_bounds of string

(** Clamps [x] into `[lo, hi]` with `<safe>` bounds & quotes.
    @param lo Lower inclusive bound
    @param hi Upper inclusive bound
    @return Clamped value
    @raise Out_of_bounds when `lo > hi` *)
val clamp : t -> t -> t -> t

(** Nested signature. *)
module type S = sig val id : int -> int end

(** Nested module. *)
module Sub : S
";
    let doc_mod = extract_module_docs(Path::new("math.mli"), documented_mli)?;
    check(
        doc_mod.module_name == "Math" && doc_mod.module_doc.is_some(),
        "module overview doc",
    )?;
    check(
        doc_mod
            .items
            .iter()
            .any(|i| i.kind == DocItemKind::Value && i.name == "clamp"),
        "clamp value item extracted",
    )?;
    let md = generate_docs_for_source(Path::new("math.mli"), documented_mli, DocFormat::Markdown)?;
    let html = generate_docs_for_source(Path::new("math.mli"), documented_mli, DocFormat::Html)?;
    check(
        md.contains("# Module `Math`")
            && md.contains("**Parameters:**")
            && md.contains("**Returns:**")
            && md.contains("**Raises:**"),
        "Markdown sections rendered",
    )?;
    check(
        html.contains("<!DOCTYPE html>")
            && html.contains("&lt;safe&gt;")
            && html.contains("href=\"Math.html#clamp\""),
        "HTML5 escaping and cross-links",
    )?;
    let hover_docs = extract_hover_docstrings_by_name(Path::new("math.mli"), documented_mli);
    check(
        hover_docs.contains_key("clamp"),
        "hover docstring lookup map",
    )?;
    Ok(())
}

/// Tests `olang-lsp` `ContentLengthTransport` framing and full `LspServer` request/notification lifecycle.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn lsp_server_diagnostics_hover_definition_completion_symbols_and_formatting() -> OlangResult<()> {
    // 1. Wire Content-Length transport roundtrip and error paths.
    let mut wire = Vec::new();
    {
        let mut writer_tx = ContentLengthTransport::new(Cursor::new(Vec::<u8>::new()), &mut wire);
        writer_tx.write_message(r#"{"jsonrpc":"2.0","method":"initialized"}"#)?;
        let _parts = writer_tx.into_parts();
    }
    let mut reader_tx = ContentLengthTransport::new(Cursor::new(wire), Vec::<u8>::new());
    let first = reader_tx.read_message()?;
    let second = reader_tx.read_message()?;
    check(
        first.is_some() && second.is_none(),
        "framed message + clean EOF",
    )?;

    for bad_wire in [
        &b"Content-Type: application/json\r\n\r\n{}"[..],
        &b"Content-Length: nope\r\n\r\n"[..],
        &b"Content-Length: 5\r\n"[..],
        &b"Content-Length: 50\r\n\r\nshort"[..],
        &b"Content-Length: 2\r\n\r\n\xFF\xFE"[..],
    ] {
        let mut bad_tx = ContentLengthTransport::new(Cursor::new(bad_wire), Vec::<u8>::new());
        check(
            bad_tx.read_message().is_err(),
            "malformed LSP wire rejected",
        )?;
    }

    // 2. Full in-memory LSP session with cross-module -I .ocmi, warnings, hover, def, completion, symbols, fmt.
    let fs = InMemoryFs::new();
    write_test_cmi(
        &fs,
        Path::new("inc/helper.mli"),
        Path::new("inc/helper.ocmi"),
        "val scale : int -> int\n",
    )?;

    let uri = "file:///workspace/demo.ml";
    let src = "(** Doubles input. *)\nlet double x = x + x\nlet partial = function true -> double 21\nlet res   =   Helper.scale (double 5)\n";

    let mut tx = InMemoryLspTransport::new();
    for msg in [
        json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}),
        json!({"jsonrpc":"2.0","method":"initialized","params":{}}),
        json!({"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":uri,"languageId":"ocaml","version":1,"text":src}}}),
        json!({"jsonrpc":"2.0","id":2,"method":"textDocument/hover","params":{"textDocument":{"uri":uri},"position":{"line":3,"character":29}}}),
        json!({"jsonrpc":"2.0","id":3,"method":"textDocument/definition","params":{"textDocument":{"uri":uri},"position":{"line":3,"character":29}}}),
        json!({"jsonrpc":"2.0","id":4,"method":"textDocument/completion","params":{"textDocument":{"uri":uri},"position":{"line":3,"character":21}}}),
        json!({"jsonrpc":"2.0","id":5,"method":"textDocument/documentSymbol","params":{"textDocument":{"uri":uri}}}),
        json!({"jsonrpc":"2.0","id":6,"method":"textDocument/formatting","params":{"textDocument":{"uri":uri}}}),
        json!({"jsonrpc":"2.0","id":7,"method":"custom/unknown","params":{}}),
        json!({"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":uri,"version":2},"contentChanges":[{"text":"let ok = 1 +\n"}]}}),
        json!({"jsonrpc":"2.0","method":"textDocument/didClose","params":{"textDocument":{"uri":uri}}}),
        json!({"jsonrpc":"2.0","id":8,"method":"shutdown"}),
        json!({"jsonrpc":"2.0","method":"exit"}),
    ] {
        tx.push_client_json(msg.to_string());
    }

    let mut server = LspServer::new(vec![PathBuf::from("inc")]);
    server.serve_loop(&mut tx, Some(&fs))?;
    check(
        server.lifecycle() == LspLifecycle::Exited,
        "server exited cleanly",
    )?;

    let joined = tx.outgoing.join("\n");
    check(
        joined.contains("\"code\":\"W8\""),
        "W8 non-exhaustive match warning published",
    )?;
    check(
        joined.contains("int -> int") && joined.contains("Doubles input."),
        "hover type + docstring",
    )?;
    check(
        joined.contains("\"line\":1"),
        "goto-definition points to line 1 (let double)",
    )?;
    check(
        joined.contains("\"label\":\"scale\""),
        "Helper. dot-completion resolved from .ocmi",
    )?;
    check(
        joined.contains("\"newText\""),
        "olang-fmt TextEdit returned",
    )?;
    check(joined.contains("-32601"), "unknown method returns -32601")?;
    let _pos = LspRange {
        start: LspPosition::default(),
        end: LspPosition {
            line: 1,
            character: 2,
        },
    };
    Ok(())
}

/// Tests `olang-tools` CLI subcommands, `argv[0]` aliases, and the compiled `olang-tools` binary.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn cli_subcommands_aliases_and_binary_subprocess() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("t.mll"), b"rule tok = parse | 'a' { 1 }\n")?;
    fs.write_bytes(
        Path::new("g.mly"),
        b"%token A EOF\n%start s\n%type <int> s\n%%\ns: A EOF { 1 };\n",
    )?;
    fs.write_bytes(Path::new("m.ml"), b"(** Doc *)\nlet x=1\n")?;
    write_test_cmi(
        &fs,
        Path::new("m.mli"),
        Path::new("m.ocmi"),
        "val x : int\n",
    )?;

    let ver = execute_tools_from_env_args(
        &[String::from("olang-tools"), String::from("--version")],
        b"",
        &fs,
    )?;
    check(ver.stdout.contains(OLANG_TOOLS_VERSION), "--version banner")?;

    // Exercise every tool persona via argv[0] aliases and subcommands.
    let _ = execute_tools_from_env_args(
        &[
            String::from("olang-lex"),
            String::from("-q"),
            String::from("t.mll"),
        ],
        b"",
        &fs,
    )?;
    check(fs.exists(Path::new("t.ml")), "olang-lex wrote t.ml")?;

    let _ = execute_tools_from_env_args(
        &[
            String::from("olang-tools"),
            String::from("yacc"),
            String::from("-v"),
            String::from("-q"),
            String::from("g.mly"),
        ],
        b"",
        &fs,
    )?;
    check(
        fs.exists(Path::new("g.ml"))
            && fs.exists(Path::new("g.mli"))
            && fs.exists(Path::new("g.output")),
        "olang-yacc wrote .ml, .mli, .output",
    )?;

    let dep_exec = execute_tools_from_env_args(
        &[
            String::from("olang-dep"),
            String::from("-modules"),
            String::from("m.ml"),
        ],
        b"",
        &fs,
    )?;
    check(dep_exec.stdout.contains("m.ml:"), "olang-dep -modules")?;

    let obj_json = execute_tools_from_env_args(
        &[
            String::from("olang-objinfo"),
            String::from("--json"),
            String::from("m.ocmi"),
        ],
        b"",
        &fs,
    )?;
    let parsed_json: Value =
        serde_json::from_str(&obj_json.stdout).map_err(|e| OlangError::JsonParse {
            context: String::from("test"),
            message: e.to_string(),
        })?;
    check(parsed_json.is_array(), "olang-objinfo --json")?;

    let fmt_stdin = execute_tools_from_env_args(&[String::from("olang-fmt")], b"let y=2\n", &fs)?;
    check(fmt_stdin.stdout.contains("let y = 2"), "olang-fmt stdin")?;

    let _ = execute_tools_from_env_args(
        &[
            String::from("olang-doc"),
            String::from("--html"),
            String::from("-o"),
            String::from("docs_dir"),
            String::from("m.ml"),
        ],
        b"",
        &fs,
    )?;
    check(
        fs.exists(Path::new("docs_dir/m.html")),
        "olang-doc html dir output",
    )?;

    verify_lsp_and_direct_command_execution(&fs)
}

/// Exercises `olang-lsp --stdio`, `parse_tools_env_args`, and direct `execute_tools_command` execution.
///
/// # Arguments
/// * `fs` - Populated [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_lsp_and_direct_command_execution(fs: &InMemoryFs) -> OlangResult<()> {
    let exit_msg = r#"{"jsonrpc":"2.0","method":"exit"}"#;
    let framed = format!("Content-Length: {}\r\n\r\n{exit_msg}", exit_msg.len());
    let _ = execute_tools_from_env_args(
        &[String::from("olang-lsp"), String::from("--stdio")],
        framed.as_bytes(),
        fs,
    )?;

    let parsed_cmd = parse_tools_env_args(&[
        String::from("olang-tools"),
        String::from("yacc"),
        String::from("g.mly"),
    ])?;
    check(
        matches!(
            parsed_cmd,
            ToolsCommand::Yacc {
                report_mode: YaccReportMode::Quiet,
                ..
            }
        ),
        "parse_tools_env_args Yacc",
    )?;
    let mut empty_in = Cursor::new(Vec::<u8>::new());
    let mut empty_out = Vec::<u8>::new();
    let _ = execute_tools_command(
        ToolsCommand::ObjInfo {
            format: ObjInfoOutputFormat::Human,
            files: vec![PathBuf::from("m.ocmi")],
        },
        &mut empty_in,
        &mut empty_out,
        fs,
    )?;
    Ok(())
}

/// Spawns the compiled `olang-tools` binary on success and failure arguments to cover `main.rs`.
///
/// # Errors
/// Returns [`OlangError`] on spawn failure or unexpected exit code.
#[test]
fn binary_main_entrypoint_exit_codes() -> OlangResult<()> {
    let bin = env!("CARGO_BIN_EXE_olang-tools");
    let ok_status = Command::new(bin)
        .arg("--version")
        .output()
        .map_err(|e| OlangError::Io {
            path: PathBuf::from(bin),
            source: e,
        })?;
    let err_status = Command::new(bin)
        .arg("--unknown-subcommand")
        .output()
        .map_err(|e| OlangError::Io {
            path: PathBuf::from(bin),
            source: e,
        })?;
    check(
        ok_status.status.success() && !err_status.status.success(),
        "main.rs exit codes",
    )?;
    Ok(())
}

/// `BufRead` + `Write` test double returning deterministic `io::Error`s for error-path coverage.
pub(super) struct FailingIo;

impl std::io::Read for FailingIo {
    /// Always returns a simulated `io::Error`.
    ///
    /// # Returns
    /// Always `Err`.
    ///
    /// # Errors
    /// Always returns `io::Error`.
    fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("simulated read error"))
    }
}

impl std::io::BufRead for FailingIo {
    /// Always returns a simulated `io::Error`.
    ///
    /// # Returns
    /// Always `Err`.
    ///
    /// # Errors
    /// Always returns `io::Error`.
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        Err(std::io::Error::other("simulated fill_buf error"))
    }

    /// No-op buffer consumption hook.
    fn consume(&mut self, _amt: usize) {}
}

impl std::io::Write for FailingIo {
    /// Always returns a simulated `io::Error`.
    ///
    /// # Returns
    /// Always `Err`.
    ///
    /// # Errors
    /// Always returns `io::Error`.
    fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("simulated write error"))
    }

    /// Always returns a simulated `io::Error`.
    ///
    /// # Errors
    /// Always returns `io::Error`.
    fn flush(&mut self) -> std::io::Result<()> {
        Err(std::io::Error::other("simulated flush error"))
    }
}
