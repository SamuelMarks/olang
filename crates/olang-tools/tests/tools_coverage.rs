// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/10-artifacts-build-and-platform-tools.md#bytecode-vm-interactive-toplevel-generators-and-lsp
//! End-to-end integration, parser/codegen, protocol, and CLI tests for `olang-tools`.

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;

use olang_codegen::{
    ExactArity, InlineableFunctionSummary, OcmxExportSymbol, OcmxSummary, PurityFlag,
    UncurriedSymbolName,
};
use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{SemaConfig, check_implementation, check_interface, emit_verified_cmi};
use olang_syntax::parser::{parse_implementation, parse_interface};
use olang_tools::{
    AssocKind, CMXA_MAGIC, ContentLengthTransport, DepConfig, DepLineStyle, DepOutputMode,
    DepTargetFilter, DocFormat, DocItemKind, FmtMode, InMemoryLspTransport, LexRuleMode,
    LspLifecycle, LspPosition, LspRange, LspServer, LspTransport, OCMO_MAGIC, OLANG_TOOLS_VERSION,
    ObjInfoOutputFormat, ToolsCommand, YaccReportMode, analyze_dependencies, compile_mll_to_ocaml,
    compile_mly_grammar, execute_fmt, execute_tools_command, execute_tools_from_env_args,
    extract_hover_docstrings_by_name, extract_module_docs, extract_unit_dependencies,
    format_ocaml_buffer, generate_docs_for_source, inspect_artifact_file, module_name_of_file,
    parse_mll_spec, parse_mly_spec, parse_tools_env_args, summarize_artifact_bytes,
    summarize_artifact_file,
};
use olang_types::{
    compiler::{OptimizationLevel, TargetTriple, UpperIdent},
    paths::NonEmptyText,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// Non-panicking boolean assertion helper for `olang-tools` tests.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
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
fn write_test_cmi(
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
fn push_len_str(buf: &mut Vec<u8>, s: &str) {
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
    check(
        mk_one.contains("app.cmo : lib/alpha.cmi app.cmi")
            && mk_one.contains("app.cmx : lib/alpha.cmx app.cmi"),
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
struct FailingIo;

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

/// Covers remaining `lex_gen.rs` and `yacc_gen.rs` branches (nested comments, captures, precedences, errors).
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn lex_and_yacc_edge_branches_and_error_diagnostics() -> OlangResult<()> {
    let adv_mll = r#"(* (x) * y (* inner *) comment *)
{
let hdr = 1
}
let a' = ['a' - 'c' '\q' '-']
let tail_dash = ['a'-]
let letter = 'l'
let let_1 = 'x'
let let'1 = 'y'
let as_1 = 'p'
let as'1 = 'q'
let eof1 = 'e'
let eof_1 = 'f'
let eof'1 = 'g'
let _u = _
rule tok = parse
  | (("ab" | "cd") as fixed_pair) (a'* as var_tail) {
      let c1 = 'x' in let c2 = '\'' in let c3 = '\x41' in let s = "a\"b" in
      let id_fn : 'a -> 'a = fun v -> v in
      (* (x) * y (* nested *) comment *)
      { ignore (c1, c2, c3, s, id_fn, fixed_pair, var_tail) }
    }
  | ("a" | "bc") ("xy" as after_var_alt) { after_var_alt }
  | ("ab" as pre_cap) "z" { pre_cap }
  | "w" ("ab" as mid_cap) "z" { mid_cap }
  | let_1 letter let'1 as_1 as'1 eof1 eof_1 eof'1 _u _ tail_dash { "" }
"#;
    let gen_lex = compile_mll_to_ocaml(Path::new("adv.mll"), adv_mll)?;
    check(
        gen_lex.contains("Lexing.sub_lexeme"),
        "TDFA submatch register sub_lexeme capture",
    )?;

    for bad_mll in [
        "let x = 'a'",
        "rule r = parse | 'a' { () }\n{ let t = 1 } trailing_garbage",
        "let ",
        "let 9 = 'a'",
        "rule r 'a'",
        "rule r = parse | abc",
        "rule r = parse | 123 { () }",
        "rule r = parse | ('a'",
        "rule r = parse | '' { () }",
        "rule r = parse | '",
        "rule r = parse | '\\",
        "rule r = parse | 'a' { (* unclosed action comment }",
    ] {
        check(
            compile_mll_to_ocaml(Path::new("b.mll"), bad_mll).is_err(),
            "expected lex error",
        )?;
    }

    // Yacc precedence ordering (rl > tl, rl < tl, %nonassoc tie removal), action string "$1", R/R tie directions.
    let prec_mly = r#"(* outer (* nested *) comment *)
%{
type box_r = { f : int }
%}
%token <int> NUM
%token CMP LOW HIGH EOF
%token EOF
%token _T'
%left LOW
%nonassoc CMP
%left HIGH
%start s e
%type <string> s
%type <int> e
%type < < m : int > > _nt'
%%
s: e EOF { let lit = "$1 \"quoted\"" in lit ^ string_of_int $1 }
 | cyc { string_of_int $1 } ;
cyc: s { int_of_string $1 } ;
e:
  | NUM { $1 }
  | e CMP e { $1 + $3 }
  | e LOW e { $1 + $3 }
  | e HIGH e { $1 * $3 }
  | a_nt { $1 }
  | b_nt { $1 }
  | a_nt opt_n NUM { $1 + $2 + $3 }
  | a_nt opt_n { $1 + $2 }
  | NUM NUM NUM NUM NUM NUM NUM NUM NUM NUM { let r = { f = $10 + $0 + $99 } in let _ = $ in r.f }
  | _nt' { 0 }
;
opt_n: { 0 } | LOW { 1 } ;
_nt': _T' { object method m = 1 end } ;
a_nt: NUM LOW { $1 } ;
b_nt: NUM LOW { $1 } ;
%%
"#;
    let y_out = compile_mly_grammar(Path::new("prec.mly"), prec_mly)?;
    check(
        y_out.reduce_reduce_conflicts >= 1,
        "R/R conflict reported in report",
    )?;
    check(
        y_out.report_output.contains("Conflicts:")
            && y_out.ml_source.contains("\"$1 \\\"quoted\\\"\""),
        "conflict banner and preserved $1 inside string literal",
    )?;

    verify_invalid_mly_diagnostics()
}

/// Verifies that malformed `.mly` grammars return structured parser-generator errors.
///
/// # Errors
/// Returns [`OlangError`] if any malformed `.mly` input unexpectedly compiles.
fn verify_invalid_mly_diagnostics() -> OlangResult<()> {
    for bad_mly in [
        "%token A\n%%\n",
        "%token A\n%start s\n%type <int> s\n%%\n",
        "/* unclosed C comment",
        "(* unclosed ML comment",
        "%{ unclosed header",
        "%type int s\n%%\ns: { 1 };",
        "%type <unclosed\n",
        "%token\n%%\ns: { 1 };",
        "not_a_directive\n%%\ns: { 1 };",
        "%token A\n%start s\n%type < (int * string) > s\n%%\ns A { 1 };",
        "%token A\n%start s\n%type <int> s\n%%\ns: A { unclosed_action",
        "%token A\n%start s\n%type <int> s\n%%\ns: A { \"unclosed_str",
        "%token A\n%start s\n%type <int> s\n%%\ns: A %prec",
        "%token A\n%start s\n%type <int> s\n%%\ns: A %prec 9",
        "%token A\n%start s\n%type <int> s\n%%\ns: A UNDECLARED { 1 };",
        "%token \n",
        "%token 123\n",
    ] {
        check(
            compile_mly_grammar(Path::new("b.mly"), bad_mly).is_err(),
            "expected yacc error",
        )?;
    }
    Ok(())
}

/// Covers remaining `dep_tool.rs` AST walkers (classes, signatures, GADTs, module types, Makefile wrapping).
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn dep_tool_full_ast_kitchen_sink_and_makefile_modes() -> OlangResult<()> {
    let _ = DepConfig::default();
    check(
        module_name_of_file(Path::new("")) == "Unit",
        "empty path fallback",
    )?;

    let kitchen_mli = r#"
open M_open
external ext_f : M_ext.t -> unit = "c_ext"
type 'a t =
  | Gadt : M_gadt.a -> 'a t
  | Rec of { f : M_rec.t }
  constraint 'a = M_con.t
type rec_d = { rf1 : M_recd.t }
type alias_t = M_al.t as 'a
type M_te.ext += ExtCtor of M_tec.t
exception Ex1 of M_ex1.t
module Fun (X : M_fsig.S) (_ : M_fign.S) () : M_fres.S with type t = M_wt.t and module Sub = M_wm.M
val v_app : Fun(M_app1)(M_app2).t
val mod_arr : (module X : M_ma1.S) -> M_ma2.t
val poly_v : 'a. M_po.t -> 'a
type pkg_t = (module M_pk.S with type M_pksub.t = M_pkc.t and type local_t = int)
module MSig : sig val x : M_msig.t end
module AliasM = M_malias
module type FT = functor (X : M_ft1.S) (_ : M_ft2.S) () -> M_ft3.S
module rec R1 : M_r1.S and R2 : M_r2.S
module type MT = module type of struct include M_inc end
type pkg_local = (module MT)
class type ct = object (M_self.t)
  inherit M_inh_ct.ct
  val x : M_val_ct.t
  method m : [ `Tag of M_pv.t | M_pvi.base ] -> < f : M_obj.t; .. >
  constraint 'a = M_cct.t
end
class type ct_plain = object val y : int end
[%%sig_ext]
"#;
    let iface_deps = extract_unit_dependencies(
        Path::new("kitchen.mli"),
        kitchen_mli,
        &[String::from("Kitchen")],
    )?;
    check(
        iface_deps.contains("M_open")
            && iface_deps.contains("M_cct")
            && !iface_deps.contains("Kitchen"),
        ".mli kitchen-sink dependencies extracted",
    )?;
    Ok(())
}

/// Tests `olang-dep` `.ml` implementation AST traversal across classes, objects, let-ops, modules, and patterns.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn dep_tool_ml_implementation_kitchen_sink() -> OlangResult<()> {
    let kitchen_ml = r#"
type 'a g =
  | G : A1.t -> 'a g
  | R of { rf : A2.t }
type A3.ext += E : A4.t -> A3.ext
exception ExG : A5.t -> exn
exception ExRebind = A6.Ex
external cfn : A7.t -> unit = "cfn"
module F (X : A8.S) (_ : A9.S) () : A10.S = struct
  let v = A8.x
end
module Ap = F (A11.Sub) (A12) ()
module rec M1 : A13.S = struct let z = 1 end
module type S1 = A14.S
class ['a] cls ?(opt = A15.d) (module P : A16.S) =
  let lx = A17.v in
  object
    inherit [A18.t] A19.base
    val mutable iv : A20.t = A21.init
    method m (type a) (p : A22.t) : A23.t =
      iv <- A24.next;
      {< iv = p >}
    initializer A25.boot lx opt
    constraint 'a = A26.t
  end
class type ct2 = [A27.t] A28.ct
class c_constrained : ct2 = (fun x -> [A29.t] A30.c x)

let exercise_exprs () =
  let type lt = A31.t in
  let module type LMT = A32.S in
  let module type LMT2 in
  let exception LEx of A33.t in
  let class lc = A34.c in
  let class type lct = A35.ct in
  let ( let+ ) x f = f x in
  let ( and+ ) x y = (x, y) in
  let _ = let+ (a, b) = (A36.x, A37.y) and+ h :: t = [A38.z] in (a, b, h, t) in
  let fn_cases = function
    | `Pv p when A39.ok p -> p
    | { A40.fld = q; bare } -> q + bare
    | [| e1 |] | e1 -> e1
    | #A41.cls -> A42.zero
    | (module Up : A43.S) -> A44.one
    | A45.(SubCtor v) -> v
  in
  let base_r = { A46.k = 1 } in
  let upd_r = { base_r with A47.k = 2 } in
  upd_r.A48.k <- 3;
  let arr = [| 1; 2 |] in
  arr.(0) <- A49.v;
  if A50.cond then A51.side ();
  while false do A52.loop () done;
  for i = 1 to 2 do ignore (i, A53.step) done;
  let coerced = (A54.e : A55.g :> A56.t) in
  let constrained_e = (1 : A66.t) in
  let fun_e = fun (x : int) : A65.t -> x in
  let fun_no_ret = fun x -> x in
  let imm_obj = object val v0 = 1 val virtual vv : int method virtual mv : int method m = A67.v end in
  let nil_m = match [] with [] -> Some A64.v | _ :: _ -> None in
  let refut = function _ -> . in
  let module Unpacked = (val A57.pkg : A58.S) in
  let packed = (module A57.Sub : A58.S) in
  let _ = (fn_cases, coerced, constrained_e, fun_e, fun_no_ret, imm_obj, nil_m, refut, packed, (1, 2), `Nullary, [%expr_ext], (A59.x [@attr])) in
  ()
module MF = functor (X : A61.S) (_ : A62.S) () -> (struct end : A63.S)
class cc = (A68.c : A69.t -> ct2)
[%%item_ext]
;;
A60.top_eval ()
"#;
    let impl_deps = extract_unit_dependencies(Path::new("kitchen.ml"), kitchen_ml, &[])?;
    check(
        impl_deps.contains("A1") && impl_deps.contains("A30") && impl_deps.contains("A60"),
        ".ml kitchen-sink dependencies extracted",
    )?;
    Ok(())
}

/// Tests `olang-dep` `MultiLine` Makefile wrapping, `-native`, `-bytecode`, `-modules`, and empty `-sort`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn dep_tool_makefile_wrapping_and_empty_sort() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("inc/readme.txt"), b"ignored")?;
    fs.write_bytes(
        Path::new("inc/very_long_dependency_module_name_alpha.mli"),
        b"type t = int\n",
    )?;
    fs.write_bytes(
        Path::new("inc/very_long_dependency_module_name_beta.ml"),
        b"let v = 1\n",
    )?;
    fs.write_bytes(
        Path::new("consumer_with_long_target_name.mli"),
        b"type w = Very_long_dependency_module_name_alpha.t * Unindexed_ext.t\n",
    )?;
    fs.write_bytes(
        Path::new("consumer_with_long_target_name.ml"),
        b"let x = Very_long_dependency_module_name_beta.v + Leaf.x + Unindexed_ext.v + Consumer_with_long_target_name.self_v\ntype u = Very_long_dependency_module_name_alpha.t\n",
    )?;
    fs.write_bytes(Path::new("leaf.mli"), b"val x : int\n")?;
    fs.write_bytes(Path::new("leaf.ml"), b"let x = Leaf.self_ref\n")?;
    fs.write_bytes(Path::new("solo.ml"), b"let s = Leaf.x\n")?;

    let empty_sort = analyze_dependencies(
        &[],
        &DepConfig {
            mode: DepOutputMode::TopologicalSort,
            include_dirs: Vec::new(),
            implicit_opens: Vec::new(),
            ..DepConfig::default()
        },
        &fs,
    )?;
    check(empty_sort.is_empty(), "empty sort returns empty string")?;

    let mods_out = analyze_dependencies(
        &[
            PathBuf::from("leaf.ml"),
            PathBuf::from("consumer_with_long_target_name.ml"),
        ],
        &DepConfig {
            mode: DepOutputMode::Modules,
            include_dirs: Vec::new(),
            implicit_opens: Vec::new(),
            ..DepConfig::default()
        },
        &fs,
    )?;
    check(
        mods_out.contains("leaf.ml:\n")
            && mods_out.contains("Very_long_dependency_module_name_alpha"),
        "-modules empty and non-empty lines",
    )?;

    for targets in [
        DepTargetFilter::NativeOnly,
        DepTargetFilter::BytecodeOnly,
        DepTargetFilter::Both,
    ] {
        let wrapped = analyze_dependencies(
            &[
                PathBuf::from("leaf.mli"),
                PathBuf::from("leaf.ml"),
                PathBuf::from("solo.ml"),
                PathBuf::from("consumer_with_long_target_name.mli"),
                PathBuf::from("consumer_with_long_target_name.ml"),
            ],
            &DepConfig {
                mode: DepOutputMode::Makefile {
                    targets,
                    line_style: DepLineStyle::MultiLine,
                },
                include_dirs: vec![PathBuf::from("inc")],
                implicit_opens: Vec::new(),
                ..DepConfig::default()
            },
            &fs,
        )?;
        check(!wrapped.is_empty(), "Makefile rules rendered")?;
    }
    let _ = analyze_dependencies(
        &[
            PathBuf::from("leaf.mli"),
            PathBuf::from("leaf.ml"),
            PathBuf::from("consumer_with_long_target_name.mli"),
            PathBuf::from("consumer_with_long_target_name.ml"),
        ],
        &DepConfig {
            mode: DepOutputMode::TopologicalSort,
            include_dirs: vec![PathBuf::from("inc")],
            implicit_opens: Vec::new(),
            ..DepConfig::default()
        },
        &fs,
    )?;
    Ok(())
}

/// Covers remaining `objinfo.rs`, `fmt_tool.rs`, and `doc_gen.rs` branches.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn objinfo_fmt_and_doc_remaining_branches() -> OlangResult<()> {
    let fs = InMemoryFs::new();

    // 1. .ocmi with assumption, external, and polymorphic arrow `'a. 'a -> 'a`.
    write_test_cmi(
        &fs,
        Path::new("inc/base.mli"),
        Path::new("inc/base.ocmi"),
        "type t = int\n",
    )?;
    let cfg_inc = SemaConfig {
        include_dirs: vec![PathBuf::from("inc")],
        emit_ocmi_output: Some(PathBuf::from("ext.ocmi")),
        ..SemaConfig::default()
    };
    let ext_mli = "external c_op : Base.t -> Base.t = \"c_op\"\nval poly_id : 'a. 'a -> 'a\n";
    let typed_ext = check_interface(Path::new("ext.mli"), ext_mli, &cfg_inc, Some(&fs))?;
    let _ = emit_verified_cmi(&typed_ext, Path::new("ext.mli"), &cfg_inc, Some(&fs))?;
    let _ = inspect_artifact_file(Path::new("inc/base.ocmi"), &fs)?;
    let ext_report = inspect_artifact_file(Path::new("ext.ocmi"), &fs)?;
    check(
        ext_report.contains("Base") && ext_report.contains("c_op (arity 1)"),
        ".ocmi assumptions and external arity",
    )?;

    // 2. .ocmx with inline `hloml` snippets (PureNoEffects & MayPerformEffects) via wrap_payload_with_header.
    let mut ocmx_payload = Vec::new();
    push_len_str(&mut ocmx_payload, "Inl");
    push_len_str(&mut ocmx_payload, "aarch64-apple-darwin");
    ocmx_payload.push(2); // O2
    ocmx_payload.extend_from_slice(&2_u32.to_le_bytes()); // 2 exported symbols
    for (sname, dsym, purity_byte) in [("p", "Inl__p", 1_u8), ("e", "Inl__e", 0_u8)] {
        push_len_str(&mut ocmx_payload, sname);
        ocmx_payload.extend_from_slice(&1_u16.to_le_bytes());
        push_len_str(&mut ocmx_payload, dsym);
        ocmx_payload.push(0); // PassesDomainStateFirst
        ocmx_payload.push(purity_byte);
        ocmx_payload.push(1); // Some(snippet)
        ocmx_payload.extend_from_slice(&1_u16.to_le_bytes()); // op_count = 1
        push_len_str(&mut ocmx_payload, dsym);
        ocmx_payload.push(0); // Public
        ocmx_payload.extend_from_slice(&0_u32.to_le_bytes()); // arg_types
        ocmx_payload.extend_from_slice(&0_u32.to_le_bytes()); // ret_types
        ocmx_payload.extend_from_slice(&0_u32.to_le_bytes()); // num_ssa_vals
        ocmx_payload.extend_from_slice(&1_u32.to_le_bytes()); // 1 block
        ocmx_payload.extend_from_slice(&0_u32.to_le_bytes()); // blk.args
        ocmx_payload.extend_from_slice(&1_u32.to_le_bytes()); // 1 op
        ocmx_payload.push(4); // FuncReturn
        ocmx_payload.extend_from_slice(&0_u32.to_le_bytes()); // 0 operands
    }
    ocmx_payload.extend_from_slice(&0_u32.to_le_bytes()); // constant_closures
    ocmx_payload.extend_from_slice(&0_u32.to_le_bytes()); // inlineable_functions
    let raw_ocmx = OcmxSummary::wrap_payload_with_header(&ocmx_payload);
    let inl_sum = summarize_artifact_bytes(Path::new("inl.ocmx"), &raw_ocmx, None)?;
    check(
        inl_sum
            .inlineable_symbols
            .iter()
            .any(|s| s.contains("pure"))
            && inl_sum
                .inlineable_symbols
                .iter()
                .any(|s| s.contains("effectful")),
        "pure and effectful hloml inline snippets",
    )?;

    // 3. Empty .ocma (kind=2, count=0), .ocmo-exe (kind=3, count=0), empty .cmxa with ccopts/cclibs, and error paths.
    for (fname, kind_b) in [("empty.ocma", 2_u8), ("empty.exe", 3_u8)] {
        let mut p = vec![kind_b];
        p.extend_from_slice(&0_u32.to_le_bytes());
        let sha: [u8; 32] = Sha256::digest(&p).into();
        let mut b = OCMO_MAGIC.to_vec();
        b.extend_from_slice(&sha);
        b.extend_from_slice(&p);
        let s = summarize_artifact_bytes(Path::new(fname), &b, None)?;
        check(!s.unit_name.is_empty(), "empty ocma/exe summary")?;
    }

    let mut cmxa_empty = Vec::new();
    push_len_str(&mut cmxa_empty, "libempty.a");
    cmxa_empty.extend_from_slice(&0_u32.to_le_bytes()); // 0 units
    cmxa_empty.extend_from_slice(&1_u32.to_le_bytes()); // 1 ccopt
    push_len_str(&mut cmxa_empty, "-O2");
    cmxa_empty.extend_from_slice(&1_u32.to_le_bytes()); // 1 cclib
    push_len_str(&mut cmxa_empty, "-lm");
    let csha: [u8; 32] = Sha256::digest(&cmxa_empty).into();
    let mut cbytes = CMXA_MAGIC.to_vec();
    cbytes.extend_from_slice(&csha);
    cbytes.extend_from_slice(&cmxa_empty);
    let csum = summarize_artifact_bytes(Path::new("empty.cmxa"), &cbytes, None)?;
    check(
        csum.unit_name == "libempty.a",
        "empty .cmxa uses archive_filename",
    )?;

    verify_cmxa_varied_unit_summaries(&fs)
}

/// Exercises `.cmxa` summaries across empty SHA-256, empty `.ocmx` filename, missing `.ocmx`, and corrupt `.ocmx`.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] backing `corrupt_sub.ocmx`.
///
/// # Errors
/// Returns [`OlangError`] on summary failure.
fn verify_cmxa_varied_unit_summaries(fs: &InMemoryFs) -> OlangResult<()> {
    fs.write_bytes(Path::new("corrupt_sub.ocmx"), b"bad")?;
    let mut cmxa_varied = Vec::new();
    push_len_str(&mut cmxa_varied, "libvar.a");
    cmxa_varied.extend_from_slice(&4_u32.to_le_bytes());
    for (uname, ofile, osha) in [
        ("U1", "u1.ocmx", ""),
        ("U2", "", "deadbeef"),
        ("U3", "missing_sub.ocmx", "deadbeef"),
        ("U4", "corrupt_sub.ocmx", "deadbeef"),
    ] {
        push_len_str(&mut cmxa_varied, uname);
        push_len_str(&mut cmxa_varied, "init");
        push_len_str(&mut cmxa_varied, ofile);
        push_len_str(&mut cmxa_varied, osha);
    }
    cmxa_varied.extend_from_slice(&0_u32.to_le_bytes());
    cmxa_varied.extend_from_slice(&0_u32.to_le_bytes());
    let vsha: [u8; 32] = Sha256::digest(&cmxa_varied).into();
    let mut vbytes = CMXA_MAGIC.to_vec();
    vbytes.extend_from_slice(&vsha);
    vbytes.extend_from_slice(&cmxa_varied);
    let _ = summarize_artifact_bytes(Path::new("var.cmxa"), &vbytes, None)?;
    let _ = summarize_artifact_bytes(Path::new("var.cmxa"), &vbytes, Some(fs))?;
    Ok(())
}

/// Tests `olang-objinfo` binary corruption diagnostics, `olang-fmt` file modes, and `olang-doc` `.ml` rendering.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn objinfo_errors_and_fmt_doc_ml_branches() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let mut cmxa_empty = Vec::new();
    push_len_str(&mut cmxa_empty, "libempty.a");
    cmxa_empty.extend_from_slice(&0_u32.to_le_bytes());
    cmxa_empty.extend_from_slice(&0_u32.to_le_bytes());
    cmxa_empty.extend_from_slice(&0_u32.to_le_bytes());

    // Error paths in objinfo (truncated headers, bad SHA-256, bad kind, truncated u8/u16/u32/str/digest, trailing cmxa).
    let wrap_ocmo = |p: &[u8]| -> Vec<u8> {
        let s: [u8; 32] = Sha256::digest(p).into();
        let mut v = OCMO_MAGIC.to_vec();
        v.extend_from_slice(&s);
        v.extend_from_slice(p);
        v
    };
    let mut trailing_cmxa = cmxa_empty;
    trailing_cmxa.push(0);
    let bad_csha: [u8; 32] = Sha256::digest(&trailing_cmxa).into();
    let mut trailing_cbytes = CMXA_MAGIC.to_vec();
    trailing_cbytes.extend_from_slice(&bad_csha);
    trailing_cbytes.extend_from_slice(&trailing_cmxa);

    for bad_art in [
        b"#!no_newline".to_vec(),
        b"OLANGBC\x01short".to_vec(),
        [OCMO_MAGIC.as_slice(), &[0_u8; 33]].concat(),
        wrap_ocmo(&[]),
        wrap_ocmo(&[99]),
        wrap_ocmo(&[2, 1]),
        wrap_ocmo(&[1, 5, 0, 0, 0, b'a']),
        wrap_ocmo(&[1, 2, 0, 0, 0, 0xFF, 0xFE]),
        wrap_ocmo(&[
            1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 2,
        ]),
        wrap_ocmo(&[
            1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1,
        ]),
        b"OLANGCMXA\x01short".to_vec(),
        [CMXA_MAGIC.as_slice(), &[0_u8; 33]].concat(),
        trailing_cbytes,
    ] {
        check(
            summarize_artifact_bytes(Path::new("bad.obj"), &bad_art, None).is_err(),
            "corrupt artifact rejected",
        )?;
    }

    // 4. fmt_tool EmitStdout on file & WriteInPlace twice so second pass sees formatted == raw.
    fs.write_bytes(Path::new("clean.ml"), b"let x   =   1\n")?;
    let out_fmt = execute_fmt(FmtMode::EmitStdout, &[PathBuf::from("clean.ml")], "", &fs)?;
    let _ = execute_fmt(FmtMode::WriteInPlace, &[PathBuf::from("clean.ml")], "", &fs)?;
    let _ = execute_fmt(FmtMode::WriteInPlace, &[PathBuf::from("clean.ml")], "", &fs)?;
    check(out_fmt.contains("let x = 1"), "EmitStdout on file")?;
    verify_rich_doc_ml_and_edge_mli()
}

/// Verifies `doc_gen` on `.ml`/`.mli` items, empty-body doc comments, unclosed inline tags, and stop comments.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
fn verify_rich_doc_ml_and_edge_mli() -> OlangResult<()> {
    // 5. doc_gen on .ml / .mli items, empty-body doc comments, unclosed inline tags, and stop comments.
    let rich_doc_ml = r#"(** Module-only header with "quotes". *)
(* ordinary comment *)
(*** Triple star banner ***)
(**/**)
external e : int -> int = "%identity"
type t = int
exception Boom
module M = struct end
module rec R : sig end = struct end
module type s = sig end
module type UP = sig end
class c = object end
class type ct = object end
(** Documented value
    @returns integer
    @raises Boom never *)
let (v : int) = 42
let _ = ()
[%%ext]
"#;
    let rich_edge_mli = r#"(**   *)
open OtherMod
external ext_v : int -> int = "ext_v"
module rec RM : sig end
module type low_mt = sig end
(**   *)
val blank_doc : int
(** Unclosed {!unclosed and [unclosed
    @param   
    @raise   
*)
val unclosed_markup : int
[%%sig_ext]
"#;
    let html_ml = generate_docs_for_source(Path::new("rich.ml"), rich_doc_ml, DocFormat::Html)?;
    let _ = generate_docs_for_source(Path::new("edge.mli"), rich_edge_mli, DocFormat::Markdown)?;
    let _ = generate_docs_for_source(Path::new("edge.mli"), rich_edge_mli, DocFormat::Html)?;
    let _ = generate_docs_for_source(
        Path::new("blank_mod.mli"),
        "(**   *)\n(** / *)\n",
        DocFormat::Markdown,
    )?;
    let only_mod_md = generate_docs_for_source(
        Path::new("only.mli"),
        "(** Overview only. *)\n",
        DocFormat::Markdown,
    )?;
    check(
        html_ml.contains("&quot;quotes&quot;") && only_mod_md.contains("Overview only."),
        "doc_gen .ml items, quotes, and module-only overview",
    )?;
    check(
        extract_hover_docstrings_by_name(Path::new("broken.ml"), "let =").is_empty(),
        "invalid syntax returns empty docstring map",
    )?;
    Ok(())
}

/// Covers remaining `lsp.rs` and `olang-tools/src/cli.rs` branches.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn lsp_and_tools_cli_exhaustive_branches() -> OlangResult<()> {
    check(
        olang_tools::lsp::path_to_uri(Path::new("/abs/a.ml")) == "file:///abs/a.ml"
            && olang_tools::lsp::path_to_uri(Path::new("rel/a.ml")) == "file:///rel/a.ml",
        "path_to_uri absolute and relative",
    )?;

    let mut failing_reader = ContentLengthTransport::new(FailingIo, Vec::<u8>::new());
    check(
        failing_reader.read_message().is_err(),
        "transport read I/O error",
    )?;
    let mut failing_writer = ContentLengthTransport::new(Cursor::new(Vec::<u8>::new()), FailingIo);
    check(
        failing_writer.write_message("{}").is_err(),
        "transport write I/O error",
    )?;
    for ok_frame in [
        b"".as_slice(),
        b"NoColonHeader\r\nContent-Type: text/plain\r\nContent-Length: 2\r\n\r\n{}".as_slice(),
    ] {
        let mut t = ContentLengthTransport::new(Cursor::new(ok_frame), Vec::<u8>::new());
        let _ = t.read_message()?;
    }
    for err_frame in [
        b"X-Header: 1\r\n".as_slice(),
        b"\r\n".as_slice(),
        b"Content-Length: nope\r\n\r\n".as_slice(),
        b"Content-Length: 9\r\n\r\n{}".as_slice(),
        b"Content-Length: 2\r\n\r\n\xff\xfe".as_slice(),
    ] {
        let mut t = ContentLengthTransport::new(Cursor::new(err_frame), Vec::<u8>::new());
        check(
            t.read_message().is_err(),
            "expected transport framing error",
        )?;
    }
    verify_lsp_in_memory_serve_loop()
}

/// Exercises `LspServer::serve_loop` across notifications, document symbols, formatting, hover, definition, and completion.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
fn verify_lsp_in_memory_serve_loop() -> OlangResult<()> {
    let mut srv = LspServer::new(Vec::new());
    check(
        srv.handle_raw_json("{invalid_json", None).is_err(),
        "invalid JSON-RPC rejected",
    )?;

    let iface_uri = "file:///w/api.mli";
    let iface_src = format_ocaml_buffer(
        Path::new("api.mli"),
        "type t = int\nexception E\nmodule type S = sig end\nmodule M : S\nclass type ct = object end\nval f : t -> t\n",
    )?;
    let impl_uri = "file:///w/code.ml";
    let impl_src = "(** Fn doc *)\nmodule Sub = struct type sub_t = int module Inner = struct end let k = 1 end\nmodule FunMod (X : sig end) = struct let fk = 1 end\ntype color = Red\nlet add a b = (+) a b * 2\n";
    let bad_uri = "file:///w/bad.ml";

    let mut tx = InMemoryLspTransport::new();
    for msg in [
        // Malformed/unknown notifications & unopened doc queries
        json!({"jsonrpc":"2.0","method":"unknown/notification"}),
        json!({"jsonrpc":"2.0","method":"textDocument/didOpen","params":{}}),
        json!({"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":""}}}),
        json!({"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":impl_uri}}}),
        json!({"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":"file:///unopened.ml"},"contentChanges":[{"text":"let z = 1"}]}}),
        json!({"jsonrpc":"2.0","id":10,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///none"},"position":{"line":0,"character":0}}}),
        json!({"jsonrpc":"2.0","id":11,"method":"textDocument/definition","params":{"textDocument":{"uri":"file:///none"},"position":{"line":0,"character":0}}}),
        json!({"jsonrpc":"2.0","id":12,"method":"textDocument/completion","params":{"textDocument":{"uri":"file:///none"},"position":{"line":0,"character":0}}}),
        json!({"jsonrpc":"2.0","id":13,"method":"textDocument/documentSymbol","params":{"textDocument":{"uri":"file:///none"}}}),
        json!({"jsonrpc":"2.0","id":14,"method":"textDocument/formatting","params":{"textDocument":{"uri":"file:///none"}}}),
        // Open .mli, .ml, and broken .ml (with identifier containing _ and ')
        json!({"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":iface_uri,"text":iface_src}}}),
        json!({"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":impl_uri,"text":impl_src}}}),
        json!({"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":bad_uri,"text":"let y = bad_id'1"}}}),
        json!({"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":impl_uri},"contentChanges":[{}]}}),
        // DocumentSymbol on .mli (covers Module, ModuleType, Class, Type, Exception, Value) & broken .ml
        json!({"jsonrpc":"2.0","method":"textDocument/didOpen","params":{"textDocument":{"uri":"file:///w/syn_err.ml","text":"let ="}}}),
        json!({"jsonrpc":"2.0","id":15,"method":"textDocument/documentSymbol","params":{"textDocument":{"uri":iface_uri}}}),
        json!({"jsonrpc":"2.0","id":16,"method":"textDocument/documentSymbol","params":{"textDocument":{"uri":"file:///w/syn_err.ml"}}}),
        // Formatting on canonically-formatted file (returns []) and syntax-broken file
        json!({"jsonrpc":"2.0","id":17,"method":"textDocument/formatting","params":{"textDocument":{"uri":iface_uri}}}),
        json!({"jsonrpc":"2.0","id":18,"method":"textDocument/formatting","params":{"textDocument":{"uri":"file:///w/syn_err.ml"}}}),
        // Hover on DEF (`add`), Stdlib REF (`+`), AST expression (`2`), col 0 & col 999, .mli whitespace, and broken file
        json!({"jsonrpc":"2.0","id":19,"method":"textDocument/hover","params":{"textDocument":{"uri":impl_uri},"position":{"line":4,"character":5}}}),
        json!({"jsonrpc":"2.0","id":20,"method":"textDocument/hover","params":{"textDocument":{"uri":impl_uri},"position":{"line":4,"character":20}}}),
        json!({"jsonrpc":"2.0","id":21,"method":"textDocument/hover","params":{"textDocument":{"uri":impl_uri},"position":{"line":4,"character":24}}}),
        json!({"jsonrpc":"2.0","id":22,"method":"textDocument/hover","params":{"textDocument":{"uri":impl_uri},"position":{"line":4,"character":0}}}),
        json!({"jsonrpc":"2.0","id":23,"method":"textDocument/hover","params":{"textDocument":{"uri":impl_uri},"position":{"line":0,"character":999}}}),
        json!({"jsonrpc":"2.0","id":24,"method":"textDocument/hover","params":{"textDocument":{"uri":iface_uri},"position":{"line":99,"character":0}}}),
        json!({"jsonrpc":"2.0","id":25,"method":"textDocument/hover","params":{"textDocument":{"uri":bad_uri},"position":{"line":0,"character":0}}}),
        json!({"jsonrpc":"2.0","id":35,"method":"textDocument/completion","params":{"textDocument":{"uri":bad_uri},"position":{"line":0,"character":0}}}),
        // Definition directly on DEF (`add`), past end of DEF line, whitespace, and broken file
        json!({"jsonrpc":"2.0","id":26,"method":"textDocument/definition","params":{"textDocument":{"uri":impl_uri},"position":{"line":4,"character":5}}}),
        json!({"jsonrpc":"2.0","id":27,"method":"textDocument/definition","params":{"textDocument":{"uri":impl_uri},"position":{"line":4,"character":99}}}),
        json!({"jsonrpc":"2.0","id":28,"method":"textDocument/definition","params":{"textDocument":{"uri":impl_uri},"position":{"line":0,"character":0}}}),
        json!({"jsonrpc":"2.0","id":29,"method":"textDocument/definition","params":{"textDocument":{"uri":bad_uri},"position":{"line":0,"character":0}}}),
        // Valid OCaml buffer for completion with _ and ', local `Sub.`, functor `FunMod.`, `UnknownMod.`, and OOB line; plus id-less request
        json!({"jsonrpc":"2.0","method":"textDocument/didChange","params":{"textDocument":{"uri":impl_uri},"contentChanges":[{"text":format!("{impl_src}let id'_1 = 1\nlet u = Sub.k\n(* id'_ *)\n(* FunMod. *)\n(* UnknownMod. *)\n")}]}}),
        json!({"jsonrpc":"2.0","id":30,"method":"textDocument/completion","params":{"textDocument":{"uri":impl_uri},"position":{"line":7,"character":7}}}),
        json!({"jsonrpc":"2.0","id":31,"method":"textDocument/completion","params":{"textDocument":{"uri":impl_uri},"position":{"line":6,"character":12}}}),
        json!({"jsonrpc":"2.0","id":32,"method":"textDocument/completion","params":{"textDocument":{"uri":impl_uri},"position":{"line":8,"character":10}}}),
        json!({"jsonrpc":"2.0","id":33,"method":"textDocument/completion","params":{"textDocument":{"uri":impl_uri},"position":{"line":9,"character":14}}}),
        json!({"jsonrpc":"2.0","id":34,"method":"textDocument/completion","params":{"textDocument":{"uri":impl_uri},"position":{"line":99,"character":0}}}),
        json!({"jsonrpc":"2.0","method":"textDocument/hover","params":{"textDocument":{"uri":iface_uri},"position":{"line":0,"character":0}}}),
    ] {
        tx.push_client_json(msg.to_string());
    }
    srv.serve_loop(&mut tx, None)?;
    Ok(())
}

/// Covers remaining `olang-tools/src/cli.rs` subcommands, flags, LSP stdio bridge, and CLI usage errors.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test failure.
#[test]
fn tools_cli_exhaustive_flags_and_errors() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("l.mll"), b"rule r = parse | 'a' { 1 }\n")?;
    fs.write_bytes(
        Path::new("amb.mly"),
        b"%token A EOF\n%start s\n%type <int> s\n%%\ns: a EOF { $1 } | b EOF { $1 };\na: A { 1 };\nb: A { 2 };\n",
    )?;
    fs.write_bytes(Path::new("d.ml"), b"(** Doc *)\nlet x = 1\n")?;
    fs.write_bytes(Path::new("d.mli"), b"val x : int\n")?;
    write_test_cmi(
        &fs,
        Path::new("d.mli"),
        Path::new("d.ocmi"),
        "val x : int\n",
    )?;

    let init_req = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#;
    let exit_req = r#"{"jsonrpc":"2.0","method":"exit"}"#;
    let lsp_in = format!(
        "Content-Length: {}\r\n\r\n{init_req}Content-Length: {}\r\n\r\n{exit_req}",
        init_req.len(),
        exit_req.len()
    );
    let lsp_cli = execute_tools_from_env_args(
        &[
            String::from("olang-tools"),
            String::from("lsp"),
            String::from("-I"),
            String::from("."),
        ],
        lsp_in.as_bytes(),
        &fs,
    )?;
    check(
        lsp_cli.stdout.contains("olang-lsp"),
        "LSP CLI stdout captured",
    )?;

    fs.write_bytes(
        Path::new("sr_amb.mly"),
        b"%token A PLUS\n%start e\n%type <int> e\n%%\ne: A { 1 } | e PLUS e { 2 };\n",
    )?;
    for ok_args in [
        vec!["olang-lex", "--version"],
        vec!["olang-lex", "-version"],
        vec!["olang-tools", "lex", "--version"],
        vec!["olang-tools", "lex", "-version"],
        vec!["olang-tools", "lex", "-o", "custom_l.ml", "l.mll"],
        vec!["olang-yacc", "-b", "custom_y", "amb.mly"],
        vec!["olang-yacc", "-b", "custom_sr", "sr_amb.mly"],
        vec![
            "olang-tools",
            "dep",
            "-sort",
            "-I",
            ".",
            "-open",
            "Std",
            "d.ml",
        ],
        vec!["olang-dep", "-native", "-one-line", "d.ml"],
        vec!["olang-dep", "-bytecode", "d.ml"],
        vec!["olang-tools", "objinfo", "d.ocmi"],
        vec!["olang-tools", "fmt", "--write", "d.ml"],
        vec!["olang-fmt", "--check", "d.ml"],
        vec!["olang-tools", "doc", "--markdown", "d.ml"],
        vec!["olang-doc", "--md", "-o", "single.md", "d.ml"],
        vec!["olang-doc", "--md", "-o", "out_docs_dir", "d.ml", "d.mli"],
    ] {
        let v: Vec<String> = ok_args.into_iter().map(str::to_owned).collect();
        let _ = execute_tools_from_env_args(&v, b"", &fs)?;
    }

    verify_tools_cli_error_invocations(&fs)
}

/// Verifies that malformed `olang-tools` and persona CLI invocations return `CliUsage` errors.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] if any invalid invocation succeeds.
fn verify_tools_cli_error_invocations(fs: &InMemoryFs) -> OlangResult<()> {
    let mut fail_in = FailingIo;
    let mut dummy_out = Vec::new();
    check(
        olang_tools::execute_tools_from_env_args_with_stdio(
            &[String::from("olang-fmt")],
            &mut fail_in,
            &mut dummy_out,
            fs,
        )
        .is_err(),
        "fmt stdin read failure",
    )?;

    for err_args in [
        vec!["olang-tools"],
        vec!["olang-tools", "bogus"],
        vec!["olang-lex"],
        vec!["olang-lex", "-bad"],
        vec!["olang-lex", "-o"],
        vec!["olang-lex", "a.mll", "b.mll"],
        vec!["olang-yacc"],
        vec!["olang-yacc", "-bad"],
        vec!["olang-yacc", "a.mly", "b.mly"],
        vec!["olang-dep"],
        vec!["olang-dep", "-bad"],
        vec!["olang-objinfo"],
        vec!["olang-objinfo", "-bad"],
        vec!["olang-fmt", "--check"],
        vec!["olang-fmt", "--check", "--write", "d.ml"],
        vec!["olang-fmt", "--write", "--check", "d.ml"],
        vec!["olang-fmt", "-bad"],
        vec!["olang-doc"],
        vec!["olang-doc", "-bad"],
        vec!["olang-lsp", "-bad"],
    ] {
        let v: Vec<String> = err_args.into_iter().map(str::to_owned).collect();
        check(
            execute_tools_from_env_args(&v, b"", fs).is_err(),
            "expected tools CLI usage error",
        )?;
    }
    Ok(())
}
