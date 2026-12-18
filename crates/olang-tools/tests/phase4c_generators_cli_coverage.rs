// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/10-artifacts-build-and-platform-tools.md#bytecode-vm-interactive-toplevel-generators-and-lsp
//! Phase 4C integration, typechecking, and 100% branch-coverage tests for `olang-tools` generators and CLI.
//!
//! Covers `olang-lex` (TDFA submatch registers, `c1 # c2`, `refill`, `Lexing.new_line`, Hopcroft array tables),
//! `olang-yacc` (LALR(1) `$end` start seed, `exception Error`, `Parsing` positions, `error` recovery,
//! OCaml-aware `{ ... }` scanner, and Menhir `%parameter`, `%inline`, named bindings, and templates),
//! `olang-fmt`, `olang-dep`, `olang-objinfo` (`.ocmt`, `.cmxs`, multi-unit `.ocma`), and `cli.rs`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    CompiledInterface, CompiledTypedArtifact, OCMT_V2_MAGIC, SemaConfig, check_implementation,
    check_interface, emit_verified_cmi,
};
use olang_syntax::doc_ir::FormatProfile;
use olang_tools::{
    AssocKind, CMXS_PLUGIN_MAGIC, DepAliasDepsPolicy, DepAllMode, DepAsMapMode, DepConfig,
    DepFileKind, DepLineStyle, DepOutputMode, DepSharedMode, DepSlashStyle, DepTargetFilter,
    FmtGrammarKind, FmtMode, FmtOptions, FmtOutsideProjectPolicy, FmtProfile,
    JANESTREET_FMT_MARGIN, LexClause, LexRegex, LexRule, LexRuleMode, MIN_FMT_MARGIN, OCMO_MAGIC,
    OCMT_V1_MAGIC, ObjInfoOutputFormat, ObjInfoSummary, ProductionRule, TokenDecl,
    ToolsCliExecution, YaccGenerated, YaccReportMode, YaccSpec, analyze_dependencies,
    compile_mll_to_ocaml, compile_mly_grammar, execute_fmt_with_options,
    execute_tools_from_env_args, extract_module_alias_map, format_objinfo_summary,
    format_ocaml_buffer_with_options, generate_ocaml_lexer, inspect_artifact_file, parse_mll_spec,
    parse_mly_spec, parse_tools_env_args, summarize_artifact_bytes, summarize_artifact_file,
    summarize_artifact_units_bytes, summarize_artifact_units_file,
};
use sha2::{Digest, Sha256};

/// Non-panicking boolean assertion helper for Phase 4C tests.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn verify(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "phase4c_generators_cli_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Appends a `u32`-length-prefixed UTF-8 string into `buf`.
///
/// # Arguments
/// * `buf` - Destination byte buffer.
/// * `text` - UTF-8 string slice.
fn push_str_u32(buf: &mut Vec<u8>, text: &str) {
    let n = u32::try_from(text.len()).unwrap_or(0);
    buf.extend_from_slice(&n.to_le_bytes());
    buf.extend_from_slice(text.as_bytes());
}

/// Compiles an `.mli` interface string into a `.ocmi` file on `fs`.
///
/// # Arguments
/// * `fs` - Target [`InMemoryFs`].
/// * `inc_dirs` - `-I` search directories needed by `mli_src`.
/// * `mli_path` - Logical `.mli` path.
/// * `ocmi_path` - Destination `.ocmi` path.
/// * `mli_src` - OCaml signature source text.
///
/// # Errors
/// Returns [`OlangError`] on typechecking or serialization failure.
fn emit_cmi_on_fs(
    fs: &InMemoryFs,
    inc_dirs: Vec<PathBuf>,
    mli_path: &Path,
    ocmi_path: &Path,
    mli_src: &str,
) -> OlangResult<()> {
    let cfg = SemaConfig {
        include_dirs: inc_dirs,
        emit_ocmi_output: Some(ocmi_path.to_path_buf()),
        ..SemaConfig::default()
    };
    let typed = check_interface(mli_path, mli_src, &cfg, Some(fs))?;
    let _ = emit_verified_cmi(&typed, mli_path, &cfg, Some(fs))?;
    Ok(())
}

/// Installs `Lexing`, `Parsing`, `Bytes`, and `Char` `.ocmi` interfaces in `std_inc/` on `fs`.
///
/// # Arguments
/// * `fs` - Target [`InMemoryFs`].
///
/// # Returns
/// [`SemaConfig`] configured with `-I std_inc`.
///
/// # Errors
/// Returns [`OlangError`] on interface compilation failure.
fn install_generator_stdlib_cmis(fs: &InMemoryFs) -> OlangResult<SemaConfig> {
    let inc = vec![PathBuf::from("std_inc")];
    emit_cmi_on_fs(
        fs,
        Vec::new(),
        Path::new("std_inc/bytes.mli"),
        Path::new("std_inc/bytes.ocmi"),
        "type t = bytes\nval get : bytes -> int -> char\n",
    )?;
    emit_cmi_on_fs(
        fs,
        Vec::new(),
        Path::new("std_inc/char.mli"),
        Path::new("std_inc/char.ocmi"),
        "val code : char -> int\n",
    )?;
    let lexing_mli = "\
type position = { pos_fname : string; pos_lnum : int; pos_bol : int; pos_cnum : int }
val dummy_pos : position
type lexbuf = {
  refill_buff : lexbuf -> unit;
  mutable lex_buffer : bytes;
  mutable lex_buffer_len : int;
  mutable lex_abs_pos : int;
  mutable lex_start_pos : int;
  mutable lex_curr_pos : int;
  mutable lex_last_pos : int;
  mutable lex_last_action : int;
  mutable lex_eof_reached : bool;
  mutable lex_mem : int array;
  mutable lex_start_p : position;
  mutable lex_curr_p : position;
}
val lexeme : lexbuf -> string
val new_line : lexbuf -> unit
val sub_lexeme : lexbuf -> int -> int -> string
val sub_lexeme_opt : lexbuf -> int -> int -> string option
val sub_lexeme_char : lexbuf -> int -> char
val sub_lexeme_char_opt : lexbuf -> int -> char option
";
    emit_cmi_on_fs(
        fs,
        inc.clone(),
        Path::new("std_inc/lexing.mli"),
        Path::new("std_inc/lexing.ocmi"),
        lexing_mli,
    )?;
    let parsing_mli = "\
exception Parse_error
val symbol_start_pos : unit -> Lexing.position
val symbol_end_pos : unit -> Lexing.position
val rhs_start_pos : int -> Lexing.position
val rhs_end_pos : int -> Lexing.position
val symbol_start : unit -> int
val symbol_end : unit -> int
val rhs_start : int -> int
val rhs_end : int -> int
val clear_parser : unit -> unit
";
    emit_cmi_on_fs(
        fs,
        inc.clone(),
        Path::new("std_inc/parsing.mli"),
        Path::new("std_inc/parsing.ocmi"),
        parsing_mli,
    )?;
    Ok(SemaConfig {
        include_dirs: inc,
        ..SemaConfig::default()
    })
}

/// Tests `olang-lex` TDFA submatch registers, character difference, `refill`, and `olang-sema` typechecking.
///
/// Exercises variable-offset captures, alternations, repetitions, scratch cycling, `c1 # c2`,
/// `Lexing.new_line`, Hopcroft minimization, and full `olang_sema::check_implementation`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn lex_tdfa_submatch_registers_diff_refill_newline_and_sema_typecheck() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let sema_cfg = install_generator_stdlib_cmis(&fs)?;

    let mll = r#"{
type lex_out =
  | KV of string * int option * char option
  | ALT of string
  | OPT_ALT of string option * string
  | LAST_CH of char
  | CYCLE of char
  | SHORT_CAP of string
  | RAW_ACTIONS of string
  | DONE
}
let lower = [a-z]
let vowel = ['a' 'e' 'i' 'o' 'u']
let consonant = lower # vowel
let non_nl = _ # '\n'
let chain_diff = (['a'-'z'] | ['0'-'9']) # 'a' # ('z' as _unused_z)

refill { fun buf -> buf.Lexing.lex_eof_reached <- true }

rule scan = parse
  | lower+ ':' (['+' '-'] as sgn)? (['0'-'9']+ as num) {
      KV (num, Some (String.length num), sgn)
    }
  | (('a'+ as x) | ('b'+ as x)) { ALT x }
  | (('a'+ as opt_s) | 'b'+) (('c' as mix) | ("de" as mix)) { OPT_ALT (opt_s, mix) }
  | (('a' | 'b') as last)+ { LAST_CH last }
  | (('a' as cyc) 'a' 'y' | 'a' ('a' as cyc) 'x' | ('a' as cyc) 'a' 'x') { CYCLE cyc }
  | '\n' { Lexing.new_line lexbuf; scan lexbuf }
  | consonant non_nl* chain_diff {
      let b1 = '{' in
      let b2 = '}' in
      let b3 = '\123' in
      let b4 = '\x7d' in
      let r1 = {| raw } brace |} in
      let r2 = {tag| raw } |tag} in
      let x' = 1 in
      let id_fn : 'a -> 'a = fun v -> v in
      (* comment containing "}" and "string" *)
      let _ = (b1, b2, b3, b4, r2, x', id_fn) in
      RAW_ACTIONS r1
    }
  | ("ac" | "bc") { RAW_ACTIONS (Lexing.lexeme lexbuf) }
  | "<<" { short_scan lexbuf }
  | eof { DONE }
and short_scan = shortest
  | ([^ '>']* as body) ">>" { SHORT_CAP body }
{
let run_once (lb : Lexing.lexbuf) : lex_out = scan lb
}
"#;
    let path = Path::new("tdfa_lexer.mll");
    let spec = parse_mll_spec(path, mll)?;
    let cloned_spec = spec.clone();
    verify(
        cloned_spec == spec && !format!("{cloned_spec:?}").is_empty(),
        "LexSpec Clone/Debug/PartialEq",
    )?;
    verify(spec.refill.is_some(), "parsed refill handler")?;

    let ml_code = generate_ocaml_lexer(path, &spec);
    verify(
        ml_code.contains("__olang_lex_refill")
            && ml_code.contains("__ec_tbl = [|")
            && ml_code.contains("__trans_tbl = [|")
            && ml_code.contains("Lexing.sub_lexeme ")
            && ml_code.contains("Lexing.sub_lexeme_opt ")
            && ml_code.contains("Lexing.sub_lexeme_char ")
            && ml_code.contains("Lexing.sub_lexeme_char_opt ")
            && ml_code.contains("__olang_lex_finish_pos lexbuf false")
            && ml_code.contains("__olang_lex_finish_pos lexbuf true"),
        "TDFA tables, submatch helpers, refill, and auto/manual new_line emitted",
    )?;

    let _typed = check_implementation(Path::new("tdfa_lexer.ml"), &ml_code, &sema_cfg, Some(&fs))?;
    verify_lex_error_and_minimizer_edges(&sema_cfg, &fs)
}

/// Covers remaining `lex_gen.rs` error diagnostics, no-leading-pipe rules, and derived traits.
///
/// # Arguments
/// * `sema_cfg` - [`SemaConfig`] with `Lexing`/`Bytes`/`Char` interfaces.
/// * `fs` - [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_lex_error_and_minimizer_edges(sema_cfg: &SemaConfig, fs: &InMemoryFs) -> OlangResult<()> {
    let bare_mll = "rule bare = parse \"\\t\\r\\n\\b\\\\\\'\\\"\\ \" { 1 } | 'b' { 2 }\nand s = shortest 'z' { 3 }\n";
    let escaped_ml = compile_mll_to_ocaml(Path::new("bare\\path\"q.mll"), bare_mll)?;
    verify(
        escaped_ml.contains("bare\\\\path\\\"q.mll"),
        "escaped #line path emitted",
    )?;
    let bare_ml = compile_mll_to_ocaml(Path::new("bare.mll"), bare_mll)?;
    let _ = check_implementation(Path::new("bare.ml"), &bare_ml, sema_cfg, Some(fs))?;

    let dummy_clause = LexClause {
        pattern: LexRegex::Empty,
        action_line: 1,
        action_code: String::from("()"),
    };
    let dummy_rule = LexRule {
        name: String::from("r"),
        args: Vec::new(),
        mode: LexRuleMode::Longest,
        clauses: vec![dummy_clause.clone()],
    };
    verify(
        dummy_rule.clone() == dummy_rule && !format!("{dummy_clause:?}{dummy_rule:?}").is_empty(),
        "LexClause/LexRule traits",
    )?;

    for bad_mll in [
        "refill { fun _ -> () } refill { fun _ -> () } rule r = parse | 'a' { () }",
        "rule r = parse | \"ab\" # 'a' { () }",
        "rule r = parse | 'a' # \"bc\" { () }",
        "rule r = parse | 'a' { {| unterminated raw }",
        "rule r = parse | 'a' { (* \"unterminated str in comment }",
    ] {
        verify(
            compile_mll_to_ocaml(Path::new("err.mll"), bad_mll).is_err(),
            "expected .mll error diagnostic",
        )?;
    }
    Ok(())
}

/// Tests the LALR(1) `$end` start-state lookahead fix, `exception Error`, `Parsing` positions, and `error` recovery.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn yacc_start_lookahead_fix_positions_error_recovery_and_braced_scanner() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let sema_cfg = install_generator_stdlib_cmis(&fs)?;

    // 1. Regression test for old `all_terms` start-state lookahead bug (`main: items` without trailing EOF).
    let no_eof_mly = r"
%token ITEM
%start <int> main
%%
main: items { $1 } ;
items: ITEM { 1 } | items ITEM { $1 + 1 } ;
";
    let no_eof_gen = compile_mly_grammar(Path::new("no_eof.mly"), no_eof_mly)?;
    verify(
        no_eof_gen.shift_reduce_conflicts == 0 && no_eof_gen.reduce_reduce_conflicts == 0,
        "seeding start item strictly with {$end} produces zero spurious S/R conflicts",
    )?;
    let _ = check_interface(
        Path::new("no_eof.mli"),
        &no_eof_gen.mli_source,
        &sema_cfg,
        Some(&fs),
    )?;
    let _ = check_implementation(
        Path::new("no_eof.ml"),
        &no_eof_gen.ml_source,
        &sema_cfg,
        Some(&fs),
    )?;

    verify_yacc_positions_recovery_and_ocaml_scanner(&sema_cfg, &fs)
}

/// Compiles and `olang-sema`-typechecks a grammar exercising `error` recovery, `Parsing` positions, and action scanning.
///
/// # Arguments
/// * `sema_cfg` - [`SemaConfig`] with `Lexing` and `Parsing` interfaces.
/// * `fs` - [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on compilation or typecheck failure.
fn verify_yacc_positions_recovery_and_ocaml_scanner(
    sema_cfg: &SemaConfig,
    fs: &InMemoryFs,
) -> OlangResult<()> {
    let rec_mly = r#"%{
type rec_box = { a : int; y : int }
let apply_lbl ~a ~y ~other ?opt_other () =
  let _ = opt_other in
  a + y + other
%}
%{
let second_header_helper (p : Lexing.position) = p.Lexing.pos_cnum
%}
%token <int> INT
%token SEMI PLUS COLON EOF
%right PLUS
%start <int> prog
%%
prog:
  | stmts = list(stmt) _ = EOF { match stmts with [] -> 0 | h :: _ -> h }
;;
stmt:
  | a = expr COLON y = INT _ = SEMI {
      let c_open = '{' in
      let c_close = '}' in
      let c_quote = '\'' in
      let c_dec = '\125' in
      let c_hex = '\x7d' in
      let raw1 = {| } { raw a |} in
      let raw2 = {tag| } a |tag} in
      let str_lit = "} \" { a" in
      (* nested (* { } *) "string *)" comment *)
      let poly_id : 'a -> 'a = fun v -> v in
      let pv = if true then `a else `Other in
      let a' = 1 in
      let r0 = { a = a + 1; y } in
      let r2 = { r0 with a = a } in
      let proj = r2.a in
      let cmp_seq = ((); a == y) in
      let sum_lbl = apply_lbl ~a ~y ~other:a ?opt_other:None () in
      let (sp_all, ep_all) = $loc in
      let (sp_s, ep_s) = $sloc in
      let (sp_a, ep_a) = $loc(a) in
      let p1 = $startpos in
      let p2 = $endpos in
      let p3 = $symbolstartpos in
      let p4 = $startpos(a) in
      let p5 = $endpos(a) in
      let p6 = $startpos($1) in
      let p7 = $endpos(1) in
      let o1 = Parsing.symbol_start () + Parsing.symbol_end () in
      let o2 = Parsing.rhs_start 1 + Parsing.rhs_end 1 in
      let _ = (c_open, c_close, c_quote, c_dec, c_hex, raw1, raw2, str_lit, poly_id, pv, a', cmp_seq) in
      let _ = (sp_all, ep_all, sp_s, ep_s, sp_a, ep_a, p2, p3, p4, p5, p6, p7, o1, o2) in
      second_header_helper p1 + sum_lbl + proj
    }
  | error SEMI {
      Parsing.yyclearin ();
      0 - 1
    }
;;
expr:
  | ~ = INT { int }
  | l = expr PLUS r = expr { l + r }
;
"#;
    let generated = compile_mly_grammar(Path::new("recover.mly"), rec_mly)?;
    verify(
        generated.shift_reduce_conflicts == 0
            && generated.reduce_reduce_conflicts == 0
            && generated.mli_source.contains("exception Error")
            && generated
                .ml_source
                .contains("exception Error = Parsing.Parse_error"),
        "error recovery grammar compiles cleanly with exception Error",
    )?;
    let _ = check_interface(
        Path::new("recover.mli"),
        &generated.mli_source,
        sema_cfg,
        Some(fs),
    )?;
    let _ = check_implementation(
        Path::new("recover.ml"),
        &generated.ml_source,
        sema_cfg,
        Some(fs),
    )?;
    Ok(())
}

/// Tests Menhir `%parameter<M : ...>`, `%inline`, all 10 built-in parameterized rules, `?`/`*`/`+`, and user templates.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn menhir_parameter_functor_inline_and_all_parameterized_templates_typecheck() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let sema_cfg = install_generator_stdlib_cmis(&fs)?;

    let menhir_mly = r#"%{
let take_opt ?a () = match a with Some v -> v | None -> 0
%}
%parameter<M : sig
  type t
  (* arrow '>' and string ">" inside parameter signature *)
  val of_int : int -> t
  val tag : string
end>
%token <int> NUM
%token LPAREN RPAREN COMMA COLON SEMI FLAG EOF
%type <int -> int> fn_tok
%start <M.t list> entry
%%
%public %inline lead_eps:
  | /* empty at pos 0 */ { ($startpos, $endpos, $loc) }
;
%inline mid_eps:
  | /* empty at pos > 0 */ { ($startpos, $endpos, $loc) }
;
%inline wrapped_num:
  | n = NUM { let _ = ($startpos, $endpos, $loc, $startpos($1), $endpos($1), $loc($1)) in n }
  | LPAREN n = NUM RPAREN { n }
;
%inline nested_inl:
  | w = wrapped_num { w + 1 }
;
fn_tok:
  | COLON { fun x -> x }
;
my_pair_list(F, X):
  | xs = F(X) { xs }
;
custom_nelist(X):
  | x = X { [x] }
  | x = X xs = custom_nelist(X) { x :: xs }
;
entry:
  | e0 = lead_eps
    a = option(NUM) SEMI
    ~ = NUM? SEMI
    c = ioption(FLAG) SEMI
    d = boption(FLAG) SEMI
    e1 = mid_eps
    xs = delimited(LPAREN, separated_list(COMMA, nested_inl), RPAREN)
    ys = delimited(LPAREN, separated_nonempty_list(COMMA, NUM), RPAREN)
    p1 = preceded(COLON, terminated(NUM, SEMI))
    ~ = pair(FLAG, NUM)
    sp = separated_pair(NUM, COLON, NUM)
    zs = delimited(LPAREN, NUM*, RPAREN)
    ps = delimited(LPAREN, NUM+, RPAREN)
    us = delimited(LPAREN, my_pair_list(custom_nelist, NUM), RPAREN)
    f = fn_tok
    _ = EOF
    {
      let opt_v = take_opt ?a () in
      let _ = (e0, e1, opt_v, num, c, d, ys, p1, pair, sp, zs, ps, us) in
      let _ = ($startpos(e0), $endpos(e0), $loc(e0), $startpos(e1), $endpos(e1), $loc(e1)) in
      let _ = ($startpos(c), $endpos(c), $loc(c), M.tag) in
      match xs with
      | [] -> []
      | h :: _ -> [M.of_int (f (h + opt_v))]
    }
;;
"#;
    let spec = parse_mly_spec(Path::new("menhir_full.mly"), menhir_mly)?;
    verify(spec.parameters.len() == 1, "one %parameter parsed")?;
    let generated = compile_mly_grammar(Path::new("menhir_full.mly"), menhir_mly)?;
    verify(
        generated.shift_reduce_conflicts == 0
            && generated.reduce_reduce_conflicts == 0
            && generated.mli_source.contains("module Make (M : sig")
            && generated.ml_source.contains("module Make (M : sig"),
        "Menhir functor Make signature and implementation emitted with 0 conflicts",
    )?;
    let _ = check_interface(
        Path::new("menhir_full.mli"),
        &generated.mli_source,
        &sema_cfg,
        Some(&fs),
    )?;
    let _ = check_implementation(
        Path::new("menhir_full.ml"),
        &generated.ml_source,
        &sema_cfg,
        Some(&fs),
    )?;

    verify_menhir_error_diagnostics_and_traits(&spec, &generated)
}

/// Covers all Menhir validation error paths, dollar-scanner edge cases, and derived yacc traits.
///
/// # Arguments
/// * `spec` - Sample [`YaccSpec`] for trait verification.
/// * `generated` - Sample [`YaccGenerated`] for trait verification.
///
/// # Errors
/// Returns [`OlangError`] if any malformed grammar unexpectedly succeeds.
fn verify_menhir_error_diagnostics_and_traits(
    spec: &YaccSpec,
    generated: &YaccGenerated,
) -> OlangResult<()> {
    let tok = TokenDecl {
        name: String::from("T"),
        payload_ty: None,
    };
    let prod = ProductionRule {
        lhs: String::from("s"),
        rhs: Vec::new(),
        prec_token: None,
        action_line: 1,
        action_code: String::from("()"),
    };
    let assoc = AssocKind::Right;
    verify(
        spec.clone() == *spec
            && generated.clone() == *generated
            && tok.clone() == tok
            && prod.clone() == prod
            && assoc == AssocKind::Right
            && !format!("{spec:?}{generated:?}{tok:?}{prod:?}{assoc:?}").is_empty(),
        "Yacc public struct/enum Clone/Debug/PartialEq traits",
    )?;

    // Dollar-macro edge cases (`$startpos(unbound)`, `$startpos($0)`, `$startpos(1`, `$startpos_ident`, `` ` ``, `'`).
    let edge_action_mly = r"
%token A
%start <int> s
%%
s: x = A {
  let startpos_custom = 1 in
  let _ = ($startpos(unbound_v), $startpos($0), $startpos(1, startpos_custom, x) in
  `Tag;
  0
} ;
";
    let _ = compile_mly_grammar(Path::new("edge_act.mly"), edge_action_mly)?;

    for bad_mly in [
        "%type <   > s\n%token A\n%start s\n%%\ns: A { 1 };",
        "%type < (* unclosed > s\n",
        "%parameter<M : sig external f : int = \"unclosed >\n",
        "%token A\n%start <int> s\n%%\n%inline s: A { 1 };",
        "%token A\n%start <int> s\n%%\ns(X): X { 1 };",
        "%token A\n%start <int> s\n%%\ntpl(X Y): X { 1 };\ns: A { 1 };",
        "%token A\n%start <int> s\n%%\ns: ~ A { 1 };",
        "%token A\n%start <int> s\n%%\ns: option(A B) { 1 };",
        "%token A\n%start <int> s\n%%\ns: unknown_tpl(A) { 1 };",
        "%token A\n%start <int> s\n%%\ns: option(A, A) { 1 };",
        "%token A\n%start <int> s\n%%\ntpl(X): X { $1 };\ns: tpl(A, A) { 1 };",
        "%token A\n%start <int> s\n%%\ninf(X): inf(option(X)) { $1 };\ns: inf(A) { 1 };",
        "%token A\n%start <int> s\n%%\n%inline a: b { $1 };\n%inline b: a { $1 };\ns: a { $1 };",
        "%token A\n%start <int> s\n%%\ns: A { {| unclosed raw };",
        "%token A\n%start <int> s\n%%\ns: A { (* unclosed comment };",
    ] {
        verify(
            compile_mly_grammar(Path::new("bad_menhir.mly"), bad_mly).is_err(),
            "expected Menhir/yacc error diagnostic",
        )?;
    }
    Ok(())
}

/// Tests `olang-fmt` [`FmtOptions`], profiles, margins, `--name`, `--impl`, `--intf`, and all error paths.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn fmt_options_profiles_margins_grammars_and_cli_flags() -> OlangResult<()> {
    verify(
        MIN_FMT_MARGIN == 20 && JANESTREET_FMT_MARGIN == 90,
        "fmt margin constants",
    )?;
    for (name, expected, syn_p, def_m) in [
        ("default", FmtProfile::Default, FormatProfile::Default, 80),
        (
            "ocamlformat",
            FmtProfile::Ocamlformat,
            FormatProfile::Ocamlformat,
            80,
        ),
        (
            "janestreet",
            FmtProfile::Janestreet,
            FormatProfile::Janestreet,
            90,
        ),
        (
            "conventional",
            FmtProfile::Conventional,
            FormatProfile::Conventional,
            80,
        ),
    ] {
        let p = FmtProfile::parse_name(name)?;
        verify(
            p == expected && p.to_syntax_profile() == syn_p && p.default_margin() == def_m,
            "FmtProfile mapping and default margin",
        )?;
    }
    verify(
        FmtProfile::parse_name("unknown_p").is_err(),
        "invalid FmtProfile rejected",
    )?;

    let opts_mli = FmtOptions {
        mode: FmtMode::EmitStdout,
        margin: Some(60),
        logical_name: Some(PathBuf::from("stdin_sig.mli")),
        grammar: FmtGrammarKind::AutoFromPath,
        profile: FmtProfile::Janestreet,
        outside_project: FmtOutsideProjectPolicy::EnabledOutsideProject,
    };
    verify(
        opts_mli.clone() == opts_mli && !format!("{opts_mli:?}").is_empty(),
        "FmtOptions Clone/Debug/PartialEq",
    )?;
    let formatted_sig = format_ocaml_buffer_with_options(
        Path::new("ignored.ml"),
        "val   f :  int ->  int\n",
        &opts_mli,
    )?;
    verify(
        formatted_sig.contains("val f : int -> int"),
        "--name stdin_sig.mli selects .mli interface grammar",
    )?;

    let opts_force_ml = FmtOptions {
        grammar: FmtGrammarKind::ForceImplementation,
        ..FmtOptions::default()
    };
    let opts_force_mli = FmtOptions {
        grammar: FmtGrammarKind::ForceInterface,
        ..FmtOptions::default()
    };
    verify(
        opts_force_ml.resolve_grammar_path(Path::new("x.pp")) == Path::new("x.ml")
            && opts_force_mli.resolve_grammar_path(Path::new("x.pp")) == Path::new("x.mli"),
        "--impl and --intf grammar path overrides",
    )?;

    let bad_margin_opts = FmtOptions {
        margin: Some(10),
        ..FmtOptions::default()
    };
    let fs = InMemoryFs::new();
    verify(
        format_ocaml_buffer_with_options(Path::new("a.ml"), "let x = 1", &bad_margin_opts).is_err()
            && format_ocaml_buffer_with_options(Path::new("a.ml"), "let =", &opts_force_ml)
                .is_err()
            && execute_fmt_with_options(&bad_margin_opts, &[], "let x = 1", &fs).is_err()
            && execute_fmt_with_options(&opts_force_ml, &[], "let =", &fs).is_err()
            && execute_fmt_with_options(&opts_force_ml, &[PathBuf::from("missing.ml")], "", &fs)
                .is_err(),
        "fmt option/IO/syntax error branches",
    )?;
    fs.write_bytes(Path::new("broken.ml"), b"let =\n")?;
    verify(
        execute_fmt_with_options(&opts_force_ml, &[PathBuf::from("broken.ml")], "", &fs).is_err(),
        "broken file syntax error in execute_fmt_with_options",
    )?;
    Ok(())
}

/// Populates `fs` with non-recursive `-I`/`-H` fixtures, `.cmi`/`.ocmi` artifacts, and Dune alias maps.
///
/// # Arguments
/// * `fs` - Target [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on write or map-extraction failure.
fn seed_dep_alias_and_include_fixtures(fs: &InMemoryFs) -> OlangResult<()> {
    fs.write_bytes(Path::new("inc/pre_only.cmi"), b"cmi")?;
    fs.write_bytes(Path::new("inc/ocmi_only.ocmi"), b"ocmi")?;
    fs.write_bytes(Path::new("inc/sub/nested.ml"), b"let v = 1\n")?;
    fs.write_bytes(Path::new("hid/hidden_u.ml"), b"let h = 1\n")?;
    fs.write_bytes(Path::new("hid/hidden_u.mli"), b"val h : int\n")?;
    fs.write_bytes(Path::new("root_dep.ml"), b"let r = 1\n")?;
    fs.write_bytes(Path::new("./dot_dep.rei"), b"val d : int\n")?;
    let map_ml = "module ShortA = My_pkg__a\nmodule ShortSelf = My_pkg__self\nmodule NotAliasStruct = struct end\nmodule NotAliasAscribed : sig end = My_pkg__x\nmodule NotAliasFun (X : sig end) = My_pkg__x\nmodule _ = My_pkg__anon\nmodule NotAliasProj = Outer.Inner\nlet helper = 1\n";
    let map_mli = "module ShortI = My_pkg__i\nmodule NotAliasSig : sig end\nmodule NotAliasFunSig (X : sig end) : sig end\nmodule _ : sig end\nmodule NotAliasProjSig = Outer.Inner\nval v : int\n";
    fs.write_bytes(Path::new("my_pkg.ml"), map_ml.as_bytes())?;
    fs.write_bytes(Path::new("my_pkg_sig.mli"), map_mli.as_bytes())?;
    fs.write_bytes(Path::new("inc/my_pkg__a.ml"), b"let x = 1\n")?;
    fs.write_bytes(Path::new("inc/my_pkg__a.mli"), b"val x : int\n")?;
    fs.write_bytes(
        Path::new("my_pkg__self.ml"),
        b"module LocalUsed = Hidden_u\nmodule LocalUnused = Ignored_mod\nlet y = ShortA.x + LocalUsed.h + Pre_only.v + Ocmi_only.v + Nested.v + Root_dep.r + Dot_dep.d\n",
    )?;
    fs.write_bytes(
        Path::new("my_pkg__self.rei"),
        b"module LocalI = Pre_only\nmodule UnusedI = Ignored_i\ntype t = LocalI.t * My_pkg_sig.ShortI.t\n",
    )?;
    let impl_alias_map =
        extract_module_alias_map(Path::new("my_pkg.ml"), map_ml, DepFileKind::Implementation)?;
    let intf_alias_map =
        extract_module_alias_map(Path::new("my_pkg_sig.mli"), map_mli, DepFileKind::Interface)?;
    verify(
        impl_alias_map
            .get("ShortA")
            .is_some_and(|v| v == "My_pkg__a")
            && intf_alias_map
                .get("ShortI")
                .is_some_and(|v| v == "My_pkg__i")
            && extract_module_alias_map(Path::new("bad.ml"), "let =", DepFileKind::Implementation)
                .is_err()
            && extract_module_alias_map(Path::new("bad.mli"), "val =", DepFileKind::Interface)
                .is_err(),
        "extract_module_alias_map .ml/.mli and syntax errors",
    )
}

/// Tests `olang-dep` non-recursive `-I`/`-H`, precompiled `.cmi`/`.ocmi`, `-all`, `-as-map`, `-map`,
/// `-no-alias-deps`, `-impl`, `-intf`, `-intf-suffix`, `-slash`, and `-shared`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn dep_non_recursive_include_cmi_alias_maps_and_flags() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    seed_dep_alias_and_include_fixtures(&fs)?;

    fs.write_bytes(Path::new("pure_alias.ml"), b"module ShortA = My_pkg__a\n")?;
    let pure_as_map = analyze_dependencies(
        &[PathBuf::from("pure_alias.ml")],
        &DepConfig {
            mode: DepOutputMode::Modules,
            as_map_mode: DepAsMapMode::AsMap,
            ..DepConfig::default()
        },
        &fs,
    )?;
    let as_map_out = analyze_dependencies(
        &[PathBuf::from("my_pkg.ml")],
        &DepConfig {
            mode: DepOutputMode::Modules,
            as_map_mode: DepAsMapMode::AsMap,
            ..DepConfig::default()
        },
        &fs,
    )?;
    let as_map_mods: Vec<&str> = as_map_out.split_whitespace().collect();
    verify(
        pure_as_map.trim() == "pure_alias.ml:"
            && !as_map_mods.contains(&"My_pkg__a")
            && !as_map_mods.contains(&"My_pkg__self")
            && as_map_mods.contains(&"Outer"),
        "-as-map omits alias targets while retaining non-alias module references",
    )?;

    let mk_cfg = DepConfig {
        mode: DepOutputMode::Makefile {
            targets: DepTargetFilter::Both,
            line_style: DepLineStyle::OneLine,
        },
        include_dirs: vec![
            PathBuf::from("inc"),
            PathBuf::from("."),
            PathBuf::from(""),
            PathBuf::from("nonexistent_dir"),
        ],
        hidden_include_dirs: vec![PathBuf::from("hid")],
        implicit_opens: vec![
            String::from("My_pkg"),
            String::from("My_pkg__self"),
            String::from("ExtraOpen"),
        ],
        all_mode: DepAllMode::AllDependencies,
        as_map_mode: DepAsMapMode::Disabled,
        map_files: vec![PathBuf::from("my_pkg.ml"), PathBuf::from("my_pkg_sig.mli")],
        alias_deps: DepAliasDepsPolicy::NoAliasDeps,
        pp_command: Some(String::from("cat")),
        ppx_commands: vec![String::from("ppx_test")],
        file_kind_overrides: BTreeMap::new(),
        intf_suffix: Some(String::from(".rei")),
        slash_style: DepSlashStyle::ForwardSlash,
        shared_mode: DepSharedMode::SharedPlugin,
    };
    let mk_out = analyze_dependencies(
        &[
            PathBuf::from("my_pkg__self.rei"),
            PathBuf::from("my_pkg__self.ml"),
        ],
        &mk_cfg,
        &fs,
    )?;
    verify(
        mk_out.contains("inc/pre_only.cmi")
            && mk_out.contains("inc/ocmi_only.cmi")
            && mk_out.contains("inc/my_pkg__a.cmi inc/my_pkg__a.cmx")
            && mk_out.contains("hid/hidden_u.cmi hid/hidden_u.cmx")
            && mk_out.contains("my_pkg__self.cmxs :")
            && !mk_out.contains("nested")
            && !mk_out.contains("Ignored_mod"),
        "non-recursive -I, precompiled .cmi/.ocmi, -H, -all, -shared, -map, and -no-alias-deps verified",
    )?;

    verify_dep_overrides_and_errors(&fs, &mk_cfg)
}

/// Covers `-map` with `TrackAliasDeps`, `-impl`/`-intf` overrides, `-slash` backslash normalization, and dep errors.
///
/// # Arguments
/// * `fs` - Populated [`InMemoryFs`].
/// * `base_cfg` - Base [`DepConfig`] for trait/clone coverage.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_dep_overrides_and_errors(fs: &InMemoryFs, base_cfg: &DepConfig) -> OlangResult<()> {
    let mut track_cfg = base_cfg.clone();
    verify(
        track_cfg == *base_cfg && !format!("{track_cfg:?}").is_empty(),
        "DepConfig Clone/Debug/PartialEq",
    )?;
    track_cfg.alias_deps = DepAliasDepsPolicy::TrackAliasDeps;
    track_cfg.mode = DepOutputMode::Modules;
    let tracked_mods = analyze_dependencies(&[PathBuf::from("my_pkg__self.ml")], &track_cfg, fs)?;
    verify(
        tracked_mods.contains("My_pkg") && tracked_mods.contains("My_pkg__a"),
        "TrackAliasDeps keeps opened map module and resolved target",
    )?;

    fs.write_bytes(Path::new(r"win\raw_impl"), b"let x = ExtMod.v\n")?;
    fs.write_bytes(Path::new(r"win\raw_intf"), b"val x : ExtMod.t\n")?;
    let mut overrides = BTreeMap::new();
    overrides.insert(PathBuf::from(r"win\raw_impl"), DepFileKind::Implementation);
    overrides.insert(PathBuf::from(r"win\raw_intf"), DepFileKind::Interface);
    let slash_cfg = DepConfig {
        mode: DepOutputMode::TopologicalSort,
        file_kind_overrides: overrides,
        slash_style: DepSlashStyle::ForwardSlash,
        intf_suffix: Some(String::new()),
        ..DepConfig::default()
    };
    verify(
        !slash_cfg.is_interface_extension(Path::new("no_ext_file"))
            && !slash_cfg.is_interface_extension(Path::new("plain.ml")),
        "is_interface_extension false branches",
    )?;
    let sorted_slash = analyze_dependencies(
        &[
            PathBuf::from(r"win\raw_impl"),
            PathBuf::from(r"win\raw_intf"),
        ],
        &slash_cfg,
        fs,
    )?;
    verify(
        sorted_slash.contains("win/raw_intf") && sorted_slash.contains("win/raw_impl"),
        "-impl/-intf without extension and -slash forward-slash normalization",
    )?;

    // Missing map file and missing input file I/O errors.
    let bad_map_cfg = DepConfig {
        map_files: vec![PathBuf::from("missing_map.ml")],
        ..DepConfig::default()
    };
    verify(
        analyze_dependencies(&[PathBuf::from("my_pkg.ml")], &bad_map_cfg, fs).is_err()
            && analyze_dependencies(
                &[PathBuf::from("missing_src.ml")],
                &DepConfig::default(),
                fs,
            )
            .is_err(),
        "missing map/source file returns Io error",
    )?;
    Ok(())
}

/// Tests `olang-objinfo` on `.ocmt` v2 & v1, `.cmxs` shared plugins, and multi-unit `.ocma` containers.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn objinfo_ocmt_v1_v2_cmxs_plugins_and_multi_unit_ocma() -> OlangResult<()> {
    let fs = InMemoryFs::new();

    // 1. Real OLANGCMT\x02 (.ocmt v2) via olang-sema + CompiledTypedArtifact.
    let typed = check_implementation(
        Path::new("typed_demo.ml"),
        "let add x y = x + y\nlet six = add 2 4\n",
        &SemaConfig::default(),
        Some(&fs),
    )?;
    let cmt_v2_bytes =
        CompiledTypedArtifact::from_typed_module(&typed, Path::new("typed_demo.ml")).encode_bytes();
    verify(
        cmt_v2_bytes.starts_with(OCMT_V2_MAGIC),
        "OLANGCMT v2 magic header",
    )?;
    fs.write_bytes(Path::new("typed_demo.ocmt"), &cmt_v2_bytes)?;
    let cmt2_sum = summarize_artifact_file(Path::new("typed_demo.ocmt"), &fs)?;
    let cmt2_txt = inspect_artifact_file(Path::new("typed_demo.ocmt"), &fs)?;
    verify(
        cmt2_sum.format == "ocmt"
            && cmt2_sum.unit_name == "Typed_demo"
            && cmt2_sum.typed_symbols >= 2
            && cmt2_sum.typed_spans >= 2
            && cmt2_txt.contains("Typed symbols:")
            && cmt2_txt.contains("Typed spans:"),
        ".ocmt v2 summary and text report",
    )?;

    // 2. OLANGCMT\x01 (.ocmt v1) envelope + error paths.
    let mut v1_payload = Vec::new();
    push_str_u32(&mut v1_payload, "Legacy_u");
    push_str_u32(&mut v1_payload, "legacy_u.ml");
    push_str_u32(&mut v1_payload, "val id : (module M : S) -> int\n");
    push_str_u32(&mut v1_payload, "DEF id\nREF x\nNOTE ignored\n");
    let v1_sha: [u8; 32] = Sha256::digest(&v1_payload).into();
    let mut v1_bytes = OCMT_V1_MAGIC.to_vec();
    v1_bytes.extend_from_slice(&v1_sha);
    v1_bytes.extend_from_slice(&v1_payload);
    let cmt1_sum = summarize_artifact_bytes(Path::new("legacy_u.cmt"), &v1_bytes, None)?;
    verify(
        cmt1_sum.unit_name == "Legacy_u"
            && cmt1_sum.typed_symbols == 1
            && cmt1_sum.typed_spans == 1
            && cmt1_sum
                .exported_functions
                .contains(&(String::from("id"), 1)),
        ".ocmt v1 summary and ModArrow arity",
    )?;

    verify_cmxs_and_multi_unit_ocma(&fs)
}

/// Variant selector for synthetic `.cmxs` `OLANGDYN\x02` descriptor generation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SyntheticCmxsKind {
    /// Minimal 0-unit, 0-flag raw descriptor at offset `0`.
    Minimal,
    /// Mach-O-prefixed descriptor with all 5 flag bits (`0x1F`) and 2 exported units.
    RichAllSections,
}

/// Exercises `.cmxs` `OLANGDYN\x02` shared-plugin inspection and multi-unit `.ocma` full bytecode skipping.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn verify_cmxs_and_multi_unit_ocma(fs: &InMemoryFs) -> OlangResult<()> {
    // 1. Embedded OLANGDYN\x02 inside simulated Mach-O `.cmxs` with all 5 flag bits (0x1F) + empty-unit raw descriptor.
    let full_cmxs = build_synthetic_cmxs_bytes(SyntheticCmxsKind::RichAllSections);
    fs.write_bytes(Path::new("plug.cmxs"), &full_cmxs)?;
    let plug_sum = summarize_artifact_file(Path::new("plug.cmxs"), fs)?;
    verify(
        plug_sum.format == "cmxs"
            && plug_sum.unit_name == "PlugA, PlugB"
            && plug_sum
                .exported_functions
                .contains(&(String::from("PlugA__init"), 1))
            && plug_sum
                .exported_functions
                .contains(&(String::from("__olang_plugin_init"), 0))
            && !plug_sum.inlineable_symbols.is_empty(),
        ".cmxs full plugin descriptor summary",
    )?;
    let min_cmxs = build_synthetic_cmxs_bytes(SyntheticCmxsKind::Minimal);
    let min_sum = summarize_artifact_bytes(Path::new("bare_plug.cmxs"), &min_cmxs, None)?;
    verify(
        min_sum.unit_name == "bare_plug",
        "0-unit .cmxs falls back to file stem",
    )?;

    // 2. Multi-unit .ocma with 2 units (`Alpha` with rich consts/instrs/patterns, and `Beta`).
    let ocma_bytes = build_two_unit_ocma_bytes();
    fs.write_bytes(Path::new("bundle.ocma"), &ocma_bytes)?;
    let per_unit = summarize_artifact_units_file(Path::new("bundle.ocma"), fs)?;
    let agg = summarize_artifact_file(Path::new("bundle.ocma"), fs)?;
    let human = inspect_artifact_file(Path::new("bundle.ocma"), fs)?;
    let _ = format_objinfo_summary(Path::new("bundle.ocma"), &ObjInfoSummary::default());
    verify(
        per_unit.len() == 2
            && agg.unit_name == "Alpha, Beta"
            && agg.assumptions.len() == 2
            && agg
                .exported_functions
                .contains(&(String::from("Alpha.fa"), 1))
            && agg
                .exported_functions
                .contains(&(String::from("Beta.fb"), 2))
            && human.contains("Unit name: Alpha")
            && human.contains("Unit name: Beta"),
        "multi-unit .ocma decodes all units without truncating after unit 0",
    )?;

    verify_objinfo_corruption_branches()
}

/// Builds a synthetic `.cmxs` byte buffer containing an `OLANGDYN\x02` descriptor.
///
/// # Arguments
/// * `kind` - [`SyntheticCmxsKind`] selecting minimal vs full-section Mach-O-prefixed descriptor.
///
/// # Returns
/// Framed `.cmxs` bytes.
fn build_synthetic_cmxs_bytes(kind: SyntheticCmxsKind) -> Vec<u8> {
    let rich = kind == SyntheticCmxsKind::RichAllSections;
    let mut body = Vec::new();
    if rich {
        body.extend_from_slice(&1_u32.to_le_bytes()); // 1 c iface
        push_str_u32(&mut body, "caml_c_stub");
        body.extend_from_slice(&2_u32.to_le_bytes()); // 2 exported units
        push_str_u32(&mut body, "PlugA");
        body.extend_from_slice(&[0x11_u8; 32]);
        push_str_u32(&mut body, "PlugB");
        body.extend_from_slice(&[0x22_u8; 32]);
        body.extend_from_slice(&1_u32.to_le_bytes()); // 1 imported unit
        push_str_u32(&mut body, "BaseMod");
        body.extend_from_slice(&[0x33_u8; 32]);
        body.extend_from_slice(&[0xAA_u8; 48]); // bits 1, 2, 4 -> 3 * 16B digests
        body.extend_from_slice(&[0xBB_u8; 16]); // bit 8 code digest
        body.extend_from_slice(&2_u32.to_le_bytes()); // 2 code entries
        body.extend_from_slice(&[0_u8; 16]);
        body.extend_from_slice(&1_u32.to_le_bytes()); // 1 gc root
        body.extend_from_slice(&[0_u8; 8]);
        body.extend_from_slice(&[0_u8; 8]); // bit 16 init_fn
    } else {
        body.extend_from_slice(&0_u32.to_le_bytes());
        body.extend_from_slice(&0_u32.to_le_bytes());
        body.extend_from_slice(&0_u32.to_le_bytes());
        body.extend_from_slice(&0_u32.to_le_bytes());
    }
    let flags: u16 = if rich { 0x001F } else { 0 };
    let total_len = u32::try_from(body.len().saturating_add(16)).unwrap_or(16);
    let mut out = if rich {
        vec![0xCF, 0xFA, 0xED, 0xFE, 0, 1, 2, 3]
    } else {
        Vec::new()
    };
    out.extend_from_slice(CMXS_PLUGIN_MAGIC);
    out.push(0); // safety = 0
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&total_len.to_le_bytes());
    out.extend_from_slice(&body);
    if rich {
        out.extend_from_slice(&[0_u8; 8]); // trailing ELF/Mach-O section padding after total_len
    }
    out
}

/// Builds a 2-unit `OLANGBC\x01` `.ocma` container exercising all constant tags `0..=8`, instruction widths, and patterns `0..=9`.
///
/// # Returns
/// `SHA-256`-framed `.ocma` bytes.
fn build_two_unit_ocma_bytes() -> Vec<u8> {
    let mut p = vec![2_u8]; // kind = 2 (.ocma)
    p.extend_from_slice(&2_u32.to_le_bytes()); // 2 units

    // Unit 0: Alpha
    push_str_u32(&mut p, "Alpha");
    push_str_u32(&mut p, "alpha.ml");
    push_str_u32(&mut p, "val fa : int -> int");
    p.extend_from_slice(&1_u32.to_le_bytes()); // 1 assumption (SharedStd)
    push_str_u32(&mut p, "SharedStd");
    p.extend_from_slice(&[0x55_u8; 32]);
    p.extend_from_slice(&1_u32.to_le_bytes()); // 1 export
    push_str_u32(&mut p, "fa");
    p.extend_from_slice(&1_u16.to_le_bytes());
    // 9 constants covering tags 0..=8:
    p.extend_from_slice(&9_u32.to_le_bytes());
    p.push(0); // Unit
    p.extend_from_slice(&[1, 1]); // Bool
    p.push(2);
    p.extend_from_slice(&42_i64.to_le_bytes()); // Int
    p.push(3);
    p.extend_from_slice(&1.5_f64.to_bits().to_le_bytes()); // Float
    p.extend_from_slice(&[4, b'x']); // Char
    p.push(5);
    push_str_u32(&mut p, "hello"); // String
    p.push(6);
    p.extend_from_slice(&7_i32.to_le_bytes()); // Int32
    p.push(7);
    p.extend_from_slice(&8_i64.to_le_bytes()); // Int64
    p.push(8);
    p.extend_from_slice(&9_i64.to_le_bytes()); // Nativeint
    // 1 function with 6 instructions (0B, 1B, 2B, 4B, 6B, 8B), 1 line entry, 10 patterns (tags 0..=9), 1 local:
    p.extend_from_slice(&1_u32.to_le_bytes());
    push_str_u32(&mut p, "fa");
    p.extend_from_slice(&1_u16.to_le_bytes());
    p.extend_from_slice(&6_u32.to_le_bytes()); // 6 instructions
    p.push(1); // 0B
    p.extend_from_slice(&[13, 0]); // 1B
    p.extend_from_slice(&[3, 0, 0]); // 2B
    p.extend_from_slice(&[0, 0, 0, 0, 0]); // 4B
    p.extend_from_slice(&[8, 0, 0, 0, 0, 0, 0]); // 6B
    p.extend_from_slice(&[29, 0, 0, 0, 0, 0, 0, 0, 0]); // 8B
    p.extend_from_slice(&1_u32.to_le_bytes()); // 1 line_table entry (4B)
    p.extend_from_slice(&1_u32.to_le_bytes());
    append_all_bc_patterns(&mut p);
    p.extend_from_slice(&1_u32.to_le_bytes()); // 1 local_name
    p.extend_from_slice(&0_u16.to_le_bytes());
    push_str_u32(&mut p, "arg_x");

    // Unit 1: Beta (shares SharedStd + adds Alpha assumption)
    push_str_u32(&mut p, "Beta");
    push_str_u32(&mut p, "beta.ml");
    push_str_u32(&mut p, "val fb : int -> int -> int");
    p.extend_from_slice(&2_u32.to_le_bytes());
    push_str_u32(&mut p, "SharedStd");
    p.extend_from_slice(&[0x55_u8; 32]);
    push_str_u32(&mut p, "Alpha");
    p.extend_from_slice(&[0x66_u8; 32]);
    p.extend_from_slice(&1_u32.to_le_bytes());
    push_str_u32(&mut p, "fb");
    p.extend_from_slice(&2_u16.to_le_bytes());
    p.extend_from_slice(&0_u32.to_le_bytes()); // 0 consts
    p.extend_from_slice(&0_u32.to_le_bytes()); // 0 fns

    let sha: [u8; 32] = Sha256::digest(&p).into();
    let mut out = OCMO_MAGIC.to_vec();
    out.extend_from_slice(&sha);
    out.extend_from_slice(&p);
    out
}

/// Appends 12 `BcPattern` records exercising every wire tag `0..=10` (including both `0` and `1` payload flags on tags `6` and `10`).
///
/// # Arguments
/// * `p` - Destination bytecode buffer.
fn append_all_bc_patterns(p: &mut Vec<u8>) {
    p.extend_from_slice(&12_u32.to_le_bytes());
    p.push(0); // Wildcard
    p.extend_from_slice(&[1, 0, 0]); // Var(0)
    p.extend_from_slice(&[2, 0, 1, 0]); // Alias(Wildcard, 1)
    p.extend_from_slice(&[3, 0]); // Const(Unit)
    p.extend_from_slice(&[4, 4, b'a', 4, b'z']); // Range('a', 'z')
    p.push(5); // Tuple([Wildcard])
    p.extend_from_slice(&1_u32.to_le_bytes());
    p.push(0);
    p.push(6); // Variant("None", None)
    push_str_u32(p, "None");
    p.push(0);
    p.push(6); // Variant("Some", Some(Wildcard))
    push_str_u32(p, "Some");
    p.extend_from_slice(&[1, 0]);
    p.push(7); // Record([("f", Wildcard)])
    p.extend_from_slice(&1_u32.to_le_bytes());
    push_str_u32(p, "f");
    p.push(0);
    // Tag 8 (Array([Or(Wildcard, Wildcard)])): covers both 8 and 9!
    p.push(8);
    p.extend_from_slice(&1_u32.to_le_bytes());
    p.extend_from_slice(&[9, 0, 0]);
    p.push(10); // ExtVariant("Ex0", 0, None)
    push_str_u32(p, "Ex0");
    p.extend_from_slice(&0_u16.to_le_bytes());
    p.push(0);
    p.push(10); // ExtVariant("Ex1", 1, Some(Wildcard))
    push_str_u32(p, "Ex1");
    p.extend_from_slice(&1_u16.to_le_bytes());
    p.extend_from_slice(&[1, 0]);
}

/// Builds corrupt `OLANGBC\x01` payloads with invalid constant, opcode, pattern, and trailing bytes.
///
/// # Returns
/// Four `SHA-256`-framed corrupt `OLANGBC\x01` byte vectors.
fn build_corrupt_bc_samples() -> [Vec<u8>; 4] {
    let wrap_bc = |payload: &[u8]| -> Vec<u8> {
        let sha: [u8; 32] = Sha256::digest(payload).into();
        let mut out = OCMO_MAGIC.to_vec();
        out.extend_from_slice(&sha);
        out.extend_from_slice(payload);
        out
    };
    let mut base = vec![1_u8];
    for _ in 0..3 {
        push_str_u32(&mut base, "");
    }
    base.extend_from_slice(&0_u32.to_le_bytes());
    base.extend_from_slice(&0_u32.to_le_bytes());
    let mut bad_const = base.clone();
    let mut bad_op = base.clone();
    let mut bad_pat = base.clone();
    let mut trailing = base;

    bad_const.extend_from_slice(&1_u32.to_le_bytes());
    bad_const.push(99);

    bad_op.extend_from_slice(&0_u32.to_le_bytes());
    bad_op.extend_from_slice(&1_u32.to_le_bytes());
    push_str_u32(&mut bad_op, "f");
    bad_op.extend_from_slice(&1_u16.to_le_bytes());
    bad_op.extend_from_slice(&1_u32.to_le_bytes());
    bad_op.push(99);

    bad_pat.extend_from_slice(&0_u32.to_le_bytes());
    bad_pat.extend_from_slice(&1_u32.to_le_bytes());
    push_str_u32(&mut bad_pat, "f");
    bad_pat.extend_from_slice(&1_u16.to_le_bytes());
    bad_pat.extend_from_slice(&0_u32.to_le_bytes());
    bad_pat.extend_from_slice(&0_u32.to_le_bytes());
    bad_pat.extend_from_slice(&1_u32.to_le_bytes());
    bad_pat.push(99);

    trailing.extend_from_slice(&0_u32.to_le_bytes());
    trailing.extend_from_slice(&0_u32.to_le_bytes());
    trailing.push(0xEE);
    [
        wrap_bc(&bad_const),
        wrap_bc(&bad_op),
        wrap_bc(&bad_pat),
        wrap_bc(&trailing),
    ]
}

/// Verifies error diagnostics across corrupt `.ocmt` v1/v2, `.cmxs`, and `OLANGBC\x01` unit bodies.
///
/// # Errors
/// Returns [`OlangError`] if any corrupt artifact unexpectedly decodes.
fn verify_objinfo_corruption_branches() -> OlangResult<()> {
    let mut cmt1_trailing = Vec::new();
    for s in ["U", "u.ml", "", ""] {
        push_str_u32(&mut cmt1_trailing, s);
    }
    cmt1_trailing.push(0xFF);
    let cmt1_sha: [u8; 32] = Sha256::digest(&cmt1_trailing).into();
    let mut wrapped_cmt1_trailing = OCMT_V1_MAGIC.to_vec();
    wrapped_cmt1_trailing.extend_from_slice(&cmt1_sha);
    wrapped_cmt1_trailing.extend_from_slice(&cmt1_trailing);

    let [bc_c, bc_o, bc_p, bc_t] = build_corrupt_bc_samples();
    let mut cmxs_trailing = build_synthetic_cmxs_bytes(SyntheticCmxsKind::Minimal);
    cmxs_trailing.push(0x99);
    let new_len = u32::try_from(cmxs_trailing.len())
        .unwrap_or(0)
        .to_le_bytes();
    let _ = cmxs_trailing
        .get_mut(12..16)
        .map(|s| s.copy_from_slice(&new_len));

    for bad in [
        b"OLANGCMT\x02short".to_vec(),
        b"OLANGCMT\x01short".to_vec(),
        [OCMT_V1_MAGIC.as_slice(), &[0_u8; 33]].concat(),
        wrapped_cmt1_trailing,
        CMXS_PLUGIN_MAGIC.to_vec(),
        [CMXS_PLUGIN_MAGIC.as_slice(), &[2_u8]].concat(),
        [CMXS_PLUGIN_MAGIC.as_slice(), &[0_u8, 0x20, 0]].concat(),
        [CMXS_PLUGIN_MAGIC.as_slice(), &[0_u8, 0, 0, 8, 0, 0, 0]].concat(),
        [CMXS_PLUGIN_MAGIC.as_slice(), &[0_u8, 0, 0, 20, 0, 0, 0]].concat(),
        cmxs_trailing,
        bc_c,
        bc_o,
        bc_p,
        bc_t,
    ] {
        verify(
            summarize_artifact_units_bytes(Path::new("corrupt.bin"), &bad, None).is_err(),
            "corrupt artifact rejected",
        )?;
    }
    Ok(())
}

/// Tests all new `cli.rs` flags, `argv[0]` OCaml tool aliases, subcommands, and CLI usage errors.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn cli_all_new_fmt_dep_objinfo_flags_aliases_and_errors() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("a.mll"), b"rule r = parse | 'a' { 1 }\n")?;
    fs.write_bytes(
        Path::new("a.mly"),
        b"%token A\n%start <int> s\n%%\ns: A { 1 };\n",
    )?;
    fs.write_bytes(Path::new("f.ml"), b"let   x  =  1\n")?;
    fs.write_bytes(Path::new("f.mli"), b"val   x :  int\n")?;
    fs.write_bytes(Path::new("map.ml"), b"module A = Pkg__a\n")?;
    fs.write_bytes(Path::new("raw_i.pp"), b"val x : int\n")?;
    fs.write_bytes(Path::new("raw_m.pp"), b"let x = 1\n")?;
    fs.write_bytes(
        Path::new("plug.cmxs"),
        &build_synthetic_cmxs_bytes(SyntheticCmxsKind::RichAllSections),
    )?;

    for ok_argv in [
        vec!["ocamllex", "a.mll"],
        vec!["ocamlyacc", "a.mly"],
        vec![
            "ocamldep",
            "-all",
            "-shared",
            "-slash",
            "-no-alias-deps",
            "-H",
            ".",
            "-map",
            "map.ml",
            "-pp",
            "cat",
            "-ppx",
            "ppx1",
            "-intf-suffix",
            ".rei",
            "-impl",
            "raw_m.pp",
            "-intf",
            "raw_i.pp",
            "f.ml",
        ],
        vec!["ocamldep", "-as-map", "map.ml"],
        vec!["ocamlobjinfo", "plug.cmxs"],
        vec!["ocamlobjinfo", "--json", "plug.cmxs"],
        vec![
            "ocamlformat",
            "--inplace",
            "--margin",
            "70",
            "--profile",
            "default",
            "--enable-outside-detected-project",
            "f.ml",
        ],
        vec![
            "olang-fmt",
            "-i",
            "-m",
            "80",
            "--profile=janestreet",
            "f.ml",
        ],
        vec![
            "olang-fmt",
            "--margin=85",
            "--profile=ocamlformat",
            "--impl",
            "raw_m.pp",
        ],
        vec!["olang-fmt", "--profile=conventional", "--intf", "raw_i.pp"],
        vec!["olang-tools", "olang-lex", "a.mll"],
        vec!["olang-tools", "olang-yacc", "a.mly"],
        vec!["olang-tools", "olang-dep", "-modules", "f.ml"],
        vec!["olang-tools", "olang-objinfo", "plug.cmxs"],
        vec!["olang-tools", "olang-fmt", "--name", "virt.mli"],
        vec!["olang-tools", "olang-fmt", "--name=virt.mli"],
        vec!["ocamldoc", "f.mli"],
        vec!["olang-tools", "olang-doc", "f.mli"],
    ] {
        let args: Vec<String> = ok_argv.into_iter().map(str::to_owned).collect();
        let _ = execute_tools_from_env_args(&args, b"val s : int\n", &fs)?;
    }

    let exit_msg = r#"{"jsonrpc":"2.0","method":"exit"}"#;
    let framed = format!("Content-Length: {}\r\n\r\n{exit_msg}", exit_msg.len());
    for lsp_argv in [
        vec![String::from("ocamllsp"), String::from("--stdio")],
        vec![String::from("olang-tools"), String::from("olang-lsp")],
    ] {
        let _ = execute_tools_from_env_args(&lsp_argv, framed.as_bytes(), &fs)?;
    }

    verify_cli_error_matrix_and_traits(&fs)
}

/// Verifies CLI flag conflict/missing-value errors and `cli.rs` derived traits.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`].
///
/// # Errors
/// Returns [`OlangError`] if any invalid CLI invocation succeeds.
fn verify_cli_error_matrix_and_traits(fs: &InMemoryFs) -> OlangResult<()> {
    let cmd = parse_tools_env_args(&[String::from("olang-fmt"), String::from("f.ml")])?;
    let exec = ToolsCliExecution::default();
    let ym = YaccReportMode::default();
    let ofmt = ObjInfoOutputFormat::default();
    verify(
        cmd.clone() == cmd
            && exec.clone() == exec
            && ym == YaccReportMode::Quiet
            && ofmt == ObjInfoOutputFormat::Human
            && !format!("{cmd:?}{exec:?}{ym:?}{ofmt:?}").is_empty(),
        "cli.rs public type traits",
    )?;

    for bad_argv in [
        vec!["olang-fmt", "--check", "--inplace", "f.ml"],
        vec!["olang-fmt", "-i", "--check", "f.ml"],
        vec!["olang-fmt", "--impl", "--intf", "f.ml"],
        vec!["olang-fmt", "--intf", "--impl", "f.ml"],
        vec!["olang-fmt", "--margin"],
        vec!["olang-fmt", "--margin", "abc", "f.ml"],
        vec!["olang-fmt", "--margin=12", "f.ml"],
        vec!["olang-fmt", "--name"],
        vec!["olang-fmt", "--name="],
        vec!["olang-fmt", "--profile"],
        vec!["olang-fmt", "--profile=nope", "f.ml"],
        vec!["olang-fmt", "--inplace"],
        vec!["olang-dep", "-H"],
        vec!["olang-dep", "-I"],
        vec!["olang-dep", "-open"],
        vec!["olang-dep", "-map"],
        vec!["olang-dep", "-pp"],
        vec!["olang-dep", "-ppx"],
        vec!["olang-dep", "-impl"],
        vec!["olang-dep", "-intf"],
        vec!["olang-dep", "-intf-suffix"],
        vec!["olang-yacc", "-b"],
        vec!["olang-doc", "-o"],
        vec!["olang-lsp", "-I"],
    ] {
        let args: Vec<String> = bad_argv.into_iter().map(str::to_owned).collect();
        verify(
            execute_tools_from_env_args(&args, b"", fs).is_err(),
            "expected CLI error",
        )?;
    }
    Ok(())
}

/// Closes remaining branches across `objinfo` (`OCMI_MAGIC` v1), `lex_gen` (TDFA duplicate epsilon & raw-string `_`),
/// `dep_tool` (`self_mod` alias removal, `with module type`, PPX/class extensions), and `yacc_gen` (`pair` type,
/// multi-dep `%inline`, `consume_keyword`, and OCaml action atom scanners).
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn generators_dep_and_objinfo_remaining_branch_closure() -> OlangResult<()> {
    let v1_cmi = CompiledInterface {
        module_name: String::from("V1_unit"),
        canonical_signature: String::from("val v : int\n"),
    };
    let v1_units =
        summarize_artifact_units_bytes(Path::new("v1_unit.ocmi"), &v1_cmi.encode_bytes(), None)?;
    verify(
        v1_units.len() == 1 && v1_units.first().is_some_and(|u| u.unit_name == "V1_unit"),
        "objinfo decodes OCMI_MAGIC v1",
    )?;

    let mll_ok = concat!(
        "rule tok = parse\n",
        "  | \"\"* 'a' { let s = {u_tag|ok|u_tag} in let f x' = x'' in ignore (s, f 1); 1 }\n",
        "  | eof { 0 }\n",
    );
    let lex_code = compile_mll_to_ocaml(Path::new("edge.mll"), mll_ok)?;
    let _ = compile_mll_to_ocaml(Path::new("q.mll"), "rule r = parse | 'a' { ''; 1 }")?;
    verify(
        !lex_code.is_empty()
            && compile_mll_to_ocaml(Path::new("bad_raw.mll"), "rule r = parse | 'a' { {abc")
                .is_err(),
        "lex_gen duplicate epsilon closure, underscore raw string, x'' prime ident, and EOF {abc",
    )?;

    let fs = InMemoryFs::new();
    fs.write_bytes(
        Path::new("pkg.ml"),
        b"module Self_u = Pkg__self_u\nmodule Other_u = Pkg__other_u\n",
    )?;
    let self_ppx_ml = concat!(
        "let v = Other_u.x + Pkg__self_u.k\n",
        "module type Mt = Base.S with module type T = Sub_m.T\n",
        "module type Me_ext = [%ext_mt]\n",
        "module M_ext = [%ext_me]\n",
        "class c_ext = [%ext_ce]\n",
        "class type ct_ext = [%ext_ct]\n",
        "class c_attr = object [@@@fl] [%%ext_cf] method m = 1 [@@at] end\n",
        "class type ct_attr = object [@@@fl] [%%ext_csf] method m : int [@@at] end\n",
    );
    fs.write_bytes(Path::new("self_u.ml"), self_ppx_ml.as_bytes())?;
    let dep_cfg = DepConfig {
        mode: DepOutputMode::Modules,
        implicit_opens: vec![String::from("Pkg")],
        map_files: vec![PathBuf::from("pkg.ml")],
        ..DepConfig::default()
    };
    let dep_out = analyze_dependencies(&[PathBuf::from("self_u.ml")], &dep_cfg, &fs)?;
    verify(
        dep_out.contains("Pkg__other_u") && !dep_out.contains("Pkg__self_u"),
        "dep_tool removes mapped self_long and walks with-module-type + PPX/class extensions",
    )?;

    verify_yacc_remaining_scanner_and_inline_branches()
}

/// Exercises `yacc_gen` `consume_keyword` boundaries, `pair` `%type` propagation, multi-dep `%inline`,
/// `$endpos`/`$loc`, `$0`/`$loc_x`, and non-code atom scanner branches.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
fn verify_yacc_remaining_scanner_and_inline_branches() -> OlangResult<()> {
    for bad_mly in [
        "%token A\n%start <int> s\n%%\n%inline_bad x: A { 1 }\ns: A { 1 }\n",
        "%token A\n%start <int> s\n%%\n%public2 x: A { 1 }\ns: A { 1 }\n",
        "%token A\n%left A\n%start <int> s\n%%\ns: A %prec'x { 1 }\n",
        "%token A\n%start <int> s\n%%\ns: A { {abc",
    ] {
        verify(
            compile_mly_grammar(Path::new("bad.mly"), bad_mly).is_err(),
            "yacc_gen consume_keyword boundaries and EOF {abc error",
        )?;
    }

    let rich_mly = concat!(
        "%token <int> NUM\n",
        "%type <-'a list -> int * int> top\n",
        "%start <int> main\n",
        "%%\n",
        "%inline i1: NUM { let _ = \"s1\" in $1 }\n",
        "%inline i2: NUM { $1 }\n",
        "%inline both: i1 i2 { ($1, $2) }\n",
        "top: p = pair(NUM, NUM) { fun _ -> p }\n",
        "main:\n",
        "  | both {\n",
        "      let ($+) a b = a + b in\n",
        "      let $loc_v = 0 and $loc2 = 0 in\n",
        "      ignore ($endpos, $loc, \"str\", $loc_v, $loc2);\n",
        "      fst $1 $+ snd $1\n",
        "    }\n",
        "  | x = NUM {\n",
        "      (* (a) * (* nested *) \"q\\\"s\" *)\n",
        "      let (+~) a b = a + b in\n",
        "      let f ~other = other in\n",
        "      let other = x +~ 1 in\n",
        "      let _ = ($startpos((* c *) x), $loc(x, x), {u_tag|r|u_tag}) in\n",
        "      let g y' = y'' in\n",
        "      let _ = ('\n; ''; '\\9999; `1; '1) in\n",
        "      g (f ~other)\n",
        "    }\n",
    );
    let generated = compile_mly_grammar(Path::new("rich_edge.mly"), rich_mly)?;
    verify(
        generated.ml_source.contains("Parsing.symbol_end_pos")
            && generated.mli_source.contains("val main"),
        "yacc_gen pair type, 2-dep %inline, $endpos/$loc, and OCaml atom scanners",
    )
}
