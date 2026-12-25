// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 4C TDFA `olang-lex`, LALR(1)/Menhir `olang-yacc`, and profile-aware `olang-fmt` tests.

use olang_error::OlangError;
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::CompiledInterface;
use olang_sema::SemaConfig;
use olang_sema::check_implementation;
use olang_sema::check_interface;
use olang_sema::emit_verified_cmi;
use olang_syntax::doc_ir::FormatProfile;
use olang_tools::AssocKind;
use olang_tools::DepConfig;
use olang_tools::DepOutputMode;
use olang_tools::FmtGrammarKind;
use olang_tools::FmtMode;
use olang_tools::FmtOptions;
use olang_tools::FmtOutsideProjectPolicy;
use olang_tools::FmtProfile;
use olang_tools::JANESTREET_FMT_MARGIN;
use olang_tools::LexClause;
use olang_tools::LexRegex;
use olang_tools::LexRule;
use olang_tools::LexRuleMode;
use olang_tools::MIN_FMT_MARGIN;
use olang_tools::ProductionRule;
use olang_tools::TokenDecl;
use olang_tools::YaccGenerated;
use olang_tools::YaccSpec;
use olang_tools::analyze_dependencies;
use olang_tools::compile_mll_to_ocaml;
use olang_tools::compile_mly_grammar;
use olang_tools::execute_fmt_with_options;
use olang_tools::format_ocaml_buffer_with_options;
use olang_tools::generate_ocaml_lexer;
use olang_tools::parse_mll_spec;
use olang_tools::parse_mly_spec;
use olang_tools::summarize_artifact_units_bytes;
use std::path::Path;
use std::path::PathBuf;

/// Non-panicking boolean assertion helper for Phase 4C tests.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
pub(super) fn verify(cond: bool, msg: &str) -> OlangResult<()> {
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
pub(super) fn push_str_u32(buf: &mut Vec<u8>, text: &str) {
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
