// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration tests achieving 100% function, line, and branch coverage for `olang-syntax`.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::{FsPort, StdFs},
    process::{CommandOutput, RecordedProcessRunner},
};
use olang_syntax::{
    format::format_ocaml_source_preserving_comments,
    lexer::{
        Comment, IntSuffix, Keyword, TokenKind, tokenize, tokenize_and_format,
        tokenize_with_comments,
    },
    preprocess::{
        PreprocessConfig, extract_leading_shebang, parse_line_directive, preprocess_source,
    },
    source_map::{LogicalLocation, SourceMap},
    unparse::{parse_and_unparse_implementation, parse_and_unparse_interface},
};
use olang_types::{
    modes::ProcessExitCode,
    span::{ByteOffset, ColumnNumber, LineNumber},
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "syntax_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Generic `Clone` helper avoiding `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned value.
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Resolves the repository root path from `CARGO_MANIFEST_DIR`.
///
/// # Returns
/// Repository root [`Path`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if parent directories are missing.
fn workspace_root() -> OlangResult<&'static Path> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| OlangError::CliUsage {
            tool: "syntax_coverage",
            message: String::from("missing workspace root"),
        })
}

/// Exercises `SourceMap` and `LogicalLocation` across exact line starts, interior UTF-8 offsets, and `#line` anchors.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn source_map_resolves_physical_and_directive_locations() -> OlangResult<()> {
    let src = "let a = 1\n# 200 \"virt.ml\"\nlet λ = 2\n";
    let mut sm = SourceMap::new(Path::new("orig.ml"), src);
    check(sm.directive_count() == 0, "initial directive count 0")?;
    sm.register_line_directive(
        LineNumber::new(2)?,
        LineNumber::new(200)?,
        PathBuf::from("virt.ml"),
    );
    let sm_cloned = clone_val(&sm);
    check(
        sm_cloned.directive_count() == 1 && !format!("{sm_cloned:?}").is_empty(),
        "SourceMap clone/debug/count",
    )?;

    let loc_start = sm.resolve_offset(ByteOffset::new(0));
    let loc_mid_line1 = sm.resolve_offset(ByteOffset::new(4));
    let loc_after_dir = sm.resolve_offset(ByteOffset::new(30));
    let loc_diff_file = LogicalLocation {
        file: PathBuf::from("other.ml"),
        line: loc_start.line,
        column: loc_start.column,
    };
    let loc_diff_line = LogicalLocation {
        file: loc_start.file.clone(),
        line: LineNumber::new(9)?,
        column: loc_start.column,
    };
    let loc_diff_col = LogicalLocation {
        file: loc_start.file.clone(),
        line: loc_start.line,
        column: ColumnNumber::new(9)?,
    };

    check(
        loc_start.file == Path::new("orig.ml")
            && loc_start.line.get() == 1
            && loc_start.column.get() == 1
            && loc_mid_line1.column.get() == 5
            && loc_after_dir.file == Path::new("virt.ml")
            && loc_after_dir.line.get() == 200
            && loc_start == clone_val(&loc_start)
            && loc_start != loc_diff_file
            && loc_start != loc_diff_line
            && loc_start != loc_diff_col
            && !format!("{loc_start:?}").is_empty(),
        "LogicalLocation fields and equality branches",
    )
}

/// Exercises `preprocess.rs` BOM/CRLF normalization, `#line` directives, and `-pp` subprocess paths.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn preprocessor_covers_directives_bom_crlf_and_external_pp() -> OlangResult<()> {
    let f = Path::new("unit.ml");
    let l1 = LineNumber::ONE;
    check(
        parse_line_directive(f, l1, "let x = 1")?.is_none()
            && parse_line_directive(f, l1, "#my_class")?.is_none()
            && parse_line_directive(f, l1, "# my_class")?.is_none()
            && parse_line_directive(f, l1, "#\tmy_class")?.is_none()
            && parse_line_directive(f, l1, "#")?.is_none(),
        "non-directive and column-1 #class_row forms",
    )?;
    let d_space = parse_line_directive(f, l1, "# 42 \"gen.ml\"")?;
    let d_tab = parse_line_directive(f, l1, "#\t7")?;
    check(
        d_space.as_ref().map(|(l, p)| (l.get(), p.as_path())) == Some((42, Path::new("gen.ml")))
            && d_tab.as_ref().map(|(l, p)| (l.get(), p.as_path())) == Some((7, f)),
        "space and tab #line directives",
    )?;

    for bad_line in [
        "# 9999999999999999999999999999999999999999",
        "# 12abc",
        "# 0 \"a.ml\"",
        "# 5 unquoted.ml",
        "# 5 \"\"",
        "# 5 \"inner\"quote\"",
    ] {
        check(
            parse_line_directive(f, l1, bad_line).is_err(),
            "malformed #line rejected",
        )?;
    }

    let cfg_default = PreprocessConfig::default();
    let cfg_pp = PreprocessConfig {
        external_pp: Some(vec![String::from("my-pp"), String::from("--opt")]),
    };
    check(
        cfg_default == clone_val(&cfg_default)
            && cfg_default != cfg_pp
            && !format!("{cfg_pp:?}").is_empty(),
        "PreprocessConfig traits",
    )?;

    let bom_crlf = "\u{FEFF}# 10 \"v.ml\"\r\nlet x = 1\r\n";
    let unit = preprocess_source(f, bom_crlf, &cfg_default, None)?;
    let unit_clone = clone_val(&unit);
    check(
        unit_clone.text == "# 10 \"v.ml\"\nlet x = 1\n"
            && unit_clone.source_map.directive_count() == 1
            && extract_leading_shebang(bom_crlf).is_none()
            && !format!("{unit_clone:?}").is_empty(),
        "BOM + CRLF stripped and directive registered",
    )?;

    let shebang_src = "\u{FEFF}#!/usr/bin/env ocaml\r\nlet x = 1\r\n";
    let sb_unit = preprocess_source(f, shebang_src, &cfg_default, None)?;
    let sb_loc = sb_unit.source_map.resolve_offset(ByteOffset::new(1));
    let sb_only = preprocess_source(f, "#!/usr/bin/env ocaml", &cfg_default, None)?;
    check(
        extract_leading_shebang(shebang_src) == Some("#!/usr/bin/env ocaml")
            && extract_leading_shebang("#!/usr/bin/env ocaml") == Some("#!/usr/bin/env ocaml")
            && sb_unit.text == "\nlet x = 1\n"
            && sb_loc.line.get() == 2
            && sb_loc.column.get() == 1
            && sb_unit.source_map.physical_line(ByteOffset::new(1)) == 2
            && sb_only.text.is_empty(),
        "leading #! shebang stripped while keeping line 2 at line 2",
    )
}

/// Exercises external `-pp` subprocess filtering, exit failures, and invalid UTF-8 stream branches.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn preprocessor_external_pp_filter_covers_all_branches() -> OlangResult<()> {
    let f = Path::new("unit.ml");
    let cfg_pp = PreprocessConfig {
        external_pp: Some(vec![String::from("my-pp"), String::from("--opt")]),
    };
    check(
        preprocess_source(f, "let x = 1", &cfg_pp, None).is_err(),
        "missing ProcessPort rejected when -pp set",
    )?;
    let empty_pp = PreprocessConfig {
        external_pp: Some(vec![]),
    };
    let runner_empty = RecordedProcessRunner::new();
    check(
        preprocess_source(f, "let x = 1", &empty_pp, Some(&runner_empty)).is_err(),
        "empty -pp argv rejected",
    )?;

    let runner = RecordedProcessRunner::new();
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: b"let pp_ok = 99\n".to_vec(),
        raw_stderr: Vec::new(),
        duration_ms: 1,
    }));
    let pp_ok = preprocess_source(f, "ignored", &cfg_pp, Some(&runner))?;
    check(pp_ok.text == "let pp_ok = 99\n", "external -pp success")?;

    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(2),
        raw_stdout: Vec::new(),
        raw_stderr: b"pp failed".to_vec(),
        duration_ms: 1,
    }));
    check(
        preprocess_source(f, "ignored", &cfg_pp, Some(&runner)).is_err(),
        "external -pp non-zero exit",
    )?;

    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(2),
        raw_stdout: Vec::new(),
        raw_stderr: vec![0xFF_u8],
        duration_ms: 1,
    }));
    check(
        preprocess_source(f, "ignored", &cfg_pp, Some(&runner)).is_err(),
        "external -pp non-utf8 stderr",
    )?;

    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(0),
        raw_stdout: vec![0xFF_u8],
        raw_stderr: Vec::new(),
        duration_ms: 1,
    }));
    check(
        preprocess_source(f, "ignored", &cfg_pp, Some(&runner)).is_err(),
        "external -pp non-utf8 stdout",
    )?;

    check(
        preprocess_source(f, "ignored", &cfg_pp, Some(&runner)).is_err(),
        "external -pp spawn failure when queue empty",
    )
}

/// Exercises every keyword, literal, escape, operator, delimiter, and formatting arm in `lexer.rs`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn lexer_all_keywords_tokens_escapes_and_summaries_covered() -> OlangResult<()> {
    let all_keywords = [
        ("and", Keyword::And),
        ("as", Keyword::As),
        ("assert", Keyword::Assert),
        ("asr", Keyword::Asr),
        ("begin", Keyword::Begin),
        ("class", Keyword::Class),
        ("constraint", Keyword::Constraint),
        ("do", Keyword::Do),
        ("done", Keyword::Done),
        ("downto", Keyword::Downto),
        ("effect", Keyword::Effect),
        ("else", Keyword::Else),
        ("end", Keyword::End),
        ("exception", Keyword::Exception),
        ("external", Keyword::External),
        ("false", Keyword::False),
        ("for", Keyword::For),
        ("fun", Keyword::Fun),
        ("function", Keyword::Function),
        ("functor", Keyword::Functor),
        ("if", Keyword::If),
        ("in", Keyword::In),
        ("include", Keyword::Include),
        ("inherit", Keyword::Inherit),
        ("initializer", Keyword::Initializer),
        ("land", Keyword::Land),
        ("lazy", Keyword::Lazy),
        ("let", Keyword::Let),
        ("lor", Keyword::Lor),
        ("lsl", Keyword::Lsl),
        ("lsr", Keyword::Lsr),
        ("lxor", Keyword::Lxor),
        ("match", Keyword::Match),
        ("method", Keyword::Method),
        ("mod", Keyword::Mod),
        ("module", Keyword::Module),
        ("mutable", Keyword::Mutable),
        ("new", Keyword::New),
        ("nonrec", Keyword::Nonrec),
        ("object", Keyword::Object),
        ("of", Keyword::Of),
        ("open", Keyword::Open),
        ("or", Keyword::Or),
        ("private", Keyword::Private),
        ("rec", Keyword::Rec),
        ("sig", Keyword::Sig),
        ("struct", Keyword::Struct),
        ("then", Keyword::Then),
        ("to", Keyword::To),
        ("true", Keyword::True),
        ("try", Keyword::Try),
        ("type", Keyword::Type),
        ("val", Keyword::Val),
        ("virtual", Keyword::Virtual),
        ("when", Keyword::When),
        ("while", Keyword::While),
        ("with", Keyword::With),
    ];
    for &(word, kw) in &all_keywords {
        check(
            Keyword::from_ident(word) == Some(kw)
                && kw.as_str() == word
                && kw == clone_val(&kw)
                && !format!("{kw:?}").is_empty(),
            "keyword roundtrip",
        )?;
    }
    check(
        Keyword::And != Keyword::With && Keyword::from_ident("not_a_kw").is_none(),
        "keyword ne/none",
    )?;
    check(
        IntSuffix::Int63 == clone_val(&IntSuffix::Int63)
            && IntSuffix::Int63 != IntSuffix::NativeInt
            && !format!("{:?}", IntSuffix::Int32).is_empty(),
        "IntSuffix traits",
    )
}

/// Exercises every literal, escape, operator, delimiter, and token summary arm in `lexer.rs`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn lexer_kitchen_sink_tokens_escapes_and_summaries_covered() -> OlangResult<()> {
    let kitchen_sink = "# 50 \"k.ml\"\n#\t60 \"k2.ml\"\n(* outer (* inner *) outer *)\nlet let* and+ _ x λ Mod ~lbl: ~pun ~_ ?opt: ?opun ?_ `Tag 'a '_ '\n42 42l 42L 42n 0x1_afL 0X10 0o7_55 0O7 0b1_01 0B1\n1.5 1. 1e2 1e+2_0 1.2E-3 0x1p2 0x1.f_fp+3_0 0x.8p-1 0x1.\n'a' '\\\\' '\\\"' '\\'' '\\n' '\\r' '\\t' '\\b' '\\ ' '\\x41' '\\o101' '\\065'\n\"hello\\n\\r\\t\\b\\\\\\'\\\"\\ \\x00\\o377\\255\\u{0041}\\u{1F680}\\\n \t continued\"\n{|raw|} {d|custom|d}\n!x != ~- ?+ |+> ## = += -> <-\n( ) [ ] { } [| |] {< >} [> [< [@ [@@ [@@@ [% [%%\n, ; ;; : :: := :> | . .. # ? ~ 0..9 0x1..0x2 ~:: ?:= ~:>\n";

    let (toks, _sm) = tokenize(Path::new("k.ml"), kitchen_sink)?;
    let cloned_toks = clone_val(&toks);
    check(
        !cloned_toks.is_empty() && !format!("{cloned_toks:?}").is_empty(),
        "tokens clone and debug",
    )?;
    let formatted = tokenize_and_format(Path::new("k.ml"), kitchen_sink)?;
    for expected_piece in [
        "KW(let)",
        "LETOP(let*)",
        "LETOP(and+)",
        "UNDERSCORE",
        "IDENT(λ)",
        "UIDENT(Mod)",
        "LABEL(~lbl:)",
        "LABEL_PUN(~pun)",
        "OPTLABEL(?opt:)",
        "OPTLABEL_PUN(?opun)",
        "POLY_TAG(`Tag)",
        "TYVAR('a)",
        "QUOTE",
        "INT(42)",
        "INT(42l)",
        "INT(42L)",
        "INT(42n)",
        "FLOAT(0x1.f_fp+3_0)",
        "CHAR(0x41)",
        "STRING(",
        "RAW_STRING(delim=d,",
        "PREFIX_OP(!)",
        "PREFIX_OP(~-)",
        "INFIX_OP(!=)",
        "LPAREN",
        "RPAREN",
        "LBRACKET",
        "RBRACKET",
        "LBRACE",
        "RBRACE",
        "LARRAY",
        "RARRAY",
        "LOBJCOPY",
        "ROBJCOPY",
        "LBRACKET_GT",
        "LBRACKET_LT",
        "ATTR_AT",
        "ATTR_ATAT",
        "ATTR_ATATAT",
        "EXT_PCT",
        "EXT_PCTPCT",
        "COMMA",
        "SEMI",
        "SEMISEMI",
        "COLON",
        "COLONCOLON",
        "COLONEQUAL",
        "COERCE",
        "PLUSEQUAL",
        "EQUAL",
        "PIPE",
        "ARROW",
        "LARROW",
        "DOT",
        "DOTDOT",
        "HASH",
        "QUESTION",
        "TILDE",
        "EOF",
    ] {
        check(formatted.contains(expected_piece), expected_piece)?;
    }
    Ok(())
}

/// Exercises every negative lexical error diagnostic branch in `lexer.rs`.
///
/// # Errors
/// Returns an [`OlangError`] on unexpected test results.
#[test]
fn lexer_rejects_all_malformed_tokens_and_escapes() -> OlangResult<()> {
    let bad_inputs = [
        "# 0 \"bad.ml\"\n",
        "(* unterminated comment",
        "(* \"unterminated string in comment *)",
        "(* {|unterminated raw in comment *)",
        "(* \"unterminated string in comment",
        "(* {|unterminated raw in comment",
        "\"unterminated string",
        "\"\\",
        "\"\\z\"",
        "\"\\x1\"",
        "\"\\xZZ\"",
        "\"\\o12\"",
        "\"\\o999\"",
        "\"\\o777\"",
        "\"\\12\"",
        "\"\\12a\"",
        "\"\\300\"",
        "\"\\u1234\"",
        "\"\\u{1234\"",
        "\"\\u{}\"",
        "\"\\u{1234567}\"",
        "\"\\u{ZZZZ}\"",
        "\"\\u{D800}\"",
        "{|unterminated raw",
        "{%42|bad|}",
        "{%foo.|bad|}",
        "{%foo bad}",
        "{%foo}",
        "{%foo|unclosed",
        "'\\z'",
        "'\\n",
        "0x",
        "0x.p1",
        "0x1.0p+",
        "0o",
        "0b",
        "1.0e-",
        "`",
        "`9bad",
        "\\",
    ];
    let p = Path::new("neg.ml");
    for snippet in &bad_inputs {
        check(tokenize_and_format(p, snippet).is_err(), snippet)?;
    }
    let _ = tokenize(p, "\x0C '' '\n'\n# 1 \"eof_no_nl.ml\"")?;
    for eof_or_edge in [
        "#!/usr/bin/env ocaml\nlet%lwt x = 1 and%lwt y = 2 in x + y",
        "(* \"*)\" \"\\\"*)\" \"\\\\\" {|*)|} {λ|*)|λ} { rec } '\"' '\\\"' '\\x41' don't '' '\n' *)",
        "{λ_delim|utf8 raw|λ_delim} {%sql|SELECT 1|} {%M.let\tλ|q|λ} {%_|u|} {%%gql d|x|d}",
        "'foo_1' 'a'' 'a'1 '_a' 'ab' 'a' '_' '0'",
        "0x1.",
        "'",
        "'a_b",
        "{abc",
        "{my_delim|x|my_delim}",
        "let",
        "a.(0) a.[0] a.{0} a.%(0)",
    ] {
        let _ = tokenize(p, eof_or_edge)?;
    }
    let (let_pct_toks, comments, _) =
        tokenize_with_comments(p, "(* doc *) let%lwt x = 1 and%lwt y = 2")?;
    let cloned_comments: Vec<Comment> = clone_val(&comments);
    check(
        cloned_comments.len() == 1
            && !format!("{cloned_comments:?}").is_empty()
            && matches!(
                let_pct_toks.first().map(|t| &t.kind),
                Some(TokenKind::Keyword(Keyword::Let))
            )
            && matches!(
                let_pct_toks.get(1).map(|t| &t.kind),
                Some(TokenKind::InfixOp(op)) if op.as_str() == "%"
            ),
        "let%lwt tokenizes as KW(let) + INFIX_OP(%) + IDENT(lwt) and captures comments",
    )?;
    let (q_toks, _) = tokenize(p, "~?+ ~9 ?9 ~ ?")?;
    check(
        matches!(
            q_toks.first().map(|t| &t.kind),
            Some(TokenKind::PrefixOp(_))
        ),
        "~?+ is valid PrefixOp",
    )?;
    Ok(())
}

/// Verifies that `tokenize` cleanly lexes 100% of `.ml` and `.mli` files across `tests/conformance/` and `tests/lit/`.
///
/// # Errors
/// Returns an [`OlangError`] if any real OCaml 5.x repository test file fails tokenization.
#[test]
fn lexer_tokenizes_entire_conformance_and_lit_corpus() -> OlangResult<()> {
    let root = workspace_root()?;
    let tests_dir = root.join("tests");
    let mut lexed_files: usize = 0;
    for path in StdFs.list_files_recursive(&tests_dir)? {
        let is_ocaml = matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("ml" | "mli")
        );
        if !is_ocaml {
            continue;
        }
        let content = StdFs.read_to_string(&path)?;
        let (tokens, _) = tokenize(&path, &content)?;
        check(!tokens.is_empty(), "non-empty token stream")?;
        let is_raw_pp_only = path.ends_with("Driver/preprocess_and_phase_flags.ml");
        if !is_raw_pp_only {
            if path.extension().and_then(|e| e.to_str()) == Some("mli") {
                let u1 = parse_and_unparse_interface(&path, &content)?;
                let u2 = parse_and_unparse_interface(&path, &u1)?;
                check(
                    u1 == u2,
                    &format!("mli idempotence failed for {}", path.display()),
                )?;
                let f1 = format_ocaml_source_preserving_comments(&path, &content)?;
                let f2 = format_ocaml_source_preserving_comments(&path, &f1)?;
                check(
                    f1 == f2,
                    &format!("mli format idempotence failed for {}", path.display()),
                )?;
            } else {
                let u1 = parse_and_unparse_implementation(&path, &content)?;
                let u2 = parse_and_unparse_implementation(&path, &u1)?;
                check(
                    u1 == u2,
                    &format!("ml idempotence failed for {}", path.display()),
                )?;
                let f1 = format_ocaml_source_preserving_comments(&path, &content)?;
                let f2 = format_ocaml_source_preserving_comments(&path, &f1)?;
                check(
                    f1 == f2,
                    &format!("ml format idempotence failed for {}", path.display()),
                )?;
            }
        }
        lexed_files = lexed_files.saturating_add(1);
    }
    check(lexed_files >= 100, "lexed >= 100 real OCaml test files")
}

/// Covers `?lbl : ty ->` and `~lbl : ty ->` arrow prefixes (and missing-colon rejections) in types and class types.
///
/// # Errors
/// Returns [`OlangError`] if spaced-colon arrow labels fail round-trip unparsing or malformed puns succeed.
#[test]
fn spaced_colon_arrow_labels_in_types_and_class_types_cover_all_branches() -> OlangResult<()> {
    let p = Path::new("spaced_arrow_labels.mli");
    let valid_mli = concat!(
        "val f : ?depth : int -> ~mode : bool -> ?fast:int -> ~tag:string -> unit\n",
        "class type ct = ?depth : int -> ~mode : bool -> ?fast:int -> ~tag:string -> object end\n",
    );
    let u1 = parse_and_unparse_interface(p, valid_mli)?;
    let u2 = parse_and_unparse_interface(p, &u1)?;
    check(
        u1 == u2,
        "spaced-colon optional and tilde arrow labels round-trip idempotently",
    )?;
    let p_ml = Path::new("tilde_neg_arg.ml");
    let ml_src = "let seed = ref ~-1 and fneg = Some ~-.1.0 and p = ref ~+1 and pf = Some ~+.1.0\n";
    let m1 = parse_and_unparse_implementation(p_ml, ml_src)?;
    let m2 = parse_and_unparse_implementation(p_ml, &m1)?;
    check(
        m1 == m2,
        "ref ~-1 prefixop argument round-trips idempotently",
    )?;

    for bad_mli in [
        "val bad1 : ?depth -> int",
        "val bad2 : ~mode -> int",
        "class type bad3 = ?depth -> object end",
        "class type bad4 = ~mode -> object end",
    ] {
        check(
            parse_and_unparse_interface(p, bad_mli).is_err(),
            "punned label without colon in type or class-type arrow must fail",
        )?;
    }
    Ok(())
}

/// Covers `OcamlStandard` UTF-8 identifier gating (`< V5_3` vs `>= V5_3`) and `[: ... :]` / `[::]` iarray parsing.
///
/// # Errors
/// Returns [`OlangError`] if standard gating or bracket-colon iarray parsing misbehaves.
#[test]
fn ocaml_standard_utf8_ident_gates_and_bracket_colon_iarray_literals_cover_all_branches()
-> OlangResult<()> {
    use olang_syntax::parser::{parse_implementation_for_standard, parse_interface_for_standard};
    use olang_types::OcamlStandard;

    let ml = Path::new("std_gate.ml");
    let mli = Path::new("std_gate.mli");

    // Rich ASCII tokens + UTF-8 inside comments and strings must succeed even in OCaml 5.0.
    let ascii_with_utf8_str = concat!(
        "(* café comment *)\n",
        "let x_1 = \"café\" and _ = 42 and b = 1.5 and c = 'z' in x_1\n",
    );
    let _ = parse_implementation_for_standard(ml, ascii_with_utf8_str, OcamlStandard::V5_0)?;
    let _ = parse_interface_for_standard(mli, "(* café *) val x : string\n", OcamlStandard::V5_0)?;

    // Every identifier-bearing TokenKind with non-ASCII UTF-8 must fail in 5.0..5.2 and parse in 5.3..5.5.
    let utf8_snippets = [
        "let café = 1\n",
        "module Café = struct end\n",
        "let f ~café:x = x\n",
        "let f ~café = café\n",
        "let f ?café:(x = 1) = x\n",
        "let f ?café = café\n",
        "let v = `café\n",
        "type 'café box = 'café list\n",
    ];
    for std in [
        OcamlStandard::V5_0,
        OcamlStandard::V5_1,
        OcamlStandard::V5_2,
    ] {
        for snippet in utf8_snippets {
            let res = parse_implementation_for_standard(ml, snippet, std);
            check(
                matches!(res, Err(OlangError::UnsupportedOcamlStandard { .. })),
                "UTF-8 extended identifier must fail prior to OCaml 5.3",
            )?;
        }
        let mli_res = parse_interface_for_standard(mli, "val café : int\n", std);
        check(
            matches!(mli_res, Err(OlangError::UnsupportedOcamlStandard { .. })),
            "UTF-8 identifier in .mli must fail prior to OCaml 5.3",
        )?;
    }
    for std in [
        OcamlStandard::V5_3,
        OcamlStandard::V5_4,
        OcamlStandard::V5_5,
    ] {
        for snippet in utf8_snippets {
            let _ = parse_implementation_for_standard(ml, snippet, std)?;
        }
        let _ = parse_interface_for_standard(mli, "val café : int\n", std)?;
    }

    // OCaml 5.4 `[::]` and `[: ... :]` immutable array expressions and patterns.
    let iarr_ok = concat!(
        "let e0 = [::]\n",
        "let e1 = [: :]\n",
        "let e2 = [: 1 :]\n",
        "let e3 = [: 1; 2; :]\n",
        "let m x = match x with\n",
        "  | [::] -> 0\n",
        "  | [: :] -> 1\n",
        "  | [: a :] -> a\n",
        "  | [: a; b; :] -> a + b\n",
        "  | _ -> -1\n",
    );
    let _ = parse_implementation_for_standard(ml, iarr_ok, OcamlStandard::V5_4)?;

    for bad_iarr in [
        "let _ = [:: 1]",
        "let _ = [: 1 ]",
        "let _ = [: 1 : 2]",
        "let _ = [: ) :]",
        "let f x = match x with [:: 1 -> 0",
        "let f x = match x with [: 1 ] -> 0",
        "let f x = match x with [: 1 : 2 -> 0",
        "let f x = match x with [: ) :] -> 0",
    ] {
        check(
            parse_implementation_for_standard(ml, bad_iarr, OcamlStandard::V5_5).is_err(),
            "malformed bracket-colon iarray literal or pattern must fail",
        )?;
    }
    Ok(())
}
