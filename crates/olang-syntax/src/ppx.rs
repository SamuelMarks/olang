// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Pure-Rust `-pp`, `-ppx`, `--cookie`, JSON AST envelope, and `Caml1999M`/`N` source-filter pipeline.
//!
//! Shared across `olang-syntax`, `olang-bc`, `olang-fc1`, and `olang-driver` with zero `mlir-sys`
//! or native C/C++ dependencies so `olang-bc` compiles cleanly to `wasm32-unknown-unknown`.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort, merge_essential_host_env},
};
use olang_types::modes::TimeoutMillis;

use crate::{
    deriving::expand_builtin_deriving,
    parser::{parse_implementation, parse_interface},
    preprocess::{PreprocessConfig, preprocess_source},
    unparse::{parse_and_unparse_implementation, parse_and_unparse_interface},
};

/// Source unit grammar flavor supplied to [`run_ppx_pipeline`] and [`load_filtered_source`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PpxSyntaxKind {
    /// OCaml implementation unit (`.ml`).
    Implementation,
    /// OCaml interface signature unit (`.mli`).
    Interface,
}

/// Indicates whether the initial PPX stage can read `file` directly or must stage an intermediate buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PpxInputOrigin {
    /// No prior `-pp` stage ran; stage 0 may pass `file` directly on `fs`.
    DirectSourceFile,
    /// A prior `-pp` filter transformed the buffer in memory; stage 0 must write a temporary file.
    PreprocessedBuffer,
}

/// Quote state while splitting a shell-quoted `-pp`, `-ppx`, `-ccopt`, or `-cclib` command string.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ShellQuoteMode {
    /// Outside any quote delimiter.
    Unquoted,
    /// Inside `'...'` single quotes.
    SingleQuoted,
    /// Inside `"..."` double quotes.
    DoubleQuoted,
}

/// Token accumulation state while splitting shell-quoted command words.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ShellTokenState {
    /// Between whitespace-delimited words.
    Idle,
    /// Actively building a word (including empty `""` or `''`).
    Active,
}

/// Splits a shell-like command string (`-pp`, `-ppx`, `-ccopt`, `-cclib`) honoring single quotes,
/// double quotes, and backslash escapes.
///
/// # Arguments
/// * `tool` - CLI tool name (`"olang"` or `"olang-fc1"`) for error reporting.
/// * `raw_cmd` - Raw command or flag string to split into words.
///
/// # Returns
/// Non-empty vector of unquoted argument strings.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw_cmd` is blank, has an unterminated quote, or ends in a lone `\`.
pub fn split_shell_words(tool: &'static str, raw_cmd: &str) -> OlangResult<Vec<String>> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut mode = ShellQuoteMode::Unquoted;
    let mut tok_state = ShellTokenState::Idle;
    let mut chars = raw_cmd.chars();

    while let Some(ch) = chars.next() {
        match mode {
            ShellQuoteMode::Unquoted => {
                if ch.is_ascii_whitespace() {
                    if tok_state == ShellTokenState::Active {
                        words.push(std::mem::take(&mut cur));
                        tok_state = ShellTokenState::Idle;
                    }
                } else if ch == '\'' {
                    mode = ShellQuoteMode::SingleQuoted;
                    tok_state = ShellTokenState::Active;
                } else if ch == '"' {
                    mode = ShellQuoteMode::DoubleQuoted;
                    tok_state = ShellTokenState::Active;
                } else if ch == '\\' {
                    let Some(escaped) = chars.next() else {
                        return Err(OlangError::CliUsage {
                            tool,
                            message: format!("trailing backslash in command '{raw_cmd}'"),
                        });
                    };
                    cur.push(escaped);
                    tok_state = ShellTokenState::Active;
                } else {
                    cur.push(ch);
                    tok_state = ShellTokenState::Active;
                }
            }
            ShellQuoteMode::SingleQuoted => {
                if ch == '\'' {
                    mode = ShellQuoteMode::Unquoted;
                } else {
                    cur.push(ch);
                }
            }
            ShellQuoteMode::DoubleQuoted => {
                if ch == '"' {
                    mode = ShellQuoteMode::Unquoted;
                } else if ch == '\\' {
                    let Some(escaped) = chars.next() else {
                        return Err(OlangError::CliUsage {
                            tool,
                            message: format!(
                                "unterminated escape inside double quotes in '{raw_cmd}'"
                            ),
                        });
                    };
                    if !matches!(escaped, '"' | '\\') {
                        cur.push('\\');
                    }
                    cur.push(escaped);
                } else {
                    cur.push(ch);
                }
            }
        }
    }

    if mode != ShellQuoteMode::Unquoted {
        return Err(OlangError::CliUsage {
            tool,
            message: format!("unterminated quote in command '{raw_cmd}'"),
        });
    }
    if tok_state == ShellTokenState::Active {
        words.push(cur);
    }
    if words.is_empty() {
        return Err(OlangError::CliUsage {
            tool,
            message: String::from("command string must not be empty"),
        });
    }
    Ok(words)
}

/// Line-mapping directive entry inside a JSON `-ppx` output envelope (`"locations"` array).
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
pub struct PpxLocationDirective {
    /// 1-based physical line index in `"source"` where this logical directive applies.
    pub line: usize,
    /// Logical origin source file path emitted into `# <line> "<file>"`.
    pub file: String,
    /// Optional 1-based logical line number in `file` (defaults to `line` when omitted).
    #[serde(default)]
    pub source_line: Option<usize>,
}

/// JSON output envelope emitted by JSON-speaking `-ppx` AST rewriters.
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize)]
struct PpxJsonEnvelope {
    /// Transformed OCaml surface source text.
    source: String,
    /// Optional `# <line> "<file>"` location mapping directives.
    #[serde(default)]
    locations: Vec<PpxLocationDirective>,
}

/// Injects `# <line> "<file>"` location directives from a JSON `-ppx` envelope into `source`.
///
/// # Arguments
/// * `source` - Decoded OCaml `"source"` string from the JSON envelope.
/// * `locations` - Ordered [`PpxLocationDirective`] slice.
///
/// # Returns
/// Source string with `# <line> "<file>"` directives spliced at column 1 of their target lines.
fn apply_ppx_location_directives(source: &str, locations: &[PpxLocationDirective]) -> String {
    if locations.is_empty() {
        return source.to_owned();
    }
    let mut out = String::new();
    let lines: Vec<&str> = source.split('\n').collect();
    for (idx, line_text) in lines.iter().enumerate() {
        if idx > 0 {
            out.push('\n');
        }
        let line_no = idx.saturating_add(1);
        for loc in locations {
            let matches_here = if line_no == 1 {
                loc.line <= 1
            } else {
                loc.line == line_no
            };
            if matches_here {
                let logical = loc.source_line.unwrap_or(loc.line).max(1);
                let _ = writeln!(out, "# {logical} \"{}\"", loc.file);
            }
        }
        out.push_str(line_text);
    }
    for loc in locations {
        if loc.line > lines.len() {
            let logical = loc.source_line.unwrap_or(loc.line).max(1);
            let _ = writeln!(out, "\n# {logical} \"{}\"", loc.file);
        }
    }
    out
}

/// Extracts transformed OCaml source from either raw OCaml stdout or a JSON `{"source": "...", "locations": [...]}` AST envelope.
///
/// Uses full RFC 8259 `serde_json` deserialization supporting `\uXXXX` Unicode escapes and location maps.
///
/// # Arguments
/// * `file` - Logical source path for JSON diagnostic context.
/// * `payload` - Raw UTF-8 payload emitted by a `-ppx` rewriter.
///
/// # Returns
/// Decoded OCaml source text (with `# <line> "<file>"` directives applied when `"locations"` is non-empty).
///
/// # Errors
/// Returns [`OlangError::JsonParse`] if `payload` begins with a JSON object header (`{"...`) that is malformed.
pub fn decode_ppx_output_payload(file: &Path, payload: &str) -> OlangResult<String> {
    let trimmed = payload.trim_start();
    let looks_like_json_obj = trimmed
        .strip_prefix('{')
        .is_some_and(|after| after.trim_start().starts_with('"'));
    if !looks_like_json_obj {
        return Ok(payload.to_owned());
    }
    let envelope: PpxJsonEnvelope =
        serde_json::from_str(trimmed).map_err(|err| OlangError::JsonParse {
            context: file.display().to_string(),
            message: err.to_string(),
        })?;
    Ok(apply_ppx_location_directives(
        &envelope.source,
        &envelope.locations,
    ))
}

/// Parses and validates a `--cookie <key=expr>` PPX cookie specification.
///
/// # Arguments
/// * `tool` - CLI tool name (`"olang-fc1"` or `"olang"`) for error reporting.
/// * `raw` - Raw `key=expr` string supplied to `--cookie`.
///
/// # Returns
/// Trimmed `(key, expr)` pair.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `'='` is missing, `key` or `expr` is empty, or `key` contains whitespace.
pub fn parse_ppx_cookie(tool: &'static str, raw: &str) -> OlangResult<(String, String)> {
    let Some((raw_key, raw_expr)) = raw.split_once('=') else {
        return Err(OlangError::CliUsage {
            tool,
            message: format!("expected --cookie <key=expr>, got '{raw}'"),
        });
    };
    let key = raw_key.trim();
    let expr = raw_expr.trim();
    if key.is_empty() || expr.is_empty() || key.chars().any(|ch| ch.is_ascii_whitespace()) {
        return Err(OlangError::CliUsage {
            tool,
            message: format!(
                "--cookie requires a non-empty key (without whitespace) and expression, got '{raw}'"
            ),
        });
    }
    Ok((key.to_owned(), expr.to_owned()))
}

/// Detects OCaml binary marshaled `Parsetree` magic prefixes (`Caml1999M*` for `.ml`, `Caml1999N*` for `.mli`).
///
/// # Arguments
/// * `bytes` - Leading bytes of a candidate source or `--as-ppx` output file.
///
/// # Returns
/// `Some(PpxSyntaxKind::Implementation)` for `Caml1999M*`, `Some(PpxSyntaxKind::Interface)` for `Caml1999N*`, or `None`.
#[must_use]
pub const fn detect_binary_ast_magic(bytes: &[u8]) -> Option<PpxSyntaxKind> {
    match bytes {
        [b'C', b'a', b'm', b'l', b'1', b'9', b'9', b'9', b'M', ..] => {
            Some(PpxSyntaxKind::Implementation)
        }
        [b'C', b'a', b'm', b'l', b'1', b'9', b'9', b'9', b'N', ..] => {
            Some(PpxSyntaxKind::Interface)
        }
        _ => None,
    }
}

/// Controls when `--as-ppx` external rewriters bridge through the black-box OCaml binary-AST helper.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PpxBinaryBridgePolicy {
    /// Probe direct execution first; bridge automatically if output is `Caml1999M`/`N` or driver rejects text magic.
    #[default]
    AutoDetect,
    /// Unconditionally execute `--as-ppx` stages via `<bridge> -ppx <driver> -dsource -stop-after parsing` (`OLANG_PPX_BINARY_AST=1`).
    ForceBinaryBridge,
}

/// Resolves [`PpxBinaryBridgePolicy`] from an optional `OLANG_PPX_BINARY_AST` environment variable value.
///
/// # Arguments
/// * `env_val` - Optional `OLANG_PPX_BINARY_AST` value.
///
/// # Returns
/// [`PpxBinaryBridgePolicy::ForceBinaryBridge`] for `"1"` or `"true"`, [`PpxBinaryBridgePolicy::AutoDetect`] otherwise.
#[must_use]
pub fn resolve_ppx_binary_bridge_policy(env_val: Option<&str>) -> PpxBinaryBridgePolicy {
    match env_val.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") => {
            PpxBinaryBridgePolicy::ForceBinaryBridge
        }
        Some(_) | None => PpxBinaryBridgePolicy::AutoDetect,
    }
}

/// Resolves the external clean-room OCaml binary-AST helper command argv (defaulting to `["ocamlc"]`).
///
/// # Arguments
/// * `override_cmd` - Optional `OLANG_OCAML_AST_BRIDGE` shell-quoted command string.
///
/// # Returns
/// Non-empty executable and flag words vector.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `override_cmd` has malformed quotes or trailing escapes.
pub fn resolve_ocaml_ast_bridge_cmd(override_cmd: Option<&str>) -> OlangResult<Vec<String>> {
    match override_cmd.map(str::trim) {
        Some(raw) if !raw.is_empty() => split_shell_words("olang-fc1", raw),
        Some(_) | None => Ok(vec![String::from("ocamlc")]),
    }
}

/// Reports whether an `--as-ppx` `stderr` diagnostic indicates a binary `ppxlib` / `Ast_mapper` driver
/// rejected UTF-8 source text because it expected marshaled `Caml1999M`/`N` binary `Parsetree` input.
///
/// # Arguments
/// * `stderr` - Captured UTF-8 `stderr` from the `--as-ppx` subprocess.
///
/// # Returns
/// `true` when `stderr` matches known `ppxlib` `Ast_io` or OCaml `Ast_mapper` binary-AST magic diagnostics.
#[must_use]
pub fn is_binary_ast_magic_rejection(stderr: &str) -> bool {
    const MAGIC_DIAGNOSTIC_NEEDLES: [&str; 7] = [
        "binary ast",
        "not_a_binary_ast",
        "file is a source file",
        "caml1999",
        "bad magic",
        "unknown magic",
        "input_value",
    ];
    let lower = stderr.to_ascii_lowercase();
    MAGIC_DIAGNOSTIC_NEEDLES
        .iter()
        .any(|needle| lower.contains(needle))
}

/// Splits a non-empty command word vector returned by [`split_shell_words`] into `(program, extra_args)`.
///
/// # Arguments
/// * `words` - Non-empty word vector.
///
/// # Returns
/// `(program, extra_args)` pair.
fn unpack_nonempty_words(words: Vec<String>) -> (String, Vec<String>) {
    let mut prog = String::new();
    let mut extra = Vec::new();
    for (idx, word) in words.into_iter().enumerate() {
        if idx == 0 {
            prog = word;
        } else {
            extra.push(word);
        }
    }
    (prog, extra)
}

/// Extracts `-dsource` OCaml text from `out` (`stdout` or `stderr` fallback) and prepends `# 1 "<file>"` if needed.
///
/// # Arguments
/// * `file` - Logical source path preserved in `# 1 "<file>"`.
/// * `out` - Completed [`olang_ports::process::CommandOutput`] from the external AST printer.
///
/// # Returns
/// Canonical OCaml source string with logical file location header.
///
/// # Errors
/// Returns [`OlangError::Utf8`] if `stdout` or fallback `stderr` is not valid UTF-8.
fn extract_dsource_output_with_location(
    file: &Path,
    out: &olang_ports::process::CommandOutput,
) -> OlangResult<String> {
    let stdout_text = out.stdout_utf8()?;
    let body = if stdout_text.trim().is_empty() {
        out.stderr_utf8()?
    } else {
        stdout_text
    };
    if body.trim_start().starts_with("# ") {
        Ok(body)
    } else {
        let clean_file = file.display().to_string().replace('"', "'");
        Ok(format!("# 1 \"{clean_file}\"\n{body}"))
    }
}

/// Converts marshaled `Caml1999M*` / `Caml1999N*` binary `Parsetree` bytes into canonical OCaml source
/// via an external black-box OCaml AST-printer subprocess (`ocamlc -dsource -stop-after parsing`).
///
/// # Arguments
/// * `file` - Logical `.ml` or `.mli` source path for `#line` preservation and temp-file staging.
/// * `ast_kind` - [`PpxSyntaxKind`] (`Implementation` -> `-impl`, `Interface` -> `-intf`).
/// * `raw_bytes` - Raw `Caml1999M*` or `Caml1999N*` binary AST bytes.
/// * `bridge_override` - Optional `OLANG_OCAML_AST_BRIDGE` command override (`None` defaults to `"ocamlc"`).
/// * `fs` - [`FsPort`] used to stage the binary AST buffer.
/// * `runner` - [`ProcessPort`] executing the external black-box AST printer.
///
/// # Returns
/// Canonical OCaml surface source text prefixed with `# 1 "<file>"`.
///
/// # Errors
/// Returns [`OlangError`] on I/O, bridge command parse failure, non-zero exit, or invalid UTF-8 output.
pub fn convert_binary_ast_to_source_with_bridge(
    file: &Path,
    ast_kind: PpxSyntaxKind,
    raw_bytes: &[u8],
    bridge_override: Option<&str>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let (prog, extra) = unpack_nonempty_words(resolve_ocaml_ast_bridge_cmd(bridge_override)?);
    let (ext, unit_flag) = match ast_kind {
        PpxSyntaxKind::Implementation => ("ml", "-impl"),
        PpxSyntaxKind::Interface => ("mli", "-intf"),
    };
    let pid = olang_ports::fs::current_process_nonce();
    let staged_ast = file.with_file_name(format!(".olang_bin_ast_{pid}.{ext}"));
    fs.write_bytes(&staged_ast, raw_bytes)?;

    let mut args: Vec<OsString> = extra.iter().map(OsString::from).collect();
    args.push(OsString::from("-dsource"));
    args.push(OsString::from("-stop-after"));
    args.push(OsString::from("parsing"));
    args.push(OsString::from(unit_flag));
    args.push(staged_ast.as_os_str().to_owned());

    let mut env = BTreeMap::new();
    merge_essential_host_env(&mut env);
    let spec = CommandSpec {
        binary: PathBuf::from(&prog),
        args,
        working_dir: None,
        env,
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let res = runner.run_command(&spec);
    let _ = fs.remove_file(&staged_ast);
    let out = res?;
    if !out.exit_code.is_success() {
        return Err(OlangError::ProcessNonZeroExit {
            binary: PathBuf::from(prog),
            exit_code: out.exit_code.raw_code(),
            stderr: out.stderr_utf8()?,
        });
    }
    extract_dsource_output_with_location(file, &out)
}

/// Converts marshaled `Caml1999M*` / `Caml1999N*` binary `Parsetree` bytes into canonical OCaml source
/// honoring `OLANG_OCAML_AST_BRIDGE` when set in the host environment.
///
/// # Arguments
/// * `file` - Logical `.ml` or `.mli` source path.
/// * `ast_kind` - [`PpxSyntaxKind`].
/// * `raw_bytes` - Raw `Caml1999M*` or `Caml1999N*` binary AST bytes.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Canonical OCaml surface source text prefixed with `# 1 "<file>"`.
///
/// # Errors
/// Returns [`OlangError`] on I/O, bridge command parse failure, non-zero exit, or invalid UTF-8 output.
pub fn convert_binary_ast_to_source(
    file: &Path,
    ast_kind: PpxSyntaxKind,
    raw_bytes: &[u8],
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let bridge_env = std::env::var("OLANG_OCAML_AST_BRIDGE").ok();
    convert_binary_ast_to_source_with_bridge(
        file,
        ast_kind,
        raw_bytes,
        bridge_env.as_deref(),
        fs,
        runner,
    )
}

/// Validates that `source` parses as a valid `.ml` or `.mli` surface AST for `kind`.
///
/// # Arguments
/// * `file` - Logical source path for diagnostics.
/// * `kind` - [`PpxSyntaxKind`] (`Implementation` vs `Interface`).
/// * `source` - Candidate OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on lexical or syntax errors.
fn validate_ppx_surface_ast(file: &Path, kind: PpxSyntaxKind, source: &str) -> OlangResult<()> {
    match kind {
        PpxSyntaxKind::Implementation => {
            let _ = parse_implementation(file, source)?;
        }
        PpxSyntaxKind::Interface => {
            let _ = parse_interface(file, source)?;
        }
    }
    Ok(())
}

/// Runtime options governing `--cookie` forwarding and binary-AST bridging across `-ppx` stages.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PpxStageOptions<'a> {
    /// Active `--cookie <key=expr>` pairs forwarded to `--as-ppx` drivers.
    pub cookies: &'a [(String, String)],
    /// Binary-AST bridge policy (`AutoDetect` vs `ForceBinaryBridge`).
    pub bridge_policy: PpxBinaryBridgePolicy,
    /// Optional `OLANG_OCAML_AST_BRIDGE` command override.
    pub bridge_override: Option<&'a str>,
}

/// Output wire protocol used by an external `-ppx` command stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PpxDriverProtocol {
    /// Standard `<ppx> <in_file>` writing OCaml text or JSON to `stdout`.
    StdoutStream,
    /// `ppxlib` / `Ast_mapper` `<ppx> --as-ppx <in_file> <out_file>` file-to-file protocol.
    AsPpxOutFile,
}

/// Appends `--cookie <key=expr>` flags to `cmd_args` for any cookie key not already specified in `extra`.
///
/// # Arguments
/// * `extra` - Existing arguments parsed from the `-ppx` command string.
/// * `cookies` - Active `(key, expr)` PPX cookie slice.
/// * `cmd_args` - Destination [`OsString`] argument vector.
fn append_missing_ppx_cookies(
    extra: &[String],
    cookies: &[(String, String)],
    cmd_args: &mut Vec<OsString>,
) {
    for (key, expr) in cookies {
        let key_eq = format!("{key}=");
        let already_set = extra.iter().any(|arg| {
            let stripped = arg.strip_prefix("--cookie=").unwrap_or(arg.as_str());
            stripped.starts_with(&key_eq)
        });
        if !already_set {
            cmd_args.push(OsString::from("--cookie"));
            cmd_args.push(OsString::from(format!("{key}={expr}")));
        }
    }
}

/// Formats a shell-quoted `-ppx` command string incorporating any missing `--cookie` bindings.
///
/// # Arguments
/// * `ppx_raw` - Original `-ppx` command string.
/// * `extra` - Parsed extra words from `ppx_raw`.
/// * `cookies` - Active `(key, expr)` PPX cookie slice.
///
/// # Returns
/// Combined `-ppx` command string suitable for `ocamlc -ppx <cmd>`.
fn format_ppx_cmd_with_cookies(
    ppx_raw: &str,
    extra: &[String],
    cookies: &[(String, String)],
) -> String {
    let mut full = ppx_raw.to_owned();
    for (key, expr) in cookies {
        let key_eq = format!("{key}=");
        let already_set = extra.iter().any(|arg| {
            let stripped = arg.strip_prefix("--cookie=").unwrap_or(arg.as_str());
            stripped.starts_with(&key_eq)
        });
        if !already_set {
            let escaped = format!("{key}={expr}").replace('\'', "'\\''");
            let _ = write!(full, " --cookie '{escaped}'");
        }
    }
    full
}

/// Executes a binary `ppxlib` / `Ast_mapper` `--as-ppx` stage through the external black-box OCaml AST bridge
/// (`<bridge> -ppx "<driver>" -dsource -stop-after parsing -impl|-intf <staged_in>`).
///
/// # Arguments
/// * `file` - Logical source path for `# 1 "<file>"` preservation.
/// * `kind` - [`PpxSyntaxKind`].
/// * `ppx_cmd` - Tuple `(ppx_raw, extra_args)` of the `--as-ppx` command.
/// * `in_path` - Staged canonical OCaml input file path.
/// * `options` - Active [`PpxStageOptions`].
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Canonical transformed OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on bridge command parse error, subprocess failure, or UTF-8 decode error.
fn run_binary_ppx_stage_via_bridge(
    file: &Path,
    kind: PpxSyntaxKind,
    ppx_cmd: (&str, &[String]),
    in_path: &Path,
    options: PpxStageOptions<'_>,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let (ppx_raw, extra) = ppx_cmd;
    let (prog, bridge_extra) =
        unpack_nonempty_words(resolve_ocaml_ast_bridge_cmd(options.bridge_override)?);
    let unit_flag = match kind {
        PpxSyntaxKind::Implementation => "-impl",
        PpxSyntaxKind::Interface => "-intf",
    };
    let full_ppx = format_ppx_cmd_with_cookies(ppx_raw, extra, options.cookies);
    let mut args: Vec<OsString> = bridge_extra.iter().map(OsString::from).collect();
    args.push(OsString::from("-ppx"));
    args.push(OsString::from(full_ppx));
    args.push(OsString::from("-dsource"));
    args.push(OsString::from("-stop-after"));
    args.push(OsString::from("parsing"));
    args.push(OsString::from(unit_flag));
    args.push(in_path.as_os_str().to_owned());

    let mut env = BTreeMap::new();
    merge_essential_host_env(&mut env);
    let spec = CommandSpec {
        binary: PathBuf::from(&prog),
        args,
        working_dir: None,
        env,
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let out = runner.run_command(&spec)?;
    if !out.exit_code.is_success() {
        return Err(OlangError::ProcessNonZeroExit {
            binary: PathBuf::from(prog),
            exit_code: out.exit_code.raw_code(),
            stderr: out.stderr_utf8()?,
        });
    }
    extract_dsource_output_with_location(file, &out)
}

/// Runs a `-ppx` subprocess directly, decoding text, JSON envelopes, or `Caml1999M`/`N` binary AST outputs,
/// and falling back to [`run_binary_ppx_stage_via_bridge`] when a binary `--as-ppx` driver rejects text input.
///
/// # Arguments
/// * `file` - Logical source path.
/// * `kind` - [`PpxSyntaxKind`].
/// * `cmd_meta` - Tuple `(prog, extra, ppx_raw, protocol)` describing the `-ppx` command.
/// * `io_paths` - Pair `(in_path, out_path)` of input and `--as-ppx` output paths.
/// * `options` - Active [`PpxStageOptions`].
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Transformed UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on subprocess, I/O, UTF-8, or JSON decode failure.
fn run_direct_ppx_command(
    file: &Path,
    kind: PpxSyntaxKind,
    cmd_meta: (&str, &[String], &str, PpxDriverProtocol),
    io_paths: (&Path, &Path),
    options: PpxStageOptions<'_>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let (prog, extra, ppx_raw, protocol) = cmd_meta;
    let is_as_ppx = protocol == PpxDriverProtocol::AsPpxOutFile;
    let (in_path, out_path) = io_paths;
    let mut cmd_args: Vec<OsString> = extra.iter().map(OsString::from).collect();
    if is_as_ppx {
        append_missing_ppx_cookies(extra, options.cookies, &mut cmd_args);
    }
    cmd_args.push(in_path.as_os_str().to_owned());
    if is_as_ppx {
        cmd_args.push(out_path.as_os_str().to_owned());
    }

    let mut env = BTreeMap::new();
    merge_essential_host_env(&mut env);
    let spec = CommandSpec {
        binary: PathBuf::from(prog),
        args: cmd_args,
        working_dir: None,
        env,
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let out = runner.run_command(&spec)?;
    if !out.exit_code.is_success() {
        if is_as_ppx {
            let _ = fs.remove_file(out_path);
        }
        let stderr = out.stderr_utf8()?;
        if is_as_ppx && is_binary_ast_magic_rejection(&stderr) {
            return run_binary_ppx_stage_via_bridge(
                file,
                kind,
                (ppx_raw, extra),
                in_path,
                options,
                runner,
            );
        }
        return Err(OlangError::ProcessNonZeroExit {
            binary: PathBuf::from(prog),
            exit_code: out.exit_code.raw_code(),
            stderr,
        });
    }
    let raw_payload = if is_as_ppx && fs.exists(out_path) {
        let out_bytes = fs.read_bytes(out_path)?;
        let _ = fs.remove_file(out_path);
        if let Some(out_kind) = detect_binary_ast_magic(&out_bytes) {
            return convert_binary_ast_to_source_with_bridge(
                file,
                out_kind,
                &out_bytes,
                options.bridge_override,
                fs,
                runner,
            );
        }
        String::from_utf8(out_bytes)
            .map_err(|err| OlangError::utf8_owned(out_path.display().to_string(), err))?
    } else {
        out.stdout_utf8()?
    };
    decode_ppx_output_payload(file, &raw_payload)
}

/// Executes a single `-ppx` command stage over `current` using `fs` and `runner`.
///
/// # Arguments
/// * `file` - Logical source file path.
/// * `kind` - [`PpxSyntaxKind`].
/// * `stage` - `(stage_index, origin, ppx_raw)` descriptor.
/// * `current` - Current UTF-8 OCaml source text.
/// * `options` - Active [`PpxStageOptions`].
/// * `fs` - [`FsPort`] used for staged `--as-ppx` or multi-stage intermediate files.
/// * `runner` - [`ProcessPort`] executing the external `-ppx` filter.
///
/// # Returns
/// Transformed UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on command parse failure, non-zero exit, JSON error, or I/O error.
fn run_single_ppx_stage(
    file: &Path,
    kind: PpxSyntaxKind,
    stage: (usize, PpxInputOrigin, &str),
    current: &str,
    options: PpxStageOptions<'_>,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let (idx, origin, ppx_raw) = stage;
    let ext = match kind {
        PpxSyntaxKind::Implementation => "ml",
        PpxSyntaxKind::Interface => "mli",
    };
    let (prog, extra) = unpack_nonempty_words(split_shell_words("olang", ppx_raw)?);
    let protocol = if extra.iter().any(|a| a == "--as-ppx") {
        PpxDriverProtocol::AsPpxOutFile
    } else {
        PpxDriverProtocol::StdoutStream
    };
    let is_as_ppx = protocol == PpxDriverProtocol::AsPpxOutFile;

    let pid = olang_ports::fs::current_process_nonce();
    let staged_in = (idx > 0 || origin == PpxInputOrigin::PreprocessedBuffer || is_as_ppx)
        .then(|| file.with_file_name(format!(".olang_ppx_in_{pid}_{idx}.{ext}")));
    let in_path = if let Some(ref st_in) = staged_in {
        let canonical = match kind {
            PpxSyntaxKind::Implementation => parse_and_unparse_implementation(file, current)?,
            PpxSyntaxKind::Interface => parse_and_unparse_interface(file, current)?,
        };
        fs.write_bytes(st_in, canonical.as_bytes())?;
        st_in.as_path()
    } else {
        validate_ppx_surface_ast(file, kind, current)?;
        file
    };

    let out_path = file.with_file_name(format!(".olang_ppx_out_{pid}_{idx}.{ext}"));
    let stage_res =
        if is_as_ppx && options.bridge_policy == PpxBinaryBridgePolicy::ForceBinaryBridge {
            run_binary_ppx_stage_via_bridge(file, kind, (ppx_raw, &extra), in_path, options, runner)
        } else {
            run_direct_ppx_command(
                file,
                kind,
                (&prog, &extra, ppx_raw, protocol),
                (in_path, &out_path),
                options,
                fs,
                runner,
            )
        };
    if let Some(ref st_in) = staged_in {
        let _ = fs.remove_file(st_in);
    }
    stage_res
}

/// Pipes `raw_source` through an ordered chain of external `-ppx <cmd>` AST rewriters with explicit
/// [`PpxStageOptions`] (`--cookie`, [`PpxBinaryBridgePolicy`], and `OLANG_OCAML_AST_BRIDGE`).
///
/// # Arguments
/// * `file` - Logical source `.ml` or `.mli` path.
/// * `kind` - [`PpxSyntaxKind`].
/// * `raw_source` - Input UTF-8 OCaml source text.
/// * `ppx_cmds` - Ordered `-ppx` command strings.
/// * `origin` - [`PpxInputOrigin`] indicating whether `file` already holds `raw_source` verbatim.
/// * `options` - [`PpxStageOptions`] configuring cookie forwarding and binary-AST bridging.
/// * `ports` - Pair `(&dyn FsPort, &dyn ProcessPort)` of filesystem and subprocess ports.
///
/// # Returns
/// Final transformed and syntax-validated UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on syntax, subprocess, JSON decode, or I/O failure.
pub fn run_ppx_pipeline_with_options(
    file: &Path,
    kind: PpxSyntaxKind,
    raw_source: &str,
    ppx_cmds: &[String],
    origin: PpxInputOrigin,
    options: PpxStageOptions<'_>,
    ports: (&dyn FsPort, &dyn ProcessPort),
) -> OlangResult<String> {
    let (fs, runner) = ports;
    let mut current = raw_source.to_owned();
    for (idx, ppx_raw) in ppx_cmds.iter().enumerate() {
        current = run_single_ppx_stage(
            file,
            kind,
            (idx, origin, ppx_raw),
            &current,
            options,
            fs,
            runner,
        )?;
    }
    if !ppx_cmds.is_empty() {
        validate_ppx_surface_ast(file, kind, &current)?;
    }
    Ok(current)
}

/// Pipes `raw_source` through an ordered chain of external `-ppx <cmd>` AST rewriters forwarding `cookies`.
///
/// # Arguments
/// * `file` - Logical source `.ml` or `.mli` path.
/// * `kind` - [`PpxSyntaxKind`].
/// * `raw_source` - Input UTF-8 OCaml source text.
/// * `ppx_cmds` - Ordered `-ppx` command strings.
/// * `cookies` - Ordered `(key, expr)` `--cookie` bindings forwarded to `--as-ppx` drivers.
/// * `origin` - [`PpxInputOrigin`] indicating whether `file` already holds `raw_source` verbatim.
/// * `ports` - Pair `(&dyn FsPort, &dyn ProcessPort)` of filesystem and subprocess ports.
///
/// # Returns
/// Final transformed and syntax-validated UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on syntax, subprocess, JSON decode, or I/O failure.
pub fn run_ppx_pipeline_with_cookies(
    file: &Path,
    kind: PpxSyntaxKind,
    raw_source: &str,
    ppx_cmds: &[String],
    cookies: &[(String, String)],
    origin: PpxInputOrigin,
    ports: (&dyn FsPort, &dyn ProcessPort),
) -> OlangResult<String> {
    let bin_env = std::env::var("OLANG_PPX_BINARY_AST").ok();
    let bridge_env = std::env::var("OLANG_OCAML_AST_BRIDGE").ok();
    let options = PpxStageOptions {
        cookies,
        bridge_policy: resolve_ppx_binary_bridge_policy(bin_env.as_deref()),
        bridge_override: bridge_env.as_deref(),
    };
    run_ppx_pipeline_with_options(file, kind, raw_source, ppx_cmds, origin, options, ports)
}

/// Pipes `raw_source` through an ordered chain of external `-ppx <cmd>` AST rewriters and re-verifies syntax.
///
/// # Arguments
/// * `file` - Logical source `.ml` or `.mli` path.
/// * `kind` - [`PpxSyntaxKind`].
/// * `raw_source` - Input UTF-8 OCaml source text.
/// * `ppx_cmds` - Ordered `-ppx` command strings.
/// * `origin` - [`PpxInputOrigin`] indicating whether `file` already holds `raw_source` verbatim.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Final transformed and syntax-validated UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on syntax, subprocess, JSON decode, or I/O failure.
pub fn run_ppx_pipeline(
    file: &Path,
    kind: PpxSyntaxKind,
    raw_source: &str,
    ppx_cmds: &[String],
    origin: PpxInputOrigin,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    run_ppx_pipeline_with_cookies(file, kind, raw_source, ppx_cmds, &[], origin, (fs, runner))
}

/// Loads and preprocesses `file` from `fs` through `-pp`, `-ppx`, and built-in `[@@deriving ...]`.
///
/// Accepts both UTF-8 OCaml source and binary `Caml1999M`/`N` marshaled AST inputs while forwarding `cookies`.
///
/// # Arguments
/// * `file` - Input `.ml` or `.mli` (or binary `.pp.ml`) path.
/// * `kind` - [`PpxSyntaxKind`] (`Implementation` or `Interface`).
/// * `pp_cmd` - Optional `-pp <cmd>` text preprocessor command string.
/// * `ppx_cmds` - Ordered `-ppx <cmd>` AST rewriter command strings.
/// * `cookies` - Ordered `(key, expr)` `--cookie` bindings.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Fully preprocessed and `[@@deriving ...]`-expanded UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on file read, UTF-8/binary-AST decode, `-pp`, `-ppx`, or `[@@deriving ...]` failure.
pub fn load_filtered_source_with_cookies(
    file: &Path,
    kind: PpxSyntaxKind,
    pp_cmd: Option<&str>,
    ppx_cmds: &[String],
    cookies: &[(String, String)],
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    let raw_bytes = fs.read_bytes(file)?;
    let (mut source, mut origin) = if let Some(ast_kind) = detect_binary_ast_magic(&raw_bytes) {
        let converted = convert_binary_ast_to_source(file, ast_kind, &raw_bytes, fs, runner)?;
        (converted, PpxInputOrigin::PreprocessedBuffer)
    } else {
        let text = String::from_utf8(raw_bytes)
            .map_err(|err| OlangError::utf8_owned(file.display().to_string(), err))?;
        (text, PpxInputOrigin::DirectSourceFile)
    };
    if let Some(cmd_str) = pp_cmd {
        let cfg = PreprocessConfig {
            external_pp: Some(split_shell_words("olang", cmd_str)?),
        };
        source = preprocess_source(file, &source, &cfg, Some(runner))?.text;
        origin = PpxInputOrigin::PreprocessedBuffer;
    }
    if !ppx_cmds.is_empty() {
        source = run_ppx_pipeline_with_cookies(
            file,
            kind,
            &source,
            ppx_cmds,
            cookies,
            origin,
            (fs, runner),
        )?;
    }
    expand_builtin_deriving(file, kind, &source, cookies)
}

/// Loads `file` from `fs`, running optional shell-quoted `-pp <cmd>`, chained `-ppx <cmd>` filters,
/// binary `Caml1999M`/`N` AST conversion, and built-in `[@@deriving ...]` expansion.
///
/// # Arguments
/// * `file` - Input source file path.
/// * `kind` - [`PpxSyntaxKind`] (`Implementation` or `Interface`).
/// * `pp_cmd` - Optional `-pp <cmd>` text preprocessor command string.
/// * `ppx_cmds` - Ordered `-ppx <cmd>` AST rewriter command strings.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Preprocessed UTF-8 OCaml source text.
///
/// # Errors
/// Returns [`OlangError`] on file read, command split, `-pp`, `-ppx`, or `[@@deriving ...]` failure.
pub fn load_filtered_source(
    file: &Path,
    kind: PpxSyntaxKind,
    pp_cmd: Option<&str>,
    ppx_cmds: &[String],
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<String> {
    load_filtered_source_with_cookies(file, kind, pp_cmd, ppx_cmds, &[], fs, runner)
}
