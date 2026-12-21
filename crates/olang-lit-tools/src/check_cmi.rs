// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `.ocmi` module interface roundtrip verifier (`check-cmi`, cf. LLVM Flang `test_modfile.py`).

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    process::{CommandSpec, ProcessPort, merge_essential_host_env},
};
use olang_types::modes::TimeoutMillis;

use crate::comment_lexer::extract_top_level_comments;

/// Normalizes multi-line OCaml module signature text by trimming blank lines and line whitespace.
///
/// # Arguments
/// * `raw` - Raw signature block text.
///
/// # Returns
/// Canonical newline-joined signature lines.
fn normalize_signature(raw: &str) -> String {
    let sep = String::from_utf8_lossy(&[0x0A_u8]);
    raw.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .collect::<Vec<_>>()
        .join(&sep)
}

/// Extracts the expected canonical module signature inside `(* CMI-BEGIN ... CMI-END *)`.
///
/// # Arguments
/// * `file` - Source `.mli` or `.ml` path.
/// * `source` - UTF-8 OCaml source text.
///
/// # Returns
/// Normalized expected signature string.
///
/// # Errors
/// Returns [`OlangError::DirectiveSyntax`] if no valid `CMI-BEGIN ... CMI-END` block exists.
pub fn extract_expected_cmi(file: &Path, source: &str) -> OlangResult<String> {
    let comments = extract_top_level_comments(file, source)?;
    for comment in comments {
        let trimmed = comment.body.trim();
        if let Some(after_begin) = trimmed.strip_prefix("CMI-BEGIN")
            && let Some(inner) = after_begin.strip_suffix("CMI-END")
        {
            let normalized = normalize_signature(inner);
            if !normalized.is_empty() {
                return Ok(normalized);
            }
        }
    }
    Err(OlangError::DirectiveSyntax {
        file: file.to_path_buf(),
        line: 1,
        raw_text: String::from("missing non-empty (* CMI-BEGIN ... CMI-END *) block"),
    })
}

/// Runs `olang-fc1 -emit-cmi` and compares the unparsed `.ocmi` output against `CMI-BEGIN...CMI-END`.
///
/// # Arguments
/// * `source_path` - Path to the `.mli` or `.ml` interface test file.
/// * `olang_fc1_bin` - Path to the `olang-fc1` executable.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Errors
/// Returns [`OlangError::ProcessNonZeroExit`] or [`OlangError::CmiRoundtripMismatch`] on failure.
pub fn run_check_cmi(
    source_path: &Path,
    olang_fc1_bin: &Path,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<()> {
    let source = fs.read_to_string(source_path)?;
    let expected = extract_expected_cmi(source_path, &source)?;

    let mut env = BTreeMap::new();
    merge_essential_host_env(&mut env);
    let spec = CommandSpec {
        binary: olang_fc1_bin.to_path_buf(),
        args: vec![
            OsString::from("-emit-cmi"),
            source_path.as_os_str().to_owned(),
        ],
        working_dir: None,
        env,
        timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
    };
    let output = runner.run_command(&spec)?;
    if !output.exit_code.is_success() {
        return Err(OlangError::ProcessNonZeroExit {
            binary: olang_fc1_bin.to_path_buf(),
            exit_code: output.exit_code.raw_code(),
            stderr: output.stderr_utf8()?,
        });
    }

    let actual = normalize_signature(&output.stdout_utf8()?);
    if actual != expected {
        return Err(OlangError::CmiRoundtripMismatch {
            file: source_path.to_path_buf(),
            expected,
            actual,
        });
    }
    Ok(())
}
