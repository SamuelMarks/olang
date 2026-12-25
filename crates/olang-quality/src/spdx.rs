// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! SPDX `Apache-2.0 WITH LLVM-exception` header and clean-room `SPEC:` citation auditor.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_types::paths::SpecCitation;

/// Mandatory SPDX license identifier required on all tracked repository files.
const REQUIRED_SPDX_HEADER: &str = "SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception";

/// Determines whether a repository-relative path is an ephemeral or generated artifact skipped by SPDX scan.
///
/// # Arguments
/// * `rel_path` - Path relative to the repository root.
///
/// # Returns
/// `true` if `rel_path` classifies as an ephemeral build/VCS/cache artifact or SPDX-exempt metadata (`Cargo.lock`, `REPLY*`).
fn is_ignored_repo_path(rel_path: &Path) -> bool {
    crate::classify_repo_rel_path(rel_path).is_spdx_ignored()
}

/// Converts a Markdown heading line (`# ...`) into a GitHub-flavored lowercase anchor slug.
///
/// # Arguments
/// * `line` - Single line from a Markdown file.
///
/// # Returns
/// `Some(slug)` if `line` begins with `#`, or `None` for non-heading lines.
#[must_use]
pub fn markdown_heading_slug(line: &str) -> Option<String> {
    let trimmed = line.trim();
    if !trimmed.starts_with('#') {
        return None;
    }
    let title = trimmed.trim_start_matches('#').trim();
    let mut slug = String::new();
    let mut prev_dash = false;
    for ch in title.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if (ch.is_whitespace() || ch == '-' || ch == '_') && !slug.is_empty() && !prev_dash {
            slug.push('-');
            prev_dash = true;
        }
    }
    while slug.ends_with('-') {
        slug.pop();
    }
    Some(slug)
}

/// Verifies that a single file starts with the required SPDX header and contains no copyleft headers.
///
/// # Arguments
/// * `path` - File path for error reporting.
/// * `content` - Full UTF-8 text of the file.
///
/// # Errors
/// Returns [`OlangError::ProvenanceViolation`] if the header is missing or declares another SPDX ID.
pub(crate) fn verify_spdx_header(path: &Path, content: &str) -> OlangResult<()> {
    let mut found_required = false;
    for line in content.lines().take(5) {
        if let Some((_, spdx_val)) = line.split_once("SPDX-License-Identifier:") {
            let cleaned = spdx_val
                .trim()
                .trim_end_matches("-->")
                .trim_end_matches("*)")
                .trim_end_matches("*/")
                .trim();
            if cleaned == "Apache-2.0 WITH LLVM-exception" {
                found_required = true;
            } else {
                return Err(OlangError::ProvenanceViolation {
                    path: path.to_path_buf(),
                    reason: format!("disallowed SPDX identifier '{cleaned}'"),
                });
            }
        }
    }
    if !found_required {
        return Err(OlangError::ProvenanceViolation {
            path: path.to_path_buf(),
            reason: format!("missing '{REQUIRED_SPDX_HEADER}' within first 5 lines"),
        });
    }
    Ok(())
}

/// Extracts and validates the `SPEC: specs/<doc>.md#<anchor>` citation using an optional pre-indexed slug map.
///
/// # Arguments
/// * `repo_root` - Root directory of the repository.
/// * `rel_path` - Path of the test file relative to `repo_root`.
/// * `content` - Full UTF-8 contents of the test file.
/// * `spec_slugs_cache` - Optional pre-parsed map from normalized `"specs/<doc>.md"` to heading slug sets.
/// * `fs` - Filesystem port used when `spec_slugs_cache` is `None`.
///
/// # Errors
/// Returns [`OlangError::ProvenanceViolation`] if `SPEC:` is missing, malformed, or points to a missing anchor.
pub(crate) fn verify_test_spec_citation_cached(
    repo_root: &Path,
    rel_path: &Path,
    content: &str,
    spec_slugs_cache: Option<&BTreeMap<String, BTreeSet<String>>>,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    let rel_str = crate::normalize_repo_rel_path(rel_path);
    let is_test_tree =
        rel_str.starts_with("tests/lit/") || rel_str.starts_with("tests/conformance/");
    let is_test_ext = matches!(
        rel_path.extension().and_then(|e| e.to_str()),
        Some("ml" | "mli" | "mlir" | "wat")
    );
    if !is_test_tree || !is_test_ext || rel_str.contains("/Inputs/") {
        return Ok(());
    }

    let full_path = repo_root.join(rel_path);
    let raw_cite = content
        .lines()
        .take(10)
        .find_map(|line| {
            line.split_once("SPEC:").map(|(_, rhs)| {
                rhs.trim()
                    .trim_end_matches("*)")
                    .trim_end_matches("-->")
                    .trim()
            })
        })
        .ok_or_else(|| OlangError::ProvenanceViolation {
            path: full_path.clone(),
            reason: String::from(
                "missing 'SPEC: specs/<doc>.md#<anchor>' citation in first 10 lines",
            ),
        })?;

    let citation =
        SpecCitation::parse(raw_cite).map_err(|err| OlangError::ProvenanceViolation {
            path: full_path.clone(),
            reason: err.to_string(),
        })?;
    let doc_rel = crate::normalize_repo_rel_path(citation.doc_path().as_path());

    let anchor_exists = if let Some(cache) = spec_slugs_cache {
        let slugs = cache
            .get(&doc_rel)
            .ok_or_else(|| OlangError::ProvenanceViolation {
                path: full_path.clone(),
                reason: format!(
                    "cited spec document '{}' does not exist",
                    citation.doc_path().as_path().display()
                ),
            })?;
        slugs.contains(citation.anchor())
    } else {
        let spec_full_path = repo_root.join(citation.doc_path().as_path());
        let spec_text =
            fs.read_to_string(&spec_full_path)
                .map_err(|_| OlangError::ProvenanceViolation {
                    path: full_path.clone(),
                    reason: format!(
                        "cited spec document '{}' does not exist",
                        citation.doc_path().as_path().display()
                    ),
                })?;
        spec_text
            .lines()
            .filter_map(markdown_heading_slug)
            .any(|slug| slug == citation.anchor())
    };

    if !anchor_exists {
        return Err(OlangError::ProvenanceViolation {
            path: full_path,
            reason: format!(
                "anchor '#{}' not found in '{}'",
                citation.anchor(),
                citation.doc_path().as_path().display()
            ),
        });
    }
    Ok(())
}

/// Audits all tracked files under `repo_root` for SPDX compliance and clean-room `SPEC:` links.
///
/// # Arguments
/// * `repo_root` - Root path of the `olang` repository.
/// * `fs` - [`FsPort`] implementation used to enumerate and read files.
///
/// # Returns
/// Number of audited files that passed provenance verification.
///
/// # Errors
/// Returns [`OlangError::ProvenanceViolation`] or [`OlangError::Io`] on any policy failure.
pub fn audit_workspace_spdx(repo_root: &Path, fs: &dyn FsPort) -> OlangResult<usize> {
    let all_files = fs.list_files_recursive(repo_root)?;
    let mut audited_count: usize = 0;
    for full_path in all_files {
        let rel_path = full_path.strip_prefix(repo_root).unwrap_or(&full_path);
        if is_ignored_repo_path(rel_path) {
            continue;
        }
        let content = fs.read_to_string(&full_path)?;
        verify_spdx_header(&full_path, &content)?;
        verify_test_spec_citation_cached(repo_root, rel_path, &content, None, fs)?;
        audited_count = audited_count.saturating_add(1);
    }
    Ok(audited_count)
}
