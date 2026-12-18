// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Lockfile-driven permissive OCaml 5 corpus manager staging suites into `target/corpus/`.
//!
//! Enforces a strict compile-time typestate progression:
//! [`CorpusEntrySpec::fetch`] -> [`DownloadedArchive<Unverified>`] ->
//! [`DownloadedArchive::verify_sha256`] -> [`DownloadedArchive<Sha256Verified>`] ->
//! [`DownloadedArchive::extract_and_verify_spdx`] -> [`AuditedSuite<SpdxVerified>`] ->
//! [`AuditedSuite::stage_lit_suite`] -> [`StagedSuite`].

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::{
    fs::FsPort,
    http::{ArchiveUrl, HttpArchivePort},
    process::{CommandSpec, ProcessPort, merge_essential_host_env},
};
use olang_types::{
    modes::TimeoutMillis,
    paths::NonEmptyText,
    provenance::{GitCommitRevision, Sha256Digest, SpdxLicenseId},
};
use serde::Deserialize;
use sha2::{Digest, Sha256};

/// Typestate marker for freshly downloaded bytes whose SHA-256 digest has not yet been checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unverified;

/// Typestate marker proving archive bytes matched the pinned 256-bit SHA-256 digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sha256Verified;

/// Typestate marker proving extracted `LICENSE*` text matched the permissive SPDX allowlist.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpdxVerified;

/// Raw TOML schema for `corpus/manifest.toml`.
#[derive(Debug, Deserialize)]
struct RawManifest {
    /// Allowed permissive SPDX strings.
    allowed_spdx: Vec<String>,
    /// Suite specifications.
    suite: Vec<RawSuite>,
}

/// Raw `[[suite.packages]]` entry in `corpus/manifest.toml`.
#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum RawPackageTarget {
    /// Multi-file executable compiled and linked via `olang`.
    MultiFileExecutable {
        /// Target identifier.
        name: String,
        /// Ordered upstream-relative `.c`, `.mli`, and `.ml` compilation units.
        units: Vec<String>,
        /// Optional extra compiler/linker flags (`["-O2"]`, `["unix.cmxa"]`, etc.).
        #[serde(default)]
        extra_flags: Vec<String>,
    },
    /// Multi-module `.cmxa` library archive built with `-no-alias-deps`, optional `-open`, and `-a`.
    WrappedLibraryArchive {
        /// Target identifier.
        name: String,
        /// Output `.cmxa` archive stem.
        archive_stem: String,
        /// Optional wrapper module opened via `-open <Module>`.
        #[serde(default)]
        open_wrapper: Option<String>,
        /// Ordered upstream-relative `.mli` and `.ml` units.
        units: Vec<String>,
    },
    /// `dune build` target run against a staged `--install-opam-aliases` switch `PATH`.
    DunePackage {
        /// Target identifier.
        name: String,
        /// Upstream-relative package root directory (`"."` for suite root).
        package_dir: String,
        /// `dune build` target path or alias.
        dune_target: String,
    },
}

/// Raw `[[suite]]` table in `corpus/manifest.toml`.
#[derive(Debug, Deserialize)]
struct RawSuite {
    /// Suite short identifier.
    name: String,
    /// HTTPS repository base URL.
    repo: String,
    /// 40-char Git commit SHA.
    rev: String,
    /// 64-char SHA-256 hex digest of `<repo>/archive/<rev>.tar.gz`.
    sha256: String,
    /// Expected SPDX license identifier.
    expected_spdx: String,
    /// Source globs of interest.
    include_globs: Vec<String>,
    /// Descriptive feature tags.
    tags: Vec<String>,
    /// Optional multi-module executable, `.cmxa` archive, and `dune build` package targets.
    #[serde(default)]
    packages: Vec<RawPackageTarget>,
}

/// Validated multi-module executable, `.cmxa` library archive, or `dune build` target in a corpus suite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CorpusPackageTarget {
    /// Multi-file executable compiled, linked, and executed via `olang`.
    MultiFileExecutable {
        /// Validated non-empty target name.
        name: String,
        /// Non-empty ordered list of upstream-relative `.c`, `.mli`, and `.ml` units.
        units: Vec<String>,
        /// Validated extra `olang` compiler/linker flags.
        extra_flags: Vec<String>,
    },
    /// Multi-module `.cmxa` library archive compiled with `-no-alias-deps`, optional `-open`, and `-a`.
    WrappedLibraryArchive {
        /// Validated non-empty target name.
        name: String,
        /// Validated non-empty `.cmxa` archive filename stem.
        archive_stem: String,
        /// Optional implicit wrapper module opened via `-open <Wrapper>`.
        open_wrapper: Option<String>,
        /// Non-empty ordered list of upstream-relative `.mli` and `.ml` units.
        units: Vec<String>,
    },
    /// `dune build` package target executed under a staged `--install-opam-aliases` switch `PATH`.
    DunePackage {
        /// Validated non-empty target name.
        name: String,
        /// Upstream-relative directory passed to `dune build --root` (`"."` for suite root).
        package_dir: String,
        /// Target path or alias passed to `dune build`.
        dune_target: String,
    },
}

/// Validates a non-empty list of non-empty compilation unit paths for a [`CorpusPackageTarget`].
///
/// # Arguments
/// * `raw_units` - Raw unit strings from `corpus/manifest.toml`.
///
/// # Returns
/// Trimmed non-empty unit path strings.
///
/// # Errors
/// Returns [`OlangError::InvalidDomainValue`] if `raw_units` is empty or contains a blank entry.
fn validate_package_units(raw_units: Vec<String>) -> OlangResult<Vec<String>> {
    if raw_units.is_empty() {
        return Err(OlangError::InvalidDomainValue {
            type_name: "CorpusPackageTarget::units",
            rejected_value: String::new(),
            constraint: "package target must list at least one compilation unit",
        });
    }
    let mut validated = Vec::with_capacity(raw_units.len());
    for raw in raw_units {
        validated.push(NonEmptyText::new(raw)?.as_str().to_owned());
    }
    Ok(validated)
}

/// Sanitizes an arbitrary target or path string into an ASCII alphanumeric/`_` identifier stem.
///
/// # Arguments
/// * `raw` - Raw target name or relative path stem.
///
/// # Returns
/// Sanitized ASCII identifier stem.
fn sanitize_corptest_stem(raw: &str) -> String {
    raw.chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect()
}

/// Extracts the final filename component of a forward-slash relative unit path.
///
/// # Arguments
/// * `rel_unit` - Forward-slash relative path (e.g. `"src/core/QCheck.ml"` or `"main.ml"`).
///
/// # Returns
/// Trailing filename slice (`"QCheck.ml"` or `"main.ml"`).
#[must_use]
pub fn unit_basename(rel_unit: &str) -> &str {
    match rel_unit.rsplit_once('/') {
        Some((_, base)) => base,
        None => rel_unit,
    }
}

/// Derives a valid OCaml capitalized module identifier from a `.ml` or `.mli` unit filename.
///
/// Returns `None` for `.c` stubs or filenames containing non-identifier characters (such as dots).
///
/// # Arguments
/// * `basename` - Trailing filename of a staged unit (e.g. `"monad_intf.ml"` or `"pagesizestub.c"`).
///
/// # Returns
/// `Some(CapitalizedModule)` for valid OCaml unit filenames, or `None` otherwise.
#[must_use]
pub fn ocaml_module_name_of_basename(basename: &str) -> Option<String> {
    let stem = basename
        .strip_suffix(".mli")
        .or_else(|| basename.strip_suffix(".ml"))?;
    let mut chars = stem.chars();
    let first = chars.next()?;
    let first_ok = first.is_ascii_alphabetic() || first == '_';
    let rest_ok = chars
        .clone()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '\'');
    if !(first_ok && rest_ok) {
        return None;
    }
    let mut module_name = String::with_capacity(stem.len());
    module_name.push(first.to_ascii_uppercase());
    for ch in chars {
        module_name.push(ch);
    }
    Some(module_name)
}

impl CorpusPackageTarget {
    /// Validates a deserialized [`RawPackageTarget`] into a strongly typed [`CorpusPackageTarget`].
    ///
    /// # Arguments
    /// * `raw` - Raw TOML package target entry.
    ///
    /// # Returns
    /// Validated [`CorpusPackageTarget`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if any required name, path, or unit list is empty.
    fn from_raw(raw: RawPackageTarget) -> OlangResult<Self> {
        match raw {
            RawPackageTarget::MultiFileExecutable {
                name,
                units,
                extra_flags,
            } => {
                let clean_name = NonEmptyText::new(name)?.as_str().to_owned();
                let clean_units = validate_package_units(units)?;
                let mut clean_flags = Vec::with_capacity(extra_flags.len());
                for flag in extra_flags {
                    clean_flags.push(NonEmptyText::new(flag)?.as_str().to_owned());
                }
                Ok(Self::MultiFileExecutable {
                    name: clean_name,
                    units: clean_units,
                    extra_flags: clean_flags,
                })
            }
            RawPackageTarget::WrappedLibraryArchive {
                name,
                archive_stem,
                open_wrapper,
                units,
            } => {
                let clean_name = NonEmptyText::new(name)?.as_str().to_owned();
                let clean_stem = NonEmptyText::new(archive_stem)?.as_str().to_owned();
                let clean_wrapper = match open_wrapper {
                    Some(w) => Some(NonEmptyText::new(w)?.as_str().to_owned()),
                    None => None,
                };
                let clean_units = validate_package_units(units)?;
                Ok(Self::WrappedLibraryArchive {
                    name: clean_name,
                    archive_stem: clean_stem,
                    open_wrapper: clean_wrapper,
                    units: clean_units,
                })
            }
            RawPackageTarget::DunePackage {
                name,
                package_dir,
                dune_target,
            } => Ok(Self::DunePackage {
                name: NonEmptyText::new(name)?.as_str().to_owned(),
                package_dir: NonEmptyText::new(package_dir)?.as_str().to_owned(),
                dune_target: NonEmptyText::new(dune_target)?.as_str().to_owned(),
            }),
        }
    }

    /// Returns the validated target identifier of this package target.
    ///
    /// # Returns
    /// Borrowed target name string slice.
    #[must_use]
    pub const fn target_name(&self) -> &str {
        match self {
            Self::MultiFileExecutable { name, .. }
            | Self::WrappedLibraryArchive { name, .. }
            | Self::DunePackage { name, .. } => name.as_str(),
        }
    }

    /// Computes the deterministic `.corptest` filename emitted for this package target.
    ///
    /// # Returns
    /// `pkg_exe_<name>.corptest`, `pkg_lib_<name>.corptest`, or `pkg_dune_<name>.corptest`.
    #[must_use]
    pub fn wrapper_filename(&self) -> String {
        let sanitized = sanitize_corptest_stem(self.target_name());
        match self {
            Self::MultiFileExecutable { .. } => format!("pkg_exe_{sanitized}.corptest"),
            Self::WrappedLibraryArchive { .. } => format!("pkg_lib_{sanitized}.corptest"),
            Self::DunePackage { .. } => format!("pkg_dune_{sanitized}.corptest"),
        }
    }

    /// Renders the `llvm-lit` `.corptest` shell script executing this multi-module or `dune` target.
    ///
    /// # Returns
    /// Multi-line `# RUN:` LIT script text.
    #[must_use]
    pub fn render_corptest_wrapper(&self) -> String {
        match self {
            Self::MultiFileExecutable {
                name,
                units,
                extra_flags,
            } => render_multi_file_exe_corptest(name, units, extra_flags),
            Self::WrappedLibraryArchive {
                archive_stem,
                open_wrapper,
                units,
                ..
            } => render_wrapped_library_corptest(archive_stem, open_wrapper.as_deref(), units),
            Self::DunePackage {
                package_dir,
                dune_target,
                ..
            } => render_dune_package_corptest(package_dir, dune_target),
        }
    }
}

/// Renders a `.corptest` LIT wrapper compiling, linking, and running a multi-file executable target.
///
/// # Arguments
/// * `name` - Target name used for the staged output binary stem.
/// * `units` - Ordered upstream-relative `.c`, `.mli`, and `.ml` units.
/// * `extra_flags` - Extra `olang` CLI flags (`-O2`, companion `.cmxa` archives, etc.).
///
/// # Returns
/// `# RUN:` LIT wrapper script text.
fn render_multi_file_exe_corptest(name: &str, units: &[String], extra_flags: &[String]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, r#"# RUN: rm -rf "%t.dir" && mkdir -p "%t.dir""#);
    let mut staged_args = Vec::with_capacity(units.len());
    for rel_u in units {
        let base = unit_basename(rel_u);
        let _ = writeln!(
            out,
            r#"# RUN: cp "%suite_upstream/{rel_u}" "%t.dir/{base}""#
        );
        staged_args.push(format!(r#""%t.dir/{base}""#));
    }
    let mut flag_segment = String::new();
    for flag in extra_flags {
        let _ = write!(flag_segment, r#" "{flag}""#);
    }
    let exe_stem = sanitize_corptest_stem(name);
    let joined_units = staged_args.join(" ");
    let _ = writeln!(
        out,
        r#"# RUN: "%olang" -I "%t.dir"{flag_segment} {joined_units} -o "%t.dir/{exe_stem}.exe""#
    );
    let _ = writeln!(out, r#"# RUN: "%t.dir/{exe_stem}.exe""#);
    out
}

/// Renders a `.corptest` LIT wrapper building a `.cmxa` archive with `-no-alias-deps` and optional `-open`.
///
/// # Arguments
/// * `archive_stem` - Output `<archive_stem>.cmxa` stem.
/// * `open_wrapper` - Optional wrapper module name opened via `-open <Wrapper>`.
/// * `units` - Ordered upstream-relative `.mli` and `.ml` units.
///
/// # Returns
/// `# RUN:` LIT wrapper script text.
fn render_wrapped_library_corptest(
    archive_stem: &str,
    open_wrapper: Option<&str>,
    units: &[String],
) -> String {
    let mut out = String::new();
    let _ = writeln!(out, r#"# RUN: rm -rf "%t.dir" && mkdir -p "%t.dir""#);
    let mut staged_args = Vec::with_capacity(units.len());
    let mut mod_names: Vec<String> = Vec::new();
    for rel_u in units {
        let base = unit_basename(rel_u);
        let _ = writeln!(
            out,
            r#"# RUN: cp "%suite_upstream/{rel_u}" "%t.dir/{base}""#
        );
        staged_args.push(format!(r#""%t.dir/{base}""#));
        if let Some(mod_name) = ocaml_module_name_of_basename(base)
            && !mod_names.contains(&mod_name)
        {
            mod_names.push(mod_name);
        }
    }
    let joined_units = staged_args.join(" ");
    let clean_stem = sanitize_corptest_stem(archive_stem);
    if let Some(wrapper_mod) = open_wrapper {
        let wrapper_lower = wrapper_mod.to_ascii_lowercase();
        let mut alias_src = String::from("(** Generated library alias map. *)");
        for mod_name in &mod_names {
            let _ = write!(alias_src, r"\nmodule {mod_name} = {mod_name}");
        }
        let _ = writeln!(
            out,
            r#"# RUN: printf '%b\n' '{alias_src}' > "%t.dir/{wrapper_lower}.ml""#
        );
        let _ = writeln!(
            out,
            r#"# RUN: "%olang" -I "%t.dir" -no-alias-deps -c "%t.dir/{wrapper_lower}.ml" -o "%t.dir/{wrapper_lower}.o""#
        );
        let _ = writeln!(
            out,
            r#"# RUN: "%olang" -I "%t.dir" -no-alias-deps -open {wrapper_mod} -a "%t.dir/{wrapper_lower}.o" {joined_units} -o "%t.dir/{clean_stem}.cmxa""#
        );
    } else {
        let _ = writeln!(
            out,
            r#"# RUN: "%olang" -I "%t.dir" -no-alias-deps -a {joined_units} -o "%t.dir/{clean_stem}.cmxa""#
        );
    }
    out
}

/// Renders a `.corptest` LIT wrapper staging `--install-opam-aliases` and invoking `dune build`.
///
/// # Arguments
/// * `package_dir` - Upstream-relative directory (`"."` for suite root).
/// * `dune_target` - Target artifact or alias passed to `dune build`.
///
/// # Returns
/// `# RUN:` LIT wrapper script text.
fn render_dune_package_corptest(package_dir: &str, dune_target: &str) -> String {
    let root_path = if package_dir == "." {
        String::from("%suite_upstream")
    } else {
        format!("%suite_upstream/{package_dir}")
    };
    let mut out = String::new();
    let _ = writeln!(
        out,
        r#"# RUN: rm -rf "%t.dir" && mkdir -p "%t.dir/switch/bin""#
    );
    let _ = writeln!(
        out,
        r#"# RUN: "%olang" --install-opam-aliases "%t.dir/switch/bin""#
    );
    let _ = writeln!(
        out,
        r#"# RUN: "%python" -c "import os,shutil,subprocess,sys; sw,rt,bd,tg=sys.argv[1:5]; env=dict(os.environ,PATH=sw+os.pathsep+os.environ.get('PATH','')); d=shutil.which('dune'); oc=os.path.join(sw,'ocamlopt.opt'+('.exe' if os.name=='nt' else '')); sys.exit(subprocess.call([d,'build','--root',rt,'--build-dir',bd,tg] if d else [oc,'-config'],env=env))" "%t.dir/switch/bin" "{root_path}" "%t.dir/_build" "{dune_target}""#
    );
    out
}

/// Validated specification of a single pinned external permissive OCaml 5 corpus suite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusEntrySpec {
    /// Suite short name (`"multicoretests"`, `"sandmark"`, etc.).
    pub name: NonEmptyText,
    /// Validated `https://` GitHub tarball URL.
    pub archive_url: ArchiveUrl,
    /// Pinned 40-character commit revision.
    pub revision: GitCommitRevision,
    /// Expected SHA-256 digest of the `.tar.gz` archive.
    pub expected_sha256: Sha256Digest,
    /// Expected permissive [`SpdxLicenseId`].
    pub expected_spdx: SpdxLicenseId,
    /// Glob patterns selecting `.ml` files within the suite.
    pub include_globs: Vec<String>,
    /// Classification tags.
    pub tags: Vec<String>,
    /// Configured multi-module executable, `.cmxa` archive, and `dune build` package targets.
    pub packages: Vec<CorpusPackageTarget>,
}

/// Validated `corpus/manifest.toml` lockfile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusManifest {
    /// Allowlisted permissive SPDX identifiers.
    pub allowed_spdx: Vec<SpdxLicenseId>,
    /// Pinned external corpus suite specifications.
    pub suites: Vec<CorpusEntrySpec>,
}

impl CorpusManifest {
    /// Parses and validates `corpus/manifest.toml` text into strongly typed domain structs.
    ///
    /// # Arguments
    /// * `manifest_path` - Path to `manifest.toml` for error reporting.
    /// * `toml_text` - Raw UTF-8 TOML text.
    ///
    /// # Returns
    /// Validated [`CorpusManifest`].
    ///
    /// # Errors
    /// Returns [`OlangError::ManifestParse`], [`OlangError::InvalidDomainValue`], or [`OlangError::CorpusDisallowedLicense`].
    pub fn parse_toml(manifest_path: &Path, toml_text: &str) -> OlangResult<Self> {
        let raw: RawManifest =
            toml::from_str(toml_text).map_err(|err| OlangError::ManifestParse {
                path: manifest_path.to_path_buf(),
                message: err.to_string(),
            })?;

        let mut allowed_spdx = Vec::with_capacity(raw.allowed_spdx.len());
        for spdx_str in &raw.allowed_spdx {
            allowed_spdx.push(SpdxLicenseId::parse_spdx(spdx_str)?);
        }

        let mut suites = Vec::with_capacity(raw.suite.len());
        for item in raw.suite {
            let name = NonEmptyText::new(item.name)?;
            let revision = GitCommitRevision::parse_hex(&item.rev)?;
            let url_str = format!(
                "{}/archive/{}.tar.gz",
                item.repo.trim_end_matches('/'),
                revision.to_hex_string()
            );
            let archive_url = ArchiveUrl::parse(&url_str)?;
            let expected_sha256 = Sha256Digest::parse_hex(&item.sha256)?;
            let expected_spdx = SpdxLicenseId::parse_spdx(&item.expected_spdx)?;
            if !allowed_spdx.contains(&expected_spdx) {
                return Err(OlangError::CorpusDisallowedLicense {
                    suite: name.as_str().to_owned(),
                    detected: expected_spdx.as_spdx_str().to_owned(),
                    allowed_summary: format_allowed_list(&allowed_spdx),
                });
            }
            let mut packages = Vec::with_capacity(item.packages.len());
            for raw_pkg in item.packages {
                packages.push(CorpusPackageTarget::from_raw(raw_pkg)?);
            }
            suites.push(CorpusEntrySpec {
                name,
                archive_url,
                revision,
                expected_sha256,
                expected_spdx,
                include_globs: item.include_globs,
                tags: item.tags,
                packages,
            });
        }

        Ok(Self {
            allowed_spdx,
            suites,
        })
    }
}

/// Formats a slice of [`SpdxLicenseId`] values as a comma-separated string.
///
/// # Arguments
/// * `allowed` - Slice of allowlisted SPDX identifiers.
///
/// # Returns
/// Comma-separated SPDX string.
fn format_allowed_list(allowed: &[SpdxLicenseId]) -> String {
    allowed
        .iter()
        .map(|id| id.as_spdx_str())
        .collect::<Vec<_>>()
        .join(", ")
}

/// Matches a byte slice against a single-segment wildcard pattern supporting `*`.
///
/// # Arguments
/// * `pat` - Pattern bytes within one path segment.
/// * `text` - Candidate filename/segment bytes.
///
/// # Returns
/// `true` if `pat` matches `text` completely.
fn match_segment_wildcard(pat: &[u8], text: &[u8]) -> bool {
    let Some((&pb, rest_p)) = pat.split_first() else {
        return text.is_empty();
    };
    if pb == b'*' {
        return match_segment_wildcard(rest_p, text)
            || text
                .split_first()
                .is_some_and(|(_, rest_t)| match_segment_wildcard(pat, rest_t));
    }
    let Some((&tb, rest_t)) = text.split_first() else {
        return false;
    };
    pb == tb && match_segment_wildcard(rest_p, rest_t)
}

/// Recursively matches `/`-split glob segments (`**` and `*`) against path segments.
///
/// # Arguments
/// * `pat` - Remaining glob pattern segments.
/// * `path` - Remaining relative path segments.
///
/// # Returns
/// `true` if `pat` matches `path`.
fn match_glob_segments(pat: &[&str], path: &[&str]) -> bool {
    let Some((&head_pat, rest_pat)) = pat.split_first() else {
        return path.is_empty();
    };
    if head_pat == "**" {
        return match_glob_segments(rest_pat, path)
            || path
                .split_first()
                .is_some_and(|(_, rest_path)| match_glob_segments(pat, rest_path));
    }
    let Some((&head_path, rest_path)) = path.split_first() else {
        return false;
    };
    match_segment_wildcard(head_pat.as_bytes(), head_path.as_bytes())
        && match_glob_segments(rest_pat, rest_path)
}

/// Matches a forward-slash upstream-relative path against a corpus `include_globs` pattern.
///
/// Supports literal path segments, single-segment `*` wildcards (e.g. `test/*.ml`), and
/// multi-directory `**` wildcards (e.g. `src/**/*.ml`).
///
/// # Arguments
/// * `pattern` - Glob pattern from `corpus/manifest.toml`.
/// * `rel_path` - Forward-slash path relative to `<suite>/upstream/`.
///
/// # Returns
/// `true` when `rel_path` matches `pattern`.
#[must_use]
pub fn matches_corpus_glob(pattern: &str, rel_path: &str) -> bool {
    let glob_parts: Vec<&str> = pattern.split('/').filter(|s| !s.is_empty()).collect();
    let rel_parts: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty()).collect();
    match_glob_segments(&glob_parts, &rel_parts)
}

/// Formats `full` relative to `base` using forward slashes (`/`).
///
/// # Arguments
/// * `base` - Ancestor directory path.
/// * `full` - Descendant file path inside `base`.
///
/// # Returns
/// Forward-slash relative path string.
fn relative_slash_path(base: &Path, full: &Path) -> String {
    let base_count = base.components().count();
    full.components()
        .skip(base_count)
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}

/// Builds a deterministic `.corptest` wrapper filename from an upstream-relative `.ml` path.
///
/// # Arguments
/// * `rel_path` - Forward-slash `.ml` path relative to `<suite>/upstream/`.
///
/// # Returns
/// Sanitized `run_<stem>.corptest` filename.
fn wrapper_corptest_filename(rel_path: &str) -> String {
    let sanitized = sanitize_corptest_stem(rel_path.trim_end_matches(".ml"));
    format!("run_{sanitized}.corptest")
}

/// Resolves the host `tar` / `tar.exe` executable from `PATH`, `SystemRoot\System32`, or `/usr/bin`.
///
/// Falls back to `"tar"` when no candidate path exists in `fs` (such as hermetic virtual filesystems).
///
/// # Arguments
/// * `path_var` - Optional `PATH` environment variable value.
/// * `system_root` - Optional Windows `SystemRoot` environment variable value.
/// * `fs` - [`FsPort`] used to probe candidate executable paths.
///
/// # Returns
/// Resolved [`PathBuf`] to `tar` or `tar.exe` (or `"tar"` fallback).
#[must_use]
pub fn resolve_tar_binary(
    path_var: Option<&OsStr>,
    system_root: Option<&OsStr>,
    fs: &dyn FsPort,
) -> PathBuf {
    let mut dirs: Vec<PathBuf> =
        path_var.map_or_else(Vec::new, |raw| std::env::split_paths(raw).collect());
    if let Some(sys_root) = system_root {
        dirs.push(Path::new(sys_root).join("System32"));
    }
    dirs.push(PathBuf::from("/usr/bin"));

    for dir in dirs {
        for name in ["tar", "tar.exe"] {
            let candidate = dir.join(name);
            if fs.exists(&candidate) {
                return candidate;
            }
        }
    }
    PathBuf::from("tar")
}

/// Derives the sibling `olang` (or `olang.exe`) compiler driver path from `olang_test_bin`.
///
/// # Arguments
/// * `olang_test_bin` - Path to the `olang-test` or `olang-test.exe` executable.
///
/// # Returns
/// Sibling `olang.exe` path when `olang_test_bin` carries an `.exe` suffix, otherwise `olang`.
#[must_use]
pub fn sibling_olang_binary(olang_test_bin: &Path) -> PathBuf {
    let is_exe = olang_test_bin
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("exe"));
    if is_exe {
        olang_test_bin.with_file_name("olang.exe")
    } else {
        olang_test_bin.with_file_name("olang")
    }
}

/// Classifies upstream `LICENSE` / `UNLICENSE` file text into an allowlisted [`SpdxLicenseId`].
///
/// # Arguments
/// * `text` - Full UTF-8 contents of the upstream license file.
///
/// # Returns
/// `Some(SpdxLicenseId)` if unambiguously recognized as a permissive license, or `None` otherwise.
#[must_use]
pub fn classify_license_text(text: &str) -> Option<SpdxLicenseId> {
    let lower = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    if lower.contains("lesser general public license")
        || lower.contains("gnu general public license")
        || lower.contains("q public license")
        || lower.contains("attribution-sharealike")
    {
        return None;
    }
    if lower.contains("llvm exceptions to the apache 2.0 license") {
        Some(SpdxLicenseId::Apache2WithLlvmException)
    } else if lower.contains("apache license") && lower.contains("version 2.0") {
        Some(SpdxLicenseId::Apache2)
    } else if lower.contains("free and unencumbered software released into the public domain") {
        Some(SpdxLicenseId::Unlicense)
    } else if lower.contains("permission to use, copy, modify, and/or distribute this software")
        || lower.contains("permission to use, copy, modify, and distribute this software")
    {
        if lower.contains("without fee is hereby granted") && !lower.contains("copyright notice") {
            Some(SpdxLicenseId::ZeroBsd)
        } else {
            Some(SpdxLicenseId::Isc)
        }
    } else if lower.contains("permission is hereby granted, free of charge") {
        Some(SpdxLicenseId::Mit)
    } else if lower.contains("redistributions in binary form") {
        if lower.contains("neither the name") {
            Some(SpdxLicenseId::Bsd3Clause)
        } else {
            Some(SpdxLicenseId::Bsd2Clause)
        }
    } else if lower.contains("cc0 1.0 universal") {
        Some(SpdxLicenseId::Cc0_1_0)
    } else {
        None
    }
}

/// Downloaded `.tar.gz` payload parameterized by verification typestate (`Unverified` or `Sha256Verified`).
#[derive(Debug)]
pub struct DownloadedArchive<'a, State> {
    /// Borrowed suite specification.
    spec: &'a CorpusEntrySpec,
    /// Raw `.tar.gz` bytes.
    bytes: Vec<u8>,
    /// Typestate marker.
    _state: PhantomData<State>,
}

impl CorpusEntrySpec {
    /// Downloads the pinned `.tar.gz` archive into an [`Unverified`] typestate container.
    ///
    /// # Arguments
    /// * `http` - [`HttpArchivePort`] implementation.
    ///
    /// # Returns
    /// [`DownloadedArchive<Unverified>`] holding the raw tarball bytes.
    ///
    /// # Errors
    /// Returns an [`OlangError`] if the HTTPS download fails.
    pub fn fetch<'a>(
        &'a self,
        http: &dyn HttpArchivePort,
    ) -> OlangResult<DownloadedArchive<'a, Unverified>> {
        let bytes = http.download_bytes(&self.archive_url)?;
        Ok(DownloadedArchive {
            spec: self,
            bytes,
            _state: PhantomData,
        })
    }
}

impl<'a> DownloadedArchive<'a, Unverified> {
    /// Computes SHA-256 over the downloaded bytes and transitions to [`Sha256Verified`] on match.
    ///
    /// # Returns
    /// [`DownloadedArchive<Sha256Verified>`].
    ///
    /// # Errors
    /// Returns [`OlangError::CorpusChecksumMismatch`] if the digest differs from `expected_sha256`.
    pub fn verify_sha256(self) -> OlangResult<DownloadedArchive<'a, Sha256Verified>> {
        let hash_arr: [u8; 32] = Sha256::digest(&self.bytes).into();
        let actual = Sha256Digest::from_bytes(hash_arr);
        if actual != self.spec.expected_sha256 {
            return Err(OlangError::CorpusChecksumMismatch {
                suite: self.spec.name.as_str().to_owned(),
                expected_hex: self.spec.expected_sha256.to_hex_string(),
                actual_hex: actual.to_hex_string(),
            });
        }
        Ok(DownloadedArchive {
            spec: self.spec,
            bytes: self.bytes,
            _state: PhantomData,
        })
    }
}

/// Extracted and SPDX-audited external corpus directory parameterized by [`SpdxVerified`].
#[derive(Debug)]
pub struct AuditedSuite<'a, State> {
    /// Borrowed suite specification.
    spec: &'a CorpusEntrySpec,
    /// Directory containing extracted upstream files.
    extracted_dir: PathBuf,
    /// Count of `.ml` files discovered in the extracted archive.
    ml_file_count: usize,
    /// Sorted upstream-relative `.ml` paths matching `spec.include_globs`.
    matched_ml_files: Vec<String>,
    /// Typestate marker.
    _state: PhantomData<State>,
}

/// Summary metadata for a fully staged external corpus suite in `target/corpus/<suite>/`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagedSuite {
    /// Suite name.
    pub name: String,
    /// Staged directory path under `target/corpus/`.
    pub suite_dir: PathBuf,
    /// Verified SPDX identifier.
    pub verified_spdx: SpdxLicenseId,
    /// Number of `.ml` files discovered in the suite.
    pub ml_file_count: usize,
    /// Total number of `.corptest` wrappers generated across `include_globs` and `packages`.
    pub staged_wrapper_count: usize,
}

impl<'a> DownloadedArchive<'a, Sha256Verified> {
    /// Extracts the verified tarball and audits its root `LICENSE*`/`UNLICENSE*` file against `allowed`.
    ///
    /// # Arguments
    /// * `corpus_root` - Out-of-tree staging root (`<repo>/target/corpus`).
    /// * `allowed` - Allowlisted [`SpdxLicenseId`] slice from `manifest.toml`.
    /// * `fs` - [`FsPort`] implementation.
    /// * `runner` - [`ProcessPort`] used to invoke `tar -xzf`.
    ///
    /// # Returns
    /// [`AuditedSuite<SpdxVerified>`] on clean license match.
    ///
    /// # Errors
    /// Returns [`OlangError::CorpusDisallowedLicense`], [`OlangError::ProcessNonZeroExit`], or [`OlangError::Io`].
    pub fn extract_and_verify_spdx(
        self,
        corpus_root: &Path,
        allowed: &[SpdxLicenseId],
        fs: &dyn FsPort,
        runner: &dyn ProcessPort,
    ) -> OlangResult<AuditedSuite<'a, SpdxVerified>> {
        let suite_dir = corpus_root.join(self.spec.name.as_str());
        let src_dir = suite_dir.join("upstream");
        fs.create_dir_all(&src_dir)?;

        let tarball_path = suite_dir.join("archive.tar.gz");
        fs.write_bytes(&tarball_path, &self.bytes)?;

        let path_var = std::env::var_os("PATH");
        let system_root = std::env::var_os("SystemRoot");
        let tar_bin = resolve_tar_binary(path_var.as_deref(), system_root.as_deref(), fs);
        let mut tar_env = BTreeMap::new();
        merge_essential_host_env(&mut tar_env);

        let tar_spec = CommandSpec {
            binary: tar_bin.clone(),
            args: vec![
                OsString::from("-xzf"),
                tarball_path.into_os_string(),
                OsString::from("-C"),
                src_dir.clone().into_os_string(),
                OsString::from("--strip-components=1"),
            ],
            working_dir: None,
            env: tar_env,
            timeout: TimeoutMillis::ONE_HUNDRED_TWENTY_SECONDS,
        };
        let tar_out = runner.run_command(&tar_spec)?;
        if !tar_out.exit_code.is_success() {
            return Err(OlangError::ProcessNonZeroExit {
                binary: tar_bin,
                exit_code: tar_out.exit_code.raw_code(),
                stderr: tar_out.stderr_utf8()?,
            });
        }

        let extracted_files = fs.list_files_recursive(&src_dir)?;
        let license_path = extracted_files
            .iter()
            .find(|p| {
                p.parent() == Some(src_dir.as_path())
                    && p.file_name().and_then(|n| n.to_str()).is_some_and(|name| {
                        let up = name.to_ascii_uppercase();
                        up.starts_with("LICENSE")
                            || up.starts_with("UNLICENSE")
                            || up.starts_with("COPYING")
                    })
            })
            .ok_or_else(|| OlangError::CorpusDisallowedLicense {
                suite: self.spec.name.as_str().to_owned(),
                detected: String::from("<missing LICENSE file>"),
                allowed_summary: format_allowed_list(allowed),
            })?;

        let license_text = fs.read_to_string(license_path)?;
        let Some(detected) = classify_license_text(&license_text) else {
            let _ = fs.remove_dir_all(&suite_dir);
            return Err(OlangError::CorpusDisallowedLicense {
                suite: self.spec.name.as_str().to_owned(),
                detected: String::from("<unrecognized or copyleft license>"),
                allowed_summary: format_allowed_list(allowed),
            });
        };

        if !allowed.contains(&detected) || detected != self.spec.expected_spdx {
            let _ = fs.remove_dir_all(&suite_dir);
            return Err(OlangError::CorpusDisallowedLicense {
                suite: self.spec.name.as_str().to_owned(),
                detected: detected.as_spdx_str().to_owned(),
                allowed_summary: format_allowed_list(allowed),
            });
        }

        let (ml_file_count, matched_ml_files) =
            collect_matching_ml_files(&src_dir, &extracted_files, &self.spec.include_globs);

        Ok(AuditedSuite {
            spec: self.spec,
            extracted_dir: suite_dir,
            ml_file_count,
            matched_ml_files,
            _state: PhantomData,
        })
    }
}

/// Counts all `.ml` files under `src_dir` and collects sorted relative paths matching `include_globs`.
///
/// # Arguments
/// * `src_dir` - Extracted upstream archive root directory.
/// * `extracted_files` - Recursive file listing under `src_dir`.
/// * `include_globs` - Suite glob patterns from `manifest.toml`.
///
/// # Returns
/// Pair `(ml_file_count, matched_ml_files)`.
fn collect_matching_ml_files(
    src_dir: &Path,
    extracted_files: &[PathBuf],
    include_globs: &[String],
) -> (usize, Vec<String>) {
    let mut ml_file_count: usize = 0;
    let mut matched_ml_files = Vec::new();
    for path in extracted_files {
        if path.extension().and_then(|e| e.to_str()) == Some("ml") {
            ml_file_count = ml_file_count.saturating_add(1);
            let rel_str = relative_slash_path(src_dir, path);
            if include_globs
                .iter()
                .any(|pat| matches_corpus_glob(pat, &rel_str))
            {
                matched_ml_files.push(rel_str);
            }
        }
    }
    matched_ml_files.sort();
    (ml_file_count, matched_ml_files)
}

/// Writes `target/corpus/lit.cfg.py` configuring `%olang_test`, `%olang`, and `%corpus_root`.
///
/// # Arguments
/// * `corpus_root` - Out-of-tree staging root (`<repo>/target/corpus`).
/// * `olang_test_bin` - Path to `olang-test` embedded into `target/corpus/lit.cfg.py`.
/// * `fs` - [`FsPort`] implementation.
///
/// # Errors
/// Returns [`OlangError::Io`] if writing `target/corpus/lit.cfg.py` fails.
fn write_corpus_root_lit_cfg(
    corpus_root: &Path,
    olang_test_bin: &Path,
    fs: &dyn FsPort,
) -> OlangResult<()> {
    let olang_bin = sibling_olang_binary(olang_test_bin);
    let mut lit_cfg = String::new();
    let _ = writeln!(
        lit_cfg,
        r#""""Generated llvm-lit config for staged permissive corpora.""""#
    );
    let _ = writeln!(lit_cfg, "import os");
    let _ = writeln!(lit_cfg, "import sys");
    let _ = writeln!(lit_cfg, "import lit.formats");
    let _ = writeln!(lit_cfg, r#"config.name = "olang-corpus""#);
    let _ = writeln!(lit_cfg, "config.test_format = lit.formats.ShTest(False)");
    let _ = writeln!(lit_cfg, r#"config.suffixes = [".corptest"]"#);
    let _ = writeln!(
        lit_cfg,
        r#"config.excludes = ["upstream", "lit.cfg.py", "lit.local.cfg"]"#
    );
    let _ = writeln!(
        lit_cfg,
        r#"config.test_source_root = r"{}""#,
        corpus_root.display()
    );
    let _ = writeln!(
        lit_cfg,
        r#"config.test_exec_root = r"{}""#,
        corpus_root.join("lit_exec").display()
    );
    let _ = writeln!(
        lit_cfg,
        r#"for env_key in ("PATH", "HOME", "TMPDIR", "SDKROOT", "DEVELOPER_DIR", "SystemRoot", "WINDIR", "SystemDrive", "COMSPEC", "PATHEXT", "TEMP", "TMP", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "INCLUDE", "LIB", "LIBPATH", "VCINSTALLDIR", "VCToolsInstallDir", "WindowsSdkDir", "WindowsSDKVersion", "UniversalCRTSdkDir", "UCRTVersion", "MLIR_SYS_230_PREFIX", "TABLEGEN_230_PREFIX", "LIBCLANG_PATH"):"#
    );
    let _ = writeln!(lit_cfg, "    env_val = os.environ.get(env_key)");
    let _ = writeln!(lit_cfg, "    if env_val is not None:");
    let _ = writeln!(lit_cfg, "        config.environment[env_key] = env_val");
    let _ = writeln!(
        lit_cfg,
        r#"config.substitutions.append(("%python", sys.executable))"#
    );
    let _ = writeln!(
        lit_cfg,
        r#"config.substitutions.append(("%olang_test", r"{}"))"#,
        olang_test_bin.display()
    );
    let _ = writeln!(
        lit_cfg,
        r#"config.substitutions.append(("%olang", r"{}"))"#,
        olang_bin.display()
    );
    let _ = writeln!(
        lit_cfg,
        r#"config.substitutions.append(("%corpus_root", r"{}"))"#,
        corpus_root.display()
    );
    fs.write_bytes(&corpus_root.join("lit.cfg.py"), lit_cfg.as_bytes())
}

impl AuditedSuite<'_, SpdxVerified> {
    /// Writes `PROVENANCE.txt`, per-suite `lit.local.cfg`, `.corptest` wrappers (both `include_globs`
    /// and multi-module / `.cmxa` / `dune` `packages`), and `target/corpus/lit.cfg.py`.
    ///
    /// # Arguments
    /// * `corpus_root` - Out-of-tree staging root (`<repo>/target/corpus`).
    /// * `olang_test_bin` - Path to `olang-test` embedded into `target/corpus/lit.cfg.py`.
    /// * `fs` - [`FsPort`] implementation.
    ///
    /// # Returns
    /// Completed [`StagedSuite`] metadata.
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if writing provenance or LIT config files fails.
    pub fn stage_lit_suite(
        self,
        corpus_root: &Path,
        olang_test_bin: &Path,
        fs: &dyn FsPort,
    ) -> OlangResult<StagedSuite> {
        let package_count = self.spec.packages.len();
        let staged_wrapper_count = self.matched_ml_files.len().saturating_add(package_count);
        let mut prov = String::new();
        let _ = writeln!(prov, "suite={}", self.spec.name.as_str());
        let _ = writeln!(prov, "rev={}", self.spec.revision.to_hex_string());
        let _ = writeln!(prov, "sha256={}", self.spec.expected_sha256.to_hex_string());
        let _ = writeln!(prov, "spdx={}", self.spec.expected_spdx.as_spdx_str());
        let _ = writeln!(prov, "ml_files={}", self.ml_file_count);
        let _ = writeln!(prov, "staged_packages={package_count}");
        let _ = writeln!(prov, "staged_wrappers={staged_wrapper_count}");
        fs.write_bytes(&self.extracted_dir.join("PROVENANCE.txt"), prov.as_bytes())?;

        let mut lit_test = String::new();
        let _ = writeln!(
            lit_test,
            "# RUN: \"%olang_test\" corpus verify --corpus-root \"%corpus_root\" --suite {}",
            self.spec.name.as_str()
        );
        fs.write_bytes(
            &self.extracted_dir.join("verify_provenance.corptest"),
            lit_test.as_bytes(),
        )?;

        let mut local_cfg = String::new();
        let _ = writeln!(
            local_cfg,
            r#""""Generated per-suite llvm-lit local config for staged permissive corpus.""""#
        );
        let _ = writeln!(local_cfg, r#"config.excludes.add("upstream")"#);
        let _ = writeln!(local_cfg, r#"config.excludes.add("lit.local.cfg")"#);
        let _ = writeln!(
            local_cfg,
            r#"config.substitutions.append(("%suite_upstream", r"{}"))"#,
            self.extracted_dir.join("upstream").display()
        );
        fs.write_bytes(
            &self.extracted_dir.join("lit.local.cfg"),
            local_cfg.as_bytes(),
        )?;

        for rel_ml in &self.matched_ml_files {
            let mut wrapper = String::new();
            let _ = writeln!(
                wrapper,
                "# RUN: \"%olang_test\" diff-oracle --mode compare --olang-bin \"%olang\" \"%suite_upstream/{rel_ml}\""
            );
            let wrapper_name = wrapper_corptest_filename(rel_ml);
            fs.write_bytes(&self.extracted_dir.join(wrapper_name), wrapper.as_bytes())?;
        }

        for pkg in &self.spec.packages {
            let pkg_wrapper = pkg.render_corptest_wrapper();
            let pkg_filename = pkg.wrapper_filename();
            fs.write_bytes(
                &self.extracted_dir.join(pkg_filename),
                pkg_wrapper.as_bytes(),
            )?;
        }

        write_corpus_root_lit_cfg(corpus_root, olang_test_bin, fs)?;

        Ok(StagedSuite {
            name: self.spec.name.as_str().to_owned(),
            suite_dir: self.extracted_dir,
            verified_spdx: self.spec.expected_spdx,
            ml_file_count: self.ml_file_count,
            staged_wrapper_count,
        })
    }
}

/// Verifies an already-staged suite's `PROVENANCE.txt` against `manifest.toml` expectations.
///
/// # Arguments
/// * `manifest` - Parsed [`CorpusManifest`].
/// * `corpus_root` - Path to `target/corpus`.
/// * `suite_filter` - Optional single suite name (`--suite <name>`).
/// * `fs` - [`FsPort`] implementation.
///
/// # Returns
/// Number of staged suites verified.
///
/// # Errors
/// Returns [`OlangError::ProvenanceViolation`] or [`OlangError::Io`] if provenance is missing or mismatched.
pub fn verify_staged_corpora(
    manifest: &CorpusManifest,
    corpus_root: &Path,
    suite_filter: Option<&str>,
    fs: &dyn FsPort,
) -> OlangResult<usize> {
    let mut verified: usize = 0;
    for spec in &manifest.suites {
        if let Some(target) = suite_filter
            && spec.name.as_str() != target
        {
            continue;
        }
        let prov_path = corpus_root.join(spec.name.as_str()).join("PROVENANCE.txt");
        let content =
            fs.read_to_string(&prov_path)
                .map_err(|_| OlangError::ProvenanceViolation {
                    path: prov_path.clone(),
                    reason: format!(
                        "staged provenance missing for suite '{}'",
                        spec.name.as_str()
                    ),
                })?;
        let expected_sha_line = format!("sha256={}", spec.expected_sha256.to_hex_string());
        let expected_spdx_line = format!("spdx={}", spec.expected_spdx.as_spdx_str());
        if !content.lines().any(|l| l == expected_sha_line)
            || !content.lines().any(|l| l == expected_spdx_line)
        {
            return Err(OlangError::ProvenanceViolation {
                path: prov_path,
                reason: String::from("staged PROVENANCE.txt did not match manifest lockfile"),
            });
        }
        verified = verified.saturating_add(1);
    }
    if verified == 0 {
        return Err(OlangError::CliUsage {
            tool: "corpus verify",
            message: String::from("no matching suite found in manifest"),
        });
    }
    Ok(verified)
}
