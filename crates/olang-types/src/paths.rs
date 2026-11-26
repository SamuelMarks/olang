// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Validated text and filesystem path newtypes enforcing extension and non-emptiness invariants.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};

/// Guaranteed non-whitespace-empty UTF-8 string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NonEmptyText(String);

impl NonEmptyText {
    /// Validates that `raw` contains at least one non-whitespace character.
    ///
    /// # Arguments
    /// * `raw` - Candidate string to validate.
    ///
    /// # Returns
    /// A validated [`NonEmptyText`] wrapper.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw.trim().is_empty()`.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let owned = raw.into();
        if owned.trim().is_empty() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "NonEmptyText",
                rejected_value: owned,
                constraint: "must contain at least one non-whitespace character",
            });
        }
        Ok(Self(owned))
    }

    /// Borrows the underlying validated string slice.
    ///
    /// # Returns
    /// Borrowed `&str` guaranteed not to be blank.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Validated path to an OCaml implementation source file ending in `.ml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcamlSourcePath(PathBuf);

impl OcamlSourcePath {
    /// Validates that `path` ends with the `.ml` file extension.
    ///
    /// # Arguments
    /// * `path` - Candidate filesystem path.
    ///
    /// # Returns
    /// A validated [`OcamlSourcePath`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if the extension is not `"ml"`.
    pub fn new(path: impl Into<PathBuf>) -> OlangResult<Self> {
        let buf = path.into();
        if buf.extension().and_then(|ext| ext.to_str()) == Some("ml") {
            Ok(Self(buf))
        } else {
            Err(OlangError::InvalidDomainValue {
                type_name: "OcamlSourcePath",
                rejected_value: buf.display().to_string(),
                constraint: "path must end with .ml extension",
            })
        }
    }

    /// Borrows the underlying [`Path`].
    ///
    /// # Returns
    /// Reference to the `.ml` path.
    #[must_use]
    pub fn as_path(&self) -> &Path {
        &self.0
    }
}

/// Validated path to an OCaml interface file ending in `.mli`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OcamlInterfacePath(PathBuf);

impl OcamlInterfacePath {
    /// Validates that `path` ends with the `.mli` file extension.
    ///
    /// # Arguments
    /// * `path` - Candidate filesystem path.
    ///
    /// # Returns
    /// A validated [`OcamlInterfacePath`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if the extension is not `"mli"`.
    pub fn new(path: impl Into<PathBuf>) -> OlangResult<Self> {
        let buf = path.into();
        if buf.extension().and_then(|ext| ext.to_str()) == Some("mli") {
            Ok(Self(buf))
        } else {
            Err(OlangError::InvalidDomainValue {
                type_name: "OcamlInterfacePath",
                rejected_value: buf.display().to_string(),
                constraint: "path must end with .mli extension",
            })
        }
    }

    /// Borrows the underlying [`Path`].
    ///
    /// # Returns
    /// Reference to the `.mli` path.
    #[must_use]
    pub fn as_path(&self) -> &Path {
        &self.0
    }
}

/// Validated path to an MLIR or IRDL file ending in `.mlir`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MlirSourcePath(PathBuf);

impl MlirSourcePath {
    /// Validates that `path` ends with the `.mlir` file extension (including `.irdl.mlir`).
    ///
    /// # Arguments
    /// * `path` - Candidate filesystem path.
    ///
    /// # Returns
    /// A validated [`MlirSourcePath`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if the extension is not `"mlir"`.
    pub fn new(path: impl Into<PathBuf>) -> OlangResult<Self> {
        let buf = path.into();
        if buf.extension().and_then(|ext| ext.to_str()) == Some("mlir") {
            Ok(Self(buf))
        } else {
            Err(OlangError::InvalidDomainValue {
                type_name: "MlirSourcePath",
                rejected_value: buf.display().to_string(),
                constraint: "path must end with .mlir extension",
            })
        }
    }

    /// Borrows the underlying [`Path`].
    ///
    /// # Returns
    /// Reference to the `.mlir` path.
    #[must_use]
    pub fn as_path(&self) -> &Path {
        &self.0
    }
}

/// Validated relative path to a clean-room specification Markdown file (`specs/<name>.md`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecDocPath(PathBuf);

impl SpecDocPath {
    /// Validates that `rel_path` starts with `specs/` and ends with `.md`.
    ///
    /// # Arguments
    /// * `rel_path` - Relative specification document path such as `"specs/06-effects-and-fibers.md"`.
    ///
    /// # Returns
    /// A validated [`SpecDocPath`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `rel_path` is outside `specs/` or not `.md`.
    pub fn parse(rel_path: &str) -> OlangResult<Self> {
        let has_prefix = rel_path.starts_with("specs/");
        let has_suffix = Path::new(rel_path)
            .extension()
            .and_then(|ext| ext.to_str())
            == Some("md");
        if has_prefix && has_suffix {
            Ok(Self(PathBuf::from(rel_path)))
        } else {
            Err(OlangError::InvalidDomainValue {
                type_name: "SpecDocPath",
                rejected_value: rel_path.to_owned(),
                constraint: "must have format specs/<name>.md",
            })
        }
    }

    /// Borrows the relative [`Path`] to the specification document.
    ///
    /// # Returns
    /// Relative path under `specs/`.
    #[must_use]
    pub fn as_path(&self) -> &Path {
        &self.0
    }
}

/// Clean-room specification citation pairing a [`SpecDocPath`] with a non-empty `#anchor`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecCitation {
    /// Target specification Markdown document.
    doc_path: SpecDocPath,
    /// Markdown heading anchor slug (without leading `#`).
    anchor: NonEmptyText,
}

impl SpecCitation {
    /// Parses a `specs/<name>.md#<anchor>` citation string.
    ///
    /// # Arguments
    /// * `raw` - Raw citation string following `SPEC:` in a clean-room test header.
    ///
    /// # Returns
    /// Validated [`SpecCitation`] containing document path and heading slug.
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `#` is missing or either half is invalid.
    pub fn parse(raw: &str) -> OlangResult<Self> {
        let Some((doc_part, anchor_part)) = raw.trim().split_once('#') else {
            return Err(OlangError::InvalidDomainValue {
                type_name: "SpecCitation",
                rejected_value: raw.to_owned(),
                constraint: "must have format specs/<name>.md#<anchor>",
            });
        };
        let doc_path = SpecDocPath::parse(doc_part)?;
        let anchor = NonEmptyText::new(anchor_part)?;
        Ok(Self { doc_path, anchor })
    }

    /// Borrows the cited specification document path.
    ///
    /// # Returns
    /// Reference to [`SpecDocPath`].
    #[must_use]
    pub const fn doc_path(&self) -> &SpecDocPath {
        &self.doc_path
    }

    /// Borrows the cited Markdown heading slug.
    ///
    /// # Returns
    /// Anchor slug string slice.
    #[must_use]
    pub fn anchor(&self) -> &str {
        self.anchor.as_str()
    }
}

/// Validated non-empty directory path used as an isolated test execution sandbox.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SandboxDirPath(PathBuf);

impl SandboxDirPath {
    /// Validates that `dir` has a non-empty path representation.
    ///
    /// # Arguments
    /// * `dir` - Candidate sandbox directory path.
    ///
    /// # Returns
    /// A validated [`SandboxDirPath`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `dir` is empty.
    pub fn new(dir: impl Into<PathBuf>) -> OlangResult<Self> {
        let buf = dir.into();
        if buf.as_os_str().is_empty() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "SandboxDirPath",
                rejected_value: String::new(),
                constraint: "sandbox directory path must not be empty",
            });
        }
        Ok(Self(buf))
    }

    /// Constructs a [`SandboxDirPath`] from [`std::env::temp_dir`], which is guaranteed non-empty by Rust's standard library.
    ///
    /// # Returns
    /// [`SandboxDirPath`] pointing to the OS temporary directory.
    #[must_use]
    pub fn from_temp_dir() -> Self {
        Self(std::env::temp_dir())
    }

    /// Borrows the underlying sandbox [`Path`].
    ///
    /// # Returns
    /// Reference to the sandbox directory path.
    #[must_use]
    pub fn as_path(&self) -> &Path {
        &self.0
    }

    /// Constructs a validated `<self>/<prefix>_<index:04>.ml` [`OcamlSourcePath`] inside this directory.
    ///
    /// # Arguments
    /// * `prefix` - Filename stem prefix (such as `"fuzz"`).
    /// * `index` - Zero-padded numeric index.
    ///
    /// # Returns
    /// Guaranteed `.ml` [`OcamlSourcePath`] child.
    #[must_use]
    pub fn join_indexed_ml(&self, prefix: &str, index: usize) -> OcamlSourcePath {
        OcamlSourcePath(self.0.join(format!("{prefix}_{index:04}.ml")))
    }

    /// Constructs a validated `<self>/<prefix>_<index:04>` child [`SandboxDirPath`].
    ///
    /// # Arguments
    /// * `prefix` - Subdirectory stem prefix (such as `"sb"`).
    /// * `index` - Zero-padded numeric index.
    ///
    /// # Returns
    /// Guaranteed non-empty child [`SandboxDirPath`].
    #[must_use]
    pub fn join_indexed_subdir(&self, prefix: &str, index: usize) -> Self {
        Self(self.0.join(format!("{prefix}_{index:04}")))
    }
}
