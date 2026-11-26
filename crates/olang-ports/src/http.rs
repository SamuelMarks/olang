// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! HTTPS archive download port, `curl` subprocess adapter, and deterministic stub fetcher.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::Mutex;

use olang_error::{OlangError, OlangResult};
use olang_types::modes::TimeoutMillis;

use crate::process::{CommandSpec, ProcessPort};

/// Validated `https://` archive URL used for pinned permissive test corpus downloads.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ArchiveUrl(String);

impl ArchiveUrl {
    /// Validates that `raw` begins with `"https://"` and has a non-empty host/path suffix.
    ///
    /// # Arguments
    /// * `raw` - Candidate HTTPS archive URL string.
    ///
    /// # Returns
    /// Validated [`ArchiveUrl`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` does not start with `"https://"` or has no host.
    pub fn parse(raw: &str) -> OlangResult<Self> {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed.strip_prefix("https://")
            && !rest.is_empty()
        {
            Ok(Self(trimmed.to_owned()))
        } else {
            Err(OlangError::InvalidDomainValue {
                type_name: "ArchiveUrl",
                rejected_value: raw.to_owned(),
                constraint: "URL must use https:// scheme with a non-empty host",
            })
        }
    }

    /// Borrows the validated URL string slice.
    ///
    /// # Returns
    /// HTTPS URL `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Abstract HTTPS byte downloader used by `olang-corpus`.
pub trait HttpArchivePort: std::fmt::Debug + Send + Sync {
    /// Downloads the raw archive bytes located at `url`.
    ///
    /// # Arguments
    /// * `url` - Validated [`ArchiveUrl`] to fetch.
    ///
    /// # Returns
    /// Raw archive payload bytes.
    ///
    /// # Errors
    /// Returns an [`OlangError`] if network transfer or HTTP status check fails.
    fn download_bytes(&self, url: &ArchiveUrl) -> OlangResult<Vec<u8>>;
}

/// Production [`HttpArchivePort`] delegating HTTPS fetches to system `curl` via [`ProcessPort`].
#[derive(Debug)]
pub struct CurlProcessFetcher<'a> {
    /// Underlying subprocess runner.
    runner: &'a dyn ProcessPort,
    /// Path to the `curl` executable (typically `/usr/bin/curl`).
    curl_binary: PathBuf,
    /// Per-download wall-clock timeout.
    timeout: TimeoutMillis,
}

impl<'a> CurlProcessFetcher<'a> {
    /// Creates a new [`CurlProcessFetcher`].
    ///
    /// # Arguments
    /// * `runner` - [`ProcessPort`] used to execute `curl`.
    /// * `curl_binary` - Path to the `curl` binary.
    /// * `timeout` - Maximum download timeout in milliseconds.
    ///
    /// # Returns
    /// Configured [`CurlProcessFetcher`].
    #[must_use]
    pub fn new(
        runner: &'a dyn ProcessPort,
        curl_binary: impl Into<PathBuf>,
        timeout: TimeoutMillis,
    ) -> Self {
        Self {
            runner,
            curl_binary: curl_binary.into(),
            timeout,
        }
    }
}

impl HttpArchivePort for CurlProcessFetcher<'_> {
    fn download_bytes(&self, url: &ArchiveUrl) -> OlangResult<Vec<u8>> {
        let spec = CommandSpec {
            binary: self.curl_binary.clone(),
            args: vec![
                OsString::from("--fail"),
                OsString::from("--silent"),
                OsString::from("--show-error"),
                OsString::from("--location"),
                OsString::from(url.as_str()),
            ],
            working_dir: None,
            env: BTreeMap::new(),
            timeout: self.timeout,
        };
        let out = self.runner.run_command(&spec)?;
        if out.exit_code.is_success() {
            Ok(out.raw_stdout)
        } else {
            let stderr = String::from_utf8_lossy(&out.raw_stderr).into_owned();
            Err(OlangError::ProcessNonZeroExit {
                binary: self.curl_binary.clone(),
                exit_code: out.exit_code.raw_code(),
                stderr,
            })
        }
    }
}

/// Deterministic in-memory [`HttpArchivePort`] map used for offline `olang-corpus` unit tests.
#[derive(Debug, Default)]
pub struct StubArchiveFetcher {
    /// Registered archive payloads keyed by URL.
    payloads: Mutex<BTreeMap<ArchiveUrl, Vec<u8>>>,
}

impl StubArchiveFetcher {
    /// Creates an empty [`StubArchiveFetcher`].
    ///
    /// # Returns
    /// Empty stub archive fetcher.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an archive payload to return when `url` is requested.
    ///
    /// # Arguments
    /// * `url` - Target [`ArchiveUrl`].
    /// * `bytes` - Raw archive bytes to serve.
    pub fn register_archive(&self, url: ArchiveUrl, bytes: Vec<u8>) {
        self.payloads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(url, bytes);
    }
}

impl HttpArchivePort for StubArchiveFetcher {
    fn download_bytes(&self, url: &ArchiveUrl) -> OlangResult<Vec<u8>> {
        let found = self
            .payloads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(url)
            .cloned();
        found.ok_or_else(|| OlangError::ProcessNonZeroExit {
            binary: PathBuf::from("stub-http"),
            exit_code: 404,
            stderr: format!("unregistered archive URL '{}'", url.as_str()),
        })
    }
}
