// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Frontend phase driver stub (`olang-fc1`, modeled on LLVM Flang's `flang -fc1`).
//!
//! Validates `.ml`/`.mli` source paths and phase flags (`-E`, `-dump-tokens`,
//! `-fdebug-unparse`, `-fsyntax-only`, `-fdebug-dump-symbols`, `-emit-cmi`,
//! `-emit-hloml`, `-emit-oml`, `-emit-llvm-dialect`), returning structured
//! [`OlangError::PhaseNotImplemented`] diagnostics until each compiler stage lands.

use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::FsPort;
use olang_types::{
    modes::FrontendPhase,
    paths::{OcamlInterfacePath, OcamlSourcePath},
};

/// Validated OCaml source or interface input supplied to `olang-fc1`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fc1SourceInput {
    /// OCaml implementation unit (`.ml`).
    Implementation(OcamlSourcePath),
    /// OCaml module signature interface unit (`.mli`).
    Interface(OcamlInterfacePath),
}

impl Fc1SourceInput {
    /// Parses a path into either `.ml` [`Fc1SourceInput::Implementation`] or `.mli` [`Fc1SourceInput::Interface`].
    ///
    /// # Arguments
    /// * `raw` - Candidate source file path string.
    ///
    /// # Returns
    /// Validated [`Fc1SourceInput`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` ends in neither `.ml` nor `.mli`.
    pub fn parse(raw: &str) -> OlangResult<Self> {
        if let Ok(ml) = OcamlSourcePath::new(raw) {
            return Ok(Self::Implementation(ml));
        }
        if let Ok(mli) = OcamlInterfacePath::new(raw) {
            return Ok(Self::Interface(mli));
        }
        Err(OlangError::InvalidDomainValue {
            type_name: "Fc1SourceInput",
            rejected_value: raw.to_owned(),
            constraint: "input file must end with .ml or .mli",
        })
    }

    /// Borrows the underlying filesystem [`Path`].
    ///
    /// # Returns
    /// Reference to the `.ml` or `.mli` path.
    #[must_use]
    pub fn as_path(&self) -> &Path {
        match self {
            Self::Implementation(p) => p.as_path(),
            Self::Interface(p) => p.as_path(),
        }
    }
}

/// Top-level command parsed from `olang-fc1` CLI arguments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fc1Command {
    /// Print driver version banner (`--version`).
    ShowVersion,
    /// Execute a frontend compiler phase on a validated `.ml` or `.mli` unit.
    RunPhase {
        /// Selected [`FrontendPhase`].
        phase: FrontendPhase,
        /// Validated input source unit.
        input: Fc1SourceInput,
    },
}

impl Fc1Command {
    /// Parses `olang-fc1` CLI arguments (excluding `argv[0]`).
    ///
    /// # Arguments
    /// * `raw_args` - Slice of CLI strings following the executable name.
    ///
    /// # Returns
    /// Validated [`Fc1Command`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] or [`OlangError::InvalidDomainValue`] on bad flags or missing input.
    pub fn parse(raw_args: &[String]) -> OlangResult<Self> {
        if raw_args.len() == 1 && raw_args.first().map(String::as_str) == Some("--version") {
            return Ok(Self::ShowVersion);
        }

        let mut phase = FrontendPhase::SyntaxOnly;
        let mut input: Option<Fc1SourceInput> = None;

        for arg in raw_args {
            if arg.starts_with('-') {
                phase = FrontendPhase::from_cli_flag(arg)?;
            } else if input.is_none() {
                input = Some(Fc1SourceInput::parse(arg)?);
            } else {
                return Err(OlangError::CliUsage {
                    tool: "olang-fc1",
                    message: format!("unexpected extra input argument '{arg}'"),
                });
            }
        }

        let Some(validated_input) = input else {
            return Err(OlangError::CliUsage {
                tool: "olang-fc1",
                message: String::from("missing required .ml or .mli source file path"),
            });
        };

        Ok(Self::RunPhase {
            phase,
            input: validated_input,
        })
    }
}

/// Executes an [`Fc1Command`] using the supplied [`FsPort`].
///
/// # Arguments
/// * `cmd` - Validated [`Fc1Command`].
/// * `fs` - [`FsPort`] used to verify input source existence and UTF-8 validity.
///
/// # Returns
/// Version string for `--version`; phase execution currently returns [`OlangError::PhaseNotImplemented`].
///
/// # Errors
/// Returns [`OlangError::Io`], [`OlangError::Utf8`], or [`OlangError::PhaseNotImplemented`].
pub fn execute_fc1(cmd: &Fc1Command, fs: &dyn FsPort) -> OlangResult<String> {
    match cmd {
        Fc1Command::ShowVersion => {
            let mut banner = String::from("olang-fc1 0.1.0 (clean-room OCaml 5 stub)");
            banner.push(char::from(0x0A));
            Ok(banner)
        }
        Fc1Command::RunPhase { phase, input } => {
            let _source_text = fs.read_to_string(input.as_path())?;
            Err(OlangError::PhaseNotImplemented {
                phase_name: phase.canonical_name(),
                cli_flag: phase.cli_flag(),
            })
        }
    }
}
