// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed compiler phase, oracle mode, concurrency policy, and process status primitives.

use std::num::NonZeroU64;

use olang_error::{OlangError, OlangResult};

/// Compiler frontend phases selectable in `olang-fc1` (modeled on `flang -fc1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontendPhase {
    /// Source normalization and line directive expansion (`-E`).
    Preprocess,
    /// Lexical token stream dump (`-dump-tokens`).
    DumpTokens,
    /// Parse tree / AST canonical unparse (`-fdebug-unparse`).
    DebugUnparse,
    /// Full syntax, name, module, type, and effect checking (`-fsyntax-only`).
    SyntaxOnly,
    /// Canonical lexical/type/effect symbol dump (`-fdebug-dump-symbols`).
    DumpSymbols,
    /// Compiled `.ocmi` interface emission (`-emit-cmi`).
    EmitCmi,
    /// High-level `hloml` MLIR dialect emission (`-emit-hloml`).
    EmitHloml,
    /// Low-level `oml` MLIR dialect emission (`-emit-oml`).
    EmitOml,
    /// Lowered MLIR `llvm` dialect emission (`-emit-llvm-dialect`).
    EmitLlvmDialect,
}

impl FrontendPhase {
    /// Parses an `olang-fc1` phase selection CLI flag.
    ///
    /// # Arguments
    /// * `flag` - Command-line phase flag such as `"-fdebug-unparse"` or `"-emit-hloml"`.
    ///
    /// # Returns
    /// Matching [`FrontendPhase`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `flag` is not a recognized phase flag.
    pub fn from_cli_flag(flag: &str) -> OlangResult<Self> {
        match flag {
            "-E" => Ok(Self::Preprocess),
            "-dump-tokens" => Ok(Self::DumpTokens),
            "-fdebug-unparse" => Ok(Self::DebugUnparse),
            "-fsyntax-only" => Ok(Self::SyntaxOnly),
            "-fdebug-dump-symbols" => Ok(Self::DumpSymbols),
            "-emit-cmi" => Ok(Self::EmitCmi),
            "-emit-hloml" => Ok(Self::EmitHloml),
            "-emit-oml" => Ok(Self::EmitOml),
            "-emit-llvm-dialect" => Ok(Self::EmitLlvmDialect),
            unknown => Err(OlangError::CliUsage {
                tool: "olang-fc1",
                message: format!("unrecognized frontend phase flag '{unknown}'"),
            }),
        }
    }

    /// Returns the CLI flag corresponding to this phase.
    ///
    /// # Returns
    /// Static CLI flag string.
    #[must_use]
    pub const fn cli_flag(self) -> &'static str {
        match self {
            Self::Preprocess => "-E",
            Self::DumpTokens => "-dump-tokens",
            Self::DebugUnparse => "-fdebug-unparse",
            Self::SyntaxOnly => "-fsyntax-only",
            Self::DumpSymbols => "-fdebug-dump-symbols",
            Self::EmitCmi => "-emit-cmi",
            Self::EmitHloml => "-emit-hloml",
            Self::EmitOml => "-emit-oml",
            Self::EmitLlvmDialect => "-emit-llvm-dialect",
        }
    }

    /// Returns the canonical human-readable phase identifier.
    ///
    /// # Returns
    /// Static phase identifier string.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Preprocess => "preprocess",
            Self::DumpTokens => "dump-tokens",
            Self::DebugUnparse => "debug-unparse",
            Self::SyntaxOnly => "syntax-only",
            Self::DumpSymbols => "dump-symbols",
            Self::EmitCmi => "emit-cmi",
            Self::EmitHloml => "emit-hloml",
            Self::EmitOml => "emit-oml",
            Self::EmitLlvmDialect => "emit-llvm-dialect",
        }
    }
}

/// Compiler driver backend used by `olang-test check-errors`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorCheckDriverMode {
    /// Validate negative/warning tests against black-box `ocamlc.opt` 5.x.
    OracleOcamlc,
    /// Validate exact diagnostic lines and messages against `olang-fc1`.
    OlangFc1,
}

impl ErrorCheckDriverMode {
    /// Parses `--mode <oracle|olang>` argument values.
    ///
    /// # Arguments
    /// * `raw` - CLI mode string (`"oracle"` or `"olang"`).
    ///
    /// # Returns
    /// Matching [`ErrorCheckDriverMode`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` is neither `"oracle"` nor `"olang"`.
    pub fn parse_mode(raw: &str) -> OlangResult<Self> {
        match raw {
            "oracle" => Ok(Self::OracleOcamlc),
            "olang" => Ok(Self::OlangFc1),
            other => Err(OlangError::CliUsage {
                tool: "check-errors",
                message: format!("expected --mode oracle|olang, got '{other}'"),
            }),
        }
    }
}

/// Differential execution mode for `olang-test diff-oracle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OracleRunMode {
    /// Verify bytecode (`ocamlc.opt`) vs native (`ocamlopt.opt`) equivalence on OCaml 5.x.
    CalibrateBytecodeVsNative,
    /// Verify `olang` native output against `ocamlopt.opt` 5.x native output.
    CompareOlangVsNative,
}

impl OracleRunMode {
    /// Parses `--mode <calibrate|compare>` argument values.
    ///
    /// # Arguments
    /// * `raw` - CLI mode string (`"calibrate"` or `"compare"`).
    ///
    /// # Returns
    /// Matching [`OracleRunMode`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` is neither `"calibrate"` nor `"compare"`.
    pub fn parse_mode(raw: &str) -> OlangResult<Self> {
        match raw {
            "calibrate" => Ok(Self::CalibrateBytecodeVsNative),
            "compare" => Ok(Self::CompareOlangVsNative),
            other => Err(OlangError::CliUsage {
                tool: "diff-oracle",
                message: format!("expected --mode calibrate|compare, got '{other}'"),
            }),
        }
    }
}

/// Output comparison policy for deterministic vs multicore-interleaved tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConcurrencyOutputPolicy {
    /// Require byte-for-byte identical normalized stdout, stderr, and exit code.
    DeterministicExact,
    /// Sort stdout lines as a multiset before comparison (for multi-domain print tests).
    UnorderedLineMultiset,
    /// Compare exit code only (for nondeterministic stress/timing outputs).
    ExitStatusOnly,
}

impl ConcurrencyOutputPolicy {
    /// Parses `--concurrency-policy <deterministic|unordered-lines|exit-only>`.
    ///
    /// # Arguments
    /// * `raw` - Policy name string.
    ///
    /// # Returns
    /// Matching [`ConcurrencyOutputPolicy`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] for unknown policy strings.
    pub fn parse_policy(raw: &str) -> OlangResult<Self> {
        match raw {
            "deterministic" => Ok(Self::DeterministicExact),
            "unordered-lines" => Ok(Self::UnorderedLineMultiset),
            "exit-only" => Ok(Self::ExitStatusOnly),
            other => Err(OlangError::CliUsage {
                tool: "diff-oracle",
                message: format!(
                    "expected --concurrency-policy deterministic|unordered-lines|exit-only, got '{other}'"
                ),
            }),
        }
    }
}

/// Severity classification for inline semantic directives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiagnosticKind {
    /// Hard compilation error (`ERROR:`).
    Error,
    /// Non-fatal compiler warning (`WARNING:`).
    Warning,
}

/// Strongly typed subprocess exit status code.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProcessExitCode(i32);

impl ProcessExitCode {
    /// Wraps a raw OS process exit code (`0` indicates success).
    ///
    /// # Arguments
    /// * `code` - Signed integer process exit code.
    ///
    /// # Returns
    /// [`ProcessExitCode`] wrapper.
    #[must_use]
    pub const fn new(code: i32) -> Self {
        Self(code)
    }

    /// Reports whether the exit code equals `0`.
    ///
    /// # Returns
    /// `true` iff `self.raw_code() == 0`.
    #[must_use]
    pub const fn is_success(self) -> bool {
        self.0 == 0
    }

    /// Returns the raw integer exit code.
    ///
    /// # Returns
    /// Signed 32-bit exit status code.
    #[must_use]
    pub const fn raw_code(self) -> i32 {
        self.0
    }
}

/// Positive subprocess execution timeout in milliseconds (`>= 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeoutMillis(NonZeroU64);

impl TimeoutMillis {
    /// Compile-time 10-second (`10_000` ms) timeout constant.
    pub const TEN_SECONDS: Self = Self(NonZeroU64::MIN.saturating_add(9_999));

    /// Compile-time 30-second (`30_000` ms) timeout constant.
    pub const THIRTY_SECONDS: Self = Self(NonZeroU64::MIN.saturating_add(29_999));

    /// Compile-time 120-second (`120_000` ms) timeout constant.
    pub const ONE_HUNDRED_TWENTY_SECONDS: Self = Self(NonZeroU64::MIN.saturating_add(119_999));

    /// Validates that `millis >= 1`.
    ///
    /// # Arguments
    /// * `millis` - Timeout limit in milliseconds.
    ///
    /// # Returns
    /// Validated [`TimeoutMillis`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `millis == 0`.
    pub fn new(millis: u64) -> OlangResult<Self> {
        NonZeroU64::new(millis)
            .map(Self)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "TimeoutMillis",
                rejected_value: millis.to_string(),
                constraint: "timeout in milliseconds must be >= 1",
            })
    }

    /// Returns the positive timeout in milliseconds.
    ///
    /// # Returns
    /// Millisecond timeout `>= 1`.
    #[must_use]
    pub const fn millis(self) -> u64 {
        self.0.get()
    }
}

/// Deterministic 64-bit PRNG seed used by `olang-fuzz-gen`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeterministicSeed(u64);

impl DeterministicSeed {
    /// Wraps a 64-bit deterministic seed value.
    ///
    /// # Arguments
    /// * `seed` - Raw 64-bit seed integer.
    ///
    /// # Returns
    /// [`DeterministicSeed`] wrapper.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Returns the underlying 64-bit seed integer.
    ///
    /// # Returns
    /// Raw `u64` seed.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Bytecode VM (`olangrun` / `olang-repl` / `olang-debug`) instruction-step fuel policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum VmStepFuel {
    /// Production unbounded execution without an artificial instruction-step ceiling.
    #[default]
    Unbounded,
    /// Deterministic sandbox or fuzzer budget capping execution at a positive step count.
    Bounded(NonZeroU64),
}

impl VmStepFuel {
    /// Constructs a [`VmStepFuel::Bounded`] policy from a positive `max_steps` limit (`>= 1`).
    ///
    /// # Arguments
    /// * `max_steps` - Maximum bytecode instructions permitted before aborting.
    ///
    /// # Returns
    /// Validated [`VmStepFuel::Bounded`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `max_steps == 0`.
    pub fn bounded(max_steps: u64) -> OlangResult<Self> {
        NonZeroU64::new(max_steps)
            .map(Self::Bounded)
            .ok_or_else(|| OlangError::InvalidDomainValue {
                type_name: "VmStepFuel",
                rejected_value: max_steps.to_string(),
                constraint: "bounded VM step fuel must be >= 1",
            })
    }

    /// Returns the configured maximum step count, or `None` when [`Self::Unbounded`].
    ///
    /// # Returns
    /// `Some(limit)` for [`Self::Bounded`], or `None` for [`Self::Unbounded`].
    #[must_use]
    pub const fn max_steps(self) -> Option<u64> {
        match self {
            Self::Unbounded => None,
            Self::Bounded(limit) => Some(limit.get()),
        }
    }
}

/// Live instruction-step counter enforcing a [`VmStepFuel`] policy inside the bytecode VM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VmFuelTracker {
    /// Remaining steps before exhaustion, or `None` when running unbounded.
    remaining: Option<u64>,
    /// Total instructions executed so far (saturating at `u64::MAX`).
    executed: u64,
}

impl VmFuelTracker {
    /// Initializes a [`VmFuelTracker`] from `policy`.
    ///
    /// # Arguments
    /// * `policy` - [`VmStepFuel`] execution budget policy.
    ///
    /// # Returns
    /// Fresh [`VmFuelTracker`] with `0` steps executed.
    #[must_use]
    pub const fn from_policy(policy: VmStepFuel) -> Self {
        Self {
            remaining: policy.max_steps(),
            executed: 0,
        }
    }

    /// Consumes one VM instruction step, failing only when a [`VmStepFuel::Bounded`] budget is exhausted.
    ///
    /// # Arguments
    /// * `artifact` - Bytecode artifact or phrase label for error reporting on exhaustion.
    ///
    /// # Errors
    /// Returns [`OlangError::BytecodeExecution`] when `remaining == Some(0)`.
    pub fn consume_step(&mut self, artifact: &str) -> OlangResult<()> {
        if let Some(rem) = &mut self.remaining {
            if *rem == 0 {
                return Err(OlangError::BytecodeExecution {
                    artifact: artifact.to_owned(),
                    reason: format!("VM step fuel exhausted after {} steps", self.executed),
                });
            }
            *rem = rem.saturating_sub(1);
        }
        self.executed = self.executed.saturating_add(1);
        Ok(())
    }

    /// Returns the total number of bytecode steps executed so far.
    ///
    /// # Returns
    /// Executed instruction count.
    #[must_use]
    pub const fn steps_executed(self) -> u64 {
        self.executed
    }
}
