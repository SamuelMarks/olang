// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed OCaml 5.5 numbered warning codes (`1..=74`) and `-w` / `-warn-error` filter parser.

use crate::{OlangError, OlangResult};

/// Validated OCaml compiler warning number (`1..=74`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OcamlWarningNumber(u8);

impl OcamlWarningNumber {
    /// Minimum valid OCaml warning number (`1`).
    pub const MIN_CODE: u8 = 1;
    /// Maximum valid OCaml 5.5 warning number (`74`).
    pub const MAX_CODE: u8 = 74;
    /// Warning 5: partially applied function result ignored.
    pub const IGNORED_PARTIAL_APPLICATION: Self = Self(5);
    /// Warning 8: partial pattern-matching (`partial-match`).
    pub const PARTIAL_MATCH: Self = Self(8);
    /// Warning 9: missing fields in a record pattern (`missing-record-field-pattern`).
    pub const MISSING_RECORD_FIELD_PATTERN: Self = Self(9);
    /// Warning 10: non-`unit` expression on the left-hand side of `;` (`non-unit-statement`).
    pub const NON_UNIT_STATEMENT: Self = Self(10);
    /// Warning 11: redundant / unused pattern-matching case (`redundant-case`).
    pub const REDUNDANT_CASE: Self = Self(11);
    /// Warning 18: non-principal type-directed disambiguation (`not-principal`).
    pub const NOT_PRINCIPAL: Self = Self(18);
    /// Warning 20: unused function argument (`unused-argument`).
    pub const UNUSED_ARGUMENT: Self = Self(20);
    /// Warning 21: non-returning statement (`nonreturning-statement`).
    pub const NONRETURNING_STATEMENT: Self = Self(21);
    /// Warning 23: useless record `with` update (`useless-record-with`).
    pub const USELESS_RECORD_WITH: Self = Self(23);
    /// Warning 26: unused bound variable (`unused-var`).
    pub const UNUSED_VAR: Self = Self(26);
    /// Warning 27: unused strict variable (`unused-var-strict`).
    pub const UNUSED_VAR_STRICT: Self = Self(27);

    /// Validates and constructs an [`OcamlWarningNumber`] in `1..=74`.
    ///
    /// # Arguments
    /// * `code` - Raw warning number (`1..=74`).
    ///
    /// # Returns
    /// Validated [`OcamlWarningNumber`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `code` lies outside `1..=74`.
    pub fn new(code: u8) -> OlangResult<Self> {
        if !(Self::MIN_CODE..=Self::MAX_CODE).contains(&code) {
            return Err(OlangError::InvalidDomainValue {
                type_name: "OcamlWarningNumber",
                rejected_value: code.to_string(),
                constraint: "must be in 1..=74",
            });
        }
        Ok(Self(code))
    }

    /// Resolves an OCaml mnemonic warning name (e.g. `"partial-match"`) to its [`OcamlWarningNumber`].
    ///
    /// # Arguments
    /// * `mnemonic` - Lowercase hyphenated OCaml warning name.
    ///
    /// # Returns
    /// `Some(number)` if recognized, or `None` for unknown mnemonics.
    #[must_use]
    pub fn from_mnemonic(mnemonic: &str) -> Option<Self> {
        match mnemonic {
            "ignored-partial-application" => Some(Self::IGNORED_PARTIAL_APPLICATION),
            "partial-match" => Some(Self::PARTIAL_MATCH),
            "missing-record-field-pattern" => Some(Self::MISSING_RECORD_FIELD_PATTERN),
            "non-unit-statement" => Some(Self::NON_UNIT_STATEMENT),
            "redundant-case" | "unused-case" => Some(Self::REDUNDANT_CASE),
            "not-principal" => Some(Self::NOT_PRINCIPAL),
            "unused-argument" => Some(Self::UNUSED_ARGUMENT),
            "nonreturning-statement" => Some(Self::NONRETURNING_STATEMENT),
            "useless-record-with" => Some(Self::USELESS_RECORD_WITH),
            "unused-var" => Some(Self::UNUSED_VAR),
            "unused-var-strict" => Some(Self::UNUSED_VAR_STRICT),
            _ => None,
        }
    }

    /// Returns the raw numeric OCaml warning code (`1..=74`).
    ///
    /// # Returns
    /// Warning code in `1..=74`.
    #[must_use]
    pub const fn code(self) -> u8 {
        self.0
    }
}

/// Disposition applied to a specific [`OcamlWarningNumber`] after evaluating `-w` and `-warn-error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarningDisposition {
    /// Warning is silenced (`-w -N`).
    Suppressed,
    /// Warning is emitted to `stderr` without failing compilation (`-w +N`).
    EmitWarning,
    /// Warning is promoted to a fatal compilation error (`-warn-error +N` or `-w @N`).
    FatalError,
}

/// Bitset-backed OCaml `-w` and `-warn-error` specification filter over codes `1..=74`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarningFilterSet {
    /// Bitmask of enabled warnings (`bit (code - 1) == 1` inside `u128`).
    enabled_mask: u128,
    /// Bitmask of warnings promoted to fatal errors (`bit (code - 1) == 1` inside `u128`).
    fatal_mask: u128,
}

impl Default for WarningFilterSet {
    /// Returns the standard OCaml 5.5 default warning set (enabling common semantic warnings, none fatal).
    ///
    /// # Returns
    /// Default [`WarningFilterSet`].
    fn default() -> Self {
        let mut set = Self {
            enabled_mask: 0,
            fatal_mask: 0,
        };
        for default_code in [5_u8, 8, 10, 11, 20, 21, 23, 26] {
            let bit = 1_u128 << u32::from(default_code.saturating_sub(1));
            set.enabled_mask |= bit;
        }
        set
    }
}

impl WarningFilterSet {
    /// Mask covering all 74 OCaml warning codes (`bits 0..74`).
    const ALL_MASK: u128 = (1_u128 << 74) - 1;

    /// Evaluates the effective [`WarningDisposition`] for `warning`.
    ///
    /// # Arguments
    /// * `warning` - [`OcamlWarningNumber`] to query.
    ///
    /// # Returns
    /// [`WarningDisposition`] (`Suppressed`, `EmitWarning`, or `FatalError`).
    #[must_use]
    pub fn disposition(self, warning: OcamlWarningNumber) -> WarningDisposition {
        let bit = 1_u128 << u32::from(warning.0.saturating_sub(1));
        if (self.enabled_mask & bit) == 0 {
            WarningDisposition::Suppressed
        } else if (self.fatal_mask & bit) != 0 {
            WarningDisposition::FatalError
        } else {
            WarningDisposition::EmitWarning
        }
    }

    /// Applies an OCaml `-w <spec>` warning modifier string (e.g. `"+a-4-40..42@8+partial-match"`).
    ///
    /// # Arguments
    /// * `spec` - OCaml warning specification string.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `spec` contains an invalid modifier, code, or range.
    pub fn apply_warning_spec(&mut self, spec: &str) -> OlangResult<()> {
        self.apply_spec_internal(spec, SpecTargetMode::WarningEnable)
    }

    /// Applies an OCaml `-warn-error <spec>` fatal-promotion modifier string (e.g. `"-a+8+11"` or `"+a"`).
    ///
    /// # Arguments
    /// * `spec` - OCaml warn-error specification string.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `spec` contains an invalid modifier, code, or range.
    pub fn apply_warn_error_spec(&mut self, spec: &str) -> OlangResult<()> {
        self.apply_spec_internal(spec, SpecTargetMode::WarnErrorFatal)
    }

    /// Shared parser applying `+`, `-`, or `@` clauses across single codes, `lo..hi` ranges, `a`/`A`, or mnemonics.
    ///
    /// # Arguments
    /// * `spec` - Specification string to parse.
    /// * `mode` - Whether `+`/`-` target `enabled_mask` (`-w`) or `fatal_mask` (`-warn-error`).
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] on malformed syntax or out-of-bounds warning codes.
    fn apply_spec_internal(&mut self, spec: &str, mode: SpecTargetMode) -> OlangResult<()> {
        let trimmed = spec.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        let bytes = trimmed.as_bytes();
        let mut idx: usize = 0;
        while let Some(&op_byte) = bytes.get(idx) {
            if op_byte.is_ascii_whitespace() || op_byte == b',' {
                idx = idx.saturating_add(1);
                continue;
            }
            let action = match op_byte {
                b'+' => SpecAction::Enable,
                b'-' => SpecAction::Disable,
                b'@' => SpecAction::EnableAndFatal,
                _ => {
                    return Err(OlangError::CliUsage {
                        tool: "olang",
                        message: format!(
                            "expected '+', '-', or '@' in warning spec '{spec}' at byte {idx}"
                        ),
                    });
                }
            };
            idx = idx.saturating_add(1);
            let start = idx;
            while let Some(&ch) = bytes.get(idx) {
                if matches!(ch, b'+' | b'-' | b'@' | b',') && idx > start {
                    // Note: hyphen inside mnemonic names like `partial-match` continues if preceded by ASCII alpha
                    // and followed by ASCII alpha!
                    let is_mnemonic_hyphen = ch == b'-'
                        && bytes
                            .get(idx.saturating_sub(1))
                            .is_some_and(u8::is_ascii_alphabetic)
                        && bytes
                            .get(idx.saturating_add(1))
                            .is_some_and(u8::is_ascii_alphabetic);
                    if !is_mnemonic_hyphen {
                        break;
                    }
                }
                if ch.is_ascii_whitespace() {
                    break;
                }
                idx = idx.saturating_add(1);
            }
            let token_bytes = bytes.get(start..idx).unwrap_or(&[]);
            let token = std::str::from_utf8(token_bytes).unwrap_or("");
            let mask = parse_warning_selector_mask(token, spec)?;
            self.apply_mask(mask, action, mode);
        }
        Ok(())
    }

    /// Updates `enabled_mask` and `fatal_mask` for `mask` according to `action` and `mode`.
    ///
    /// # Arguments
    /// * `mask` - Bitmask of target warning codes (`bits 0..74`).
    /// * `action` - Parsed `+`, `-`, or `@` operator.
    /// * `mode` - Target mode (`-w` vs `-warn-error`).
    const fn apply_mask(&mut self, mask: u128, action: SpecAction, mode: SpecTargetMode) {
        match (mode, action) {
            (SpecTargetMode::WarningEnable, SpecAction::Enable) => {
                self.enabled_mask |= mask;
            }
            (SpecTargetMode::WarningEnable, SpecAction::Disable) => {
                self.enabled_mask &= !mask;
                self.fatal_mask &= !mask;
            }
            (
                SpecTargetMode::WarningEnable | SpecTargetMode::WarnErrorFatal,
                SpecAction::EnableAndFatal,
            ) => {
                self.enabled_mask |= mask;
                self.fatal_mask |= mask;
            }
            (SpecTargetMode::WarnErrorFatal, SpecAction::Enable) => {
                self.fatal_mask |= mask;
            }
            (SpecTargetMode::WarnErrorFatal, SpecAction::Disable) => {
                self.fatal_mask &= !mask;
            }
        }
    }
}

/// Target flag family being parsed (`-w` vs `-warn-error`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecTargetMode {
    /// Standard `-w <spec>` enabling/disabling warning emission.
    WarningEnable,
    /// Fatal `-warn-error <spec>` promoting enabled warnings to errors.
    WarnErrorFatal,
}

/// Operator prefix inside an OCaml warning specification clause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SpecAction {
    /// `+` prefix.
    Enable,
    /// `-` prefix.
    Disable,
    /// `@` prefix (enable and make fatal).
    EnableAndFatal,
}

/// Resolves a single selector token (`"a"`, `"A"`, `"8"`, `"40..42"`, or `"partial-match"`) to a 74-bit mask.
///
/// # Arguments
/// * `token` - Selector substring following `+`, `-`, or `@`.
/// * `full_spec` - Full specification string for error reporting.
///
/// # Returns
/// Bitmask (`u128`) of selected warning codes.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `token` is empty, unrecognized, or out of `1..=74`.
fn parse_warning_selector_mask(token: &str, full_spec: &str) -> OlangResult<u128> {
    if token == "a" || token == "A" {
        return Ok(WarningFilterSet::ALL_MASK);
    }
    if let Some((lo_str, hi_str)) = token.split_once("..") {
        let lo = parse_code_u8(lo_str, full_spec)?;
        let hi = parse_code_u8(hi_str, full_spec)?;
        if lo > hi {
            return Err(OlangError::CliUsage {
                tool: "olang",
                message: format!("inverted warning range '{token}' in '{full_spec}'"),
            });
        }
        let mut mask = 0_u128;
        for c in lo..=hi {
            mask |= 1_u128 << u32::from(c.saturating_sub(1));
        }
        return Ok(mask);
    }
    if token.bytes().all(|b| b.is_ascii_digit()) && !token.is_empty() {
        let code = parse_code_u8(token, full_spec)?;
        return Ok(1_u128 << u32::from(code.saturating_sub(1)));
    }
    if let Some(num) = OcamlWarningNumber::from_mnemonic(token) {
        return Ok(1_u128 << u32::from(num.code().saturating_sub(1)));
    }
    Err(OlangError::CliUsage {
        tool: "olang",
        message: format!("unknown warning selector '{token}' in '{full_spec}'"),
    })
}

/// Parses an integer warning number in `1..=74` for `-w` / `-warn-error`.
///
/// # Arguments
/// * `raw` - Decimal digits string.
/// * `full_spec` - Full warning spec for diagnostic messages.
///
/// # Returns
/// Validated `u8` warning code in `1..=74`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `raw` is not an integer in `1..=74`.
fn parse_code_u8(raw: &str, full_spec: &str) -> OlangResult<u8> {
    let parsed = raw.parse::<u8>().map_err(|_| OlangError::CliUsage {
        tool: "olang",
        message: format!("invalid warning number '{raw}' in '{full_spec}'"),
    })?;
    let checked = OcamlWarningNumber::new(parsed).map_err(|_| OlangError::CliUsage {
        tool: "olang",
        message: format!("warning number '{parsed}' out of range 1..=74 in '{full_spec}'"),
    })?;
    Ok(checked.code())
}
