// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed OCaml 5.5 numbered warning codes (`1..=74`), mnemonics, and alert filters.
//!
//! Covers all 74 official kebab-case mnemonics, single-letter warning groups (`a`..`z`),
//! `-w` / `-warn-error` filter sets, and `[@@ocaml.alert]` / `-alert` domain filters.

use std::collections::BTreeMap;

use crate::{OlangError, OlangResult};

/// Validated OCaml compiler warning number (`1..=74`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OcamlWarningNumber(u8);

impl OcamlWarningNumber {
    /// Minimum valid OCaml warning number (`1`).
    pub const MIN_CODE: u8 = 1;
    /// Maximum valid OCaml 5.5 warning number (`74`).
    pub const MAX_CODE: u8 = 74;

    /// Warning 1: suspicious-looking start-of-comment mark (`comment-start`).
    pub const COMMENT_START: Self = Self(1);
    /// Warning 2: suspicious-looking end-of-comment mark (`comment-not-end`).
    pub const COMMENT_NOT_END: Self = Self(2);
    /// Warning 3: deprecated synonym for the `'deprecated'` alert (`deprecated`).
    pub const DEPRECATED: Self = Self(3);
    /// Warning 4: fragile pattern matching over extensible or multi-constructor types (`fragile-match`).
    pub const FRAGILE_MATCH: Self = Self(4);
    /// Warning 5: partially applied function result ignored (`ignored-partial-application`).
    pub const IGNORED_PARTIAL_APPLICATION: Self = Self(5);
    /// Warning 6: label omitted in function application (`labels-omitted`).
    pub const LABELS_OMITTED: Self = Self(6);
    /// Warning 7: method overridden without `method!` (`method-override`).
    pub const METHOD_OVERRIDE: Self = Self(7);
    /// Warning 8: partial pattern-matching (`partial-match`).
    pub const PARTIAL_MATCH: Self = Self(8);
    /// Warning 9: missing fields in a record pattern (`missing-record-field-pattern`).
    pub const MISSING_RECORD_FIELD_PATTERN: Self = Self(9);
    /// Warning 10: non-`unit` expression on the left-hand side of `;` (`non-unit-statement`).
    pub const NON_UNIT_STATEMENT: Self = Self(10);
    /// Warning 11: redundant / unused pattern-matching case (`redundant-case`).
    pub const REDUNDANT_CASE: Self = Self(11);
    /// Warning 12: redundant sub-pattern in a pattern-matching (`redundant-subpattern`).
    pub const REDUNDANT_SUBPATTERN: Self = Self(12);
    /// Warning 13: instance variable overridden without `val!` (`instance-variable-override`).
    pub const INSTANCE_VARIABLE_OVERRIDE: Self = Self(13);
    /// Warning 14: illegal backslash escape in string (`illegal-backslash`).
    pub const ILLEGAL_BACKSLASH: Self = Self(14);
    /// Warning 15: private method made public implicitly (`implicit-public-methods`).
    pub const IMPLICIT_PUBLIC_METHODS: Self = Self(15);
    /// Warning 16: unerasable optional argument (`unerasable-optional-argument`).
    pub const UNERASABLE_OPTIONAL_ARGUMENT: Self = Self(16);
    /// Warning 17: undeclared virtual method (`undeclared-virtual-method`).
    pub const UNDECLARED_VIRTUAL_METHOD: Self = Self(17);
    /// Warning 18: non-principal type-directed disambiguation (`not-principal`).
    pub const NOT_PRINCIPAL: Self = Self(18);
    /// Warning 19: type without principality for label erasure (`non-principal-labels`).
    pub const NON_PRINCIPAL_LABELS: Self = Self(19);
    /// Warning 20: unused function argument after diverging callee (`ignored-extra-argument`).
    pub const IGNORED_EXTRA_ARGUMENT: Self = Self(20);
    /// Compatibility alias for Warning 20 (`ignored-extra-argument`).
    pub const UNUSED_ARGUMENT: Self = Self::IGNORED_EXTRA_ARGUMENT;
    /// Warning 21: non-returning statement (`nonreturning-statement`).
    pub const NONRETURNING_STATEMENT: Self = Self(21);
    /// Warning 22: preprocessor warning (`preprocessor`).
    pub const PREPROCESSOR: Self = Self(22);
    /// Warning 23: useless record `with` update (`useless-record-with`).
    pub const USELESS_RECORD_WITH: Self = Self(23);
    /// Warning 24: bad source file name for module (`bad-module-name`).
    pub const BAD_MODULE_NAME: Self = Self(24);
    /// Warning 25: retired pattern-matching all-clauses-guarded code (`ignored-var`).
    pub const IGNORED_VAR: Self = Self(25);
    /// Warning 26: unused `let`-bound variable (`unused-var`).
    pub const UNUSED_VAR: Self = Self(26);
    /// Warning 27: unused strict parameter variable (`unused-var-strict`).
    pub const UNUSED_VAR_STRICT: Self = Self(27);
    /// Warning 28: wildcard pattern given as argument to a constant constructor (`wildcards-in-to-clause`).
    pub const WILDCARDS_IN_TO_CLAUSE: Self = Self(28);
    /// Warning 29: unescaped end-of-line in string constant (`unnested-str-line-end`).
    pub const UNNESTED_STR_LINE_END: Self = Self(29);
    /// Warning 30: two labels or constructors of the same name in mutual types (`duplicate-definitions`).
    pub const DUPLICATE_DEFINITIONS: Self = Self(30);
    /// Warning 31: module is linked twice in the same executable (`module-linked-twice`).
    pub const MODULE_LINKED_TWICE: Self = Self(31);
    /// Warning 32: unused value declaration (`unused-value-declaration`).
    pub const UNUSED_VALUE_DECLARATION: Self = Self(32);
    /// Warning 33: unused `open` statement (`unused-open`).
    pub const UNUSED_OPEN: Self = Self(33);
    /// Warning 34: unused type declaration (`unused-type-declaration`).
    pub const UNUSED_TYPE_DECLARATION: Self = Self(34);
    /// Warning 35: unused `for`-loop index (`unused-for-index`).
    pub const UNUSED_FOR_INDEX: Self = Self(35);
    /// Warning 36: unused ancestor variable (`unused-ancestor`).
    pub const UNUSED_ANCESTOR: Self = Self(36);
    /// Warning 37: unused constructor (`unused-constructor`).
    pub const UNUSED_CONSTRUCTOR: Self = Self(37);
    /// Warning 38: unused extension constructor (`unused-extension`).
    pub const UNUSED_EXTENSION: Self = Self(38);
    /// Warning 39: unused `rec` flag (`unused-rec-flag`).
    pub const UNUSED_REC_FLAG: Self = Self(39);
    /// Warning 40: constructor or label name used out of scope (`name-out-of-scope`).
    pub const NAME_OUT_OF_SCOPE: Self = Self(40);
    /// Warning 41: ambiguous constructor or label name (`ambiguous-name`).
    pub const AMBIGUOUS_NAME: Self = Self(41);
    /// Warning 42: disambiguated constructor or label name (`disambiguated-name`).
    pub const DISAMBIGUATED_NAME: Self = Self(42);
    /// Warning 43: nonoptional label applied as optional (`nonoptional-label`).
    pub const NONOPTIONAL_LABEL: Self = Self(43);
    /// Warning 44: `open` statement shadows an already defined identifier (`open-shadow-identifier`).
    pub const OPEN_SHADOW_IDENTIFIER: Self = Self(44);
    /// Warning 45: `open` statement shadows an already defined label or constructor (`open-shadow-label-constructor`).
    pub const OPEN_SHADOW_LABEL_CONSTRUCTOR: Self = Self(45);
    /// Warning 46: error in environment variable (`bad-env-variable`).
    pub const BAD_ENV_VARIABLE: Self = Self(46);
    /// Warning 47: illegal attribute payload (`attribute-payload`).
    pub const ATTRIBUTE_PAYLOAD: Self = Self(47);
    /// Warning 48: implicit elimination of optional arguments (`eliminated-optional-arguments`).
    pub const ELIMINATED_OPTIONAL_ARGUMENTS: Self = Self(48);
    /// Warning 49: absent `.cmi` file when looking up module alias (`no-cmi-file`).
    pub const NO_CMI_FILE: Self = Self(49);
    /// Warning 50: unexpected documentation comment (`unexpected-docstring`).
    pub const UNEXPECTED_DOCSTRING: Self = Self(50);
    /// Warning 51: function call annotated with an incorrect `[@tailcall]` (`wrong-tailcall-expectation`).
    pub const WRONG_TAILCALL_EXPECTATION: Self = Self(51);
    /// Warning 52: fragile constant pattern (`fragile-literal-pattern`).
    pub const FRAGILE_LITERAL_PATTERN: Self = Self(52);
    /// Warning 53: attribute cannot appear in this context (`misplaced-attribute`).
    pub const MISPLACED_ATTRIBUTE: Self = Self(53);
    /// Warning 54: attribute used more than once on an expression (`duplicated-attribute`).
    pub const DUPLICATED_ATTRIBUTE: Self = Self(54);
    /// Warning 55: inlining impossible (`inlining-impossible`).
    pub const INLINING_IMPOSSIBLE: Self = Self(55);
    /// Warning 56: unreachable case in a pattern-matching based on GADT type information (`unreachable-case`).
    pub const UNREACHABLE_CASE: Self = Self(56);
    /// Warning 57: ambiguous `|`-pattern variables under guard (`ambiguous-var-in-pattern-guard`).
    pub const AMBIGUOUS_VAR_IN_PATTERN_GUARD: Self = Self(57);
    /// Warning 58: missing `.cmx` file (`no-cmx-file`).
    pub const NO_CMX_FILE: Self = Self(58);
    /// Warning 59: assignment to non-mutable value (`flambda-assignment-to-non-mutable-value`).
    pub const FLAMBDA_ASSIGNMENT_TO_NON_MUTABLE_VALUE: Self = Self(59);
    /// Warning 60: unused module declaration (`unused-module`).
    pub const UNUSED_MODULE: Self = Self(60);
    /// Warning 61: unboxable type in primitive declaration (`unboxable-type-in-prim-decl`).
    pub const UNBOXABLE_TYPE_IN_PRIM_DECL: Self = Self(61);
    /// Warning 62: type constraint on GADT type declaration (`constraint-on-gadt`).
    pub const CONSTRAINT_ON_GADT: Self = Self(62);
    /// Warning 63: erroneous printed signature (`erroneous-printed-signature`).
    pub const ERRONEOUS_PRINTED_SIGNATURE: Self = Self(63);
    /// Warning 64: `-unsafe` used with a preprocessor returning a syntax tree (`unsafe-array-syntax-without-parsing`).
    pub const UNSAFE_ARRAY_SYNTAX_WITHOUT_PARSING: Self = Self(64);
    /// Warning 65: type declaration defining a new `()` constructor (`redefining-unit`).
    pub const REDEFINING_UNIT: Self = Self(65);
    /// Warning 66: unused `open!` statement (`unused-open-bang`).
    pub const UNUSED_OPEN_BANG: Self = Self(66);
    /// Warning 67: unused functor parameter (`unused-functor-parameter`).
    pub const UNUSED_FUNCTOR_PARAMETER: Self = Self(67);
    /// Warning 68: pattern-matching depending on mutable state prevents remaining arguments from uncurrying (`match-on-mutable-state-prevent-uncurry`).
    pub const MATCH_ON_MUTABLE_STATE_PREVENT_UNCURRY: Self = Self(68);
    /// Warning 69: unused record field (`unused-field`).
    pub const UNUSED_FIELD: Self = Self(69);
    /// Warning 70: missing interface `.mli` file (`missing-mli`).
    pub const MISSING_MLI: Self = Self(70);
    /// Warning 71: unused `@tail_mod_cons` attribute (`unused-tmc-attribute`).
    pub const UNUSED_TMC_ATTRIBUTE: Self = Self(71);
    /// Warning 72: a tail call is turned into a non-tail call by `@tail_mod_cons` (`tmc-breaks-tailcall`).
    pub const TMC_BREAKS_TAILCALL: Self = Self(72);
    /// Warning 73: a generative functor is applied to an empty structure `(struct end)` rather than `()` (`generative-application-expects-unit`).
    pub const GENERATIVE_APPLICATION_EXPECTS_UNIT: Self = Self(73);
    /// Warning 74: degraded `effect` syntax (`degraded-to-partial-effect-syntax`).
    pub const DEGRADED_TO_PARTIAL_EFFECT_SYNTAX: Self = Self(74);

    /// Complete catalog of all 74 OCaml 5.5 warning codes paired with their official kebab-case mnemonics.
    pub const ALL_CATALOG: [(Self, &'static str); 74] = [
        (Self::COMMENT_START, "comment-start"),
        (Self::COMMENT_NOT_END, "comment-not-end"),
        (Self::DEPRECATED, "deprecated"),
        (Self::FRAGILE_MATCH, "fragile-match"),
        (
            Self::IGNORED_PARTIAL_APPLICATION,
            "ignored-partial-application",
        ),
        (Self::LABELS_OMITTED, "labels-omitted"),
        (Self::METHOD_OVERRIDE, "method-override"),
        (Self::PARTIAL_MATCH, "partial-match"),
        (
            Self::MISSING_RECORD_FIELD_PATTERN,
            "missing-record-field-pattern",
        ),
        (Self::NON_UNIT_STATEMENT, "non-unit-statement"),
        (Self::REDUNDANT_CASE, "redundant-case"),
        (Self::REDUNDANT_SUBPATTERN, "redundant-subpattern"),
        (
            Self::INSTANCE_VARIABLE_OVERRIDE,
            "instance-variable-override",
        ),
        (Self::ILLEGAL_BACKSLASH, "illegal-backslash"),
        (Self::IMPLICIT_PUBLIC_METHODS, "implicit-public-methods"),
        (
            Self::UNERASABLE_OPTIONAL_ARGUMENT,
            "unerasable-optional-argument",
        ),
        (Self::UNDECLARED_VIRTUAL_METHOD, "undeclared-virtual-method"),
        (Self::NOT_PRINCIPAL, "not-principal"),
        (Self::NON_PRINCIPAL_LABELS, "non-principal-labels"),
        (Self::IGNORED_EXTRA_ARGUMENT, "ignored-extra-argument"),
        (Self::NONRETURNING_STATEMENT, "nonreturning-statement"),
        (Self::PREPROCESSOR, "preprocessor"),
        (Self::USELESS_RECORD_WITH, "useless-record-with"),
        (Self::BAD_MODULE_NAME, "bad-module-name"),
        (Self::IGNORED_VAR, "ignored-var"),
        (Self::UNUSED_VAR, "unused-var"),
        (Self::UNUSED_VAR_STRICT, "unused-var-strict"),
        (Self::WILDCARDS_IN_TO_CLAUSE, "wildcards-in-to-clause"),
        (Self::UNNESTED_STR_LINE_END, "unnested-str-line-end"),
        (Self::DUPLICATE_DEFINITIONS, "duplicate-definitions"),
        (Self::MODULE_LINKED_TWICE, "module-linked-twice"),
        (Self::UNUSED_VALUE_DECLARATION, "unused-value-declaration"),
        (Self::UNUSED_OPEN, "unused-open"),
        (Self::UNUSED_TYPE_DECLARATION, "unused-type-declaration"),
        (Self::UNUSED_FOR_INDEX, "unused-for-index"),
        (Self::UNUSED_ANCESTOR, "unused-ancestor"),
        (Self::UNUSED_CONSTRUCTOR, "unused-constructor"),
        (Self::UNUSED_EXTENSION, "unused-extension"),
        (Self::UNUSED_REC_FLAG, "unused-rec-flag"),
        (Self::NAME_OUT_OF_SCOPE, "name-out-of-scope"),
        (Self::AMBIGUOUS_NAME, "ambiguous-name"),
        (Self::DISAMBIGUATED_NAME, "disambiguated-name"),
        (Self::NONOPTIONAL_LABEL, "nonoptional-label"),
        (Self::OPEN_SHADOW_IDENTIFIER, "open-shadow-identifier"),
        (
            Self::OPEN_SHADOW_LABEL_CONSTRUCTOR,
            "open-shadow-label-constructor",
        ),
        (Self::BAD_ENV_VARIABLE, "bad-env-variable"),
        (Self::ATTRIBUTE_PAYLOAD, "attribute-payload"),
        (
            Self::ELIMINATED_OPTIONAL_ARGUMENTS,
            "eliminated-optional-arguments",
        ),
        (Self::NO_CMI_FILE, "no-cmi-file"),
        (Self::UNEXPECTED_DOCSTRING, "unexpected-docstring"),
        (
            Self::WRONG_TAILCALL_EXPECTATION,
            "wrong-tailcall-expectation",
        ),
        (Self::FRAGILE_LITERAL_PATTERN, "fragile-literal-pattern"),
        (Self::MISPLACED_ATTRIBUTE, "misplaced-attribute"),
        (Self::DUPLICATED_ATTRIBUTE, "duplicated-attribute"),
        (Self::INLINING_IMPOSSIBLE, "inlining-impossible"),
        (Self::UNREACHABLE_CASE, "unreachable-case"),
        (
            Self::AMBIGUOUS_VAR_IN_PATTERN_GUARD,
            "ambiguous-var-in-pattern-guard",
        ),
        (Self::NO_CMX_FILE, "no-cmx-file"),
        (
            Self::FLAMBDA_ASSIGNMENT_TO_NON_MUTABLE_VALUE,
            "flambda-assignment-to-non-mutable-value",
        ),
        (Self::UNUSED_MODULE, "unused-module"),
        (
            Self::UNBOXABLE_TYPE_IN_PRIM_DECL,
            "unboxable-type-in-prim-decl",
        ),
        (Self::CONSTRAINT_ON_GADT, "constraint-on-gadt"),
        (
            Self::ERRONEOUS_PRINTED_SIGNATURE,
            "erroneous-printed-signature",
        ),
        (
            Self::UNSAFE_ARRAY_SYNTAX_WITHOUT_PARSING,
            "unsafe-array-syntax-without-parsing",
        ),
        (Self::REDEFINING_UNIT, "redefining-unit"),
        (Self::UNUSED_OPEN_BANG, "unused-open-bang"),
        (Self::UNUSED_FUNCTOR_PARAMETER, "unused-functor-parameter"),
        (
            Self::MATCH_ON_MUTABLE_STATE_PREVENT_UNCURRY,
            "match-on-mutable-state-prevent-uncurry",
        ),
        (Self::UNUSED_FIELD, "unused-field"),
        (Self::MISSING_MLI, "missing-mli"),
        (Self::UNUSED_TMC_ATTRIBUTE, "unused-tmc-attribute"),
        (Self::TMC_BREAKS_TAILCALL, "tmc-breaks-tailcall"),
        (
            Self::GENERATIVE_APPLICATION_EXPECTS_UNIT,
            "generative-application-expects-unit",
        ),
        (
            Self::DEGRADED_TO_PARTIAL_EFFECT_SYNTAX,
            "degraded-to-partial-effect-syntax",
        ),
    ];

    /// Secondary historical OCaml mnemonic aliases accepted by `-w` / `-warn-error`.
    const COMPAT_MNEMONIC_ALIASES: [(Self, &'static str); 4] = [
        (Self::REDUNDANT_CASE, "unused-case"),
        (Self::IGNORED_EXTRA_ARGUMENT, "unused-argument"),
        (
            Self::WILDCARDS_IN_TO_CLAUSE,
            "wildcard-arg-to-constant-constr",
        ),
        (Self::UNNESTED_STR_LINE_END, "eol-in-string"),
    ];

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

    /// Returns the official kebab-case OCaml mnemonic for this warning number (`1..=74`).
    ///
    /// # Returns
    /// Official static mnemonic slice (e.g. `"partial-match"` for Warning 8).
    #[must_use]
    pub fn mnemonic(self) -> &'static str {
        let mut matched = "comment-start";
        for &(num, name) in &Self::ALL_CATALOG {
            if num.0 == self.0 {
                matched = name;
            }
        }
        matched
    }

    /// Resolves an OCaml mnemonic warning name (e.g. `"partial-match"`) to its [`OcamlWarningNumber`].
    ///
    /// # Arguments
    /// * `mnemonic` - Lowercase hyphenated OCaml warning name.
    ///
    /// # Returns
    /// `Some(number)` if recognized among the 74 official mnemonics or compatibility aliases, or `None`.
    #[must_use]
    pub fn from_mnemonic(mnemonic: &str) -> Option<Self> {
        for &(num, name) in &Self::ALL_CATALOG {
            if name == mnemonic {
                return Some(num);
            }
        }
        for &(num, alias) in &Self::COMPAT_MNEMONIC_ALIASES {
            if alias == mnemonic {
                return Some(num);
            }
        }
        None
    }

    /// Returns the raw numeric OCaml warning code (`1..=74`).
    ///
    /// # Returns
    /// Warning code in `1..=74`.
    #[must_use]
    pub const fn code(self) -> u8 {
        self.0
    }

    /// Converts this warning code (`1..=74`) into its single-bit `u128` filter mask.
    ///
    /// # Returns
    /// `1_u128 << (self.code() - 1)`.
    #[must_use]
    pub const fn bit_mask(self) -> u128 {
        1_u128 << (self.0.saturating_sub(1))
    }
}

/// Official single-letter OCaml warning group selector (`a`/`A`, `c`/`C`..`z`/`Z`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WarningGroupLetter {
    /// `a` / `A`: all warnings (`1..=74`).
    All,
    /// `c` / `C`: suspicious comment warnings (`[1, 2]`).
    Comment,
    /// `d` / `D`: deprecated warning (`[3]`).
    Deprecated,
    /// `e` / `E`: fragile pattern match (`[4]`).
    FragileMatch,
    /// `f` / `F`: partially applied function (`[5]`).
    PartiallyApplied,
    /// `k` / `K`: unused declaration warnings (`[32, 33, 34, 35, 36, 37, 38, 39]`).
    UnusedDeclaration,
    /// `l` / `L`: omitted labels (`[6]`).
    LabelsOmitted,
    /// `m` / `M`: overridden method (`[7]`).
    MethodOverride,
    /// `p` / `P`: partial match (`[8]`).
    PartialMatch,
    /// `r` / `R`: missing record field pattern (`[9]`).
    MissingRecordField,
    /// `s` / `S`: non-`unit` statement (`[10]`).
    NonUnitStatement,
    /// `u` / `U`: redundant match case or subpattern (`[11, 12]`).
    RedundantMatch,
    /// `v` / `V`: hidden / overridden instance variable (`[13]`).
    InstanceVarOverride,
    /// `x` / `X`: miscellaneous lexical/OO/principality warnings (`[14..=24, 30]`).
    Miscellaneous,
    /// `y` / `Y`: unused `let`-bound variable (`[26]`).
    UnusedVar,
    /// `z` / `Z`: unused strict variable (`[27]`).
    UnusedVarStrict,
}

impl WarningGroupLetter {
    /// Parses a single ASCII letter (`'a'`..`'z'` or `'A'`..`'Z'`) into an official OCaml [`WarningGroupLetter`].
    ///
    /// # Arguments
    /// * `letter` - Candidate group character.
    ///
    /// # Returns
    /// `Some(group)` if `letter` denotes a defined OCaml warning group, or `None` for unassigned letters (e.g. `'b'`, `'q'`).
    #[must_use]
    pub const fn from_char(letter: char) -> Option<Self> {
        match letter {
            'a' | 'A' => Some(Self::All),
            'c' | 'C' => Some(Self::Comment),
            'd' | 'D' => Some(Self::Deprecated),
            'e' | 'E' => Some(Self::FragileMatch),
            'f' | 'F' => Some(Self::PartiallyApplied),
            'k' | 'K' => Some(Self::UnusedDeclaration),
            'l' | 'L' => Some(Self::LabelsOmitted),
            'm' | 'M' => Some(Self::MethodOverride),
            'p' | 'P' => Some(Self::PartialMatch),
            'r' | 'R' => Some(Self::MissingRecordField),
            's' | 'S' => Some(Self::NonUnitStatement),
            'u' | 'U' => Some(Self::RedundantMatch),
            'v' | 'V' => Some(Self::InstanceVarOverride),
            'x' | 'X' => Some(Self::Miscellaneous),
            'y' | 'Y' => Some(Self::UnusedVar),
            'z' | 'Z' => Some(Self::UnusedVarStrict),
            _ => None,
        }
    }

    /// Computes the 74-bit warning mask corresponding to this official OCaml warning group.
    ///
    /// # Returns
    /// Bitmask (`u128`) with bits set for every warning code belonging to `self`.
    #[must_use]
    pub fn mask(self) -> u128 {
        match self {
            Self::All => WarningFilterSet::ALL_MASK,
            Self::Comment => codes_to_mask(&[1, 2]),
            Self::Deprecated => codes_to_mask(&[3]),
            Self::FragileMatch => codes_to_mask(&[4]),
            Self::PartiallyApplied => codes_to_mask(&[5]),
            Self::UnusedDeclaration => codes_to_mask(&[32, 33, 34, 35, 36, 37, 38, 39]),
            Self::LabelsOmitted => codes_to_mask(&[6]),
            Self::MethodOverride => codes_to_mask(&[7]),
            Self::PartialMatch => codes_to_mask(&[8]),
            Self::MissingRecordField => codes_to_mask(&[9]),
            Self::NonUnitStatement => codes_to_mask(&[10]),
            Self::RedundantMatch => codes_to_mask(&[11, 12]),
            Self::InstanceVarOverride => codes_to_mask(&[13]),
            Self::Miscellaneous => codes_to_mask(&[14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 30]),
            Self::UnusedVar => codes_to_mask(&[26]),
            Self::UnusedVarStrict => codes_to_mask(&[27]),
        }
    }
}

/// Converts a slice of 1-based warning numbers into a `u128` bitmask.
///
/// # Arguments
/// * `codes` - Slice of 1-based warning codes in `1..=74`.
///
/// # Returns
/// Combined `u128` bitmask.
fn codes_to_mask(codes: &[u8]) -> u128 {
    let mut mask = 0_u128;
    for &code in codes {
        mask |= 1_u128 << u32::from(code.saturating_sub(1));
    }
    mask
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
        Self {
            enabled_mask: codes_to_mask(&[
                1, 2, 3, 5, 6, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 26,
                28, 31, 43, 46, 47, 49, 51, 52, 53, 54, 55, 56, 57, 59, 61, 62, 63, 64, 65, 71, 72,
                73,
            ]),
            fatal_mask: 0,
        }
    }
}

impl WarningFilterSet {
    /// Mask covering all 74 OCaml warning codes (`bits 0..74`).
    pub const ALL_MASK: u128 = (1_u128 << 74) - 1;

    /// Evaluates the effective [`WarningDisposition`] for `warning`.
    ///
    /// # Arguments
    /// * `warning` - [`OcamlWarningNumber`] to query.
    ///
    /// # Returns
    /// [`WarningDisposition`] (`Suppressed`, `EmitWarning`, or `FatalError`).
    #[must_use]
    pub const fn disposition(self, warning: OcamlWarningNumber) -> WarningDisposition {
        let bit = warning.bit_mask();
        if (self.enabled_mask & bit) == 0 {
            WarningDisposition::Suppressed
        } else if (self.fatal_mask & bit) != 0 {
            WarningDisposition::FatalError
        } else {
            WarningDisposition::EmitWarning
        }
    }

    /// Applies an OCaml `-w <spec>` warning modifier string (e.g. `"@a-4-29-40..42+partial-match"` or `"+A-k-z"`).
    ///
    /// # Arguments
    /// * `spec` - OCaml warning specification string.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `spec` contains an invalid modifier, code, group, or range.
    pub fn apply_warning_spec(&mut self, spec: &str) -> OlangResult<()> {
        self.apply_spec_internal(spec, SpecTargetMode::WarningEnable)
    }

    /// Applies an OCaml `-warn-error <spec>` fatal-promotion modifier string (e.g. `"-a+8+11"` or `"+A-k"`).
    ///
    /// # Arguments
    /// * `spec` - OCaml warn-error specification string.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `spec` contains an invalid modifier, code, group, or range.
    pub fn apply_warn_error_spec(&mut self, spec: &str) -> OlangResult<()> {
        self.apply_spec_internal(spec, SpecTargetMode::WarnErrorFatal)
    }

    /// Shared parser applying `+`, `-`, or `@` clauses across codes, `lo..hi` ranges, `a..z` groups, or mnemonics.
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
            let token_len = scan_warning_selector_len(trimmed, idx);
            let end = idx.saturating_add(token_len);
            let token_bytes = bytes.get(idx..end).unwrap_or(&[]);
            let token = std::str::from_utf8(token_bytes).unwrap_or("");
            let mask = parse_warning_selector_mask(token, spec)?;
            self.apply_mask(mask, action, mode);
            idx = end;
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

/// Reports whether `byte` starts a new warning modifier clause or separates clauses.
///
/// # Arguments
/// * `byte` - Candidate ASCII byte.
///
/// # Returns
/// `true` if `byte` is `+`, `-`, `@`, `,`, or ASCII whitespace.
const fn is_spec_delimiter(byte: u8) -> bool {
    matches!(byte, b'+' | b'-' | b'@' | b',') || byte.is_ascii_whitespace()
}

/// Determines the byte length of the selector token starting at `start` inside `trimmed`.
///
/// Handles concatenated single-letter groups (`+A-k-z`), concatenated mnemonics
/// (`+partial-match-unused-var`), numeric ranges (`40..42`), and malformed tokens.
///
/// # Arguments
/// * `trimmed` - Trimmed warning specification string.
/// * `start` - Byte index immediately following `+`, `-`, or `@`.
///
/// # Returns
/// Byte length of the selector token (`0` if `start` is at end or another operator).
fn scan_warning_selector_len(trimmed: &str, start: usize) -> usize {
    let rest = trimmed.get(start..).unwrap_or("");
    let rest_bytes = rest.as_bytes();
    let Some(&first) = rest_bytes.first() else {
        return 0;
    };
    if is_spec_delimiter(first) {
        return 0;
    }
    if first.is_ascii_alphabetic() {
        if let Some(mnem_len) = match_known_mnemonic_prefix(rest) {
            return mnem_len;
        }
        if rest_bytes
            .get(1)
            .is_none_or(|&next| is_spec_delimiter(next))
        {
            return 1;
        }
    }
    let mut len: usize = 0;
    while let Some(&ch) = rest_bytes.get(len) {
        if matches!(ch, b'+' | b'@' | b',') || ch.is_ascii_whitespace() {
            break;
        }
        if ch == b'-' {
            let prev_alpha = rest_bytes
                .get(len.saturating_sub(1))
                .is_some_and(u8::is_ascii_alphabetic);
            let next_alpha = rest_bytes
                .get(len.saturating_add(1))
                .is_some_and(u8::is_ascii_alphabetic);
            if !(prev_alpha && next_alpha) {
                break;
            }
        }
        len = len.saturating_add(1);
    }
    len
}

/// Matches the longest official or compatibility warning mnemonic at the start of `rest`
/// followed by end-of-input or a clause delimiter (`+`, `-`, `@`, `,`, or whitespace).
///
/// # Arguments
/// * `rest` - Remaining warning specification slice starting at a selector token.
///
/// # Returns
/// `Some(byte_len)` of the matched mnemonic, or `None` if no known mnemonic matches cleanly.
fn match_known_mnemonic_prefix(rest: &str) -> Option<usize> {
    let mut best_len: usize = 0;
    for &(_, name) in &OcamlWarningNumber::ALL_CATALOG {
        if rest.starts_with(name)
            && rest
                .as_bytes()
                .get(name.len())
                .is_none_or(|&next| is_spec_delimiter(next))
        {
            best_len = best_len.max(name.len());
        }
    }
    for &(_, alias) in &OcamlWarningNumber::COMPAT_MNEMONIC_ALIASES {
        if rest.starts_with(alias)
            && rest
                .as_bytes()
                .get(alias.len())
                .is_none_or(|&next| is_spec_delimiter(next))
        {
            best_len = best_len.max(alias.len());
        }
    }
    if best_len > 0 { Some(best_len) } else { None }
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

/// Resolves a single selector token (`"a"`, `"k"`, `"8"`, `"40..42"`, or `"partial-match"`) to a 74-bit mask.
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
    let mut chars = token.chars();
    if let (Some(ch), None) = (chars.next(), chars.next())
        && let Some(group) = WarningGroupLetter::from_char(ch)
    {
        return Ok(group.mask());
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
        return Ok(num.bit_mask());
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

/// Validated OCaml `[@@ocaml.alert <name> "<msg>"]` identifier (`deprecated`, `unsafe`, etc.).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AlertName(String);

impl AlertName {
    /// Validates an OCaml alert category identifier (lowercase ASCII letter or `'_'` followed by `[a-zA-Z0-9_']`).
    ///
    /// # Arguments
    /// * `raw` - Candidate alert identifier (must not be `"all"`, which is reserved for `-alert` wildcard specs).
    ///
    /// # Returns
    /// Validated [`AlertName`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is empty, `"all"`, or violates alert identifier syntax.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let mut chars = s.chars();
        let valid = s != "all"
            && chars.next().is_some_and(|first| {
                (first.is_ascii_lowercase() || first == '_')
                    && chars.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '\'')
            });
        if !valid {
            return Err(OlangError::InvalidDomainValue {
                type_name: "AlertName",
                rejected_value: s,
                constraint: "alert name must start with lowercase letter or '_' (not 'all') followed by identifier chars",
            });
        }
        Ok(Self(s))
    }

    /// Borrows the validated alert name slice.
    ///
    /// # Returns
    /// Alert identifier `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Effective disposition for an `[@@ocaml.alert]` category under `-alert <spec>`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlertDisposition {
    /// Alert is silenced (`-alert -name` or `-alert -all`).
    Suppressed,
    /// Alert is emitted as a non-fatal warning (`-alert +name` or default).
    EmitAlert,
    /// Alert is promoted to a fatal compilation error (`-alert @name` or `-alert ++name`).
    FatalError,
}

impl AlertDisposition {
    /// Applies a `++` fatal-promotion transition (promoting [`Self::EmitAlert`] to [`Self::FatalError`] while keeping [`Self::Suppressed`]).
    ///
    /// # Returns
    /// Updated [`AlertDisposition`].
    #[must_use]
    const fn promote_if_enabled(self) -> Self {
        match self {
            Self::Suppressed => Self::Suppressed,
            Self::EmitAlert | Self::FatalError => Self::FatalError,
        }
    }

    /// Applies a `--` fatal-demotion transition (demoting [`Self::FatalError`] to [`Self::EmitAlert`] while keeping [`Self::Suppressed`]).
    ///
    /// # Returns
    /// Updated [`AlertDisposition`].
    #[must_use]
    const fn demote_if_fatal(self) -> Self {
        match self {
            Self::Suppressed => Self::Suppressed,
            Self::EmitAlert | Self::FatalError => Self::EmitAlert,
        }
    }
}

/// Modifier operator inside an OCaml `-alert <spec>` clause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AlertAction {
    /// `+name`: enable as non-fatal alert.
    Enable,
    /// `-name`: suppress alert.
    Disable,
    /// `@name`: enable and make fatal.
    EnableAndFatal,
    /// `++name`: make fatal if currently enabled.
    PromoteFatal,
    /// `--name`: make non-fatal if currently fatal.
    DemoteFatal,
}

/// Configurable OCaml 5.5 `-alert <spec>` and `[@@@ocaml.alert "<spec>"]` filter state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlertFilterSet {
    /// Baseline disposition for alerts without an explicit per-name override (`EmitAlert` by default).
    default_disposition: AlertDisposition,
    /// Explicit per-alert overrides keyed by [`AlertName`].
    overrides: BTreeMap<AlertName, AlertDisposition>,
}

impl Default for AlertFilterSet {
    /// Constructs the default OCaml 5.5 alert filter (all alerts enabled, none fatal).
    ///
    /// # Returns
    /// Default [`AlertFilterSet`].
    fn default() -> Self {
        Self {
            default_disposition: AlertDisposition::EmitAlert,
            overrides: BTreeMap::new(),
        }
    }
}

impl AlertFilterSet {
    /// Queries the effective [`AlertDisposition`] for `alert`.
    ///
    /// # Arguments
    /// * `alert` - Validated [`AlertName`] being checked.
    ///
    /// # Returns
    /// Effective [`AlertDisposition`] (`Suppressed`, `EmitAlert`, or `FatalError`).
    #[must_use]
    pub fn disposition(&self, alert: &AlertName) -> AlertDisposition {
        self.overrides
            .get(alert)
            .copied()
            .unwrap_or(self.default_disposition)
    }

    /// Applies an OCaml `-alert <spec>` specification string (e.g. `"-all+deprecated@unsafe++unstable--deprecated"`).
    ///
    /// # Arguments
    /// * `spec` - Alert specification string containing `+`, `-`, `@`, `++`, or `--` clauses over `all` or alert identifiers.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `spec` contains malformed operators or invalid alert names.
    pub fn apply_alert_spec(&mut self, spec: &str) -> OlangResult<()> {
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
            let (action, op_len) = parse_alert_operator(bytes, idx, spec)?;
            idx = idx.saturating_add(op_len);
            let start = idx;
            while let Some(&ch) = bytes.get(idx) {
                if is_spec_delimiter(ch) {
                    break;
                }
                idx = idx.saturating_add(1);
            }
            let name_bytes = bytes.get(start..idx).unwrap_or(&[]);
            let raw_target = std::str::from_utf8(name_bytes).unwrap_or("");
            self.apply_alert_clause(action, raw_target, spec)?;
        }
        Ok(())
    }

    /// Applies a single parsed `(action, raw_target)` clause to `self`.
    ///
    /// # Arguments
    /// * `action` - Parsed [`AlertAction`].
    /// * `raw_target` - Target alert name or `"all"`.
    /// * `full_spec` - Full specification string for error reporting.
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw_target` is empty or not a valid alert identifier.
    fn apply_alert_clause(
        &mut self,
        action: AlertAction,
        raw_target: &str,
        full_spec: &str,
    ) -> OlangResult<()> {
        if raw_target == "all" {
            match action {
                AlertAction::Enable => {
                    self.default_disposition = AlertDisposition::EmitAlert;
                    self.overrides.clear();
                }
                AlertAction::Disable => {
                    self.default_disposition = AlertDisposition::Suppressed;
                    self.overrides.clear();
                }
                AlertAction::EnableAndFatal => {
                    self.default_disposition = AlertDisposition::FatalError;
                    self.overrides.clear();
                }
                AlertAction::PromoteFatal => {
                    self.default_disposition = self.default_disposition.promote_if_enabled();
                    for disp in self.overrides.values_mut() {
                        *disp = disp.promote_if_enabled();
                    }
                }
                AlertAction::DemoteFatal => {
                    self.default_disposition = self.default_disposition.demote_if_fatal();
                    for disp in self.overrides.values_mut() {
                        *disp = disp.demote_if_fatal();
                    }
                }
            }
            return Ok(());
        }
        let alert = AlertName::new(raw_target).map_err(|_| OlangError::CliUsage {
            tool: "olang",
            message: format!("invalid alert name '{raw_target}' in '-alert {full_spec}'"),
        })?;
        let current = self.disposition(&alert);
        let updated = match action {
            AlertAction::Enable => AlertDisposition::EmitAlert,
            AlertAction::Disable => AlertDisposition::Suppressed,
            AlertAction::EnableAndFatal => AlertDisposition::FatalError,
            AlertAction::PromoteFatal => current.promote_if_enabled(),
            AlertAction::DemoteFatal => current.demote_if_fatal(),
        };
        let _ = self.overrides.insert(alert, updated);
        Ok(())
    }
}

/// Parses an alert operator prefix (`+`, `++`, `-`, `--`, or `@`) at `idx` in `bytes`.
///
/// # Arguments
/// * `bytes` - Raw specification bytes.
/// * `idx` - Current byte offset.
/// * `spec` - Full specification string for diagnostics.
///
/// # Returns
/// `(AlertAction, operator_byte_len)`.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `bytes[idx]` is not `+`, `-`, or `@`.
fn parse_alert_operator(bytes: &[u8], idx: usize, spec: &str) -> OlangResult<(AlertAction, usize)> {
    let first = bytes.get(idx).copied().unwrap_or(0);
    let second = bytes.get(idx.saturating_add(1)).copied();
    match (first, second) {
        (b'+', Some(b'+')) => Ok((AlertAction::PromoteFatal, 2)),
        (b'+', _) => Ok((AlertAction::Enable, 1)),
        (b'-', Some(b'-')) => Ok((AlertAction::DemoteFatal, 2)),
        (b'-', _) => Ok((AlertAction::Disable, 1)),
        (b'@', _) => Ok((AlertAction::EnableAndFatal, 1)),
        _ => Err(OlangError::CliUsage {
            tool: "olang",
            message: format!("expected '+', '-', or '@' in alert spec '{spec}' at byte {idx}"),
        }),
    }
}
