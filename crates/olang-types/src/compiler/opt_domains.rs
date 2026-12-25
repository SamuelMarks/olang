// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed optimization and representation domain enums for `hloml` and `oml` MLIR passes.

/// Static array element representation classification resolved during semantic/lowering analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArrayStorageKind {
    /// Polymorphic or uniform 64-bit tagged/boxed OCaml `value` array requiring tag/barrier dispatch.
    GenericValue,
    /// Statically proven contiguous unboxed IEEE-754 `f64` array (`Double_array_tag = 254` / `floatarray`).
    UniformFloat64,
}

impl ArrayStorageKind {
    /// Returns the canonical MLIR attribute string representation for `self`.
    ///
    /// # Returns
    /// Static `snake_case` attribute token (`"generic_value"` or `"uniform_float64"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::GenericValue => "generic_value",
            Self::UniformFloat64 => "uniform_float64",
        }
    }

    /// Parses an MLIR attribute string into an [`ArrayStorageKind`].
    ///
    /// # Arguments
    /// * `raw` - Raw attribute token string to decode.
    ///
    /// # Returns
    /// `Some(kind)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "generic_value" => Some(Self::GenericValue),
            "uniform_float64" => Some(Self::UniformFloat64),
            _ => None,
        }
    }
}

/// Explicit array/bytes/string bounds-checking policy replacing raw boolean flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BoundsCheckMode {
    /// Emit a runtime unsigned bounds guard raising `Invalid_argument("index out of bounds")` on failure.
    Checked,
    /// Statically proven `0 <= idx < len` by induction-interval analysis; omit runtime branch safely.
    ProvablyInBounds,
    /// Explicit `Array.unsafe_get` / `Array.unsafe_set` / `Float.Array.unsafe_*` requested in source.
    ExplicitUnsafe,
}

impl BoundsCheckMode {
    /// Returns the canonical MLIR `bounds_mode` attribute string representation for `self`.
    ///
    /// # Returns
    /// Static `snake_case` attribute token (`"checked"`, `"provably_in_bounds"`, or `"explicit_unsafe"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::Checked => "checked",
            Self::ProvablyInBounds => "provably_in_bounds",
            Self::ExplicitUnsafe => "explicit_unsafe",
        }
    }

    /// Parses an MLIR `bounds_mode` attribute string into a [`BoundsCheckMode`].
    ///
    /// # Arguments
    /// * `raw` - Raw attribute token string to decode.
    ///
    /// # Returns
    /// `Some(mode)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "checked" => Some(Self::Checked),
            "provably_in_bounds" => Some(Self::ProvablyInBounds),
            "explicit_unsafe" => Some(Self::ExplicitUnsafe),
            _ => None,
        }
    }
}

/// Memory placement decision produced by aggregate escape analysis (`hloml-stack-alloc`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AllocPlacement {
    /// Value may escape the frame or cross a loop backedge; allocate on the domain minor heap.
    MinorHeap,
    /// Value is provably non-escaping and non-loop-carried; allocate on the function entry `alloca` frame.
    StackFrame,
}

impl AllocPlacement {
    /// Returns the canonical MLIR attribute string representation for `self`.
    ///
    /// # Returns
    /// Static `snake_case` attribute token (`"minor_heap"` or `"stack_frame"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::MinorHeap => "minor_heap",
            Self::StackFrame => "stack_frame",
        }
    }

    /// Parses an MLIR attribute string into an [`AllocPlacement`].
    ///
    /// # Arguments
    /// * `raw` - Raw attribute token string to decode.
    ///
    /// # Returns
    /// `Some(placement)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "minor_heap" => Some(Self::MinorHeap),
            "stack_frame" => Some(Self::StackFrame),
            _ => None,
        }
    }
}

/// Effect-handler region lowering strategy classified by `hloml-fuse-local-effects`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EffectFusionKind {
    /// Body performs zero effects; inline directly and elide fiber stack allocation completely.
    EffectFreeBody,
    /// Every handled arm resumes `k` at most once in tail position without `k` escaping; lower to CFG jumps.
    OneShotTailResumptive,
    /// Continuation `k` escapes or resumes non-tail; lower via full OCaml 5 runtime fiber stack switching.
    GeneralFiber,
}

impl EffectFusionKind {
    /// Returns the canonical MLIR attribute string representation for `self`.
    ///
    /// # Returns
    /// Static `snake_case` attribute token (`"effect_free_body"`, `"one_shot_tail_resumptive"`, or `"general_fiber"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::EffectFreeBody => "effect_free_body",
            Self::OneShotTailResumptive => "one_shot_tail_resumptive",
            Self::GeneralFiber => "general_fiber",
        }
    }

    /// Parses an MLIR attribute string into an [`EffectFusionKind`].
    ///
    /// # Arguments
    /// * `raw` - Raw attribute token string to decode.
    ///
    /// # Returns
    /// `Some(kind)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "effect_free_body" => Some(Self::EffectFreeBody),
            "one_shot_tail_resumptive" => Some(Self::OneShotTailResumptive),
            "general_fiber" => Some(Self::GeneralFiber),
            _ => None,
        }
    }
}

/// Interprocedural GC safepoint and heap-relocation effect summary for an `oml`/`llvm` function.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GcLeafStatus {
    /// Function (and its transitive call SCC) never allocates, polls safepoints, or triggers GC relocation.
    GcLeaf,
    /// Function may allocate on the heap, switch fibers, poll safepoints, or invoke a non-leaf callee.
    MayTriggerGc,
}

impl GcLeafStatus {
    /// Returns the canonical MLIR attribute string representation for `self`.
    ///
    /// # Returns
    /// Static `snake_case` attribute token (`"gc_leaf"` or `"may_trigger_gc"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::GcLeaf => "gc_leaf",
            Self::MayTriggerGc => "may_trigger_gc",
        }
    }

    /// Parses an MLIR attribute string into a [`GcLeafStatus`].
    ///
    /// # Arguments
    /// * `raw` - Raw attribute token string to decode.
    ///
    /// # Returns
    /// `Some(status)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "gc_leaf" => Some(Self::GcLeaf),
            "may_trigger_gc" => Some(Self::MayTriggerGc),
            _ => None,
        }
    }
}

/// Static equality representation hint guiding polymorphic `=` / `<>` (`hloml.cmp`) lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarEqHint {
    /// Requires structural `@olang_rt_caml_equal` inspection (floats, strings, boxed ints, aggregates, `'a`).
    GenericVal,
    /// At least one operand is a pure tagged immediate (`int`, `bool`, `char`, `unit`, nullary ADT); 1-cycle `icmp` is exact.
    ImmediateScalar,
}

impl ScalarEqHint {
    /// Returns the canonical MLIR `eq_hint` attribute string representation for `self`.
    ///
    /// # Returns
    /// Static `snake_case` attribute token (`"generic_val"` or `"immediate_scalar"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::GenericVal => "generic_val",
            Self::ImmediateScalar => "immediate_scalar",
        }
    }

    /// Parses an MLIR `eq_hint` attribute string into a [`ScalarEqHint`].
    ///
    /// # Arguments
    /// * `raw` - Raw attribute token string to decode.
    ///
    /// # Returns
    /// `Some(hint)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "generic_val" => Some(Self::GenericVal),
            "immediate_scalar" => Some(Self::ImmediateScalar),
            _ => None,
        }
    }
}
