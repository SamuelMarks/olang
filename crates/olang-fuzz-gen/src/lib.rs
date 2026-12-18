// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deterministic type- and effect-directed OCaml 5.0–5.5.2 program synthesizer and reducer.
//!
//! Generates terminating, statically well-typed clean-room OCaml 5.5.2 `.ml` programs
//! exercising algebraic data types, mutable and immutable inline records, pattern guards,
//! curried closures, applicative functors, deep and shallow algebraic effect handlers,
//! single- and multi-arm OCaml 5.3 `match ... with effect` handlers, non-escaping vs
//! `ref`-escaping tuples and options in loops (`hloml-stack-alloc`), static `float array`
//! reduction loops, OCaml 5.4 labeled tuples / `iarray` / `[@atomic]` `[%atomic.loc ...]`,
//! OCaml 5.5 higher-rank polymorphic parameters / modular explicits, and `Atomic.t` operations,
//! and executes them through `olang-oracle`.

use std::fmt::Write as _;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};

/// Recursive fuel-bounded type- and effect-directed OCaml 5.5 AST representation and synthesizer.
pub mod ast;
/// Multi-unit `.mli` + `.ml` AST module synthesis, hierarchical AST delta shrinking, and 4-way fuzzing.
pub mod module_and_shrink;

pub use ast::{
    AstSynthEnv, FuzzActiveEffect, FuzzExpr, FuzzPat, FuzzTy, GadtShape, PolyVarPayload,
    synthesize_expr, synthesize_int_expr, synthesize_int_expr_for_slot,
};
pub use module_and_shrink::{
    FuzzDecl, FuzzModulePair, normalize_four_way_toolchain, run_fuzz_batch_4way, shrink_ast_expr,
    shrink_fuzz_module,
};

use olang_error::{OlangError, OlangResult};
use olang_oracle::{
    OracleTargetMode, OracleToolchain, absolutize_binary_with_cwd, absolutize_dir_with_cwd,
    run_diff_oracle,
};
use olang_ports::{fs::FsPort, process::ProcessPort};
use olang_types::{
    modes::{ConcurrencyOutputPolicy, DeterministicSeed, OracleRunMode},
    paths::SandboxDirPath,
};

/// Zero-dependency `SplitMix64` deterministic pseudo-random number generator.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeterministicRng {
    /// Internal 64-bit `SplitMix64` state word.
    state: u64,
}

impl DeterministicRng {
    /// Initializes a [`DeterministicRng`] from `seed`.
    ///
    /// # Arguments
    /// * `seed` - [`DeterministicSeed`] value.
    ///
    /// # Returns
    /// Initialized [`DeterministicRng`].
    #[must_use]
    pub const fn new(seed: DeterministicSeed) -> Self {
        Self { state: seed.raw() }
    }

    /// Advances the `SplitMix64` state and returns the next 64-bit word.
    ///
    /// # Returns
    /// Pseudo-random `u64`.
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniformly modulo-samples an index in `0..upper.get()`.
    ///
    /// # Arguments
    /// * `upper` - Non-zero exclusive upper bound.
    ///
    /// # Returns
    /// Sampled `usize` in `0..upper.get()`.
    pub fn next_index(&mut self, upper: NonZeroUsize) -> usize {
        let bound_nz = NonZeroU64::try_from(upper).unwrap_or(NonZeroU64::MAX);
        let rem = self.next_u64() % bound_nz;
        usize::try_from(rem).unwrap_or(0)
    }

    /// Samples a small bounded signed integer in `-50..=50` safe from overflow.
    ///
    /// # Returns
    /// Small `i32` literal suitable for terminating arithmetic expressions.
    pub fn next_small_i32(&mut self) -> i32 {
        let raw = i32::try_from(self.next_u64() % 101).unwrap_or(0);
        raw.saturating_sub(50)
    }

    /// Samples a small bounded unsigned count in `min..=max` (or `min` when `max <= min`).
    ///
    /// # Arguments
    /// * `min` - Inclusive lower bound for deterministic loop/array sizing.
    /// * `max` - Inclusive upper bound for deterministic loop/array sizing.
    ///
    /// # Returns
    /// Deterministic `u8` count in `min..=max` (or `min` when `max <= min`).
    pub fn next_bounded_u8(&mut self, min: u8, max: u8) -> u8 {
        let span = u64::from(max.saturating_sub(min)).saturating_add(1);
        let span_nz = NonZeroU64::new(span).unwrap_or(NonZeroU64::MIN);
        let delta = u8::try_from(self.next_u64() % span_nz).unwrap_or(0);
        min.saturating_add(delta)
    }
}

/// Strongly typed construct selector enumerating every OCaml 5.0–5.5.2 template family in [`SynthStep`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuzzConstructKind {
    /// ADT with inline record + tuple payload matched with nested patterns and `when` guard.
    AdtPatternMatch,
    /// Curried higher-order closure + partial application + applicative functor instantiation.
    ClosureAndFunctor,
    /// OCaml 5 `Effect.Deep.match_with` one-shot continuation handler.
    DeepEffectHandler,
    /// OCaml 5 `Effect.Shallow.fiber` + `continue_with` single-step continuation handler.
    ShallowEffectHandler,
    /// Sequentially consistent `Atomic.t` make, `fetch_and_add`, and `compare_and_set` block.
    AtomicSequence,
    /// OCaml 5.3 `match ... with | effect ...` single-arm deep effect handler.
    EffectMatchSyntax,
    /// OCaml 5.4 labeled tuple (`~x, ~y`), `: int iarray`, and `[@atomic]` / `[%atomic.loc ...]` step.
    LabeledTupleIarrayAtomicLoc,
    /// OCaml 5.5 higher-rank polymorphic parameter (`'a. 'a -> 'a`) and modular explicit `(module M : SEED)` step.
    PolyParamAndModularExplicit,
    /// Non-escaping local tuples & `option` matches in `for` loops alongside escaping `ref`-stored tuples.
    StackEscapeTupleOptionLoop,
    /// Statically typed `float array` reduction loop with guarded index bounds.
    StaticFloatArrayReductionLoop,
    /// Multi-arm OCaml 5.3 `match ... with effect` tail-resumptive handler with 2 distinct local effects.
    MultiArmEffectFusion,
    /// Mutable inline-record ADT (`Cons of { mutable v : int; next : t }`) mutated inside a bounded `for` loop.
    MutableInlineRecordLoop,
}

impl FuzzConstructKind {
    /// Exhaustive table of all 12 construct selector variants in canonical slot order.
    pub const ALL: [Self; 12] = [
        Self::AdtPatternMatch,
        Self::ClosureAndFunctor,
        Self::DeepEffectHandler,
        Self::ShallowEffectHandler,
        Self::AtomicSequence,
        Self::EffectMatchSyntax,
        Self::LabeledTupleIarrayAtomicLoc,
        Self::PolyParamAndModularExplicit,
        Self::StackEscapeTupleOptionLoop,
        Self::StaticFloatArrayReductionLoop,
        Self::MultiArmEffectFusion,
        Self::MutableInlineRecordLoop,
    ];

    /// Maps an integer slot index (`0..12`, clamping `>= 11` to the final variant) to [`FuzzConstructKind`].
    ///
    /// # Arguments
    /// * `slot` - Zero-based construct index.
    ///
    /// # Returns
    /// Selected [`FuzzConstructKind`].
    #[must_use]
    pub const fn from_slot(slot: usize) -> Self {
        match slot {
            0 => Self::AdtPatternMatch,
            1 => Self::ClosureAndFunctor,
            2 => Self::DeepEffectHandler,
            3 => Self::ShallowEffectHandler,
            4 => Self::AtomicSequence,
            5 => Self::EffectMatchSyntax,
            6 => Self::LabeledTupleIarrayAtomicLoc,
            7 => Self::PolyParamAndModularExplicit,
            8 => Self::StackEscapeTupleOptionLoop,
            9 => Self::StaticFloatArrayReductionLoop,
            10 => Self::MultiArmEffectFusion,
            _ => Self::MutableInlineRecordLoop,
        }
    }

    /// Uniformly samples one of the 12 [`FuzzConstructKind`] variants from `rng`.
    ///
    /// # Arguments
    /// * `rng` - Mutable [`DeterministicRng`].
    ///
    /// # Returns
    /// Sampled [`FuzzConstructKind`].
    pub fn sample(rng: &mut DeterministicRng) -> Self {
        let twelve = NonZeroUsize::MIN.saturating_add(11);
        Self::from_slot(rng.next_index(twelve))
    }
}

/// Typed static typing & effect environment tracking in-scope integer bindings and active effects.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SynthContext {
    /// In-scope `int`-typed OCaml value bindings.
    pub int_bindings: Vec<String>,
    /// Declared `'a Effect.t` constructor names available in the program.
    pub effect_ops: Vec<String>,
}

/// Self-contained, well-typed OCaml 5 computation block contributing an `int` to the program checksum.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SynthStep {
    /// ADT with inline record + tuple payload matched with nested patterns and `when` guard.
    AdtPatternMatch {
        /// First integer payload.
        a: i32,
        /// Second integer payload.
        b: i32,
    },
    /// Curried higher-order closure + partial application + applicative functor instantiation.
    ClosureAndFunctor {
        /// Captured closure offset.
        capture: i32,
        /// Functor input constant.
        functor_seed: i32,
    },
    /// OCaml 5 `Effect.Deep.match_with` one-shot continuation handler.
    DeepEffectHandler {
        /// Performed effect argument.
        performed: i32,
        /// Continuation resume multiplier.
        multiplier: i32,
    },
    /// OCaml 5 `Effect.Shallow.fiber` + `continue_with` single-step continuation handler.
    ShallowEffectHandler {
        /// Base value yielded through the shallow effect.
        base: i32,
    },
    /// Sequentially consistent `Atomic.t` make, `fetch_and_add`, and `compare_and_set` block.
    AtomicSequence {
        /// Initial atomic integer value.
        initial: i32,
        /// Delta added via `Atomic.fetch_and_add`.
        delta: i32,
    },
    /// OCaml 5.3 `match ... with | effect ...` deep effect pattern-matching handler step.
    EffectMatchSyntax {
        /// Performed effect argument.
        performed: i32,
        /// Continuation offset added inside the `effect` handler arm.
        offset: i32,
    },
    /// OCaml 5.4 labeled tuple (`~x, ~y`), `: int iarray`, and `[@atomic]` / `[%atomic.loc ...]` step.
    LabeledTupleIarrayAtomicLoc {
        /// First labeled tuple component (`~x`).
        x: i32,
        /// Second labeled tuple component (`~y`).
        y: i32,
        /// Delta added via `Atomic.Loc.fetch_and_add`.
        delta: i32,
    },
    /// OCaml 5.5 higher-rank polymorphic parameter (`'a. 'a -> 'a`) and modular explicit `(module M : SEED)` step.
    PolyParamAndModularExplicit {
        /// Integer passed through the higher-rank polymorphic parameter.
        poly_arg: i32,
        /// Concrete integer exported by the local `SEED` module argument.
        module_seed: i32,
    },
    /// Non-escaping local tuples & `option` pattern matches inside a `for` loop alongside escaping `ref`-stored tuples.
    StackEscapeTupleOptionLoop {
        /// Initial integer bias for local and escaping tuples.
        base: i32,
        /// Per-iteration stride combined into option branches.
        stride: i32,
        /// Inclusive upper loop bound (`1..=6`) ensuring deterministic termination.
        iters: u8,
    },
    /// Statically typed `float array` reduction loop with guarded index bounds.
    StaticFloatArrayReductionLoop {
        /// Initial integer-valued element fill converted to `float`.
        seed_val: i32,
        /// Per-slot integer delta accumulated across the array.
        delta: i32,
        /// Array length (`2..=8`) exercising bounded vector/scalar loops.
        len: u8,
    },
    /// Multi-arm OCaml 5.3 `match ... with effect` tail-resumptive handler with 2 distinct local effects.
    MultiArmEffectFusion {
        /// Initial mutable state integer read by the first local effect.
        first_arg: i32,
        /// State delta applied by the second local effect.
        second_delta: i32,
        /// Additive gain returned when resuming the first local effect.
        gain: i32,
    },
    /// Inline-record ADT constructors with mutable fields (`Cons of { mutable v : int; next : t }`) mutated in loops.
    MutableInlineRecordLoop {
        /// Initial `v` field of the head `Cons` inline record.
        head_init: i32,
        /// Initial `v` field of the second `Cons` inline record.
        tail_init: i32,
        /// Per-round delta applied to the mutable `v` field.
        step_delta: i32,
        /// Number of bounded mutation loop iterations (`1..=5`).
        rounds: u8,
    },
}

impl SynthStep {
    /// Returns the [`FuzzConstructKind`] tag corresponding to this [`SynthStep`].
    ///
    /// # Returns
    /// Matching [`FuzzConstructKind`] selector variant.
    #[must_use]
    pub const fn construct_kind(&self) -> FuzzConstructKind {
        match self {
            Self::AdtPatternMatch { .. } => FuzzConstructKind::AdtPatternMatch,
            Self::ClosureAndFunctor { .. } => FuzzConstructKind::ClosureAndFunctor,
            Self::DeepEffectHandler { .. } => FuzzConstructKind::DeepEffectHandler,
            Self::ShallowEffectHandler { .. } => FuzzConstructKind::ShallowEffectHandler,
            Self::AtomicSequence { .. } => FuzzConstructKind::AtomicSequence,
            Self::EffectMatchSyntax { .. } => FuzzConstructKind::EffectMatchSyntax,
            Self::LabeledTupleIarrayAtomicLoc { .. } => {
                FuzzConstructKind::LabeledTupleIarrayAtomicLoc
            }
            Self::PolyParamAndModularExplicit { .. } => {
                FuzzConstructKind::PolyParamAndModularExplicit
            }
            Self::StackEscapeTupleOptionLoop { .. } => {
                FuzzConstructKind::StackEscapeTupleOptionLoop
            }
            Self::StaticFloatArrayReductionLoop { .. } => {
                FuzzConstructKind::StaticFloatArrayReductionLoop
            }
            Self::MultiArmEffectFusion { .. } => FuzzConstructKind::MultiArmEffectFusion,
            Self::MutableInlineRecordLoop { .. } => FuzzConstructKind::MutableInlineRecordLoop,
        }
    }

    /// Deterministically synthesizes payloads for `kind` using `rng`.
    ///
    /// # Arguments
    /// * `kind` - Target [`FuzzConstructKind`] template family.
    /// * `rng` - Mutable [`DeterministicRng`].
    ///
    /// # Returns
    /// Newly sampled [`SynthStep`] with bounded terminating parameters.
    pub fn sample_for_kind(kind: FuzzConstructKind, rng: &mut DeterministicRng) -> Self {
        match kind {
            FuzzConstructKind::AdtPatternMatch => Self::AdtPatternMatch {
                a: rng.next_small_i32(),
                b: rng.next_small_i32(),
            },
            FuzzConstructKind::ClosureAndFunctor => Self::ClosureAndFunctor {
                capture: rng.next_small_i32(),
                functor_seed: rng.next_small_i32(),
            },
            FuzzConstructKind::DeepEffectHandler => Self::DeepEffectHandler {
                performed: rng.next_small_i32(),
                multiplier: rng.next_small_i32().clamp(-5, 5),
            },
            FuzzConstructKind::ShallowEffectHandler => Self::ShallowEffectHandler {
                base: rng.next_small_i32(),
            },
            FuzzConstructKind::AtomicSequence => Self::AtomicSequence {
                initial: rng.next_small_i32(),
                delta: rng.next_small_i32(),
            },
            FuzzConstructKind::EffectMatchSyntax => Self::EffectMatchSyntax {
                performed: rng.next_small_i32(),
                offset: rng.next_small_i32(),
            },
            FuzzConstructKind::LabeledTupleIarrayAtomicLoc => Self::LabeledTupleIarrayAtomicLoc {
                x: rng.next_small_i32(),
                y: rng.next_small_i32(),
                delta: rng.next_small_i32(),
            },
            FuzzConstructKind::PolyParamAndModularExplicit => Self::PolyParamAndModularExplicit {
                poly_arg: rng.next_small_i32(),
                module_seed: rng.next_small_i32(),
            },
            FuzzConstructKind::StackEscapeTupleOptionLoop => Self::StackEscapeTupleOptionLoop {
                base: rng.next_small_i32(),
                stride: rng.next_small_i32(),
                iters: rng.next_bounded_u8(2, 6),
            },
            FuzzConstructKind::StaticFloatArrayReductionLoop => {
                Self::StaticFloatArrayReductionLoop {
                    seed_val: rng.next_small_i32(),
                    delta: rng.next_small_i32(),
                    len: rng.next_bounded_u8(3, 8),
                }
            }
            FuzzConstructKind::MultiArmEffectFusion => Self::MultiArmEffectFusion {
                first_arg: rng.next_small_i32(),
                second_delta: rng.next_small_i32(),
                gain: rng.next_small_i32(),
            },
            FuzzConstructKind::MutableInlineRecordLoop => Self::MutableInlineRecordLoop {
                head_init: rng.next_small_i32(),
                tail_init: rng.next_small_i32(),
                step_delta: rng.next_small_i32(),
                rounds: rng.next_bounded_u8(2, 5),
            },
        }
    }
}

/// Complete synthesized, well-typed, terminating OCaml 5 program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SynthProgram {
    /// Originating seed identifier.
    pub seed: DeterministicSeed,
    /// Typing and effect context summary.
    pub context: SynthContext,
    /// Ordered computation blocks summed into the final printed result.
    pub steps: Vec<SynthStep>,
}

impl SynthProgram {
    /// Synthesizes a deterministic well-typed OCaml 5 program from `seed` with `step_count` blocks.
    ///
    /// # Arguments
    /// * `seed` - [`DeterministicSeed`] driving [`DeterministicRng`].
    /// * `step_count` - Non-zero number of [`SynthStep`] blocks to synthesize.
    ///
    /// # Returns
    /// Synthesized [`SynthProgram`].
    #[must_use]
    pub fn generate_non_empty(seed: DeterministicSeed, step_count: NonZeroUsize) -> Self {
        let mut rng = DeterministicRng::new(seed);
        let mut ctx = SynthContext {
            int_bindings: vec![String::from("acc_0")],
            effect_ops: vec![
                String::from("StepDeep"),
                String::from("StepShallow"),
                String::from("StepMatch"),
                String::from("StepFuseRead"),
                String::from("StepFuseAcc"),
            ],
        };
        let mut steps = Vec::with_capacity(step_count.get());

        for idx in 0..step_count.get() {
            let kind = FuzzConstructKind::sample(&mut rng);
            let step = SynthStep::sample_for_kind(kind, &mut rng);
            ctx.int_bindings
                .push(format!("acc_{}", idx.saturating_add(1)));
            steps.push(step);
        }

        Self {
            seed,
            context: ctx,
            steps,
        }
    }

    /// Synthesizes a deterministic well-typed OCaml 5 program from `seed` with `step_count` blocks.
    ///
    /// # Arguments
    /// * `seed` - [`DeterministicSeed`] driving [`DeterministicRng`].
    /// * `step_count` - Number of [`SynthStep`] blocks to synthesize (`>= 1`).
    ///
    /// # Returns
    /// Synthesized [`SynthProgram`].
    ///
    /// # Errors
    /// Returns [`OlangError::FuzzGeneration`] if `step_count == 0`.
    pub fn generate(seed: DeterministicSeed, step_count: usize) -> OlangResult<Self> {
        let Some(non_zero) = NonZeroUsize::new(step_count) else {
            return Err(OlangError::FuzzGeneration {
                seed: seed.raw(),
                reason: String::from("step_count must be >= 1"),
            });
        };
        Ok(Self::generate_non_empty(seed, non_zero))
    }

    /// Renders this [`SynthProgram`] as a clean-room `Apache-2.0 WITH LLVM-exception` OCaml 5 `.ml` file
    /// with `(** ... *)` documentation comments and bounded deterministic loops.
    ///
    /// # Returns
    /// Complete `.ml` source code string.
    #[must_use]
    pub fn render_ocaml_source(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "(** Deterministic clean-room synthesized OCaml 5 differential test program (seed {}). *)",
            self.seed.raw()
        );
        let _ = writeln!(
            out,
            "(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)"
        );
        let _ = writeln!(
            out,
            "(* SPEC: specs/06-effects-and-fibers.md#deep-effect-pattern-matching-syntax *)"
        );
        let _ = writeln!(
            out,
            "(** Immutable algebraic shape exercising inline-record and tuple pattern guards. *)"
        );
        let _ = writeln!(out, "type shape =");
        let _ = writeln!(out, "  | Inline of {{ x : int; y : int }}");
        let _ = writeln!(out, "  | Pair of int * int");
        let _ = writeln!(out, "  | Single of int");
        let _ = writeln!(
            out,
            "(** Mutable inline-record ADT chain exercising in-place field mutation inside loops. *)"
        );
        let _ = writeln!(out, "type t =");
        let _ = writeln!(out, "  | Nil");
        let _ = writeln!(out, "  | Cons of {{ mutable v : int; next : t }}");
        let _ = writeln!(
            out,
            "(** Single-field record carrying an OCaml 5.4 [@atomic] integer slot. *)"
        );
        let _ = writeln!(
            out,
            "type atomic_cell = {{ mutable count : int [@atomic] }}"
        );
        let _ = writeln!(
            out,
            "(** Module signature for applicative functor and modular-explicit steps. *)"
        );
        let _ = writeln!(out, "module type SEED = sig val v : int end");
        let _ = writeln!(
            out,
            "(** Applicative functor adding a constant offset to [S.v]. *)"
        );
        let _ = writeln!(out, "module Bump (S : SEED) = struct let out = S.v + 7 end");
        let _ = writeln!(out, "(** Deep handler effect operation. *)");
        let _ = writeln!(out, "type _ Effect.t += StepDeep : int -> int Effect.t");
        let _ = writeln!(out, "(** Shallow handler effect operation. *)");
        let _ = writeln!(out, "type _ Effect.t += StepShallow : int -> int Effect.t");
        let _ = writeln!(out, "(** Single-arm OCaml 5.3 effect-match operation. *)");
        let _ = writeln!(out, "type _ Effect.t += StepMatch : int -> int Effect.t");
        let _ = writeln!(
            out,
            "(** First local effect for multi-arm tail-resumptive fusion handlers. *)"
        );
        let _ = writeln!(out, "type _ Effect.t += StepFuseRead : int -> int Effect.t");
        let _ = writeln!(
            out,
            "(** Second local effect for multi-arm tail-resumptive fusion handlers. *)"
        );
        let _ = writeln!(out, "type _ Effect.t += StepFuseAcc : int -> unit Effect.t");
        let _ = writeln!(
            out,
            "(** Entry point evaluating all synthesized computation blocks deterministically. *)"
        );
        let _ = writeln!(out, "let () =");
        let _ = writeln!(out, "  let acc = ref 0 in");

        for (idx, step) in self.steps.iter().enumerate() {
            render_step(&mut out, idx, step);
        }

        let _ = writeln!(out, "  print_endline (string_of_int !acc)");
        out
    }
}

/// Appends the OCaml 5 source lines for a single [`SynthStep`] to `out`.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique module/binding names.
/// * `step` - [`SynthStep`] variant to emit.
fn render_step(out: &mut String, idx: usize, step: &SynthStep) {
    match step {
        SynthStep::AdtPatternMatch { a, b } => render_adt_step(out, idx, *a, *b),
        SynthStep::ClosureAndFunctor {
            capture,
            functor_seed,
        } => render_closure_functor_step(out, idx, *capture, *functor_seed),
        SynthStep::DeepEffectHandler {
            performed,
            multiplier,
        } => render_deep_effect_step(out, idx, *performed, *multiplier),
        SynthStep::ShallowEffectHandler { base } => render_shallow_effect_step(out, idx, *base),
        SynthStep::AtomicSequence { initial, delta } => {
            render_atomic_step(out, idx, *initial, *delta);
        }
        SynthStep::EffectMatchSyntax { performed, offset } => {
            render_effect_match_step(out, idx, *performed, *offset);
        }
        SynthStep::LabeledTupleIarrayAtomicLoc { x, y, delta } => {
            render_ocaml54_step(out, idx, *x, *y, *delta);
        }
        SynthStep::PolyParamAndModularExplicit {
            poly_arg,
            module_seed,
        } => {
            render_ocaml55_step(out, idx, *poly_arg, *module_seed);
        }
        SynthStep::StackEscapeTupleOptionLoop {
            base,
            stride,
            iters,
        } => {
            render_stack_escape_loop_step(out, idx, *base, *stride, *iters);
        }
        SynthStep::StaticFloatArrayReductionLoop {
            seed_val,
            delta,
            len,
        } => {
            render_float_array_loop_step(out, idx, *seed_val, *delta, *len);
        }
        SynthStep::MultiArmEffectFusion {
            first_arg,
            second_delta,
            gain,
        } => {
            render_multi_arm_effect_step(out, idx, *first_arg, *second_delta, *gain);
        }
        SynthStep::MutableInlineRecordLoop {
            head_init,
            tail_init,
            step_delta,
            rounds,
        } => {
            render_mutable_inline_record_step(
                out,
                idx,
                *head_init,
                *tail_init,
                *step_delta,
                *rounds,
            );
        }
    }
}

/// Appends an ADT inline-record and `when`-guard pattern-matching step to `out`.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique binding names.
/// * `a` - First integer payload.
/// * `b` - Second integer payload.
fn render_adt_step(out: &mut String, idx: usize, a: i32, b: i32) {
    let _ = writeln!(
        out,
        "  let v_{idx} = match [Inline {{ x = ({a}); y = ({b}) }}; Pair (({a}), ({b})); Single ({a})] with"
    );
    let _ = writeln!(out, "    | Inline {{ x; y }} :: _ when x >= y -> x - y");
    let _ = writeln!(
        out,
        "    | ((Inline {{ x; y }} | Pair (x, y)) as _hd) :: _ -> x + y"
    );
    let _ = writeln!(out, "    | Single x :: _ -> x");
    let _ = writeln!(out, "    | [] -> 0 in");
    let _ = writeln!(out, "  acc := !acc + v_{idx};");
}

/// Appends a curried closure partial-application and `Bump` functor step to `out`.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique binding and module names.
/// * `capture` - Captured integer offset.
/// * `functor_seed` - Seed integer supplied to `Bump`.
fn render_closure_functor_step(out: &mut String, idx: usize, capture: i32, functor_seed: i32) {
    let _ = writeln!(
        out,
        "  let make_add_{idx} c a b = c + a + b in let part_{idx} = make_add_{idx} ({capture}) (3) in"
    );
    let _ = writeln!(
        out,
        "  let module M_{idx} = Bump (struct let v = ({functor_seed}) end) in"
    );
    let _ = writeln!(out, "  acc := !acc + part_{idx} M_{idx}.out;");
}

/// Appends an `Effect.Deep.match_with` handler step to `out`.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique binding names.
/// * `performed` - Effect payload integer.
/// * `multiplier` - Continuation multiplier integer.
fn render_deep_effect_step(out: &mut String, idx: usize, performed: i32, multiplier: i32) {
    let _ = writeln!(
        out,
        "  let d_{idx} = Effect.Deep.match_with (fun () -> Effect.perform (StepDeep ({performed})) + 1) ()"
    );
    let _ = writeln!(
        out,
        "    {{ retc = (fun r -> r); exnc = raise; effc = (fun (type a) (e : a Effect.t) ->"
    );
    let _ = writeln!(
        out,
        "        match e with StepDeep n -> Some (fun (k : (a, _) Effect.Deep.continuation) -> Effect.Deep.continue k (n * ({multiplier}))) | _ -> None) }} in"
    );
    let _ = writeln!(out, "  acc := !acc + d_{idx};");
}

/// Appends an `Effect.Shallow.fiber` + `continue_with` handler step to `out`.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique binding names.
/// * `base` - Yielded base integer.
fn render_shallow_effect_step(out: &mut String, idx: usize, base: i32) {
    let _ = writeln!(
        out,
        "  let k_{idx} = Effect.Shallow.fiber (fun () -> Effect.perform (StepShallow ({base})) + 2) in"
    );
    let _ = writeln!(
        out,
        "  let s_{idx} = Effect.Shallow.continue_with k_{idx} ()"
    );
    let _ = writeln!(
        out,
        "    {{ retc = (fun r -> r); exnc = raise; effc = (fun (type a) (e : a Effect.t) ->"
    );
    let _ = writeln!(
        out,
        "        match e with StepShallow n -> Some (fun (k2 : (a, _) Effect.Shallow.continuation) ->"
    );
    let _ = writeln!(
        out,
        "          Effect.Shallow.continue_with k2 (n + 5) {{ retc = (fun r -> r); exnc = raise; effc = (fun _ -> None) }}) | _ -> None) }} in"
    );
    let _ = writeln!(out, "  acc := !acc + s_{idx};");
}

/// Appends an `Atomic.make` / `fetch_and_add` / `compare_and_set` step to `out`.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique binding names.
/// * `initial` - Initial atomic value.
/// * `delta` - Atomic delta value.
fn render_atomic_step(out: &mut String, idx: usize, initial: i32, delta: i32) {
    let _ = writeln!(out, "  let at_{idx} = Atomic.make ({initial}) in");
    let _ = writeln!(
        out,
        "  let prev_{idx} = Atomic.fetch_and_add at_{idx} ({delta}) in"
    );
    let _ = writeln!(
        out,
        "  let _cas_{idx} = Atomic.compare_and_set at_{idx} (prev_{idx} + ({delta})) 0 in"
    );
    let _ = writeln!(out, "  acc := !acc + prev_{idx} + Atomic.get at_{idx};");
}

/// Appends an OCaml 5.3 `match ... with | effect ...` deep handler step to `out`.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique binding names.
/// * `performed` - Effect payload integer.
/// * `offset` - Continuation offset added inside the `effect` arm.
fn render_effect_match_step(out: &mut String, idx: usize, performed: i32, offset: i32) {
    let _ = writeln!(
        out,
        "  let em_{idx} = match Effect.perform (StepMatch ({performed})) + 3 with"
    );
    let _ = writeln!(out, "    | v -> v");
    let _ = writeln!(
        out,
        "    | effect (StepMatch n), k -> Effect.Deep.continue k (n + ({offset})) in"
    );
    let _ = writeln!(out, "  acc := !acc + em_{idx};");
}

/// Appends an OCaml 5.4 labeled-tuple, `: int iarray`, and `[@atomic]` / `[%atomic.loc ...]` step to `out`.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique binding names.
/// * `x` - First labeled tuple component (`~x`).
/// * `y` - Second labeled tuple component (`~y`).
/// * `delta` - Delta added via `Atomic.Loc.fetch_and_add`.
fn render_ocaml54_step(out: &mut String, idx: usize, x: i32, y: i32, delta: i32) {
    let _ = writeln!(
        out,
        "  let lt_{idx} : x:int * y:int = (let x = ({x}) in let y = ({y}) in (~x, ~y)) in"
    );
    let _ = writeln!(out, "  let (~x:lx_{idx}, ~y:ly_{idx}) = lt_{idx} in");
    let _ = writeln!(
        out,
        "  let ia_{idx} : int iarray = [| lx_{idx}; ly_{idx} |] in"
    );
    let _ = writeln!(
        out,
        "  let ia_sum_{idx} = (match ia_{idx} with [| a; b |] -> a + b | _ -> 0) + Iarray.length ia_{idx} in"
    );
    let _ = writeln!(out, "  let rc_{idx} = {{ count = ia_sum_{idx} }} in");
    let _ = writeln!(
        out,
        "  let prev_loc_{idx} = Atomic.Loc.fetch_and_add [%atomic.loc rc_{idx}.count] ({delta}) in"
    );
    let _ = writeln!(
        out,
        "  let _cas_loc_{idx} = Atomic.Loc.compare_and_set [%atomic.loc rc_{idx}.count] (prev_loc_{idx} + ({delta})) lx_{idx} in"
    );
    let _ = writeln!(
        out,
        "  acc := !acc + prev_loc_{idx} + Atomic.Loc.get [%atomic.loc rc_{idx}.count];"
    );
}

/// Appends an OCaml 5.5 higher-rank polymorphic parameter and modular explicit step to `out`.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique binding and module names.
/// * `poly_arg` - Integer passed through `(f : 'a. 'a -> 'a)`.
/// * `module_seed` - Integer bound in the local `SEED` module argument.
fn render_ocaml55_step(out: &mut String, idx: usize, poly_arg: i32, module_seed: i32) {
    let _ = writeln!(
        out,
        "  let poly_fn_{idx} (f : 'a. 'a -> 'a) = if f true then f ({poly_arg}) else 0 in"
    );
    let _ = writeln!(
        out,
        "  let mod_fn_{idx} (module M : SEED) (extra : int) = M.v + extra in"
    );
    let _ = writeln!(
        out,
        "  let module S_{idx} = struct let v = ({module_seed}) end in"
    );
    let _ = writeln!(
        out,
        "  let pm_{idx} = poly_fn_{idx} (fun z -> z) + mod_fn_{idx} (module S_{idx}) 4 in"
    );
    let _ = writeln!(out, "  acc := !acc + pm_{idx};");
}

/// Appends a bounded `for` loop mixing non-escaping local tuples/`option`s with `ref`-escaping tuples.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique binding names.
/// * `base` - Initial bias integer.
/// * `stride` - Per-iteration stride integer.
/// * `iters` - Bounded iteration count clamped to `1..=8`.
fn render_stack_escape_loop_step(out: &mut String, idx: usize, base: i32, stride: i32, iters: u8) {
    let last = u32::from(iters).clamp(1, 8);
    let _ = writeln!(out, "  let esc_tup_{idx} = ref (({base}), ({stride})) in");
    let _ = writeln!(out, "  let loc_sum_{idx} = ref 0 in");
    let _ = writeln!(out, "  for i_{idx} = 0 to {last} do");
    let _ = writeln!(
        out,
        "    let local_tup_{idx} = (i_{idx} + ({base}), i_{idx} * 2, ({stride})) in"
    );
    let _ = writeln!(
        out,
        "    let (ta_{idx}, tb_{idx}, tc_{idx}) = local_tup_{idx} in"
    );
    let _ = writeln!(
        out,
        "    let local_opt_{idx} = if (i_{idx} land 1) = 0 then Some (ta_{idx} + tb_{idx}) else None in"
    );
    let _ = writeln!(
        out,
        "    let step_v_{idx} = match local_opt_{idx} with Some s -> s + tc_{idx} | None -> ta_{idx} - tc_{idx} in"
    );
    let _ = writeln!(out, "    loc_sum_{idx} := !loc_sum_{idx} + step_v_{idx};");
    let _ = writeln!(out, "    let (ea_{idx}, eb_{idx}) = !esc_tup_{idx} in");
    let _ = writeln!(
        out,
        "    esc_tup_{idx} := (ea_{idx} + 1, eb_{idx} + step_v_{idx})"
    );
    let _ = writeln!(out, "  done;");
    let _ = writeln!(out, "  let (fa_{idx}, fb_{idx}) = !esc_tup_{idx} in");
    let _ = writeln!(out, "  acc := !acc + !loc_sum_{idx} + fa_{idx} + fb_{idx};");
}

/// Appends a statically typed `float array` guarded-bounds update and reduction loop step.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique binding names.
/// * `seed_val` - Initial integer fill converted to `float`.
/// * `delta` - Per-element integer delta converted to `float`.
/// * `len` - Array length clamped to `2..=12`.
fn render_float_array_loop_step(out: &mut String, idx: usize, seed_val: i32, delta: i32, len: u8) {
    let arr_len = u32::from(len).clamp(2, 12);
    let _ = writeln!(
        out,
        "  let farr_{idx} : float array = Array.make {arr_len} (float_of_int ({seed_val})) in"
    );
    let _ = writeln!(out, "  for i_{idx} = 0 to Array.length farr_{idx} - 1 do");
    let _ = writeln!(
        out,
        "    if i_{idx} >= 0 && i_{idx} < Array.length farr_{idx} then"
    );
    let _ = writeln!(
        out,
        "      farr_{idx}.(i_{idx}) <- farr_{idx}.(i_{idx}) +. float_of_int (i_{idx} + ({delta}))"
    );
    let _ = writeln!(out, "  done;");
    let _ = writeln!(out, "  let probe_{idx} = ({seed_val}) land 7 in");
    let _ = writeln!(
        out,
        "  if probe_{idx} >= 0 && probe_{idx} < Array.length farr_{idx} then"
    );
    let _ = writeln!(
        out,
        "    farr_{idx}.(probe_{idx}) <- farr_{idx}.(probe_{idx}) +. 2.0;"
    );
    let _ = writeln!(out, "  let fsum_{idx} = ref 0.0 in");
    let _ = writeln!(out, "  for i_{idx} = 0 to Array.length farr_{idx} - 1 do");
    let _ = writeln!(
        out,
        "    if i_{idx} >= 0 && i_{idx} < Array.length farr_{idx} then"
    );
    let _ = writeln!(
        out,
        "      fsum_{idx} := !fsum_{idx} +. farr_{idx}.(i_{idx})"
    );
    let _ = writeln!(out, "  done;");
    let _ = writeln!(out, "  acc := !acc + int_of_float !fsum_{idx};");
}

/// Appends a 2-effect multi-arm OCaml 5.3 `match ... with effect` tail-resumptive handler step.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique binding names.
/// * `first_arg` - Initial state integer.
/// * `second_delta` - Delta passed to `StepFuseAcc`.
/// * `gain` - Resume offset added inside the `StepFuseRead` arm.
fn render_multi_arm_effect_step(
    out: &mut String,
    idx: usize,
    first_arg: i32,
    second_delta: i32,
    gain: i32,
) {
    let _ = writeln!(out, "  let fuse_st_{idx} = ref ({first_arg}) in");
    let _ = writeln!(out, "  let mf_{idx} = match");
    let _ = writeln!(
        out,
        "      let r1_{idx} = Effect.perform (StepFuseRead 1) in"
    );
    let _ = writeln!(out, "      Effect.perform (StepFuseAcc ({second_delta}));");
    let _ = writeln!(
        out,
        "      let r2_{idx} = Effect.perform (StepFuseRead 2) in"
    );
    let _ = writeln!(out, "      r1_{idx} + r2_{idx}");
    let _ = writeln!(out, "    with");
    let _ = writeln!(out, "    | v -> v + !fuse_st_{idx}");
    let _ = writeln!(
        out,
        "    | effect (StepFuseRead k_in), k -> Effect.Deep.continue k (!fuse_st_{idx} + k_in + ({gain}))"
    );
    let _ = writeln!(
        out,
        "    | effect (StepFuseAcc d_in), k -> (fuse_st_{idx} := !fuse_st_{idx} + d_in; Effect.Deep.continue k ()) in"
    );
    let _ = writeln!(out, "  acc := !acc + mf_{idx};");
}

/// Appends a bounded loop mutating `Cons of { mutable v : int; next : t }` inline-record fields.
///
/// # Arguments
/// * `out` - Destination source buffer.
/// * `idx` - 0-based step index for unique binding names.
/// * `head_init` - Initial `v` field of the head `Cons` cell.
/// * `tail_init` - Initial `v` field of the second `Cons` cell.
/// * `step_delta` - Per-round delta added to `cell.v`.
/// * `rounds` - Loop iteration count clamped to `1..=6`.
fn render_mutable_inline_record_step(
    out: &mut String,
    idx: usize,
    head_init: i32,
    tail_init: i32,
    step_delta: i32,
    rounds: u8,
) {
    let loop_hi = u32::from(rounds).clamp(1, 6);
    let _ = writeln!(
        out,
        "  let chain_{idx} : t = Cons {{ v = ({head_init}); next = Cons {{ v = ({tail_init}); next = Nil }} }} in"
    );
    let _ = writeln!(out, "  for r_{idx} = 1 to {loop_hi} do");
    let _ = writeln!(
        out,
        "    (match chain_{idx} with Nil -> () | Cons cell -> cell.v <- cell.v + ({step_delta}) + r_{idx}; (match cell.next with Nil -> () | Cons nc -> nc.v <- nc.v + r_{idx}))"
    );
    let _ = writeln!(out, "  done;");
    let _ = writeln!(
        out,
        "  let csum_{idx} = match chain_{idx} with Nil -> 0 | Cons {{ v = v1; next = rest }} -> v1 + (match rest with Nil -> 0 | Cons {{ v = v2; next = _ }} -> v2) in"
    );
    let _ = writeln!(out, "  acc := !acc + csum_{idx};");
}

/// Minimizes a failing [`SynthProgram`] by removing redundant [`SynthStep`] items while `predicate` holds.
///
/// # Arguments
/// * `initial` - Failing [`SynthProgram`] to reduce.
/// * `predicate` - Closure returning `true` when a candidate program still triggers the target failure.
///
/// # Returns
/// Minimized [`SynthProgram`] with `>= 1` step.
pub fn shrink_failing_program(
    initial: &SynthProgram,
    predicate: &mut dyn FnMut(&SynthProgram) -> bool,
) -> SynthProgram {
    let mut current = initial.clone();
    let mut idx: usize = 0;
    while idx < current.steps.len() && current.steps.len() > 1 {
        let mut candidate_steps = current.steps.clone();
        let _ = candidate_steps.remove(idx);
        let candidate = SynthProgram {
            seed: current.seed,
            context: current.context.clone(),
            steps: candidate_steps,
        };
        if predicate(&candidate) {
            current = candidate;
        } else {
            idx = idx.saturating_add(1);
        }
    }
    current
}

/// Maximum number of concurrent worker threads spawned after seed `0` warms caches.
const MAX_FUZZ_WORKERS: usize = 12;

/// Anchors relative `wasmtime_bin` and `wasi_sysroot` paths inside an [`OracleTargetMode`] against `cwd`.
///
/// # Arguments
/// * `mode` - Input [`OracleTargetMode`] (`HostNative` or `WasmWasi`).
/// * `cwd` - Working directory used to anchor relative `Wasmtime` or `wasi-sysroot` paths.
///
/// # Returns
/// Normalized [`OracleTargetMode`] safe for per-seed sandbox `current_dir` execution.
#[must_use]
pub fn normalize_target_mode(mode: &OracleTargetMode, cwd: &Path) -> OracleTargetMode {
    match mode {
        OracleTargetMode::HostNative => OracleTargetMode::HostNative,
        OracleTargetMode::WasmWasi {
            triple,
            wasmtime_bin,
            wasi_sysroot,
            extra_driver_flags,
        } => OracleTargetMode::WasmWasi {
            triple: triple.clone(),
            wasmtime_bin: absolutize_binary_with_cwd(wasmtime_bin, cwd),
            wasi_sysroot: wasi_sysroot
                .as_ref()
                .map(|sysroot| absolutize_dir_with_cwd(sysroot, cwd)),
            extra_driver_flags: extra_driver_flags.clone(),
        },
    }
}

/// Anchors a relative tool binary path against `cwd` (or `sibling_dir` Cargo target-dir fallback).
///
/// # Arguments
/// * `bin` - Candidate tool executable path.
/// * `cwd` - Host working directory.
/// * `sibling_dir` - Optional directory of the active runner executable.
/// * `fs` - [`FsPort`] used to test candidate binary existence.
///
/// # Returns
/// Anchored executable [`PathBuf`].
#[must_use]
pub fn resolve_relative_tool_binary(
    bin: &Path,
    cwd: &Path,
    sibling_dir: Option<&Path>,
    fs: &dyn FsPort,
) -> PathBuf {
    if bin.has_root() {
        return bin.to_path_buf();
    }
    let anchored = cwd.join(bin);
    if fs.exists(&anchored) {
        return anchored;
    }
    if let Some(dir) = sibling_dir
        && let Some(fname) = bin.file_name()
    {
        let sibling = dir.join(fname);
        if fs.exists(&sibling) {
            return sibling;
        }
    }
    anchored
}

/// Resolves relative `olang_bin` and `WasmWasi` paths against `cwd` (or `sibling_dir` fallback) before sandboxes.
///
/// # Arguments
/// * `toolchain` - Input [`OracleToolchain`].
/// * `cwd` - Working directory used to anchor relative `olang_bin` paths.
/// * `sibling_dir` - Optional directory of the active runner executable for Cargo target-dir fallback.
/// * `fs` - [`FsPort`] used to probe candidate binary existence.
///
/// # Returns
/// Normalized [`OracleToolchain`] with anchored `olang_bin` and [`OracleTargetMode`] paths when present.
#[must_use]
pub fn normalize_batch_toolchain(
    toolchain: &OracleToolchain,
    cwd: &Path,
    sibling_dir: Option<&Path>,
    fs: &dyn FsPort,
) -> OracleToolchain {
    let resolved_olang = toolchain
        .olang_bin
        .as_deref()
        .map(|bin| resolve_relative_tool_binary(bin, cwd, sibling_dir, fs));
    OracleToolchain {
        ocamlc_bin: toolchain.ocamlc_bin.clone(),
        ocamlopt_bin: toolchain.ocamlopt_bin.clone(),
        olang_bin: resolved_olang,
        target_mode: normalize_target_mode(&toolchain.target_mode, cwd),
        backtrace_mode: toolchain.backtrace_mode,
    }
}

/// Shared immutable execution parameters for [`run_fuzz_batch`] workers.
struct FuzzBatchContext<'a> {
    /// Starting [`DeterministicSeed`].
    base_seed: DeterministicSeed,
    /// Number of [`SynthStep`] blocks synthesized per program.
    step_count: NonZeroUsize,
    /// Output directory where `fuzz_<idx>.ml` and `sb_<idx>` are created.
    out_dir: &'a SandboxDirPath,
    /// Differential oracle execution mode.
    mode: OracleRunMode,
    /// Normalized [`OracleToolchain`].
    toolchain: &'a OracleToolchain,
    /// Filesystem port.
    fs: &'a dyn FsPort,
    /// Subprocess execution port.
    runner: &'a dyn ProcessPort,
}

impl FuzzBatchContext<'_> {
    /// Synthesizes, writes, and executes the single fuzz program at `offset`.
    ///
    /// # Arguments
    /// * `offset` - 0-based program index within the batch.
    ///
    /// # Errors
    /// Returns [`OlangError`] if writing the `.ml` file or running `run_diff_oracle` fails.
    fn run_single_seed(&self, offset: usize) -> OlangResult<()> {
        let offset_u64 = u64::try_from(offset).unwrap_or(0);
        let seed = DeterministicSeed::new(self.base_seed.raw().wrapping_add(offset_u64));
        let prog = SynthProgram::generate_non_empty(seed, self.step_count);
        let validated_ml = self.out_dir.join_indexed_ml("fuzz", offset);
        self.fs.write_bytes(
            validated_ml.as_path(),
            prog.render_ocaml_source().as_bytes(),
        )?;

        let sb = self.out_dir.join_indexed_subdir("sb", offset);
        let _ = run_diff_oracle(
            &validated_ml,
            self.mode,
            ConcurrencyOutputPolicy::DeterministicExact,
            self.toolchain,
            &sb,
            self.fs,
            self.runner,
        )?;
        Ok(())
    }
}

/// Generates `program_count` seeded OCaml 5 programs in `out_dir` and verifies each via `run_diff_oracle`.
///
/// Seed `0` executes first on the calling thread (retrying once on cold-cache `ProcessTimeout`) so
/// `olang`'s `stdlib` artifact cache is warm before strided worker threads execute `1..program_count`.
///
/// # Arguments
/// * `base_seed` - Starting [`DeterministicSeed`].
/// * `program_count` - Number of `.ml` programs to emit and execute (`>= 1`).
/// * `out_dir` - Output directory where `fuzz_<idx>.ml` files are written.
/// * `mode` - [`OracleRunMode`] (`CalibrateBytecodeVsNative` or `CompareOlangVsNative`).
/// * `toolchain` - Reference OCaml 5 and optional `olang` toolchain paths.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Number of generated programs that passed differential oracle execution.
///
/// # Errors
/// Returns [`OlangError`] if `program_count == 0`, file I/O fails, or any generated program fails the oracle.
pub fn run_fuzz_batch(
    base_seed: DeterministicSeed,
    program_count: usize,
    out_dir: &SandboxDirPath,
    mode: OracleRunMode,
    toolchain: &OracleToolchain,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<usize> {
    if program_count == 0 {
        return Err(OlangError::FuzzGeneration {
            seed: base_seed.raw(),
            reason: String::from("program_count must be >= 1"),
        });
    }
    fs.create_dir_all(out_dir.as_path())?;
    let cwd = std::env::current_dir().unwrap_or_default();
    let exe_buf = std::env::current_exe().unwrap_or_default();
    let resolved_tc = normalize_batch_toolchain(toolchain, &cwd, exe_buf.parent(), fs);
    let ctx = FuzzBatchContext {
        base_seed,
        step_count: NonZeroUsize::MIN.saturating_add(11),
        out_dir,
        mode,
        toolchain: &resolved_tc,
        fs,
        runner,
    };

    if let Err(err) = ctx.run_single_seed(0) {
        if let OlangError::ProcessTimeout { .. } = &err {
            ctx.run_single_seed(0)?;
        } else {
            return Err(err);
        }
    }

    let worker_count = program_count.saturating_sub(1).min(MAX_FUZZ_WORKERS);
    let ctx_ref = &ctx;
    let results: Vec<OlangResult<()>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for worker_idx in 0..worker_count {
            handles.push(scope.spawn(move || -> OlangResult<()> {
                let mut offset = worker_idx.saturating_add(1);
                while offset < program_count {
                    ctx_ref.run_single_seed(offset)?;
                    offset = offset.saturating_add(worker_count);
                }
                Ok(())
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or(Ok(())))
            .collect()
    });
    for res in results {
        res?;
    }
    Ok(program_count)
}
