// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Recursive fuel-bounded type- and effect-directed OCaml 5.5 AST representation and synthesizer.
//!
//! Defines [`FuzzTy`], [`FuzzPat`], [`GadtShape`], [`PolyVarPayload`], [`FuzzActiveEffect`],
//! [`AstSynthEnv`], and [`FuzzExpr`] covering mutually recursive ADTs, parameterized GADTs,
//! mutable and `[@atomic]` records, OCaml 5.4 labeled tuples and `'a iarray`, polymorphic
//! variants, higher-order curried / labeled / optional closures, `[@tail_mod_cons]` recursion,
//! applicative & generative functors, first-class modules, OCaml 5.5 modular explicits &
//! higher-rank polymorphic parameters, immediate objects, `Printf.sprintf` / `Format.asprintf`
//! GADT formatting, deep & shallow algebraic effect handlers (with unhandled effect forwarding
//! across nested handlers), and `Domain.spawn` + `Atomic` + `Gc` + `Marshal` round-trips.

use std::num::NonZeroUsize;

use crate::DeterministicRng;
/// AST subterm rebuilding and deterministic OCaml 5.5 source code rendering.
mod shrink_and_render;
/// Fuel-bounded type- and effect-directed OCaml 5.5 expression synthesis.
mod synthesize;

pub use synthesize::{synthesize_expr, synthesize_int_expr, synthesize_int_expr_for_slot};

/// Target static OCaml 5.5 type directing recursive [`FuzzExpr`] synthesis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FuzzTy {
    /// 63-bit tagged immediate integer (`int`).
    Int,
    /// IEEE-754 double-precision float (`float`).
    Float,
    /// Boolean (`bool`).
    Bool,
    /// Immutable byte/UTF-8 string (`string`).
    String,
    /// Binary positional tuple (`'a * 'b`).
    Tuple(Box<Self>, Box<Self>),
    /// OCaml 5.4 labeled tuple (`x:'a * y:'b`).
    LabeledTuple(Box<Self>, Box<Self>),
    /// Parametric option (`'a option`).
    Option(Box<Self>),
    /// Parametric immutable linked list (`'a list`).
    List(Box<Self>),
    /// OCaml 5.4 parametric immutable array (`'a iarray`).
    Iarray(Box<Self>),
    /// Mutually recursive algebraic data type (`mut_tree_a` / `mut_tree_b`).
    Adt,
    /// Parameterized generalized algebraic data type (`int gadt_expr`).
    Gadt,
    /// Mutable and `[@atomic]` record (`fuzz_rec`).
    Record,
    /// Structural polymorphic variant (`[ `Alpha of int | `Beta of bool ]`).
    PolyVariant,
    /// Curried function arrow (`'a -> 'b`).
    Arrow(Box<Self>, Box<Self>),
    /// Structural immediate object (`< get : int; bump : int -> unit >`).
    Object,
}

impl FuzzTy {
    /// Renders this [`FuzzTy`] as an explicit OCaml 5.5 type annotation string.
    ///
    /// # Returns
    /// Valid OCaml 5.5 type expression string.
    #[must_use]
    pub fn render_ocaml_type(&self) -> String {
        match self {
            Self::Int => String::from("int"),
            Self::Float => String::from("float"),
            Self::Bool => String::from("bool"),
            Self::String => String::from("string"),
            Self::Tuple(lhs, rhs) => {
                format!(
                    "({} * {})",
                    lhs.render_ocaml_type(),
                    rhs.render_ocaml_type()
                )
            }
            Self::LabeledTuple(lhs, rhs) => {
                format!(
                    "(x:{} * y:{})",
                    lhs.render_ocaml_type(),
                    rhs.render_ocaml_type()
                )
            }
            Self::Option(inner) => format!("({} option)", inner.render_ocaml_type()),
            Self::List(inner) => format!("({} list)", inner.render_ocaml_type()),
            Self::Iarray(inner) => format!("({} iarray)", inner.render_ocaml_type()),
            Self::Adt => String::from("mut_tree_a"),
            Self::Gadt => String::from("int gadt_expr"),
            Self::Record => String::from("fuzz_rec"),
            Self::PolyVariant => String::from("[ `Alpha of int | `Beta of bool ]"),
            Self::Arrow(arg, ret) => {
                format!(
                    "({} -> {})",
                    arg.render_ocaml_type(),
                    ret.render_ocaml_type()
                )
            }
            Self::Object => String::from("< get : int; bump : int -> unit >"),
        }
    }

    /// Constructs the canonical zero/empty type-preserving leaf [`FuzzExpr`] for delta shrinking.
    ///
    /// # Returns
    /// Minimal constant [`FuzzExpr`] inhabiting `self`.
    #[must_use]
    pub fn zero_leaf_expr(&self) -> FuzzExpr {
        match self {
            Self::Int => FuzzExpr::IntLit(0),
            Self::Float => FuzzExpr::FloatLit(0),
            Self::Bool => FuzzExpr::BoolLit(false),
            Self::String => FuzzExpr::StringLit(String::new()),
            Self::Tuple(lhs, rhs) => FuzzExpr::TuplePair(
                Box::new(lhs.zero_leaf_expr()),
                Box::new(rhs.zero_leaf_expr()),
            ),
            Self::LabeledTuple(lhs, rhs) => FuzzExpr::LabeledTuplePair(
                Box::new(lhs.zero_leaf_expr()),
                Box::new(rhs.zero_leaf_expr()),
            ),
            Self::Option(inner) => FuzzExpr::OptionLit {
                elem_ty: (**inner).clone(),
                value: None,
            },
            Self::List(inner) => FuzzExpr::ListLit {
                elem_ty: (**inner).clone(),
                elems: Vec::new(),
            },
            Self::Iarray(inner) => FuzzExpr::IarrayLit {
                elem_ty: (**inner).clone(),
                elems: Vec::new(),
            },
            Self::Adt => FuzzExpr::AdtConstruct {
                head: Box::new(FuzzExpr::IntLit(0)),
                child: None,
            },
            Self::Gadt => FuzzExpr::GadtConstruct(GadtShape::Const(Box::new(FuzzExpr::IntLit(0)))),
            Self::Record => FuzzExpr::RecordLit {
                tag: Box::new(FuzzExpr::IntLit(0)),
                mut_init: Box::new(FuzzExpr::IntLit(0)),
                atom_init: Box::new(FuzzExpr::IntLit(0)),
            },
            Self::PolyVariant => FuzzExpr::PolyVarConstruct(PolyVarPayload::BetaBool(Box::new(
                FuzzExpr::BoolLit(false),
            ))),
            Self::Arrow(param_ty, ret_ty) => FuzzExpr::Lambda {
                param: String::from("p_zero"),
                param_ty: (**param_ty).clone(),
                body: Box::new(ret_ty.zero_leaf_expr()),
                ret_ty: (**ret_ty).clone(),
            },
            Self::Object => FuzzExpr::ObjectLit(Box::new(FuzzExpr::IntLit(0))),
        }
    }

    /// Samples a fuel-0 base leaf [`FuzzExpr`] of type `self` from `env` and `rng`.
    ///
    /// # Arguments
    /// * `env` - Current lexical typing & effect environment.
    /// * `rng` - Mutable [`DeterministicRng`].
    ///
    /// # Returns
    /// Guaranteed-terminating base [`FuzzExpr`] of type `self`.
    pub fn sample_leaf_expr(&self, env: &AstSynthEnv, rng: &mut DeterministicRng) -> FuzzExpr {
        match self {
            Self::Int => sample_int_leaf(env, rng),
            Self::Float => FuzzExpr::FloatLit(rng.next_small_i32()),
            Self::Bool => sample_bool_leaf(env, rng),
            Self::String => FuzzExpr::StringLit(format!("s{}", rng.next_bounded_u8(0, 9))),
            Self::Tuple(lhs, rhs) => FuzzExpr::TuplePair(
                Box::new(lhs.sample_leaf_expr(env, rng)),
                Box::new(rhs.sample_leaf_expr(env, rng)),
            ),
            Self::LabeledTuple(lhs, rhs) => FuzzExpr::LabeledTuplePair(
                Box::new(lhs.sample_leaf_expr(env, rng)),
                Box::new(rhs.sample_leaf_expr(env, rng)),
            ),
            Self::Option(inner) => FuzzExpr::OptionLit {
                elem_ty: (**inner).clone(),
                value: None,
            },
            Self::List(inner) => FuzzExpr::ListLit {
                elem_ty: (**inner).clone(),
                elems: Vec::new(),
            },
            Self::Iarray(inner) => FuzzExpr::IarrayLit {
                elem_ty: (**inner).clone(),
                elems: Vec::new(),
            },
            Self::Adt => FuzzExpr::AdtConstruct {
                head: Box::new(FuzzExpr::IntLit(rng.next_small_i32())),
                child: None,
            },
            Self::Gadt => FuzzExpr::GadtConstruct(GadtShape::Const(Box::new(FuzzExpr::IntLit(
                rng.next_small_i32(),
            )))),
            Self::Record => FuzzExpr::RecordLit {
                tag: Box::new(FuzzExpr::IntLit(rng.next_small_i32())),
                mut_init: Box::new(FuzzExpr::IntLit(rng.next_small_i32())),
                atom_init: Box::new(FuzzExpr::IntLit(rng.next_small_i32())),
            },
            Self::PolyVariant => FuzzExpr::PolyVarConstruct(PolyVarPayload::BetaBool(Box::new(
                FuzzExpr::BoolLit((rng.next_u64() & 1) == 0),
            ))),
            Self::Arrow(param_ty, ret_ty) => FuzzExpr::Lambda {
                param: format!("p_{}", env.bind_depth),
                param_ty: (**param_ty).clone(),
                body: Box::new(ret_ty.zero_leaf_expr()),
                ret_ty: (**ret_ty).clone(),
            },
            Self::Object => FuzzExpr::ObjectLit(Box::new(FuzzExpr::IntLit(rng.next_small_i32()))),
        }
    }
}

/// Uniformly samples one item from `items` when non-empty without slice indexing.
///
/// # Arguments
/// * `items` - Candidate slice.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// `Some(&item)` when `items` is non-empty, or `None` when empty.
pub(super) fn choose_from_slice<'a, T>(
    items: &'a [T],
    rng: &mut DeterministicRng,
) -> Option<&'a T> {
    let first = items.first()?;
    let len_nz = NonZeroUsize::new(items.len()).unwrap_or(NonZeroUsize::MIN);
    Some(items.get(rng.next_index(len_nz)).unwrap_or(first))
}

/// Samples a fuel-0 `int` leaf expression (active effect `perform`, in-scope variable, or literal).
///
/// # Arguments
/// * `env` - Current lexical typing & effect environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Well-typed `int` [`FuzzExpr`].
fn sample_int_leaf(env: &AstSynthEnv, rng: &mut DeterministicRng) -> FuzzExpr {
    if rng.next_u64().trailing_zeros() >= 2
        && let Some(effect) = choose_from_slice(&env.active_effects, rng).copied()
    {
        return FuzzExpr::EffectPerform {
            effect,
            payload: Box::new(FuzzExpr::IntLit(rng.next_small_i32())),
        };
    }
    if (rng.next_u64() & 1) == 0
        && let Some(name) = choose_from_slice(&env.int_vars, rng)
    {
        return FuzzExpr::Var {
            name: name.clone(),
            ty: FuzzTy::Int,
        };
    }
    FuzzExpr::IntLit(rng.next_small_i32())
}

/// Samples a fuel-0 `bool` leaf expression (in-scope boolean variable or boolean literal).
///
/// # Arguments
/// * `env` - Current lexical typing & effect environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Well-typed `bool` [`FuzzExpr`].
fn sample_bool_leaf(env: &AstSynthEnv, rng: &mut DeterministicRng) -> FuzzExpr {
    if (rng.next_u64() & 1) == 0
        && let Some(name) = choose_from_slice(&env.bool_vars, rng)
    {
        return FuzzExpr::Var {
            name: name.clone(),
            ty: FuzzTy::Bool,
        };
    }
    FuzzExpr::BoolLit((rng.next_u64() & 1) == 0)
}

/// Typed OCaml 5.5 pattern AST node used in `let` destructuring and `match` arms.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FuzzPat {
    /// Wildcard pattern (`_`).
    Wildcard,
    /// Simple value binder (`x`).
    Var(String),
    /// Binary tuple pattern (`(p1, p2)`).
    Tuple(Box<Self>, Box<Self>),
    /// OCaml 5.4 labeled tuple pattern (`(~x:vx, ~y:vy)`).
    LabeledTuple {
        /// Variable bound to `~x`.
        x_bind: String,
        /// Variable bound to `~y`.
        y_bind: String,
    },
    /// `None` option constructor pattern.
    OptionNone,
    /// `Some v` option constructor pattern.
    OptionSome(String),
    /// Empty list pattern (`[]`).
    ListNil,
    /// Non-empty list cons pattern (`head :: tail`).
    ListCons {
        /// Head element binder.
        head: String,
        /// Tail list binder.
        tail: String,
    },
    /// `LeafA v` ADT constructor pattern.
    AdtLeafA(String),
    /// `NodeA (v, b)` mutually recursive ADT constructor pattern.
    AdtNodeA {
        /// Integer payload binder.
        val_bind: String,
        /// Nested `mut_tree_b` binder.
        sub_bind: String,
    },
    /// Polymorphic variant `` `Alpha v `` pattern.
    PolyAlpha(String),
    /// Polymorphic variant `` `Beta b `` pattern.
    PolyBeta(String),
}

impl FuzzPat {
    /// Renders this [`FuzzPat`] as OCaml 5.5 pattern syntax.
    ///
    /// # Returns
    /// Valid OCaml pattern string.
    #[must_use]
    pub fn render(&self) -> String {
        match self {
            Self::Wildcard => String::from("_"),
            Self::Var(name) => name.clone(),
            Self::Tuple(lhs, rhs) => format!("({}, {})", lhs.render(), rhs.render()),
            Self::LabeledTuple { x_bind, y_bind } => format!("(~x:{x_bind}, ~y:{y_bind})"),
            Self::OptionNone => String::from("None"),
            Self::OptionSome(v) => format!("Some {v}"),
            Self::ListNil => String::from("[]"),
            Self::ListCons { head, tail } => format!("{head} :: {tail}"),
            Self::AdtLeafA(v) => format!("LeafA {v}"),
            Self::AdtNodeA { val_bind, sub_bind } => format!("NodeA ({val_bind}, {sub_bind})"),
            Self::PolyAlpha(v) => format!("`Alpha {v}"),
            Self::PolyBeta(b) => format!("`Beta {b}"),
        }
    }
}

/// Well-typed `int gadt_expr` constructor forms eliminating partial `Option` combinations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GadtShape {
    /// `GInt <int_expr>`.
    Const(Box<FuzzExpr>),
    /// `GIf (GBool <cond>, GAdd (GInt <left>, GInt <right>), GInt 0)`.
    CondAdd {
        /// Boolean condition wrapped in `GBool`.
        cond: Box<FuzzExpr>,
        /// Left `GInt` operand of `GAdd`.
        left: Box<FuzzExpr>,
        /// Right `GInt` operand of `GAdd`.
        right: Box<FuzzExpr>,
    },
}

/// Variant constructor choice for `[ `Alpha of int | `Beta of bool ]` polymorphic variants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PolyVarPayload {
    /// `` `Alpha <int_expr> `` constructor.
    AlphaInt(Box<FuzzExpr>),
    /// `` `Beta <bool_expr> `` constructor.
    BetaBool(Box<FuzzExpr>),
}

/// Algebraic effect constructors tracked in [`AstSynthEnv::active_effects`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FuzzActiveEffect {
    /// Outer handler effect (`EffOuter : int -> int Effect.t`), forwarded unhandled across inner handlers.
    EffOuter,
    /// Inner nested handler effect (`EffInner : int -> int Effect.t`).
    EffInner,
}

impl FuzzActiveEffect {
    /// Returns the OCaml constructor identifier for this algebraic effect.
    ///
    /// # Returns
    /// Static OCaml constructor name (`"EffOuter"` or `"EffInner"`).
    #[must_use]
    pub const fn constructor_name(self) -> &'static str {
        match self {
            Self::EffOuter => "EffOuter",
            Self::EffInner => "EffInner",
        }
    }
}

/// Lexical typing and active-effect environment threaded through recursive AST synthesis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AstSynthEnv {
    /// Companion `.mli`-sealed module name (e.g. `"Fuzz_sig_0"`).
    pub companion_mod: String,
    /// In-scope `int`-typed lexical variable identifiers.
    pub int_vars: Vec<String>,
    /// In-scope `bool`-typed lexical variable identifiers.
    pub bool_vars: Vec<String>,
    /// Currently handled algebraic effects safe to `Effect.perform` on the current fiber.
    pub active_effects: Vec<FuzzActiveEffect>,
    /// Monotonic lexical binder depth used to mint shadow-free local variable names.
    pub bind_depth: usize,
}

impl AstSynthEnv {
    /// Creates an empty root [`AstSynthEnv`] bound to `companion_mod`.
    ///
    /// # Arguments
    /// * `companion_mod` - Capitalized OCaml module name of the `.mli`-sealed companion unit.
    ///
    /// # Returns
    /// Root [`AstSynthEnv`].
    #[must_use]
    pub const fn new(companion_mod: String) -> Self {
        Self {
            companion_mod,
            int_vars: Vec::new(),
            bool_vars: Vec::new(),
            active_effects: Vec::new(),
            bind_depth: 0,
        }
    }

    /// Clones `self` with `active_effects` cleared (used inside closure bodies that may outlive a handler).
    ///
    /// # Returns
    /// Effect-cleared [`AstSynthEnv`].
    #[must_use]
    pub fn without_effects(&self) -> Self {
        Self {
            companion_mod: self.companion_mod.clone(),
            int_vars: self.int_vars.clone(),
            bool_vars: self.bool_vars.clone(),
            active_effects: Vec::new(),
            bind_depth: self.bind_depth.saturating_add(1),
        }
    }
}

/// Recursive, statically typed OCaml 5.5 expression AST node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FuzzExpr {
    /// Signed 63-bit integer literal.
    IntLit(i32),
    /// Float literal converted from bounded integer (`0.0` when `0`).
    FloatLit(i32),
    /// Boolean literal (`true` or `false`).
    BoolLit(bool),
    /// ASCII string literal.
    StringLit(String),
    /// Reference to an in-scope lexical variable with known [`FuzzTy`].
    Var {
        /// OCaml variable identifier.
        name: String,
        /// Static type of `name`.
        ty: FuzzTy,
    },
    /// Integer addition (`a + b`).
    IntAdd(Box<Self>, Box<Self>),
    /// Floating-point addition (`a +. b`).
    FloatAdd(Box<Self>, Box<Self>),
    /// Float-to-int truncation (`int_of_float e`).
    FloatToInt(Box<Self>),
    /// Boolean negation (`not e`).
    BoolNot(Box<Self>),
    /// Typed `if cond then then_br else else_br` conditional.
    IfThenElse {
        /// Boolean condition expression.
        cond: Box<Self>,
        /// Then-branch expression.
        then_br: Box<Self>,
        /// Else-branch expression.
        else_br: Box<Self>,
        /// Common static result type.
        result_ty: FuzzTy,
    },
    /// GADT format synthesis (`Printf.sprintf "%d:%s" i (Format.asprintf "%B" b)`).
    FormatSprintf {
        /// Integer `%d` argument.
        int_expr: Box<Self>,
        /// Boolean `%B` argument formatted via `Format.asprintf`.
        bool_expr: Box<Self>,
    },
    /// `String.length s` projection.
    StringLen(Box<Self>),
    /// Binary positional tuple `(a, b)`.
    TuplePair(Box<Self>, Box<Self>),
    /// OCaml 5.4 labeled tuple `(~x:a, ~y:b)`.
    LabeledTuplePair(Box<Self>, Box<Self>),
    /// Pattern-destructuring `let pat = bound in body` binding.
    LetPatIn {
        /// Destructuring [`FuzzPat`] (`Tuple`, `LabeledTuple`, or `Var`).
        pat: FuzzPat,
        /// Bound value expression.
        bound: Box<Self>,
        /// Guard tuple expression silencing unused-binder warnings under `-w +a`.
        used_vars_guard: String,
        /// Body expression evaluated in the extended scope.
        body: Box<Self>,
        /// Static type of `body`.
        result_ty: FuzzTy,
    },
    /// Typed `'a option` constructor (`None` or `Some v`).
    OptionLit {
        /// Element type `'a`.
        elem_ty: FuzzTy,
        /// Optional element payload.
        value: Option<Box<Self>>,
    },
    /// Pattern match over an `int option` scrutinee.
    MatchOption {
        /// `int option` scrutinee expression.
        scrutinee: Box<Self>,
        /// Variable bound in `Some v`.
        some_var: String,
        /// `Some` branch expression.
        some_arm: Box<Self>,
        /// `None` branch expression.
        none_arm: Box<Self>,
        /// Static result type.
        result_ty: FuzzTy,
    },
    /// Typed `'a list` literal.
    ListLit {
        /// Element type `'a`.
        elem_ty: FuzzTy,
        /// Ordered list elements.
        elems: Vec<Self>,
    },
    /// `[@tail_mod_cons]` list map + sum (`int list -> int`).
    TmcListMapSum(Box<Self>),
    /// OCaml 5.4 `'a iarray` immutable array literal.
    IarrayLit {
        /// Element type `'a`.
        elem_ty: FuzzTy,
        /// Ordered immutable array elements.
        elems: Vec<Self>,
    },
    /// `Iarray.length ia` projection.
    IarrayLen(Box<Self>),
    /// Mutually recursive `mut_tree_a` / `mut_tree_b` constructor (`LeafA` or `NodeA (h, LinkB c)`).
    AdtConstruct {
        /// Head integer payload.
        head: Box<Self>,
        /// Optional recursive `mut_tree_a` child linked via `LinkB`.
        child: Option<Box<Self>>,
    },
    /// Pattern match evaluating a mutually recursive `mut_tree_a` value to `int`.
    MatchAdt(Box<Self>),
    /// Parameterized `int gadt_expr` constructor (`GInt` or `GIf (GBool c, GAdd (...), GInt 0)`).
    GadtConstruct(GadtShape),
    /// Locally-abstract `type a.` GADT evaluator application (`eval_gadt e`).
    EvalGadt(Box<Self>),
    /// Mutable + `[@atomic]` record literal (`fuzz_rec`).
    RecordLit {
        /// Immutable `tag_id` integer field.
        tag: Box<Self>,
        /// Mutable `mut_acc` initial integer field.
        mut_init: Box<Self>,
        /// `[@atomic]` `atom_cnt` initial integer field.
        atom_init: Box<Self>,
    },
    /// In-place mutable field write + `Atomic.Loc.fetch_and_add [%atomic.loc r.atom_cnt]` operation.
    RecordMutateAndAtomicLoc {
        /// Target `fuzz_rec` expression.
        rec_expr: Box<Self>,
        /// Delta added to `r.mut_acc`.
        mut_delta: Box<Self>,
        /// Delta added via `[%atomic.loc r.atom_cnt]`.
        atom_delta: Box<Self>,
    },
    /// Polymorphic variant constructor (`[ `Alpha of int | `Beta of bool ]`).
    PolyVarConstruct(PolyVarPayload),
    /// Pattern match reducing `[ `Alpha of int | `Beta of bool ]` to `int`.
    MatchPolyVar(Box<Self>),
    /// Immediate object expression (`object val mutable x = ... method get = ... method bump = ... end`).
    ObjectLit(Box<Self>),
    /// Method dispatch mutating `o#bump delta` and reading `o#get`.
    ObjectBumpGet {
        /// Target immediate object expression.
        obj: Box<Self>,
        /// Integer delta passed to `#bump`.
        delta: Box<Self>,
    },
    /// Typed curried closure `(fun (param : param_ty) -> body)`.
    Lambda {
        /// Parameter identifier.
        param: String,
        /// Parameter static type.
        param_ty: FuzzTy,
        /// Closure body expression.
        body: Box<Self>,
        /// Closure return static type.
        ret_ty: FuzzTy,
    },
    /// Function application `(func arg)`.
    Apply {
        /// Function expression of type `arg.ty() -> ret_ty`.
        func: Box<Self>,
        /// Argument expression.
        arg: Box<Self>,
        /// Result static type.
        ret_ty: FuzzTy,
    },
    /// Cross-module call into `.mli`-sealed abstract type with labeled `~delta` and optional `?scale`.
    CompanionSealedCall {
        /// Companion module name (e.g. `"Fuzz_sig_0"`).
        companion_mod: String,
        /// Initial hidden counter seed passed to `<Mod>.make`.
        init: Box<Self>,
        /// Labeled `~delta` argument passed to `<Mod>.step`.
        delta: Box<Self>,
        /// Optional `?scale` argument passed to `<Mod>.step`.
        opt_scale: Option<Box<Self>>,
    },
    /// Applicative & generative functors + first-class `(module M : BOX)` + `'a. 'a -> 'a` + modular explicit.
    FunctorFirstClassExplicit {
        /// Companion module name exporting `BOX`, `MakeApp`, and `MakeGen`.
        companion_mod: String,
        /// Base integer bound inside the local `BOX` structure.
        base_expr: Box<Self>,
    },
    /// Algebraic effect invocation `Effect.perform (<Eff> <payload>)` valid only when `<Eff>` is active.
    EffectPerform {
        /// Active effect constructor (`EffOuter` or `EffInner`).
        effect: FuzzActiveEffect,
        /// `int` payload passed to the effect constructor.
        payload: Box<Self>,
    },
    /// Nested deep `match ... with effect` handlers forwarding unhandled `EffOuter` across the inner handler.
    NestedEffectHandler {
        /// Inner body synthesized with both `EffInner` and `EffOuter` active.
        inner_body: Box<Self>,
        /// Multiplier applied when resuming `EffInner`.
        inner_scale: i32,
        /// Additive bias applied when the outer handler resumes forwarded `EffOuter`.
        outer_bias: i32,
    },
    /// `Effect.Shallow.fiber` + `Effect.Shallow.continue_with` single-step shallow effect block.
    ShallowEffectBlock {
        /// Integer payload performed via `EffShallow`.
        payload: Box<Self>,
        /// Offset added when resuming the shallow continuation.
        resume_add: i32,
    },
    /// Bounded `Domain.spawn` + `Atomic.fetch_and_add` + `Gc.major_slice` + `Gc.compact` + `Marshal` round-trip.
    DomainAtomicGcMarshal {
        /// Initial `Atomic.t` integer value.
        init_expr: Box<Self>,
        /// Delta added inside the spawned `Domain`.
        spawn_delta: Box<Self>,
        /// First-order `mut_tree_a` value round-tripped through `Marshal.to_string` / `Marshal.from_string`.
        adt_expr: Box<Self>,
    },
}

impl FuzzExpr {
    /// Computes the exact static [`FuzzTy`] of this [`FuzzExpr`].
    ///
    /// # Returns
    /// Static [`FuzzTy`] of `self`.
    #[must_use]
    pub fn ty(&self) -> FuzzTy {
        match self {
            Self::IntLit(_)
            | Self::IntAdd(_, _)
            | Self::FloatToInt(_)
            | Self::StringLen(_)
            | Self::TmcListMapSum(_)
            | Self::IarrayLen(_)
            | Self::MatchAdt(_)
            | Self::EvalGadt(_)
            | Self::RecordMutateAndAtomicLoc { .. }
            | Self::MatchPolyVar(_)
            | Self::ObjectBumpGet { .. }
            | Self::CompanionSealedCall { .. }
            | Self::FunctorFirstClassExplicit { .. }
            | Self::EffectPerform { .. }
            | Self::NestedEffectHandler { .. }
            | Self::ShallowEffectBlock { .. }
            | Self::DomainAtomicGcMarshal { .. } => FuzzTy::Int,
            Self::FloatLit(_) | Self::FloatAdd(_, _) => FuzzTy::Float,
            Self::BoolLit(_) | Self::BoolNot(_) => FuzzTy::Bool,
            Self::StringLit(_) | Self::FormatSprintf { .. } => FuzzTy::String,
            Self::Var { ty, .. } => ty.clone(),
            Self::IfThenElse { result_ty, .. }
            | Self::LetPatIn { result_ty, .. }
            | Self::MatchOption { result_ty, .. } => result_ty.clone(),
            Self::TuplePair(lhs, rhs) => FuzzTy::Tuple(Box::new(lhs.ty()), Box::new(rhs.ty())),
            Self::LabeledTuplePair(lhs, rhs) => {
                FuzzTy::LabeledTuple(Box::new(lhs.ty()), Box::new(rhs.ty()))
            }
            Self::OptionLit { elem_ty, .. } => FuzzTy::Option(Box::new(elem_ty.clone())),
            Self::ListLit { elem_ty, .. } => FuzzTy::List(Box::new(elem_ty.clone())),
            Self::IarrayLit { elem_ty, .. } => FuzzTy::Iarray(Box::new(elem_ty.clone())),
            Self::AdtConstruct { .. } => FuzzTy::Adt,
            Self::GadtConstruct(_) => FuzzTy::Gadt,
            Self::RecordLit { .. } => FuzzTy::Record,
            Self::PolyVarConstruct(_) => FuzzTy::PolyVariant,
            Self::ObjectLit(_) => FuzzTy::Object,
            Self::Lambda {
                param_ty, ret_ty, ..
            } => FuzzTy::Arrow(Box::new(param_ty.clone()), Box::new(ret_ty.clone())),
            Self::Apply { ret_ty, .. } => ret_ty.clone(),
        }
    }

    /// Reports whether `self` is already equal to its type's canonical zero/empty constant leaf.
    ///
    /// # Returns
    /// `true` iff `self == &self.ty().zero_leaf_expr()`.
    #[must_use]
    pub fn is_minimal_leaf(&self) -> bool {
        *self == self.ty().zero_leaf_expr()
    }

    /// Reports whether `self` is closed (no free [`Self::Var`] and no unshielded [`Self::EffectPerform`]).
    ///
    /// # Returns
    /// `true` when `self` has no lexical variable references or unhandled effect performs.
    #[must_use]
    pub fn is_closed_for_hoist(&self) -> bool {
        !self.has_free_var() && !self.has_unshielded_effect()
    }

    /// Checks whether any [`Self::Var`] node occurs inside `self`.
    ///
    /// # Returns
    /// `true` if `self` references a lexical variable.
    fn has_free_var(&self) -> bool {
        matches!(self, Self::Var { .. }) || self.direct_children().iter().any(Self::has_free_var)
    }

    /// Checks whether an [`Self::EffectPerform`] occurs outside an enclosing effect handler node.
    ///
    /// # Returns
    /// `true` if `self` performs an effect requiring an enclosing handler.
    fn has_unshielded_effect(&self) -> bool {
        if matches!(self, Self::EffectPerform { .. }) {
            return true;
        }
        if matches!(
            self,
            Self::NestedEffectHandler { .. } | Self::ShallowEffectBlock { .. }
        ) {
            return false;
        }
        self.direct_children()
            .iter()
            .any(Self::has_unshielded_effect)
    }

    /// Returns the ordered direct child [`FuzzExpr`] subtrees of `self` for uniform traversal and shrinking.
    ///
    /// # Returns
    /// Cloned vector of direct child expressions (`Vec::new()` for leaf nodes).
    #[must_use]
    pub fn direct_children(&self) -> Vec<Self> {
        match self {
            Self::IntLit(_)
            | Self::FloatLit(_)
            | Self::BoolLit(_)
            | Self::StringLit(_)
            | Self::Var { .. } => Vec::new(),
            Self::FloatToInt(e)
            | Self::BoolNot(e)
            | Self::StringLen(e)
            | Self::TmcListMapSum(e)
            | Self::IarrayLen(e)
            | Self::MatchAdt(e)
            | Self::EvalGadt(e)
            | Self::MatchPolyVar(e)
            | Self::ObjectLit(e)
            | Self::Lambda { body: e, .. }
            | Self::FunctorFirstClassExplicit { base_expr: e, .. }
            | Self::EffectPerform { payload: e, .. }
            | Self::NestedEffectHandler { inner_body: e, .. }
            | Self::ShallowEffectBlock { payload: e, .. }
            | Self::GadtConstruct(GadtShape::Const(e))
            | Self::PolyVarConstruct(PolyVarPayload::AlphaInt(e) | PolyVarPayload::BetaBool(e)) => {
                vec![(**e).clone()]
            }
            Self::IntAdd(a, b)
            | Self::FloatAdd(a, b)
            | Self::FormatSprintf {
                int_expr: a,
                bool_expr: b,
            }
            | Self::TuplePair(a, b)
            | Self::LabeledTuplePair(a, b)
            | Self::LetPatIn {
                bound: a, body: b, ..
            }
            | Self::ObjectBumpGet { obj: a, delta: b }
            | Self::Apply {
                func: a, arg: b, ..
            } => vec![(**a).clone(), (**b).clone()],
            Self::IfThenElse {
                cond: a,
                then_br: b,
                else_br: c,
                ..
            }
            | Self::MatchOption {
                scrutinee: a,
                some_arm: b,
                none_arm: c,
                ..
            }
            | Self::GadtConstruct(GadtShape::CondAdd {
                cond: a,
                left: b,
                right: c,
            })
            | Self::RecordLit {
                tag: a,
                mut_init: b,
                atom_init: c,
            }
            | Self::RecordMutateAndAtomicLoc {
                rec_expr: a,
                mut_delta: b,
                atom_delta: c,
            }
            | Self::DomainAtomicGcMarshal {
                init_expr: a,
                spawn_delta: b,
                adt_expr: c,
            } => {
                vec![(**a).clone(), (**b).clone(), (**c).clone()]
            }
            Self::OptionLit { value, .. } => value
                .as_ref()
                .map_or_else(Vec::new, |v| vec![(**v).clone()]),
            Self::ListLit { elems, .. } | Self::IarrayLit { elems, .. } => elems.clone(),
            Self::AdtConstruct { head, child } => child.as_ref().map_or_else(
                || vec![(**head).clone()],
                |c| vec![(**head).clone(), (**c).clone()],
            ),
            Self::CompanionSealedCall {
                init,
                delta,
                opt_scale,
                ..
            } => opt_scale.as_ref().map_or_else(
                || vec![(**init).clone(), (**delta).clone()],
                |sc| vec![(**init).clone(), (**delta).clone(), (**sc).clone()],
            ),
        }
    }
}
