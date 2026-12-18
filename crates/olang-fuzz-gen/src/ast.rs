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
fn choose_from_slice<'a, T>(items: &'a [T], rng: &mut DeterministicRng) -> Option<&'a T> {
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

    /// Rebuilds `self` replacing its direct child subtrees with `new_children` in [`Self::direct_children`] order.
    ///
    /// # Arguments
    /// * `new_children` - Replacement direct child expressions.
    ///
    /// # Returns
    /// Rebuilt [`FuzzExpr`] preserving static [`FuzzTy`].
    #[must_use]
    pub fn replace_direct_children(&self, new_children: &[Self]) -> Self {
        let mut it = new_children.iter();
        match self {
            Self::IntLit(_)
            | Self::FloatLit(_)
            | Self::BoolLit(_)
            | Self::StringLit(_)
            | Self::Var { .. } => self.clone(),
            Self::FloatToInt(e) => Self::FloatToInt(Box::new(next_or(&mut it, e))),
            Self::BoolNot(e) => Self::BoolNot(Box::new(next_or(&mut it, e))),
            Self::StringLen(e) => Self::StringLen(Box::new(next_or(&mut it, e))),
            Self::TmcListMapSum(e) => Self::TmcListMapSum(Box::new(next_or(&mut it, e))),
            Self::IarrayLen(e) => Self::IarrayLen(Box::new(next_or(&mut it, e))),
            Self::MatchAdt(e) => Self::MatchAdt(Box::new(next_or(&mut it, e))),
            Self::EvalGadt(e) => Self::EvalGadt(Box::new(next_or(&mut it, e))),
            Self::MatchPolyVar(e) => Self::MatchPolyVar(Box::new(next_or(&mut it, e))),
            Self::ObjectLit(e) => Self::ObjectLit(Box::new(next_or(&mut it, e))),
            Self::Lambda {
                param,
                param_ty,
                body,
                ret_ty,
            } => Self::Lambda {
                param: param.clone(),
                param_ty: param_ty.clone(),
                body: Box::new(next_or(&mut it, body)),
                ret_ty: ret_ty.clone(),
            },
            Self::FunctorFirstClassExplicit {
                companion_mod,
                base_expr,
            } => rebuild_functor_explicit_node(companion_mod, base_expr, &mut it),
            Self::EffectPerform { effect, payload } => Self::EffectPerform {
                effect: *effect,
                payload: Box::new(next_or(&mut it, payload)),
            },
            Self::NestedEffectHandler {
                inner_body,
                inner_scale,
                outer_bias,
            } => rebuild_nested_effect_node(inner_body, *inner_scale, *outer_bias, &mut it),
            Self::ShallowEffectBlock {
                payload,
                resume_add,
            } => rebuild_shallow_effect_node(payload, *resume_add, &mut it),
            Self::GadtConstruct(GadtShape::Const(e)) => {
                Self::GadtConstruct(GadtShape::Const(Box::new(next_or(&mut it, e))))
            }
            Self::PolyVarConstruct(payload) => rebuild_poly_var_node(payload, &mut it),
            Self::IntAdd(a, b) => {
                Self::IntAdd(Box::new(next_or(&mut it, a)), Box::new(next_or(&mut it, b)))
            }
            Self::FloatAdd(a, b) => {
                Self::FloatAdd(Box::new(next_or(&mut it, a)), Box::new(next_or(&mut it, b)))
            }
            Self::TuplePair(a, b) => {
                Self::TuplePair(Box::new(next_or(&mut it, a)), Box::new(next_or(&mut it, b)))
            }
            Self::LabeledTuplePair(a, b) => {
                Self::LabeledTuplePair(Box::new(next_or(&mut it, a)), Box::new(next_or(&mut it, b)))
            }
            other @ (Self::IfThenElse { .. }
            | Self::FormatSprintf { .. }
            | Self::LetPatIn { .. }
            | Self::OptionLit { .. }
            | Self::MatchOption { .. }
            | Self::ListLit { .. }
            | Self::IarrayLit { .. }
            | Self::AdtConstruct { .. }
            | Self::GadtConstruct(GadtShape::CondAdd { .. })
            | Self::RecordLit { .. }
            | Self::RecordMutateAndAtomicLoc { .. }
            | Self::ObjectBumpGet { .. }
            | Self::Apply { .. }
            | Self::CompanionSealedCall { .. }
            | Self::DomainAtomicGcMarshal { .. }) => other.rebuild_multi_child(new_children),
        }
    }

    /// Rebuilds binary-struct, ternary, and container [`FuzzExpr`] variants from `new_children`.
    ///
    /// # Arguments
    /// * `new_children` - Replacement direct child expressions.
    ///
    /// # Returns
    /// Rebuilt [`FuzzExpr`] (or `self.clone()` for leaf/unary variants).
    #[must_use]
    pub fn rebuild_multi_child(&self, new_children: &[Self]) -> Self {
        let mut it = new_children.iter();
        match self {
            Self::FormatSprintf {
                int_expr,
                bool_expr,
            } => Self::FormatSprintf {
                int_expr: Box::new(next_or(&mut it, int_expr)),
                bool_expr: Box::new(next_or(&mut it, bool_expr)),
            },
            Self::LetPatIn {
                pat,
                bound,
                used_vars_guard,
                body,
                result_ty,
            } => rebuild_let_pat_node(pat, bound, used_vars_guard, body, result_ty, &mut it),
            Self::ObjectBumpGet { obj, delta } => Self::ObjectBumpGet {
                obj: Box::new(next_or(&mut it, obj)),
                delta: Box::new(next_or(&mut it, delta)),
            },
            Self::Apply { func, arg, ret_ty } => Self::Apply {
                func: Box::new(next_or(&mut it, func)),
                arg: Box::new(next_or(&mut it, arg)),
                ret_ty: ret_ty.clone(),
            },
            Self::IfThenElse {
                cond,
                then_br,
                else_br,
                result_ty,
            } => rebuild_if_node(cond, then_br, else_br, result_ty, &mut it),
            Self::MatchOption {
                scrutinee,
                some_var,
                some_arm,
                none_arm,
                result_ty,
            } => {
                rebuild_match_opt_node(scrutinee, some_var, some_arm, none_arm, result_ty, &mut it)
            }
            Self::GadtConstruct(GadtShape::CondAdd { cond, left, right }) => {
                rebuild_gadt_cond_add_node(cond, left, right, &mut it)
            }
            other @ (Self::IntLit(_)
            | Self::FloatLit(_)
            | Self::BoolLit(_)
            | Self::StringLit(_)
            | Self::Var { .. }
            | Self::IntAdd(..)
            | Self::FloatAdd(..)
            | Self::FloatToInt(_)
            | Self::BoolNot(_)
            | Self::StringLen(_)
            | Self::TuplePair(..)
            | Self::LabeledTuplePair(..)
            | Self::OptionLit { .. }
            | Self::ListLit { .. }
            | Self::TmcListMapSum(_)
            | Self::IarrayLit { .. }
            | Self::IarrayLen(_)
            | Self::AdtConstruct { .. }
            | Self::MatchAdt(_)
            | Self::GadtConstruct(GadtShape::Const(_))
            | Self::EvalGadt(_)
            | Self::RecordLit { .. }
            | Self::RecordMutateAndAtomicLoc { .. }
            | Self::PolyVarConstruct(_)
            | Self::MatchPolyVar(_)
            | Self::ObjectLit(_)
            | Self::Lambda { .. }
            | Self::CompanionSealedCall { .. }
            | Self::FunctorFirstClassExplicit { .. }
            | Self::EffectPerform { .. }
            | Self::NestedEffectHandler { .. }
            | Self::ShallowEffectBlock { .. }
            | Self::DomainAtomicGcMarshal { .. }) => {
                other.rebuild_record_or_container(new_children)
            }
        }
    }

    /// Rebuilds record, container, ADT, companion-call, and domain [`FuzzExpr`] variants from `new_children`.
    ///
    /// # Arguments
    /// * `new_children` - Replacement direct child expressions.
    ///
    /// # Returns
    /// Rebuilt [`FuzzExpr`] (or `self.clone()` for other variants).
    #[must_use]
    pub fn rebuild_record_or_container(&self, new_children: &[Self]) -> Self {
        let mut it = new_children.iter();
        match self {
            Self::RecordLit {
                tag,
                mut_init,
                atom_init,
            } => Self::RecordLit {
                tag: Box::new(next_or(&mut it, tag)),
                mut_init: Box::new(next_or(&mut it, mut_init)),
                atom_init: Box::new(next_or(&mut it, atom_init)),
            },
            Self::RecordMutateAndAtomicLoc {
                rec_expr,
                mut_delta,
                atom_delta,
            } => rebuild_record_mutate_node(rec_expr, mut_delta, atom_delta, &mut it),
            Self::DomainAtomicGcMarshal {
                init_expr,
                spawn_delta,
                adt_expr,
            } => rebuild_domain_gc_node(init_expr, spawn_delta, adt_expr, &mut it),
            Self::OptionLit { elem_ty, value } => Self::OptionLit {
                elem_ty: elem_ty.clone(),
                value: value.as_ref().map(|v| Box::new(next_or(&mut it, v))),
            },
            Self::ListLit { elem_ty, .. } => Self::ListLit {
                elem_ty: elem_ty.clone(),
                elems: new_children.to_vec(),
            },
            Self::IarrayLit { elem_ty, .. } => Self::IarrayLit {
                elem_ty: elem_ty.clone(),
                elems: new_children.to_vec(),
            },
            Self::AdtConstruct { head, child } => Self::AdtConstruct {
                head: Box::new(next_or(&mut it, head)),
                child: child.as_ref().map(|c| Box::new(next_or(&mut it, c))),
            },
            Self::CompanionSealedCall {
                companion_mod,
                init,
                delta,
                opt_scale,
            } => rebuild_companion_call_node(
                companion_mod,
                init,
                delta,
                opt_scale.as_deref(),
                &mut it,
            ),
            Self::IntLit(_)
            | Self::FloatLit(_)
            | Self::BoolLit(_)
            | Self::StringLit(_)
            | Self::Var { .. }
            | Self::IntAdd(_, _)
            | Self::FloatAdd(_, _)
            | Self::FloatToInt(_)
            | Self::BoolNot(_)
            | Self::IfThenElse { .. }
            | Self::FormatSprintf { .. }
            | Self::StringLen(_)
            | Self::TuplePair(_, _)
            | Self::LabeledTuplePair(_, _)
            | Self::LetPatIn { .. }
            | Self::MatchOption { .. }
            | Self::TmcListMapSum(_)
            | Self::IarrayLen(_)
            | Self::MatchAdt(_)
            | Self::GadtConstruct(_)
            | Self::EvalGadt(_)
            | Self::PolyVarConstruct(_)
            | Self::MatchPolyVar(_)
            | Self::ObjectLit(_)
            | Self::ObjectBumpGet { .. }
            | Self::Lambda { .. }
            | Self::Apply { .. }
            | Self::FunctorFirstClassExplicit { .. }
            | Self::EffectPerform { .. }
            | Self::NestedEffectHandler { .. }
            | Self::ShallowEffectBlock { .. } => self.clone(),
        }
    }

    /// Renders this [`FuzzExpr`] into parenthesized, warning-free OCaml 5.5 expression syntax.
    ///
    /// # Returns
    /// Valid OCaml 5.5 expression string of static type `self.ty()`.
    #[must_use]
    pub fn render(&self) -> String {
        match self {
            Self::IntLit(n) => format!("({n})"),
            Self::FloatLit(n) => render_float_lit(*n),
            Self::BoolLit(b) => String::from(if *b { "true" } else { "false" }),
            Self::StringLit(s) => format!("{s:?}"),
            Self::Var { name, .. } => name.clone(),
            Self::IntAdd(a, b) => format!("({} + {})", a.render(), b.render()),
            Self::FloatAdd(a, b) => format!("({} +. {})", a.render(), b.render()),
            Self::FloatToInt(e) => format!("(int_of_float {})", e.render()),
            Self::BoolNot(e) => format!("(not {})", e.render()),
            Self::IfThenElse {
                cond,
                then_br,
                else_br,
                ..
            } => render_if_expr(cond, then_br, else_br),
            Self::FormatSprintf {
                int_expr,
                bool_expr,
            } => render_format_sprintf(int_expr, bool_expr),
            Self::StringLen(s) => format!("(String.length {})", s.render()),
            Self::TuplePair(a, b) => format!("({}, {})", a.render(), b.render()),
            Self::LabeledTuplePair(a, b) => format!("(~x:{}, ~y:{})", a.render(), b.render()),
            Self::LetPatIn {
                pat,
                bound,
                used_vars_guard,
                body,
                ..
            } => render_let_pat_in(pat, bound, used_vars_guard, body),
            Self::OptionLit { elem_ty, value } => render_option_lit(elem_ty, value.as_deref()),
            Self::MatchOption {
                scrutinee,
                some_var,
                some_arm,
                none_arm,
                ..
            } => render_match_option(scrutinee, some_var, some_arm, none_arm),
            Self::ListLit { elem_ty, elems } => render_list_or_iarray(elem_ty, elems, "[", "]"),
            Self::TmcListMapSum(lst) => format!("(sum_int_list (tmc_map_inc {}))", lst.render()),
            Self::IarrayLit { elem_ty, elems } => {
                render_list_or_iarray(elem_ty, elems, "[| ", " |]")
            }
            Self::IarrayLen(ia) => format!("(Iarray.length {})", ia.render()),
            other @ (Self::AdtConstruct { .. }
            | Self::MatchAdt(_)
            | Self::GadtConstruct(_)
            | Self::EvalGadt(_)
            | Self::RecordLit { .. }
            | Self::RecordMutateAndAtomicLoc { .. }
            | Self::PolyVarConstruct(_)
            | Self::MatchPolyVar(_)
            | Self::ObjectLit(_)
            | Self::ObjectBumpGet { .. }
            | Self::Lambda { .. }
            | Self::Apply { .. }
            | Self::CompanionSealedCall { .. }
            | Self::FunctorFirstClassExplicit { .. }
            | Self::EffectPerform { .. }
            | Self::NestedEffectHandler { .. }
            | Self::ShallowEffectBlock { .. }
            | Self::DomainAtomicGcMarshal { .. }) => other.render_nominal_or_runtime(),
        }
    }

    /// Renders ADT, GADT, record, variant, object, closure, module, effect, and domain [`FuzzExpr`] nodes.
    ///
    /// # Returns
    /// Parenthesized OCaml 5.5 expression string (or `"0"` when called directly on scalar/container nodes).
    #[must_use]
    pub fn render_nominal_or_runtime(&self) -> String {
        match self {
            Self::AdtConstruct { head, child } => child.as_ref().map_or_else(
                || format!("(LeafA {})", head.render()),
                |c| format!("(NodeA ({}, LinkB {}))", head.render(), c.render()),
            ),
            Self::MatchAdt(e) => render_match_adt(e),
            Self::GadtConstruct(GadtShape::Const(v)) => format!("(GInt {})", v.render()),
            Self::GadtConstruct(GadtShape::CondAdd { cond, left, right }) => {
                render_gadt_cond_add(cond, left, right)
            }
            Self::EvalGadt(g) => format!("(eval_gadt {})", g.render()),
            Self::RecordLit {
                tag,
                mut_init,
                atom_init,
            } => render_record_lit(tag, mut_init, atom_init),
            Self::RecordMutateAndAtomicLoc {
                rec_expr,
                mut_delta,
                atom_delta,
            } => render_record_mutate(rec_expr, mut_delta, atom_delta),
            Self::PolyVarConstruct(payload) => render_poly_var_construct(payload),
            Self::MatchPolyVar(pv) => render_match_poly_var(pv),
            Self::ObjectLit(init) => format!(
                "(object val mutable x = {} method get = x method bump d = x <- x + d end)",
                init.render()
            ),
            Self::ObjectBumpGet { obj, delta } => format!(
                "(let o_b = {} in o_b#bump {}; o_b#get)",
                obj.render(),
                delta.render()
            ),
            other @ (Self::IntLit(_)
            | Self::FloatLit(_)
            | Self::BoolLit(_)
            | Self::StringLit(_)
            | Self::Var { .. }
            | Self::IntAdd(..)
            | Self::FloatAdd(..)
            | Self::FloatToInt(_)
            | Self::BoolNot(_)
            | Self::IfThenElse { .. }
            | Self::FormatSprintf { .. }
            | Self::StringLen(_)
            | Self::TuplePair(..)
            | Self::LabeledTuplePair(..)
            | Self::LetPatIn { .. }
            | Self::OptionLit { .. }
            | Self::MatchOption { .. }
            | Self::ListLit { .. }
            | Self::TmcListMapSum(_)
            | Self::IarrayLit { .. }
            | Self::IarrayLen(_)
            | Self::Lambda { .. }
            | Self::Apply { .. }
            | Self::CompanionSealedCall { .. }
            | Self::FunctorFirstClassExplicit { .. }
            | Self::EffectPerform { .. }
            | Self::NestedEffectHandler { .. }
            | Self::ShallowEffectBlock { .. }
            | Self::DomainAtomicGcMarshal { .. }) => other.render_module_effect_or_domain(),
        }
    }

    /// Renders closure, module, functor, algebraic-effect, and domain [`FuzzExpr`] nodes.
    ///
    /// # Returns
    /// Parenthesized OCaml 5.5 expression string (or `"0"` when called directly on other variants).
    #[must_use]
    pub fn render_module_effect_or_domain(&self) -> String {
        match self {
            Self::Lambda {
                param,
                param_ty,
                body,
                ..
            } => format!(
                "(fun ({param} : {}) -> let _ = {param} in {})",
                param_ty.render_ocaml_type(),
                body.render()
            ),
            Self::Apply { func, arg, .. } => format!("({} {})", func.render(), arg.render()),
            Self::CompanionSealedCall {
                companion_mod,
                init,
                delta,
                opt_scale,
            } => render_companion_call(companion_mod, init, delta, opt_scale.as_deref()),
            Self::FunctorFirstClassExplicit {
                companion_mod,
                base_expr,
            } => format!(
                "(let bv = {} in let module BLoc = struct let base = bv end in let module AInst = {companion_mod}.MakeApp (BLoc) in let module GInst = {companion_mod}.MakeGen (BLoc) () in AInst.out + GInst.out + apply_poly_explicit (fun z -> z) (module BLoc))",
                base_expr.render()
            ),
            Self::EffectPerform { effect, payload } => format!(
                "(Effect.perform ({} {}))",
                effect.constructor_name(),
                payload.render()
            ),
            Self::NestedEffectHandler {
                inner_body,
                inner_scale,
                outer_bias,
            } => format!(
                "(match (match {} with v_in -> v_in | effect (EffInner x_in), k_in -> Effect.Deep.continue k_in (x_in * ({inner_scale}))) with v_out -> v_out | effect (EffOuter y_out), k_out -> Effect.Deep.continue k_out (y_out + ({outer_bias})))",
                inner_body.render()
            ),
            Self::ShallowEffectBlock {
                payload,
                resume_add,
            } => format!("(run_shallow_once {} ({resume_add}))", payload.render()),
            Self::DomainAtomicGcMarshal {
                init_expr,
                spawn_delta,
                adt_expr,
            } => format!(
                "(run_domain_gc_marshal {} {} {})",
                init_expr.render(),
                spawn_delta.render(),
                adt_expr.render()
            ),
            Self::IntLit(_)
            | Self::FloatLit(_)
            | Self::BoolLit(_)
            | Self::StringLit(_)
            | Self::Var { .. }
            | Self::IntAdd(_, _)
            | Self::FloatAdd(_, _)
            | Self::FloatToInt(_)
            | Self::BoolNot(_)
            | Self::IfThenElse { .. }
            | Self::FormatSprintf { .. }
            | Self::StringLen(_)
            | Self::TuplePair(_, _)
            | Self::LabeledTuplePair(_, _)
            | Self::LetPatIn { .. }
            | Self::OptionLit { .. }
            | Self::MatchOption { .. }
            | Self::ListLit { .. }
            | Self::TmcListMapSum(_)
            | Self::IarrayLit { .. }
            | Self::IarrayLen(_)
            | Self::AdtConstruct { .. }
            | Self::MatchAdt(_)
            | Self::GadtConstruct(_)
            | Self::EvalGadt(_)
            | Self::RecordLit { .. }
            | Self::RecordMutateAndAtomicLoc { .. }
            | Self::PolyVarConstruct(_)
            | Self::MatchPolyVar(_)
            | Self::ObjectLit(_)
            | Self::ObjectBumpGet { .. } => String::from("0"),
        }
    }
}

/// Pulls the next child from `it` or clones `fallback` when `it` is exhausted.
///
/// # Arguments
/// * `it` - Slice iterator over replacement children.
/// * `fallback` - Existing child expression retained if `it` has ended.
///
/// # Returns
/// Replacement or fallback [`FuzzExpr`].
fn next_or(it: &mut std::slice::Iter<'_, FuzzExpr>, fallback: &FuzzExpr) -> FuzzExpr {
    it.next().cloned().unwrap_or_else(|| fallback.clone())
}

/// Rebuilds a [`FuzzExpr::FunctorFirstClassExplicit`] node from `it`.
///
/// # Arguments
/// * `companion_mod` - Companion module identifier.
/// * `base_expr` - Fallback base integer expression.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::FunctorFirstClassExplicit`].
fn rebuild_functor_explicit_node(
    companion_mod: &str,
    base_expr: &FuzzExpr,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::FunctorFirstClassExplicit {
        companion_mod: companion_mod.to_owned(),
        base_expr: Box::new(next_or(it, base_expr)),
    }
}

/// Rebuilds a [`FuzzExpr::NestedEffectHandler`] node from `it`.
///
/// # Arguments
/// * `inner_body` - Fallback inner handler body expression.
/// * `inner_scale` - Multiplier for `EffInner`.
/// * `outer_bias` - Additive bias for forwarded `EffOuter`.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::NestedEffectHandler`].
fn rebuild_nested_effect_node(
    inner_body: &FuzzExpr,
    inner_scale: i32,
    outer_bias: i32,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::NestedEffectHandler {
        inner_body: Box::new(next_or(it, inner_body)),
        inner_scale,
        outer_bias,
    }
}

/// Rebuilds a [`FuzzExpr::ShallowEffectBlock`] node from `it`.
///
/// # Arguments
/// * `payload` - Fallback payload expression.
/// * `resume_add` - Offset added upon shallow continuation resume.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::ShallowEffectBlock`].
fn rebuild_shallow_effect_node(
    payload: &FuzzExpr,
    resume_add: i32,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::ShallowEffectBlock {
        payload: Box::new(next_or(it, payload)),
        resume_add,
    }
}

/// Rebuilds a [`FuzzExpr::PolyVarConstruct`] node from `it`.
///
/// # Arguments
/// * `payload` - Existing [`PolyVarPayload`] variant.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::PolyVarConstruct`].
fn rebuild_poly_var_node(
    payload: &PolyVarPayload,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    match payload {
        PolyVarPayload::AlphaInt(e) => {
            FuzzExpr::PolyVarConstruct(PolyVarPayload::AlphaInt(Box::new(next_or(it, e))))
        }
        PolyVarPayload::BetaBool(e) => {
            FuzzExpr::PolyVarConstruct(PolyVarPayload::BetaBool(Box::new(next_or(it, e))))
        }
    }
}

/// Rebuilds a [`FuzzExpr::LetPatIn`] node from `it`.
///
/// # Arguments
/// * `pat` - Destructuring [`FuzzPat`].
/// * `bound` - Fallback bound expression.
/// * `used_vars_guard` - Unused-variable guard tuple expression.
/// * `body` - Fallback body expression.
/// * `result_ty` - Static result [`FuzzTy`].
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::LetPatIn`].
fn rebuild_let_pat_node(
    pat: &FuzzPat,
    bound: &FuzzExpr,
    used_vars_guard: &str,
    body: &FuzzExpr,
    result_ty: &FuzzTy,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::LetPatIn {
        pat: pat.clone(),
        bound: Box::new(next_or(it, bound)),
        used_vars_guard: used_vars_guard.to_owned(),
        body: Box::new(next_or(it, body)),
        result_ty: result_ty.clone(),
    }
}

/// Rebuilds a [`FuzzExpr::IfThenElse`] node from `it`.
///
/// # Arguments
/// * `cond` - Fallback condition expression.
/// * `then_br` - Fallback then-branch expression.
/// * `else_br` - Fallback else-branch expression.
/// * `result_ty` - Common static result [`FuzzTy`].
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::IfThenElse`].
fn rebuild_if_node(
    cond: &FuzzExpr,
    then_br: &FuzzExpr,
    else_br: &FuzzExpr,
    result_ty: &FuzzTy,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::IfThenElse {
        cond: Box::new(next_or(it, cond)),
        then_br: Box::new(next_or(it, then_br)),
        else_br: Box::new(next_or(it, else_br)),
        result_ty: result_ty.clone(),
    }
}

/// Rebuilds a [`FuzzExpr::MatchOption`] node from `it`.
///
/// # Arguments
/// * `scrutinee` - Fallback option scrutinee expression.
/// * `some_var` - `Some` binder variable name.
/// * `some_arm` - Fallback `Some` arm expression.
/// * `none_arm` - Fallback `None` arm expression.
/// * `result_ty` - Static result [`FuzzTy`].
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::MatchOption`].
fn rebuild_match_opt_node(
    scrutinee: &FuzzExpr,
    some_var: &str,
    some_arm: &FuzzExpr,
    none_arm: &FuzzExpr,
    result_ty: &FuzzTy,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::MatchOption {
        scrutinee: Box::new(next_or(it, scrutinee)),
        some_var: some_var.to_owned(),
        some_arm: Box::new(next_or(it, some_arm)),
        none_arm: Box::new(next_or(it, none_arm)),
        result_ty: result_ty.clone(),
    }
}

/// Rebuilds a [`GadtShape::CondAdd`] [`FuzzExpr::GadtConstruct`] node from `it`.
///
/// # Arguments
/// * `cond` - Fallback boolean condition child.
/// * `left` - Fallback left integer child.
/// * `right` - Fallback right integer child.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::GadtConstruct`].
fn rebuild_gadt_cond_add_node(
    cond: &FuzzExpr,
    left: &FuzzExpr,
    right: &FuzzExpr,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::GadtConstruct(GadtShape::CondAdd {
        cond: Box::new(next_or(it, cond)),
        left: Box::new(next_or(it, left)),
        right: Box::new(next_or(it, right)),
    })
}

/// Rebuilds a [`FuzzExpr::RecordMutateAndAtomicLoc`] node from `it`.
///
/// # Arguments
/// * `rec_expr` - Fallback target record expression.
/// * `mut_delta` - Fallback mutable-field delta expression.
/// * `atom_delta` - Fallback atomic-location delta expression.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::RecordMutateAndAtomicLoc`].
fn rebuild_record_mutate_node(
    rec_expr: &FuzzExpr,
    mut_delta: &FuzzExpr,
    atom_delta: &FuzzExpr,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::RecordMutateAndAtomicLoc {
        rec_expr: Box::new(next_or(it, rec_expr)),
        mut_delta: Box::new(next_or(it, mut_delta)),
        atom_delta: Box::new(next_or(it, atom_delta)),
    }
}

/// Rebuilds a [`FuzzExpr::DomainAtomicGcMarshal`] node from `it`.
///
/// # Arguments
/// * `init_expr` - Fallback initial atomic integer expression.
/// * `spawn_delta` - Fallback spawned-domain delta expression.
/// * `adt_expr` - Fallback marshaled ADT expression.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::DomainAtomicGcMarshal`].
fn rebuild_domain_gc_node(
    init_expr: &FuzzExpr,
    spawn_delta: &FuzzExpr,
    adt_expr: &FuzzExpr,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::DomainAtomicGcMarshal {
        init_expr: Box::new(next_or(it, init_expr)),
        spawn_delta: Box::new(next_or(it, spawn_delta)),
        adt_expr: Box::new(next_or(it, adt_expr)),
    }
}

/// Rebuilds a [`FuzzExpr::CompanionSealedCall`] node from `it`.
///
/// # Arguments
/// * `companion_mod` - Companion module name.
/// * `init` - Fallback initial counter expression.
/// * `delta` - Fallback labeled `~delta` expression.
/// * `opt_scale` - Optional fallback `?scale` expression.
/// * `it` - Replacement child iterator.
///
/// # Returns
/// Rebuilt [`FuzzExpr::CompanionSealedCall`].
fn rebuild_companion_call_node(
    companion_mod: &str,
    init: &FuzzExpr,
    delta: &FuzzExpr,
    opt_scale: Option<&FuzzExpr>,
    it: &mut std::slice::Iter<'_, FuzzExpr>,
) -> FuzzExpr {
    FuzzExpr::CompanionSealedCall {
        companion_mod: companion_mod.to_owned(),
        init: Box::new(next_or(it, init)),
        delta: Box::new(next_or(it, delta)),
        opt_scale: opt_scale.map(|sc| Box::new(next_or(it, sc))),
    }
}

/// Renders a [`FuzzExpr::FloatLit`] integer seed into warning-free OCaml `float` syntax.
///
/// # Arguments
/// * `n` - Signed integer seed (`0` renders as `(0.0)`).
///
/// # Returns
/// Parenthesized OCaml `float` expression string.
fn render_float_lit(n: i32) -> String {
    if n == 0 {
        String::from("(0.0)")
    } else {
        format!("(float_of_int ({n}))")
    }
}

/// Renders a [`FuzzExpr::IfThenElse`] conditional into parenthesized OCaml syntax.
///
/// # Arguments
/// * `cond` - Boolean condition expression.
/// * `then_br` - Then-branch expression.
/// * `else_br` - Else-branch expression.
///
/// # Returns
/// Parenthesized OCaml `if ... then ... else ...` expression string.
fn render_if_expr(cond: &FuzzExpr, then_br: &FuzzExpr, else_br: &FuzzExpr) -> String {
    format!(
        "(if {} then {} else {})",
        cond.render(),
        then_br.render(),
        else_br.render()
    )
}

/// Renders a [`FuzzExpr::FormatSprintf`] GADT format call (`Printf.sprintf` + `Format.asprintf`).
///
/// # Arguments
/// * `int_expr` - Integer `%d` argument expression.
/// * `bool_expr` - Boolean `%B` argument expression.
///
/// # Returns
/// Parenthesized OCaml format expression string.
fn render_format_sprintf(int_expr: &FuzzExpr, bool_expr: &FuzzExpr) -> String {
    format!(
        "(Printf.sprintf \"%d:%s\" {} (Format.asprintf \"%B\" {}))",
        int_expr.render(),
        bool_expr.render()
    )
}

/// Renders a [`FuzzExpr::LetPatIn`] destructuring binding with an unused-variable guard.
///
/// # Arguments
/// * `pat` - Destructuring [`FuzzPat`].
/// * `bound` - Bound value expression.
/// * `used_vars_guard` - Guard expression referencing bound identifiers.
/// * `body` - Body expression evaluated in the extended scope.
///
/// # Returns
/// Parenthesized OCaml `let ... in ...` expression string.
fn render_let_pat_in(
    pat: &FuzzPat,
    bound: &FuzzExpr,
    used_vars_guard: &str,
    body: &FuzzExpr,
) -> String {
    format!(
        "(let {} = {} in let _ = {used_vars_guard} in {})",
        pat.render(),
        bound.render(),
        body.render()
    )
}

/// Renders a [`GadtShape::CondAdd`] parameterized `int gadt_expr` constructor expression.
///
/// # Arguments
/// * `cond` - Boolean condition expression wrapped in `GBool`.
/// * `left` - Left integer operand wrapped in `GInt`.
/// * `right` - Right integer operand wrapped in `GInt`.
///
/// # Returns
/// Parenthesized OCaml `GIf` GADT constructor string.
fn render_gadt_cond_add(cond: &FuzzExpr, left: &FuzzExpr, right: &FuzzExpr) -> String {
    format!(
        "(GIf (GBool {}, GAdd (GInt {}, GInt {}), GInt 0))",
        cond.render(),
        left.render(),
        right.render()
    )
}

/// Renders a [`FuzzExpr::RecordLit`] `fuzz_rec` literal expression.
///
/// # Arguments
/// * `tag` - Immutable `tag_id` field expression.
/// * `mut_init` - Initial `mut_acc` field expression.
/// * `atom_init` - Initial `[@atomic]` `atom_cnt` field expression.
///
/// # Returns
/// Parenthesized OCaml `fuzz_rec` literal string.
fn render_record_lit(tag: &FuzzExpr, mut_init: &FuzzExpr, atom_init: &FuzzExpr) -> String {
    format!(
        "({{ tag_id = {}; mut_acc = {}; atom_cnt = {} }})",
        tag.render(),
        mut_init.render(),
        atom_init.render()
    )
}

/// Renders an annotated `'a option` constructor literal.
///
/// # Arguments
/// * `elem_ty` - Element [`FuzzTy`].
/// * `value` - Optional payload expression.
///
/// # Returns
/// Annotated OCaml `Some`/`None` expression string.
fn render_option_lit(elem_ty: &FuzzTy, value: Option<&FuzzExpr>) -> String {
    let annot = FuzzTy::Option(Box::new(elem_ty.clone())).render_ocaml_type();
    value.map_or_else(
        || format!("(None : {annot})"),
        |v| format!("(Some {} : {annot})", v.render()),
    )
}

/// Renders a pattern match over an `'a option` scrutinee using [`FuzzPat`].
///
/// # Arguments
/// * `scrutinee` - Option expression.
/// * `some_var` - Binder name in `Some`.
/// * `some_arm` - `Some` branch expression.
/// * `none_arm` - `None` branch expression.
///
/// # Returns
/// Parenthesized OCaml `match` expression string.
fn render_match_option(
    scrutinee: &FuzzExpr,
    some_var: &str,
    some_arm: &FuzzExpr,
    none_arm: &FuzzExpr,
) -> String {
    let p_some = FuzzPat::OptionSome(some_var.to_owned()).render();
    let p_none = FuzzPat::OptionNone.render();
    format!(
        "(match {} with {p_some} -> (let _ = {some_var} in {}) | {p_none} -> {})",
        scrutinee.render(),
        some_arm.render(),
        none_arm.render()
    )
}

/// Renders an annotated list (`[...]`) or OCaml 5.4 immutable array (`[| ... |]`) literal.
///
/// # Arguments
/// * `elem_ty` - Element [`FuzzTy`].
/// * `elems` - Slice of element expressions.
/// * `open_delim` - Opening delimiter (`"["` or `"[| "`).
/// * `close_delim` - Closing delimiter (`"]"` or `" |]"`).
///
/// # Returns
/// Type-annotated OCaml list or `iarray` literal string.
fn render_list_or_iarray(
    elem_ty: &FuzzTy,
    elems: &[FuzzExpr],
    open_delim: &str,
    close_delim: &str,
) -> String {
    let body = elems
        .iter()
        .map(FuzzExpr::render)
        .collect::<Vec<String>>()
        .join("; ");
    let container_ty = if open_delim == "[" {
        FuzzTy::List(Box::new(elem_ty.clone()))
    } else {
        FuzzTy::Iarray(Box::new(elem_ty.clone()))
    };
    format!(
        "({open_delim}{body}{close_delim} : {})",
        container_ty.render_ocaml_type()
    )
}

/// Renders a pattern match over a mutually recursive `mut_tree_a` expression using [`FuzzPat`].
///
/// # Arguments
/// * `expr` - Target `mut_tree_a` expression.
///
/// # Returns
/// Parenthesized OCaml `match` expression string.
fn render_match_adt(expr: &FuzzExpr) -> String {
    let p_leaf = FuzzPat::AdtLeafA(String::from("va")).render();
    let p_node = FuzzPat::AdtNodeA {
        val_bind: String::from("va"),
        sub_bind: String::from("sb"),
    }
    .render();
    format!(
        "(match {} with {p_leaf} -> va | {p_node} -> va + eval_tree_b sb)",
        expr.render()
    )
}

/// Renders an in-place mutable record update paired with `[%atomic.loc r.atom_cnt]` atomic fetch-and-add.
///
/// # Arguments
/// * `rec_expr` - Target `fuzz_rec` expression.
/// * `mut_delta` - Delta added to `mut_acc`.
/// * `atom_delta` - Delta added via `Atomic.Loc.fetch_and_add`.
///
/// # Returns
/// Parenthesized OCaml expression string.
fn render_record_mutate(
    rec_expr: &FuzzExpr,
    mut_delta: &FuzzExpr,
    atom_delta: &FuzzExpr,
) -> String {
    format!(
        "(let r_m = {} in r_m.mut_acc <- r_m.mut_acc + {}; let prev_a = Atomic.Loc.fetch_and_add [%atomic.loc r_m.atom_cnt] {} in r_m.mut_acc + prev_a + r_m.tag_id + Atomic.Loc.get [%atomic.loc r_m.atom_cnt])",
        rec_expr.render(),
        mut_delta.render(),
        atom_delta.render()
    )
}

/// Renders a type-annotated polymorphic variant constructor expression.
///
/// # Arguments
/// * `payload` - [`PolyVarPayload`] constructor variant.
///
/// # Returns
/// Annotated OCaml polymorphic variant expression string.
fn render_poly_var_construct(payload: &PolyVarPayload) -> String {
    let ty_str = FuzzTy::PolyVariant.render_ocaml_type();
    match payload {
        PolyVarPayload::AlphaInt(n) => format!("(`Alpha {} : {ty_str})", n.render()),
        PolyVarPayload::BetaBool(b) => format!("(`Beta {} : {ty_str})", b.render()),
    }
}

/// Renders a pattern match over `[ `Alpha of int | `Beta of bool ]` using [`FuzzPat`].
///
/// # Arguments
/// * `pv` - Polymorphic variant scrutinee expression.
///
/// # Returns
/// Parenthesized OCaml `match` expression string.
fn render_match_poly_var(pv: &FuzzExpr) -> String {
    let p_a = FuzzPat::PolyAlpha(String::from("pa")).render();
    let p_b = FuzzPat::PolyBeta(String::from("pb")).render();
    format!(
        "(match {} with {p_a} -> pa | {p_b} -> if pb then 1 else 0)",
        pv.render()
    )
}

/// Renders a cross-module `.mli`-sealed call with labeled `~delta` and optional `?scale`.
///
/// # Arguments
/// * `companion_mod` - Companion OCaml module name.
/// * `init` - Seed expression passed to `<Mod>.make`.
/// * `delta` - Labeled `~delta` expression.
/// * `opt_scale` - Optional `?scale` expression.
///
/// # Returns
/// Parenthesized OCaml call expression string.
fn render_companion_call(
    companion_mod: &str,
    init: &FuzzExpr,
    delta: &FuzzExpr,
    opt_scale: Option<&FuzzExpr>,
) -> String {
    opt_scale.map_or_else(
        || {
            format!(
                "(let hc = {companion_mod}.make {} in {companion_mod}.step hc ~delta:{} ())",
                init.render(),
                delta.render()
            )
        },
        |sc| {
            format!(
                "(let hc = {companion_mod}.make {} in {companion_mod}.step hc ~delta:{} ~scale:{} ())",
                init.render(),
                delta.render(),
                sc.render()
            )
        },
    )
}

/// Recursively synthesizes a guaranteed-terminating, well-typed [`FuzzExpr`] of `target_ty` bounded by `fuel`.
///
/// # Arguments
/// * `target_ty` - Required static [`FuzzTy`] of the synthesized expression.
/// * `fuel` - Maximum recursion depth (`0` emits a base leaf expression).
/// * `env` - Lexical typing and active-effect environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Synthesized [`FuzzExpr`] whose `.ty()` equals `target_ty`.
pub fn synthesize_expr(
    target_ty: &FuzzTy,
    fuel: usize,
    env: &AstSynthEnv,
    rng: &mut DeterministicRng,
) -> FuzzExpr {
    if fuel == 0 {
        return target_ty.sample_leaf_expr(env, rng);
    }
    let sub_fuel = fuel.saturating_sub(1);
    match target_ty {
        FuzzTy::Int => synthesize_int_expr(sub_fuel, env, rng),
        FuzzTy::Float => {
            if (rng.next_u64() & 1) == 0 {
                FuzzExpr::FloatAdd(
                    Box::new(synthesize_expr(&FuzzTy::Float, sub_fuel, env, rng)),
                    Box::new(synthesize_expr(&FuzzTy::Float, sub_fuel, env, rng)),
                )
            } else {
                target_ty.sample_leaf_expr(env, rng)
            }
        }
        FuzzTy::Bool => {
            if (rng.next_u64() & 1) == 0 {
                FuzzExpr::BoolNot(Box::new(synthesize_expr(&FuzzTy::Bool, sub_fuel, env, rng)))
            } else {
                target_ty.sample_leaf_expr(env, rng)
            }
        }
        FuzzTy::String => {
            if (rng.next_u64() & 1) == 0 {
                FuzzExpr::FormatSprintf {
                    int_expr: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
                    bool_expr: Box::new(synthesize_expr(&FuzzTy::Bool, sub_fuel, env, rng)),
                }
            } else {
                target_ty.sample_leaf_expr(env, rng)
            }
        }
        FuzzTy::Tuple(lhs, rhs) => FuzzExpr::TuplePair(
            Box::new(synthesize_expr(lhs, sub_fuel, env, rng)),
            Box::new(synthesize_expr(rhs, sub_fuel, env, rng)),
        ),
        FuzzTy::LabeledTuple(lhs, rhs) => FuzzExpr::LabeledTuplePair(
            Box::new(synthesize_expr(lhs, sub_fuel, env, rng)),
            Box::new(synthesize_expr(rhs, sub_fuel, env, rng)),
        ),
        FuzzTy::Option(inner) => FuzzExpr::OptionLit {
            elem_ty: (**inner).clone(),
            value: ((rng.next_u64() & 1) == 0)
                .then(|| Box::new(synthesize_expr(inner, sub_fuel, env, rng))),
        },
        FuzzTy::List(inner) => FuzzExpr::ListLit {
            elem_ty: (**inner).clone(),
            elems: (0..usize::from(rng.next_bounded_u8(1, 3)))
                .map(|_| synthesize_expr(inner, sub_fuel, env, rng))
                .collect(),
        },
        FuzzTy::Iarray(inner) => FuzzExpr::IarrayLit {
            elem_ty: (**inner).clone(),
            elems: (0..usize::from(rng.next_bounded_u8(1, 2)))
                .map(|_| synthesize_expr(inner, sub_fuel, env, rng))
                .collect(),
        },
        FuzzTy::Adt => FuzzExpr::AdtConstruct {
            head: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            child: ((rng.next_u64() & 1) == 0)
                .then(|| Box::new(synthesize_expr(&FuzzTy::Adt, sub_fuel, env, rng))),
        },
        FuzzTy::Gadt => synthesize_gadt_expr(sub_fuel, env, rng),
        FuzzTy::Record => FuzzExpr::RecordLit {
            tag: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            mut_init: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            atom_init: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
        },
        FuzzTy::PolyVariant => synthesize_poly_var_expr(sub_fuel, env, rng),
        FuzzTy::Arrow(param_ty, ret_ty) => {
            synthesize_arrow_expr(param_ty, ret_ty, sub_fuel, env, rng)
        }
        FuzzTy::Object => {
            FuzzExpr::ObjectLit(Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)))
        }
    }
}

/// Synthesizes a parameterized `int gadt_expr` [`FuzzExpr::GadtConstruct`].
///
/// # Arguments
/// * `sub_fuel` - Decremented recursion fuel.
/// * `env` - Current lexical environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Synthesized [`FuzzExpr::GadtConstruct`].
fn synthesize_gadt_expr(
    sub_fuel: usize,
    env: &AstSynthEnv,
    rng: &mut DeterministicRng,
) -> FuzzExpr {
    let shape = if (rng.next_u64() & 1) == 0 {
        GadtShape::CondAdd {
            cond: Box::new(synthesize_expr(&FuzzTy::Bool, sub_fuel, env, rng)),
            left: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            right: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
        }
    } else {
        GadtShape::Const(Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)))
    };
    FuzzExpr::GadtConstruct(shape)
}

/// Synthesizes a polymorphic variant [`FuzzExpr::PolyVarConstruct`].
///
/// # Arguments
/// * `sub_fuel` - Decremented recursion fuel.
/// * `env` - Current lexical environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Synthesized [`FuzzExpr::PolyVarConstruct`].
fn synthesize_poly_var_expr(
    sub_fuel: usize,
    env: &AstSynthEnv,
    rng: &mut DeterministicRng,
) -> FuzzExpr {
    let payload = if (rng.next_u64() & 1) == 0 {
        PolyVarPayload::AlphaInt(Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)))
    } else {
        PolyVarPayload::BetaBool(Box::new(synthesize_expr(&FuzzTy::Bool, sub_fuel, env, rng)))
    };
    FuzzExpr::PolyVarConstruct(payload)
}

/// Synthesizes a typed curried closure [`FuzzExpr::Lambda`] clearing outer active effects.
///
/// # Arguments
/// * `param_ty` - Parameter [`FuzzTy`].
/// * `ret_ty` - Return [`FuzzTy`].
/// * `sub_fuel` - Decremented recursion fuel.
/// * `env` - Enclosing lexical environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Synthesized [`FuzzExpr::Lambda`].
fn synthesize_arrow_expr(
    param_ty: &FuzzTy,
    ret_ty: &FuzzTy,
    sub_fuel: usize,
    env: &AstSynthEnv,
    rng: &mut DeterministicRng,
) -> FuzzExpr {
    let param = format!("fn_p_{}", env.bind_depth);
    let mut body_env = env.without_effects();
    if *param_ty == FuzzTy::Int {
        body_env.int_vars.push(param.clone());
    } else if *param_ty == FuzzTy::Bool {
        body_env.bool_vars.push(param.clone());
    }
    FuzzExpr::Lambda {
        param,
        param_ty: param_ty.clone(),
        body: Box::new(synthesize_expr(ret_ty, sub_fuel, &body_env, rng)),
        ret_ty: ret_ty.clone(),
    }
}

/// Synthesizes one of 21 recursive `int`-producing [`FuzzExpr`] rules (including active effect performs).
///
/// # Arguments
/// * `sub_fuel` - Decremented recursion fuel.
/// * `env` - Lexical typing and active-effect environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Synthesized `int`-typed [`FuzzExpr`].
pub fn synthesize_int_expr(
    sub_fuel: usize,
    env: &AstSynthEnv,
    rng: &mut DeterministicRng,
) -> FuzzExpr {
    if rng.next_u64().trailing_zeros() >= 2
        && let Some(effect) = choose_from_slice(&env.active_effects, rng).copied()
    {
        return FuzzExpr::EffectPerform {
            effect,
            payload: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
        };
    }
    let twenty = NonZeroUsize::MIN.saturating_add(19);
    let slot = rng.next_index(twenty);
    synthesize_int_expr_for_slot(slot, sub_fuel, env, rng)
}

/// Synthesizes the `int`-typed [`FuzzExpr`] selected by `slot` (`0..20`).
///
/// # Arguments
/// * `slot` - Rule selector index (`0..20`).
/// * `sub_fuel` - Decremented recursion fuel.
/// * `env` - Lexical typing and active-effect environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Synthesized `int`-typed [`FuzzExpr`].
pub fn synthesize_int_expr_for_slot(
    slot: usize,
    sub_fuel: usize,
    env: &AstSynthEnv,
    rng: &mut DeterministicRng,
) -> FuzzExpr {
    match slot {
        0 => FuzzExpr::IntAdd(
            Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
        ),
        1 => FuzzExpr::IfThenElse {
            cond: Box::new(synthesize_expr(&FuzzTy::Bool, sub_fuel, env, rng)),
            then_br: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            else_br: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            result_ty: FuzzTy::Int,
        },
        2 => FuzzExpr::FloatToInt(Box::new(synthesize_expr(
            &FuzzTy::Float,
            sub_fuel,
            env,
            rng,
        ))),
        3 => FuzzExpr::StringLen(Box::new(synthesize_expr(
            &FuzzTy::String,
            sub_fuel,
            env,
            rng,
        ))),
        4 => synthesize_let_tuple_int(sub_fuel, env, rng),
        5 => synthesize_let_labeled_tuple_int(sub_fuel, env, rng),
        6 => synthesize_match_option_int(sub_fuel, env, rng),
        7 => FuzzExpr::TmcListMapSum(Box::new(synthesize_expr(
            &FuzzTy::List(Box::new(FuzzTy::Int)),
            sub_fuel,
            env,
            rng,
        ))),
        8 => FuzzExpr::IarrayLen(Box::new(synthesize_expr(
            &FuzzTy::Iarray(Box::new(FuzzTy::Int)),
            sub_fuel,
            env,
            rng,
        ))),
        9 => FuzzExpr::MatchAdt(Box::new(synthesize_expr(&FuzzTy::Adt, sub_fuel, env, rng))),
        _ => synthesize_int_expr_high_slot(slot, sub_fuel, env, rng),
    }
}

/// Synthesizes `int`-typed [`FuzzExpr`] rules for slots `10..20`.
///
/// # Arguments
/// * `slot` - Rule selector index (`>= 10`).
/// * `sub_fuel` - Decremented recursion fuel.
/// * `env` - Lexical typing and active-effect environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Synthesized `int`-typed [`FuzzExpr`].
fn synthesize_int_expr_high_slot(
    slot: usize,
    sub_fuel: usize,
    env: &AstSynthEnv,
    rng: &mut DeterministicRng,
) -> FuzzExpr {
    match slot {
        10 => FuzzExpr::EvalGadt(Box::new(synthesize_expr(&FuzzTy::Gadt, sub_fuel, env, rng))),
        11 => FuzzExpr::RecordMutateAndAtomicLoc {
            rec_expr: Box::new(synthesize_expr(&FuzzTy::Record, sub_fuel, env, rng)),
            mut_delta: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            atom_delta: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
        },
        12 => FuzzExpr::MatchPolyVar(Box::new(synthesize_expr(
            &FuzzTy::PolyVariant,
            sub_fuel,
            env,
            rng,
        ))),
        13 => FuzzExpr::ObjectBumpGet {
            obj: Box::new(synthesize_expr(&FuzzTy::Object, sub_fuel, env, rng)),
            delta: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
        },
        14 => {
            let arrow_ty = FuzzTy::Arrow(Box::new(FuzzTy::Int), Box::new(FuzzTy::Int));
            FuzzExpr::Apply {
                func: Box::new(synthesize_expr(&arrow_ty, sub_fuel, env, rng)),
                arg: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
                ret_ty: FuzzTy::Int,
            }
        }
        15 => FuzzExpr::CompanionSealedCall {
            companion_mod: env.companion_mod.clone(),
            init: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            delta: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            opt_scale: ((rng.next_u64() & 1) == 0)
                .then(|| Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng))),
        },
        16 => FuzzExpr::FunctorFirstClassExplicit {
            companion_mod: env.companion_mod.clone(),
            base_expr: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
        },
        17 => synthesize_nested_effect_handler(sub_fuel, env, rng),
        18 => FuzzExpr::ShallowEffectBlock {
            payload: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            resume_add: rng.next_small_i32(),
        },
        _ => FuzzExpr::DomainAtomicGcMarshal {
            init_expr: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            spawn_delta: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
            adt_expr: Box::new(synthesize_expr(&FuzzTy::Adt, sub_fuel, env, rng)),
        },
    }
}

/// Synthesizes a nested deep effect handler forwarding unhandled `EffOuter` across an inner `EffInner` handler.
///
/// # Arguments
/// * `sub_fuel` - Decremented recursion fuel.
/// * `env` - Enclosing lexical environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Synthesized [`FuzzExpr::NestedEffectHandler`].
fn synthesize_nested_effect_handler(
    sub_fuel: usize,
    env: &AstSynthEnv,
    rng: &mut DeterministicRng,
) -> FuzzExpr {
    let mut handler_env = env.clone();
    handler_env.active_effects.push(FuzzActiveEffect::EffOuter);
    handler_env.active_effects.push(FuzzActiveEffect::EffInner);
    handler_env.bind_depth = env.bind_depth.saturating_add(1);
    let inner_first = FuzzExpr::EffectPerform {
        effect: FuzzActiveEffect::EffInner,
        payload: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, &handler_env, rng)),
    };
    let outer_forwarded = FuzzExpr::EffectPerform {
        effect: FuzzActiveEffect::EffOuter,
        payload: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, &handler_env, rng)),
    };
    FuzzExpr::NestedEffectHandler {
        inner_body: Box::new(FuzzExpr::IntAdd(
            Box::new(inner_first),
            Box::new(outer_forwarded),
        )),
        inner_scale: rng.next_small_i32().clamp(-4, 4),
        outer_bias: rng.next_small_i32(),
    }
}

/// Synthesizes a `let (ta, tb) = ... in ...` positional tuple destructuring expression.
///
/// # Arguments
/// * `sub_fuel` - Decremented recursion fuel.
/// * `env` - Current lexical environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Synthesized `int`-typed [`FuzzExpr::LetPatIn`].
fn synthesize_let_tuple_int(
    sub_fuel: usize,
    env: &AstSynthEnv,
    rng: &mut DeterministicRng,
) -> FuzzExpr {
    let d = env.bind_depth;
    let va = format!("ta_{d}");
    let vb = format!("tb_{d}");
    let tup_ty = FuzzTy::Tuple(Box::new(FuzzTy::Int), Box::new(FuzzTy::Int));
    let bound = Box::new(synthesize_expr(&tup_ty, sub_fuel, env, rng));
    let mut next_env = env.clone();
    next_env.bind_depth = d.saturating_add(1);
    next_env.int_vars.push(va.clone());
    next_env.int_vars.push(vb.clone());
    let guard = format!("({va}, {vb})");
    let pat = FuzzPat::Tuple(Box::new(FuzzPat::Var(va)), Box::new(FuzzPat::Var(vb)));
    FuzzExpr::LetPatIn {
        pat,
        bound,
        used_vars_guard: guard,
        body: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, &next_env, rng)),
        result_ty: FuzzTy::Int,
    }
}

/// Synthesizes a `let (~x:lx, ~y:ly) = ... in ...` OCaml 5.4 labeled-tuple destructuring expression.
///
/// # Arguments
/// * `sub_fuel` - Decremented recursion fuel.
/// * `env` - Current lexical environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Synthesized `int`-typed [`FuzzExpr::LetPatIn`].
fn synthesize_let_labeled_tuple_int(
    sub_fuel: usize,
    env: &AstSynthEnv,
    rng: &mut DeterministicRng,
) -> FuzzExpr {
    let d = env.bind_depth;
    let vx = format!("lx_{d}");
    let vy = format!("ly_{d}");
    let lt_ty = FuzzTy::LabeledTuple(Box::new(FuzzTy::Int), Box::new(FuzzTy::Bool));
    let bound = Box::new(synthesize_expr(&lt_ty, sub_fuel, env, rng));
    let mut next_env = env.clone();
    next_env.bind_depth = d.saturating_add(1);
    next_env.int_vars.push(vx.clone());
    next_env.bool_vars.push(vy.clone());
    let guard = format!("({vx}, {vy})");
    let pat = FuzzPat::LabeledTuple {
        x_bind: vx,
        y_bind: vy,
    };
    FuzzExpr::LetPatIn {
        pat,
        bound,
        used_vars_guard: guard,
        body: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, &next_env, rng)),
        result_ty: FuzzTy::Int,
    }
}

/// Synthesizes a `match opt with Some sv -> ... | None -> ...` option-matching expression.
///
/// # Arguments
/// * `sub_fuel` - Decremented recursion fuel.
/// * `env` - Current lexical environment.
/// * `rng` - Mutable [`DeterministicRng`].
///
/// # Returns
/// Synthesized `int`-typed [`FuzzExpr::MatchOption`].
fn synthesize_match_option_int(
    sub_fuel: usize,
    env: &AstSynthEnv,
    rng: &mut DeterministicRng,
) -> FuzzExpr {
    let d = env.bind_depth;
    let sv = format!("sv_{d}");
    let opt_ty = FuzzTy::Option(Box::new(FuzzTy::Int));
    let scrutinee = Box::new(synthesize_expr(&opt_ty, sub_fuel, env, rng));
    let mut some_env = env.clone();
    some_env.bind_depth = d.saturating_add(1);
    some_env.int_vars.push(sv.clone());
    FuzzExpr::MatchOption {
        scrutinee,
        some_var: sv,
        some_arm: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, &some_env, rng)),
        none_arm: Box::new(synthesize_expr(&FuzzTy::Int, sub_fuel, env, rng)),
        result_ty: FuzzTy::Int,
    }
}
