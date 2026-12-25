// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Fuel-bounded type- and effect-directed OCaml 5.5 expression synthesis.

use std::num::NonZeroUsize;

use crate::DeterministicRng;

use super::{
    AstSynthEnv, FuzzActiveEffect, FuzzExpr, FuzzPat, FuzzTy, GadtShape, PolyVarPayload,
    choose_from_slice,
};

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
