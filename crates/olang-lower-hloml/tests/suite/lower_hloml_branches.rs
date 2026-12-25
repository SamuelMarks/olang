// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Deep branch, AST node, object/module/closure/pattern, and error-propagation coverage tests for `olang-lower-hloml`.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::{
    CtorDesc, CtorFlavor, ExternalDesc, FieldDesc, LowerCtx, attrs_have,
    closure_lower::{ClosureParamSpec, SavedScope, collect_free_vars_expr, extract_param_specs},
    compute_tag_hash_i64, format_mod_path_flat, lower_constant, lower_expr,
    lower_implementation_to_hloml, lower_interface_to_hloml, lower_type_id,
    lower_typed_module_to_hloml, lower_typed_module_to_spec,
    module_object_lower::{
        ActiveObjectSelf, ClassDesc, ModValDesc, lower_clone_object, lower_new_instance,
        lower_set_inst_var,
    },
    parse_ocaml_float_lit, parse_ocaml_int_lit,
    pattern_compile::{PatBindings, ScrutineeSpec, collect_pattern_vars, compile_single_pattern},
    sanitize_symbol, synthesize_builtin_value, value_name_str,
};
use olang_mlir::{
    BuilderFault, MeliorBackend,
    builder::{AttrFlag, FunctionBuilder, HlomlType, MlirType, SsaVal, SymbolVisibility},
};
use olang_sema::{
    SemaConfig, check_implementation,
    types::{
        AtomicFieldFlag, CtorInfo, CtorPayload, FieldInfo, GadtFlag, ObjRowId, PolyRowId, PrimTy,
        SemTypeKind, SigId, SkolemInfo, SkolemOrigin, Ty, TypeArena, TypeDeclInfo, TypeId,
        TypeScheme, UnboxedFlag, builtin_stamps,
    },
};
use olang_syntax::{
    ast::{
        AstArena, AttrPayload, AttrStyle, Attribute, Constant, FuncParam, InjectivityFlag, ModPath,
        MutableFlag, ParamLabel, PrivateFlag, QualIdent, ValueName, Variance,
    },
    lexer::{IntSuffix, Keyword},
};
use olang_types::{
    compiler::{
        AttrName, ClassExprId, ExprId, ExternalTypeTag, LowerIdent, ModExprId, OperatorIdent,
        PatId, SkolemId, StampId, StructItemId, TypeVarId, UpperIdent,
    },
    span::{ByteOffset, SourceSpan},
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` predicate.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "lower_hloml_branches",
            message: msg.to_owned(),
        })
    }
}

/// Generic `Clone` helper avoiding `clippy::clone_on_copy`.
///
/// # Arguments
/// * `val` - Value to clone.
///
/// # Returns
/// Cloned value.
fn clone_val<T: Clone>(val: &T) -> T {
    val.clone()
}

/// Lowers `src` and asserts verification succeeds.
///
/// # Arguments
/// * `src` - OCaml 5.5.2 implementation source.
///
/// # Returns
/// Verified MLIR text.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn lower_ml(src: &str) -> OlangResult<String> {
    let mut backend = MeliorBackend::new();
    let (v, _) = lower_implementation_to_hloml(
        Path::new("branch.ml"),
        src,
        &SemaConfig::default(),
        None,
        &mut backend,
    )?;
    Ok(v.as_str().to_owned())
}

/// Exercises scalar parsers, symbol helpers, metadata descriptors, and all `TypeArena` -> `MlirType` branches.
///
/// # Errors
/// Returns [`OlangError`] on unexpected values.
#[test]
fn scalar_parsers_helpers_and_type_lowering_branches() -> OlangResult<()> {
    check(
        sanitize_symbol("abc_1") == "abc_1"
            && sanitize_symbol("a-b.c") == "a_b_c"
            && sanitize_symbol("p/q^") == "p_q_x5e_"
            && sanitize_symbol("") == "u"
            && compute_tag_hash_i64("") == 0
            && compute_tag_hash_i64("Tag") > 0,
        "sanitize_symbol and compute_tag_hash_i64",
    )?;

    let v_id = ValueName::Ident(LowerIdent::new("x")?);
    let v_op = ValueName::Operator(OperatorIdent::new("+++")?);
    let v_kw = ValueName::KeywordOp(Keyword::Mod);
    check(
        value_name_str(&v_id) == "x"
            && value_name_str(&v_op) == "+++"
            && value_name_str(&v_kw) == "mod",
        "value_name_str arms",
    )?;

    let span = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let attr = Attribute {
        style: AttrStyle::ItemAt,
        name: AttrName::new("unboxed")?,
        payload: AttrPayload::Empty,
        span,
    };
    check(
        attrs_have(std::slice::from_ref(&attr), "unboxed") && !attrs_have(&[attr], "atomic"),
        "attrs_have",
    )?;

    check(
        parse_ocaml_int_lit("42") == 42
            && parse_ocaml_int_lit("+1_0") == 10
            && parse_ocaml_int_lit("-0x10") == -16
            && parse_ocaml_int_lit("0X20") == 32
            && parse_ocaml_int_lit("0o10") == 8
            && parse_ocaml_int_lit("0O11") == 9
            && parse_ocaml_int_lit("0b101") == 5
            && parse_ocaml_int_lit("0B110") == 6
            && parse_ocaml_int_lit("bad") == 0,
        "parse_ocaml_int_lit radices",
    )?;

    check(
        (parse_ocaml_float_lit("1_2.5") - 12.5).abs() < 1e-9
            && (parse_ocaml_float_lit("0x1.8p2") - 6.0).abs() < 1e-9
            && (parse_ocaml_float_lit("-0X2p-1") - (-1.0)).abs() < 1e-9
            && parse_ocaml_float_lit("0xzz").abs() < 1e-9,
        "parse_ocaml_float_lit decimal and hex",
    )?;

    let u_a = UpperIdent::new("A")?;
    let u_b = UpperIdent::new("B")?;
    let mp = ModPath::Apply(
        Box::new(ModPath::Dot(Box::new(ModPath::Ident(u_a)), u_b.clone())),
        Box::new(ModPath::Ident(u_b)),
    );
    check(
        format_mod_path_flat(&mp) == "A.B(B)",
        "format_mod_path_flat",
    )?;

    check_descriptor_traits()?;
    check_all_type_arena_arms()
}

/// Exercises `Clone`, `Debug`, and `PartialEq` across public lowering descriptors.
///
/// # Errors
/// Returns [`OlangError`] on trait check failure.
fn check_descriptor_traits() -> OlangResult<()> {
    let f1 = CtorFlavor::Adt;
    let f2 = CtorFlavor::Exn;
    let f3 = CtorFlavor::Effect;
    check(
        f1 == clone_val(&f1) && f1 != f2 && f2 != f3 && !format!("{f1:?}{f2:?}{f3:?}").is_empty(),
        "CtorFlavor traits",
    )?;
    let cd = CtorDesc {
        runtime_tag: 0,
        arity: 1,
        unboxed: UnboxedFlag::Boxed,
        flavor: f1,
        inline_fields: vec![String::from("a")],
    };
    let fd = FieldDesc {
        slot_index: 0,
        atomic: AtomicFieldFlag::Standard,
        unboxed: UnboxedFlag::Boxed,
        has_mutable_field: false,
        is_flat_float: false,
        all_fields: vec![String::from("a")],
    };
    let ed = ExternalDesc {
        primitive: String::from("p"),
        noalloc: AttrFlag::Enabled,
        arity: 1,
        ret_ty: MlirType::Hloml(HlomlType::Val),
        abi_sig: None,
        wasm_import: None,
        wasm_unit_domain: AttrFlag::Disabled,
    };
    let ssa = SsaVal {
        id: 0,
        ty: MlirType::Hloml(HlomlType::Val),
    };
    let mv = ModValDesc {
        ssa,
        slot_names: Vec::new(),
        sub_modules: BTreeMap::new(),
    };
    let cld = ClassDesc {
        ctor_val: ssa,
        self_pat: None,
        params: Vec::new(),
        inherited_bindings: Vec::new(),
        external_inherits: Vec::new(),
        ivar_inits: Vec::new(),
        methods: Vec::new(),
        initializers: Vec::new(),
    };
    let aos = ActiveObjectSelf {
        self_obj: ssa,
        ivar_slots: BTreeMap::new(),
        slot_delta: None,
    };
    let pb = PatBindings::default();
    let ss = ScrutineeSpec {
        val: ssa,
        sem_ty: None,
    };
    let cps = ClosureParamSpec {
        label: ParamLabel::Nolabel,
        has_default: AttrFlag::Disabled,
    };
    check(
        !format!(
            "{:?}{:?}{:?}{:?}{:?}{:?}{:?}{:?}{:?}",
            clone_val(&cd),
            clone_val(&fd),
            clone_val(&ed),
            clone_val(&mv),
            clone_val(&cld),
            clone_val(&aos),
            clone_val(&pb),
            clone_val(&ss),
            clone_val(&cps),
        )
        .is_empty(),
        "descriptor Clone/Debug",
    )
}

/// Exercises every `Ty` and `SemTypeKind` arm in `lower_type_id`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected lowered types.
fn check_all_type_arena_arms() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    check(
        lower_type_id(&arena, TypeId::new(999_999)) == MlirType::Hloml(HlomlType::Val),
        "out-of-bounds TypeId fallback",
    )?;
    for prim in [
        PrimTy::Unit,
        PrimTy::Bool,
        PrimTy::Char,
        PrimTy::Int,
        PrimTy::Int32,
        PrimTy::Int64,
        PrimTy::Nativeint,
        PrimTy::Float,
        PrimTy::String,
        PrimTy::Bytes,
        PrimTy::Exn,
    ] {
        let tid = arena.alloc(Ty::Prim(prim));
        let _ = lower_type_id(&arena, tid);
    }
    let f_ty = arena.alloc(Ty::Prim(PrimTy::Float));
    let i_ty = arena.alloc(Ty::Prim(PrimTy::Int));
    let arr_f = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::ARRAY,
        display_name: String::from("array"),
        args: vec![f_ty],
    });
    let arr_i = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::ARRAY,
        display_name: String::from("array"),
        args: vec![i_ty],
    });
    let arr_empty = arena.alloc(Ty::Constr {
        stamp: builtin_stamps::ARRAY,
        display_name: String::from("array"),
        args: Vec::new(),
    });
    check(
        lower_type_id(&arena, arr_f) == MlirType::Hloml(HlomlType::FloatArray)
            && lower_type_id(&arena, arr_i) == MlirType::Hloml(HlomlType::Array)
            && lower_type_id(&arena, arr_empty) == MlirType::Hloml(HlomlType::Array),
        "array vs floatarray lowering",
    )?;

    for stamp in [
        builtin_stamps::IARRAY,
        builtin_stamps::REF,
        builtin_stamps::LAZY_T,
        builtin_stamps::EFFECT_T,
        builtin_stamps::DEEP_CONT,
        builtin_stamps::SHALLOW_CONT,
        builtin_stamps::ATOMIC_T,
        builtin_stamps::ATOMIC_LOC,
        builtin_stamps::DOMAIN_T,
        builtin_stamps::DLS_KEY,
        StampId::new(888_888),
    ] {
        let t = arena.alloc(Ty::Constr {
            stamp,
            display_name: String::from("b"),
            args: Vec::new(),
        });
        let _ = lower_type_id(&arena, t);
    }

    check_custom_type_decls_and_compound_tys(&mut arena, i_ty)
}

/// Registers custom `TypeDeclInfo` variants (`Record`, `Variant`, `Open`, `Alias`, `Abstract`, `External`) and compound `Ty`s.
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `i_ty` - Pre-allocated `int` [`TypeId`].
///
/// # Errors
/// Returns [`OlangError`] on unexpected lowered types.
fn check_custom_type_decls_and_compound_tys(
    arena: &mut TypeArena,
    i_ty: TypeId,
) -> OlangResult<()> {
    let st_tmp = StampId::new(500);
    let kinds = [
        (
            UnboxedFlag::Unboxed,
            SemTypeKind::Record(vec![FieldInfo {
                name: String::from("f"),
                owner_stamp: st_tmp,
                owner_name: String::from("r"),
                type_params: Vec::new(),
                owner_args: Vec::new(),
                field_ty: i_ty,
                mutability: MutableFlag::Immutable,
                atomic: AtomicFieldFlag::Standard,
                slot_index: 0,
            }]),
        ),
        (
            UnboxedFlag::Unboxed,
            SemTypeKind::Variant(vec![CtorInfo {
                name: String::from("W"),
                owner_stamp: st_tmp,
                owner_name: String::from("v"),
                universal_vars: Vec::new(),
                existential_vars: Vec::new(),
                payload: CtorPayload::Tuple(vec![i_ty]),
                ret_args: Vec::new(),
                gadt_flag: GadtFlag::StandardAdt,
                runtime_tag: 0,
            }]),
        ),
        (UnboxedFlag::Boxed, SemTypeKind::Record(Vec::new())),
        (UnboxedFlag::Boxed, SemTypeKind::Variant(Vec::new())),
        (UnboxedFlag::Boxed, SemTypeKind::Open),
        (UnboxedFlag::Boxed, SemTypeKind::Alias(i_ty)),
        (UnboxedFlag::Boxed, SemTypeKind::Abstract),
        (
            UnboxedFlag::Boxed,
            SemTypeKind::External(ExternalTypeTag::new("ext")?),
        ),
    ];
    for (unboxed, kind) in kinds {
        let st = arena.fresh_stamp();
        arena.register_type_decl(TypeDeclInfo {
            stamp: st,
            display_name: String::from("custom"),
            param_vars: Vec::new(),
            variances: Vec::new(),
            injectivities: Vec::new(),
            manifest: None,
            kind,
            private_flag: PrivateFlag::Public,
            unboxed,
            local_scope_depth: None,
        });
        let c = arena.alloc(Ty::Constr {
            stamp: st,
            display_name: String::from("custom"),
            args: Vec::new(),
        });
        let _ = lower_type_id(arena, c);
    }

    let st_poly_unboxed = arena.fresh_stamp();
    arena.register_type_decl(TypeDeclInfo {
        stamp: st_poly_unboxed,
        display_name: String::from("pu"),
        param_vars: vec![TypeVarId::new(0)],
        variances: vec![Variance::Invariant],
        injectivities: vec![InjectivityFlag::NonInjective],
        manifest: None,
        kind: SemTypeKind::Abstract,
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Unboxed,
        local_scope_depth: None,
    });
    let cpu = arena.alloc(Ty::Constr {
        stamp: st_poly_unboxed,
        display_name: String::from("pu"),
        args: Vec::new(),
    });
    let _ = lower_type_id(arena, cpu);

    check_compound_tys(arena, i_ty, st_tmp);
    Ok(())
}

/// Exercises compound `Ty` variants (`Tuple`, `Arrow`, `ModArrow`, `PolyVariant`, `Object`, `Package`, `Poly`, `Var`, `Skolem`).
///
/// # Arguments
/// * `arena` - Mutable [`TypeArena`].
/// * `i_ty` - Pre-allocated `int` [`TypeId`].
/// * `st_tmp` - Scratch [`StampId`].
fn check_compound_tys(arena: &mut TypeArena, i_ty: TypeId, st_tmp: StampId) {
    for node in [
        Ty::Tuple(vec![(None, i_ty)]),
        Ty::Arrow {
            label: ParamLabel::Nolabel,
            domain: i_ty,
            codomain: i_ty,
        },
        Ty::ModArrow {
            param_name: None,
            param_stamp: st_tmp,
            sig_id: SigId::new(0),
            codomain: i_ty,
        },
        Ty::PolyVariant(PolyRowId::new(0)),
        Ty::Object(ObjRowId::new(0)),
        Ty::Package {
            sig_name: String::from("S"),
            sig_id: SigId::new(0),
            constraints: Vec::new(),
        },
        Ty::Poly(TypeScheme::mono(i_ty)),
        Ty::Var(TypeVarId::new(0)),
        Ty::Skolem(SkolemInfo {
            id: SkolemId::new(1),
            name: String::from("a"),
            scope_depth: 0,
            origin: SkolemOrigin::LocallyAbstract,
        }),
    ] {
        let tid = arena.alloc(node);
        let _ = lower_type_id(arena, tid);
    }
}

/// Exercises operators, intrinsics, indexing, bindings, modules, classes, objects, and `let rec` data cycles.
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
#[test]
fn expressions_intrinsics_modules_objects_and_closures_branches() -> OlangResult<()> {
    let ir1 = lower_ml(
        r#"
external ext_zero : int = "c_zero"
external ext_one : int -> int = "c_one" [@@noalloc]
external ext_poly : 'a. 'a -> 'a = "c_id"
type pv_base = [ `Alpha | `Beta of int ]
type pv_ext = [ pv_base | `Gamma ]
type inl_adt = EmptyC | BoxC of int * int | RecC of { mutable a : int; b : int }
type exn += MyExtExn of int
exception InlExn of { msg : string }
exception RebExn = Exit

let scalars () =
  let a = ((), false, true, 'z', "str", {|raw|}, 1.5, 42, 7l, 8L, 9n) in
  let b = (Int.max_int, Int.min_int) in
  let i = (1 + 2 - 3 * 4 / 2) mod 3 in
  let bw = (i land 7) lor (1 lxor (2 lsl 1)) lor (8 lsr 1) lor (8 asr 1) lor (lnot 3) in
  let u = (- bw) + (~- 1) in
  let fl = (1.0 +. 2.0 -. 0.5) *. 2.0 /. 1.5 +. (-. 1.0) +. (~-. 2.0) in
  let cmps = (1 = 1) && (1 <> 2) && (1 == 1) && (1 != 2) && (1 < 2) && (1 <= 2) && (2 > 1) && (2 >= 1) || (not true) in
  let r = ref 10 in
  r := !r + 1;
  let piped = !r |> (fun v -> v + 1) in
  let appd = (fun v -> v + 1) @@ piped in
  let e1 = ext_one 5 in
  let f_one = ext_one in
  let _ = (a, b, u, fl, cmps, appd, e1, f_one, ext_zero, ext_poly) in
  let (+) x y = x + y in
  1 + 2
"#,
    )?;
    check(
        ir1.contains("hloml.box_int32") && ir1.contains("hloml.external_call"),
        "scalars and ops",
    )?;

    let ir2 = lower_ml(
        r"
let intrinsics_and_runtime_ops () =
  let a = Atomic.make 0 in
  Atomic.set a 1;
  let _ = Atomic.get a in
  let _ = Atomic.exchange a 2 in
  let _ = Atomic.compare_and_set a 2 3 in
  let _ = Atomic.fetch_and_add a 4 in
  let lz = lazy (10 + 20) in
  let lv = match lz with lazy v -> v in
  let lv2 = Lazy.force lz in
  let arr = [| 1; 2; 3 |] in
  let farr : float array = [| 1.0; 2.0 |] in
  arr.(0) <- arr.(1);
  let alen = Array.length arr + Array.get arr 0 in
  Array.set arr 1 9;
  let ia : int iarray = [| 4; 5 |] in
  let ilen = Iarray.length ia + Iarray.get ia 0 in
  let d = Domain.spawn (fun () -> lv + lv2 + alen + ilen) in
  let joined = Domain.join d in
  let _ = farr in
  for i = 0 to 2 do () done;
  for _ = 2 downto 0 do () done;
  while false do () done;
  if false then ();
  assert true;
  joined
",
    )?;
    check(
        ir2.contains("hloml.construct_float_array")
            && ir2.contains("hloml.domain_spawn")
            && ir2.contains("hloml.atomic_fetch_add"),
        "intrinsics, loops, lazy, domain, atomic",
    )?;

    check_letop_commutation_modules_and_objects()
}

/// Exercises `let*`/`and*`, `~lbl`/`?opt` commutation, `let rec` cycles, `module rec`, functors, and classes/objects.
///
/// # Errors
/// Returns [`OlangError`] on lowering or verification failure.
fn check_letop_commutation_modules_and_objects() -> OlangResult<()> {
    let ir3 = lower_ml(
        r"
let ( let* ) x f = f x
let ( and* ) a b = (a, b)

let use_letop base =
  let* x = base + 1 and* y = base + 2 in
  x + y

let f_lbl ~a ?(b = 10) ?c x =
  let c_v = match c with Some v -> v | None -> 0 in
  a + b + c_v + x

let f_two ~a ~b = a + b

let commuted () =
  let full1 = f_lbl ~b:2 ~a:1 ~c:3 4 in
  let opt_pass = Some 5 in
  let full2 = f_lbl ~a:1 ?c:opt_pass 4 in
  let part = f_two ~a:7 in
  full1 + full2 + part ~b:3

let rec even = function 0 -> true | n -> odd (n - 1)
and odd n = if n = 0 then false else even (n - 1)

type cyc_rec = { self_r : cyc_rec }
type tup_box = { pair_f : int * tup_box }
let rec ones = 1 :: ones
let rec cyc_tup = (1, cyc_box) and cyc_box = { pair_f = cyc_tup }
let rec cyc_r = { self_r = cyc_r }

type pv_disp = [ `One | `Two ]
let match_extras (v : [ `One | `Two | `Three of int ]) (lst : int list) =
  let a = match v with #pv_disp -> 1 | `Three k -> k in
  let b = match lst with [] -> 0 | (1 | 2) :: tl -> 1 | h :: _ -> h in
  a + b
",
    )?;
    check(
        ir3.contains("hloml.make_rec_closures") && ir3.contains("commute_eta"),
        "let*, commutation, let rec functions and data cycles",
    )?;

    let ir4 = lower_ml(
        r"
module type SIG = sig val v : int end
module Base = struct
  module Inner = struct let z = 9 end
  let v = 4
end
module Make (X : SIG) () = struct
  let doubled = X.v + X.v
end
module Applied = Make (Base) ()
module AliasB = Base
include Base
open Inner

module rec RecA : sig val f : int -> int end = struct
  let f n = if n <= 0 then 0 else RecB.g (n - 1)
end
and RecB : sig val g : int -> int end = struct
  let g n = RecA.f n
end

class base_c (init_x : int) = object (self)
  val mutable x = init_x
  method get = x
  method bump d = x <- x + d; self#get
  method clone_with nx = {< x = nx >}
  initializer x <- x + 1
end

class sub_c (n : int) = object (self)
  inherit base_c n as super
  val mutable x = n + 10
  method! get = super#get + x
  method super_fn = super#bump
end

let run_mod_obj () =
  let packed : (module SIG) = (module Base) in
  let (module Unp : SIG) = packed in
  let module Unp2 = (val packed : SIG) in
  let o = new sub_c 3 in
  let o2 = o#clone_with 8 in
  let mfn = o#bump in
  let imm = object (s)
    val mutable k = 1
    method get = k
    initializer k <- 2
  end in
  Applied.doubled + AliasB.Inner.z + z + Unp.v + Unp2.v + RecA.f 1 + o#get + o2#get + mfn 1 + imm#get
",
    )?;
    check(
        ir4.contains("hloml.apply_functor")
            && ir4.contains("hloml.clone_object")
            && ir4.contains("hloml.method_lookup"),
        "modules, functors, module rec, classes, inheritance, objects",
    )?;

    check_direct_ast_fallbacks_and_errors()
}

/// Exercises defensive fallback paths and out-of-bounds AST / MLIR backend error propagation.
///
/// # Errors
/// Returns [`OlangError`] if an expected error or fallback fails.
fn check_direct_ast_fallbacks_and_errors() -> OlangResult<()> {
    let typed = check_implementation(
        Path::new("fb.ml"),
        "let x = 1\n",
        &SemaConfig::default(),
        None,
    )?;
    let mut arena = AstArena::new();
    let span = SourceSpan::from_ordered(ByteOffset::new(0), 1);
    let lit_id = arena.alloc(olang_syntax::ast::Expr::Constant(Constant::Unit), span);
    let p_any = arena.alloc(olang_syntax::ast::Pattern::Any, span);
    let p_exn = arena.alloc(olang_syntax::ast::Pattern::Exception(p_any), span);
    let p_eff = arena.alloc(
        olang_syntax::ast::Pattern::Effect {
            eff_pat: p_any,
            cont_pat: p_any,
        },
        span,
    );

    let mut fb = FunctionBuilder::new(
        "direct_test",
        SymbolVisibility::Public,
        &[],
        &[MlirType::Hloml(HlomlType::Val)],
    );
    let _ = lower_constant(&mut fb, &Constant::Int(String::from("5"), IntSuffix::Int63));

    let mut ctx = LowerCtx::new(&typed, &arena);
    let dummy_val = fb.hloml().const_int(0);
    ctx.active_self = Some(ActiveObjectSelf {
        self_obj: dummy_val,
        ivar_slots: BTreeMap::new(),
        slot_delta: None,
    });
    let saved = SavedScope::capture(&ctx, None);
    let entry = [dummy_val];
    saved.enter_sub_fn(&mut ctx, &entry);
    saved.restore(&mut ctx);

    ctx.active_self = None;
    for key in [
        "max_int",
        "Int.max_int",
        "min_int",
        "Int.min_int",
        "infinity",
        "Float.infinity",
        "neg_infinity",
        "Float.neg_infinity",
        "nan",
        "Float.nan",
        "custom_fn",
        "custom_v",
    ] {
        let target_ty = if key == "custom_fn" {
            MlirType::Hloml(HlomlType::Closure)
        } else {
            MlirType::Hloml(HlomlType::Val)
        };
        let _ = synthesize_builtin_value(&mut ctx, &mut fb, key, target_ty);
    }
    let _ = lower_set_inst_var(&mut ctx, &mut fb, "missing_ivar", lit_id)?;
    let _ = lower_clone_object(&mut ctx, &mut fb, &[(LowerIdent::new("iv")?, lit_id)])?;
    let unk_cls = QualIdent {
        module_path: None,
        name: LowerIdent::new("unknown_cls")?,
    };
    let _ = lower_new_instance(
        &mut ctx,
        &mut fb,
        &unk_cls,
        MlirType::Hloml(HlomlType::Object),
    )?;

    check_pattern_and_backend_errors(&arena, &mut ctx, &mut fb, dummy_val, (p_exn, p_eff))
}

/// Exercises pattern var collection, out-of-bounds AST IDs, and `MeliorBackend` fault propagation.
///
/// # Arguments
/// * `arena` - Populated [`AstArena`].
/// * `ctx` - Active [`LowerCtx`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `dummy_val` - Scratch [`SsaVal`].
/// * `pats` - `(p_exn, p_eff)` [`PatId`] pair.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test results.
fn check_pattern_and_backend_errors(
    arena: &AstArena,
    ctx: &mut LowerCtx<'_>,
    fb: &mut FunctionBuilder,
    dummy_val: SsaVal,
    pats: (PatId, PatId),
) -> OlangResult<()> {
    let (p_exn, p_eff) = pats;
    let mut vset = BTreeSet::new();
    collect_pattern_vars(arena, p_exn, &mut vset)?;
    collect_pattern_vars(arena, p_eff, &mut vset)?;
    let (fblk, _) = fb.create_block(&[]);
    let mut pbinds = PatBindings::default();
    compile_single_pattern(
        ctx,
        fb,
        p_exn,
        ScrutineeSpec {
            val: dummy_val,
            sem_ty: None,
        },
        fblk,
        &mut pbinds,
    )?;

    let params = [FuncParam::NewType(vec![LowerIdent::new("a")?])];
    check(extract_param_specs(&params).is_empty(), "NewType erased")?;

    check(
        lower_expr(ctx, fb, ExprId::new(99_999)).is_err()
            && collect_free_vars_expr(arena, ExprId::new(99_999), &BTreeSet::new()).is_err()
            && collect_pattern_vars(arena, PatId::new(99_999), &mut vset).is_err(),
        "out-of-bounds AST IDs return OlangError",
    )?;
    let _ = (ClassExprId::new(0), ModExprId::new(0), StructItemId::new(0));
    let _ = lower_typed_module_to_spec(ctx.typed)?;

    let mut faulty = MeliorBackend::new();
    faulty.set_builder_fault(BuilderFault::FailModuleVerify);
    check(
        lower_typed_module_to_hloml(ctx.typed, &mut faulty).is_err()
            && lower_implementation_to_hloml(
                Path::new("bad.ml"),
                "let =",
                &SemaConfig::default(),
                None,
                &mut faulty,
            )
            .is_err()
            && lower_interface_to_hloml(
                Path::new("bad.mli"),
                "val :",
                &SemaConfig::default(),
                None,
                &mut faulty,
            )
            .is_err(),
        "backend and syntax errors propagate",
    )
}
