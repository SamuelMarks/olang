// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage suite for `[@tail_mod_cons]`, flat all-`float` records, qualified/aliased C-ABI types,
//! and `.ml` DWARF source-line registration in `olang-lower-hloml`.

use std::path::Path;

use olang_codegen::{ImportedOcmxTable, lookup_lowered_function_lines};
use olang_error::{OlangError, OlangResult};
use olang_lower_hloml::{
    LowerCtx, lower_implementation_to_hloml, lower_typed_module_with_ocmx,
    register_type_decls_meta,
    tmc_lower::{lower_tmc_leaf_expr, try_lower_tmc_rec_group},
};
use olang_mlir::{
    MeliorBackend,
    builder::{FunctionBuilder, HlomlType, MlirType, SymbolVisibility},
};
use olang_sema::{
    SemaConfig, check_implementation,
    types::{SemTypeKind, TypeDeclInfo, UnboxedFlag},
};
use olang_syntax::ast::{
    AstArena, AttrPayload, AttrStyle, Attribute, Constant, ConstructorHead, Expr, FuncParam,
    LetBinding, ParamLabel, Pattern, PrivateFlag, TypeDecl, TypeDeclKind, ValueName,
};
use olang_types::{
    compiler::{AttrName, ExprId, LowerIdent, StampId},
    span::{ByteOffset, SourceSpan},
};

/// Non-panicking assertion helper for `olang-lower-hloml` tests.
///
/// # Arguments
/// * `cond` - Expected `true` condition.
/// * `msg` - Failure diagnostic message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "tmc_flat_float_and_abi_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Lowers `src` under logical filename `file_name` to `(verified_hloml, warnings)` with custom `cfg`.
///
/// # Arguments
/// * `file_name` - Logical `.ml` filename.
/// * `src` - OCaml 5.5.2 source code.
/// * `cfg` - [`SemaConfig`] controlling warning filters.
///
/// # Returns
/// Pair `(verified_hloml_text, emitted_warnings)`.
///
/// # Errors
/// Returns [`OlangError`] on frontend, lowering, or fatal-warning failure.
fn lower_named_ml_with_warnings(
    file_name: &str,
    src: &str,
    cfg: &SemaConfig,
) -> OlangResult<(String, Vec<olang_sema::checker::SemaDiagnostic>)> {
    let mut backend = MeliorBackend::new();
    let (verified, warnings) =
        lower_implementation_to_hloml(Path::new(file_name), src, cfg, None, &mut backend)?;
    Ok((verified.as_str().to_owned(), warnings))
}

/// Lowers `src` under logical filename `file_name` to verified canonical `hloml` MLIR text.
///
/// # Arguments
/// * `file_name` - Logical `.ml` filename.
/// * `src` - OCaml 5.5.2 source code.
///
/// # Returns
/// Verified `hloml` MLIR text string.
///
/// # Errors
/// Returns [`OlangError`] on frontend or lowering failure.
fn lower_named_ml(file_name: &str, src: &str) -> OlangResult<String> {
    let (ir, _) = lower_named_ml_with_warnings(file_name, src, &SemaConfig::default())?;
    Ok(ir)
}

/// Verifies `[@tail_mod_cons]` and `[@ocaml.tail_mod_cons]` DPS synthesis across lists, ADTs,
/// mutual SCCs, module-qualified/inline-record/tuple/record blocks, intermediate `let`/`if`/`match`/`;`
/// frames, `~labeled`/`?optional`/`(module M : S)` parameters, and `[@tailcall]` self-calls.
///
/// # Errors
/// Returns [`OlangError`] if DPS companion functions or `tmc_init` links are missing.
#[test]
fn tail_mod_cons_synthesizes_dps_companions_across_lists_and_adts() -> OlangResult<()> {
    let (ir, warnings) = lower_named_ml_with_warnings(
        "tmc_suite.ml",
        r"
type 'a chain = Empty | Link of 'a * 'a chain | Wrap of 'a chain
type 'a bin = Leaf | Fork of 'a bin * 'a bin
type pair_wrap = PNil | PWrap of (int * int)
type _ gadt_tag = GInt : int gadt_tag | GBool : bool gadt_tag

module SubM = struct
  let qual_fn (x : int) : int = x + 3
end

let other_fn (x : int) : int = x + 1
let lbl_fn ~(k : int) : int = k + 2

let[@tail_mod_cons] rec map f = function
  | [] -> []
  | x :: xs -> f x :: ((map [@tailcall]) f xs)

let[@tail_mod_cons] rec map_tc_app f = function
  | [] -> []
  | x :: xs -> f x :: ((map_tc_app f xs) [@tailcall true])

let[@ocaml.tail_mod_cons] rec filter_dup p xs =
  match xs with
  | [] -> []
  | x :: rest ->
    if p x then
      let y = x + 1 in
      (ignore y; ((x :: (y :: filter_dup p rest)) : int list))
    else
      filter_dup p rest

let[@tail_mod_cons] rec map_chain f c =
  match c with
  | Empty -> Empty
  | Wrap inner -> Wrap (map_chain f inner)
  | Link (v, next) -> Link (f v, map_chain f next)

let[@tail_mod_cons] rec mirror_right t =
  match t with
  | Leaf -> Leaf
  | Fork (l, r) ->
    Fork (((mirror_right [@inline]) r : 'a bin), ((mirror_right [@tail_mod_cons]) l : 'a bin))

let[@tail_mod_cons] rec unary_mix xs =
  match xs with
  | [] -> []
  | h :: t ->
    let _pw = PWrap (h, h) in
    if h = 0 then lbl_fn ~k:h :: unary_mix t
    else if h = 1 then SubM.qual_fn h :: unary_mix t
    else if h = 2 then (fun z -> z) h :: unary_mix t
    else other_fn h :: unary_mix t

let[@tail_mod_cons] rec esc_self_map xs =
  match xs with
  | [] -> []
  | h :: t ->
    let _keep = esc_self_map in
    h :: esc_self_map t

let[@tail_mod_cons] rec gadt_refute (w : int gadt_tag) = function
  | [] -> (match w with GBool -> . | GInt -> [])
  | h :: t -> (match w with GBool -> . | GInt -> h :: gadt_refute w t)

let[@tail_mod_cons] rec gadt_top : int gadt_tag -> int list = function
  | GBool -> .
  | GInt -> 1 :: gadt_top GInt

let make_adder (bias : int) =
  let[@tail_mod_cons] rec go = fun xs ->
    match xs with
    | [] -> []
    | h :: t ->
      let _keep_self = go in
      (h + bias) :: go t
  in
  go
",
        &SemaConfig::default(),
    )?;
    check(
        warnings.is_empty(),
        &format!("valid TMC suite emits zero warnings, got {warnings:?}"),
    )?;
    check(
        ir.contains("@Tmc_suite__tmc_dps_map_")
            && ir.contains("@Tmc_suite__tmc_dps_map_tc_app_")
            && ir.contains("@Tmc_suite__rec_map_")
            && ir.contains("_direct(")
            && ir.contains("@Tmc_suite__map(")
            && ir.contains("@Tmc_suite__tmc_dps_filter_dup_")
            && ir.contains("@Tmc_suite__tmc_dps_map_chain_")
            && ir.contains("@Tmc_suite__tmc_dps_mirror_right_")
            && ir.contains("@Tmc_suite__tmc_dps_go_")
            && ir.contains("tmc_init")
            && ir.contains("hloml.mutate_field"),
        "TMC lowers lists, single/multi-field ADTs, disambiguation, [@tailcall], and captured closures",
    )
}

/// Verifies mutually recursive TMC SCCs, module-qualified/inline-record/tuple/record constructors,
/// intermediate `let`/`if`/`match`/`;` frames, and `~labeled`/`?optional`/`(module M : S)` parameters.
///
/// # Errors
/// Returns [`OlangError`] if DPS companions are missing or unexpected warnings are emitted.
#[test]
fn tail_mod_cons_mutual_sccs_extended_ctors_frames_and_params() -> OlangResult<()> {
    let (ir, warnings) = lower_named_ml_with_warnings(
        "tmc_ext.ml",
        r"
module type S = sig val k : int end
module ModC = struct
  type mc = MNil | MCons of int * mc
end
type pbox = PBoxNil | PBox1 of (int * pbox)
type inl = InlNil | InlCons of { hd : int; tl : inl }
type rec_node = { rhd : int; rtl : rec_node option }

let other_fn (x : int) : int = x + 1

let[@tail_mod_cons] rec scc_even = function
  | [] -> []
  | x :: xs -> (x + 10) :: scc_odd xs
and[@tail_mod_cons] scc_odd = function
  | [] -> []
  | x :: xs -> (x + 20) :: scc_even xs
and scc_helper (z : int) : int = z + 1

let[@tail_mod_cons] rec scc_bridge_a = function
  | [] -> []
  | x :: xs -> (scc_helper x) :: scc_bridge_b xs
and[@tail_mod_cons] scc_bridge_b = function
  | [] -> []
  | xs -> scc_bridge_a xs

let[@tail_mod_cons] rec mod_ctor_fn xs =
  match xs with
  | [] -> ModC.MNil
  | h :: t -> ModC.MCons (h, mod_ctor_fn t)

let[@tail_mod_cons] rec inline_rec_fn x =
  match x with
  | InlNil -> InlNil
  | InlCons r ->
    let hd = r.hd + 1 in
    InlCons { hd; tl = inline_rec_fn r.tl }

let[@tail_mod_cons] rec pbox_fn n =
  if n <= 0 then PBoxNil else PBox1 (n, pbox_fn (n - 1))

let[@tail_mod_cons] rec build_rec_nodes n =
  let rhd = n in
  if n <= 0 then { rhd; rtl = None }
  else { rhd; rtl = Some (build_rec_nodes (n - 1)) }

let[@tail_mod_cons] rec intermediate_frames xs =
  match xs with
  | [] -> []
  | x :: rest ->
    x :: (
      let y = other_fn x in
      ignore y;
      if y > 0 then
        match rest with
        | [] -> []
        | z :: zs -> z :: intermediate_frames zs
      else
        intermediate_frames rest
    )

let[@tail_mod_cons] rec labeled_self ~k xs =
  match xs with
  | [] -> []
  | h :: t -> (h + k) :: labeled_self ~k t

let[@tail_mod_cons] rec with_opt_omitted : 'a. ?step:int -> int -> int list =
  fun ?(step = 1) n ->
    if n <= 0 then [] else (n + step) :: with_opt_omitted (n - 1)

let[@tail_mod_cons] rec with_opt_labeled : 'a. ?step:int -> int -> int list =
  fun ?(step = 1) n ->
    if n <= 0 then [] else n :: with_opt_labeled ~step (n - step)

let[@tail_mod_cons] rec with_opt ?(step = 1) n =
  if n <= 0 then [] else n :: with_opt ?step:(Some step) (n - step)

let[@tail_mod_cons] rec (with_mod_rec : (module M : S) -> int -> int list) =
  fun (module M : S) n ->
    if n <= 0 then [] else M.k :: with_mod_rec (module M) (n - 1)

let[@tail_mod_cons] rec scalar_tmc (n : float) : float list =
  if n <= 0.0 then [] else n :: scalar_tmc (n -. 1.0)
",
        &SemaConfig::default(),
    )?;
    check(
        warnings.is_empty(),
        "extended TMC suite emits zero warnings",
    )?;
    check(
        ir.contains("@Tmc_ext__tmc_dps_scc_even_")
            && ir.contains("@Tmc_ext__tmc_dps_scc_odd_")
            && ir.contains("@Tmc_ext__tmc_dps_scc_bridge_a_")
            && ir.contains("@Tmc_ext__tmc_dps_scc_bridge_b_")
            && ir.contains("@Tmc_ext__tmc_dps_mod_ctor_fn_")
            && ir.contains("@Tmc_ext__tmc_dps_inline_rec_fn_")
            && ir.contains("@Tmc_ext__tmc_dps_pbox_fn_")
            && ir.contains("@Tmc_ext__tmc_dps_build_rec_nodes_")
            && ir.contains("@Tmc_ext__tmc_dps_intermediate_frames_")
            && ir.contains("@Tmc_ext__tmc_dps_labeled_self_")
            && ir.contains("@Tmc_ext__tmc_dps_with_opt_")
            && ir.contains("@Tmc_ext__tmc_dps_with_mod_rec_")
            && ir.contains("@Tmc_ext__tmc_dps_scalar_tmc_"),
        "TMC lowers mutual SCCs, module/inline/tuple/record ctors, intermediate frames, and labeled/opt/mod params",
    )
}

/// Verifies graceful fallback to standard `let rec` lowering and Warning 71 / Warning 72 emission
/// (including scoped `[@warning]` suppression and `-warn-error` fatal promotion) on non-TMC or
/// tailcall-breaking `[@tail_mod_cons]` forms.
///
/// # Errors
/// Returns [`OlangError`] if fallback shapes fail lowering or W71/W72 diagnostics are missing.
#[test]
fn tail_mod_cons_fallbacks_preserve_standard_let_rec_semantics() -> OlangResult<()> {
    use olang_error::warnings::OcamlWarningNumber;

    let (ir, warnings) = lower_named_ml_with_warnings(
        "tmc_fallbacks.ml",
        r#"
module type S = sig val k : int end
type unb = UWrap of int [@@unboxed]
type flat_f = { fx : float; fy : float }
type atom_r = { ax : int; mutable ay : int [@atomic] }
type tree = TLeaf | TNode of tree * tree
exception ExWrap of exn
module MakeDynExn () = struct exception DynE of int end

let[@tail_mod_cons] non_rec_fn (x : int) : int list = [x]

let[@tail_mod_cons] rec even n = if n = 0 then true else odd (n - 1)
and[@tail_mod_cons] odd n = if n = 0 then false else even (n - 1)

let[@tail_mod_cons] rec with_mod (module M : S) (n : int) : int list =
  [M.k; n]

let[@tail_mod_cons] rec plain_sum acc n =
  if n <= 0 then acc else plain_sum (acc + n) (n - 1)

let[@tail_mod_cons] rec ambig t =
  match t with
  | TLeaf -> TLeaf
  | TNode (l, r) -> TNode (((ambig [@tailcall]) l), ambig r)

let[@tail_mod_cons] rec double_tmc_ambig t =
  match t with
  | TLeaf -> TLeaf
  | TNode (l, r) ->
    TNode (((double_tmc_ambig [@tail_mod_cons]) l), ((double_tmc_ambig [@tail_mod_cons] [@tailcall]) r))

let[@tail_mod_cons] rec nested_ambig t =
  match t with
  | TLeaf -> TLeaf
  | TNode (l, r) -> TNode (TLeaf, TNode (nested_ambig l, nested_ambig r))

let[@tail_mod_cons] rec shadowed xs =
  match xs with
  | [] -> []
  | h :: t ->
    let shadowed = fun _ -> [] in
    h :: shadowed t

let[@tail_mod_cons] rec pat_shadowed xs =
  match xs with
  | [] -> []
  | pat_shadowed :: _ -> [pat_shadowed]

let[@tail_mod_cons] rec cases_pat_shadowed = function
  | [] -> []
  | cases_pat_shadowed :: _ -> [cases_pat_shadowed]

let[@tail_mod_cons] rec arg_let_shadowed xs =
  match xs with
  | [] -> []
  | h :: t -> h :: (let arg_let_shadowed = fun _ -> [] in arg_let_shadowed t)

let[@tail_mod_cons] rec exn_match xs =
  match xs with
  | [] -> []
  | exception Not_found -> []
  | h :: t -> h :: exn_match t

let[@tail_mod_cons] rec exn_cases = function
  | [] -> []
  | exception Exit -> []
  | h :: t -> h :: exn_cases t

let[@tail_mod_cons] rec cyclic_ones = 1 :: cyclic_ones

let[@tail_mod_cons] rec unb_fn n =
  if n <= 0 then UWrap 0 else UWrap (let UWrap v = unb_fn (n - 1) in v)

let[@tail_mod_cons] rec flat_f_fn n =
  if n <= 0.0 then { fx = 0.0; fy = 0.0 }
  else { fx = n; fy = (flat_f_fn (n -. 1.0)).fy }

let[@tail_mod_cons] rec atom_r_fn n =
  if n <= 0 then { ax = 0; ay = 0 }
  else { ax = n; ay = (atom_r_fn (n - 1)).ax }

let[@tail_mod_cons] rec partial_opt ?(step = 1) a b =
  if a <= 0 then [] else [step + b]

let[@tail_mod_cons] rec partial_self_caller ?(step = 1) a b =
  let _f = partial_self_caller ?step:(Some step) 0 in
  if a <= 0 then [] else [b]

let[@tail_mod_cons] rec wrap_exn n =
  if n <= 0 then Exit else ExWrap (wrap_exn (n - 1))

let dyn_exn_holder () =
  let module D = MakeDynExn () in
  let[@tail_mod_cons] rec dyn_fn n =
    if n <= 0 then Exit else D.DynE n
  in
  dyn_fn 0

let[@tail_mod_cons] [@warning "-71"] rec suppressed_w71 x = x

let[@tail_mod_cons] rec _ = fun (x : int) -> x
"#,
        &SemaConfig::default(),
    )?;
    let w71_count = warnings
        .iter()
        .filter(|w| w.warning_number() == Some(OcamlWarningNumber::UNUSED_TMC_ATTRIBUTE))
        .count();
    let w72_count = warnings
        .iter()
        .filter(|w| w.warning_number() == Some(OcamlWarningNumber::TMC_BREAKS_TAILCALL))
        .count();
    check(
        !ir.contains("tmc_dps_")
            && ir.contains("@Tmc_fallbacks__entry")
            && w71_count >= 18
            && w72_count >= 2,
        "non-TMC-eligible shapes fall back cleanly and emit W71 and W72 diagnostics",
    )
}

/// Verifies Warning 72 (`tmc-breaks-tailcall`) emission and `-warn-error +72` fatal promotion on active TMC functions.
///
/// # Errors
/// Returns [`OlangError`] if W72 emission or fatal promotion fails.
#[test]
fn tail_mod_cons_w72_breaks_tailcall_and_fatal_promotion() -> OlangResult<()> {
    use olang_error::warnings::{OcamlWarningNumber, WarningFilterSet};

    let (w72_ir, w72_warns) = lower_named_ml_with_warnings(
        "tmc_w72_active.ml",
        r"
type 'a bin = Leaf | Fork of 'a bin * 'a bin
let fallback_leaf (x : int) : int list = [x]

let[@tail_mod_cons] rec tmc_with_non_tmc_tail xs =
  match xs with
  | [] -> ((fallback_leaf [@tailcall]) 0)
  | [single] -> fallback_leaf single
  | x :: rest -> x :: tmc_with_non_tmc_tail rest

let[@tail_mod_cons] rec tmc_fork_breaks t =
  match t with
  | Leaf -> Leaf
  | Fork (l, r) ->
    Fork (((tmc_fork_breaks [@tailcall false]) l), ((tmc_fork_breaks [@tail_mod_cons]) r))

let[@tail_mod_cons] rec tmc_fork_w72 t =
  match t with
  | Leaf -> Leaf
  | Fork (l, r) ->
    Fork (((tmc_fork_w72 [@tailcall]) l), ((tmc_fork_w72 [@tail_mod_cons]) r))
",
        &SemaConfig::default(),
    )?;
    let active_w72 = w72_warns
        .iter()
        .filter(|w| w.warning_number() == Some(OcamlWarningNumber::TMC_BREAKS_TAILCALL))
        .count();
    check(
        w72_ir.contains("@Tmc_w72_active__tmc_dps_tmc_with_non_tmc_tail_")
            && w72_ir.contains("@Tmc_w72_active__tmc_dps_tmc_fork_breaks_")
            && w72_ir.contains("@Tmc_w72_active__tmc_dps_tmc_fork_w72_")
            && active_w72 == 3,
        "active TMC functions emit W72 on non-TMC tail calls and broken [@tailcall] sibling args (ignoring [@tailcall false])",
    )?;

    let mut fatal_w72_filters = WarningFilterSet::default();
    fatal_w72_filters.apply_warn_error_spec("+72")?;
    let fatal_w72_cfg = SemaConfig {
        warning_filters: fatal_w72_filters,
        ..SemaConfig::default()
    };
    let fatal_res = lower_named_ml_with_warnings(
        "tmc_fatal_w72.ml",
        r#"
let helper () : int list = []
let[@tail_mod_cons] [@warnerror "+72"] rec bad xs =
  match xs with
  | [] -> helper ()
  | x :: rest -> x :: bad rest
"#,
        &fatal_w72_cfg,
    );
    check(
        fatal_res.is_err(),
        "W72 promoted via -warn-error +72 / [@warnerror] returns a fatal error",
    )
}

/// Verifies OCaml 5 flat `Double_array_tag = 254` all-`float` records across construction, `{ with }`,
/// `.field`, `.field <-`, pattern matching, and local `let type`, while preserving `'a ref` and `[@@unboxed]`.
///
/// # Errors
/// Returns [`OlangError`] if flat float records do not use `float_array` ops or if `'a ref` is altered.
#[test]
fn flat_all_float_records_use_double_array_layout_and_preserve_refs() -> OlangResult<()> {
    let ir = lower_named_ml(
        "flat_float_rec.ml",
        r"
module Float = struct type t = float end
module Stdlib = struct module Float = struct type t = float end end
type f_alias = Float.t
type vec3 = { x : float; mutable y : f_alias; z : Stdlib.Float.t }
type unboxed_f = { raw : float } [@@unboxed]
type atomic_f = { a : float; tag : int; mutable b : float [@atomic] }

let transform (v : vec3) (dy : float) : float =
  v.y <- dy;
  let y = v.y +. 1.0 in
  let v2 = { v with x = 4.0; y } in
  match v2 with
  | { x; y = py; z } -> x +. py +. z

let build_and_local () : float =
  let base = { x = 1.0; y = 2.0; z = 3.0 } in
  let r = ref 5.0 in
  r := !r +. 1.0;
  let u = { raw = 7.0 } in
  let af = { a = 1.0; tag = 0; b = 2.0 } in
  let local_sum =
    let type vec2 = { u0 : float; u1 : Float.t } in
    let p = { u0 = 2.5; u1 = 3.5 } in
    p.u0 +. p.u1
  in
  transform base 8.0 +. !r +. u.raw +. af.a +. local_sum
",
    )?;
    check(
        ir.contains("hloml.construct_float_array")
            && ir.contains("hloml.float_array_get")
            && ir.contains("hloml.float_array_set")
            && ir.contains("hloml.construct_record"),
        "flat all-float records use Double_array_tag ops while ref/atomic records remain standard",
    )
}

/// Verifies `classify_c_abi_type` resolution of `Float.t`, `Int64.t`, `Int32.t`, `Nativeint.t`, `Int.t`,
/// semantic scalar aliases, `[@@unboxed]` wrappers, and `.ml` DWARF source-line registration.
///
/// # Errors
/// Returns [`OlangError`] if `@@abi:` descriptors or registered `.ml` line numbers mismatch.
#[test]
fn external_c_abi_resolves_qualified_scalars_aliases_and_registers_ml_lines() -> OlangResult<()> {
    let ir = lower_named_ml(
        "c_abi_lines.ml",
        r#"
module Float = struct type t = float end
module Int32 = struct type t = int32 end
module Int64 = struct type t = int64 end
module Nativeint = struct type t = nativeint end
module Int = struct type t = int end
module Stdlib = struct
  type float = Float.t
  type int32 = Int32.t
  type int64 = Int64.t
  type nativeint = Nativeint.t
  type int = Int.t
  module Float = struct type t = float end
  module Int32 = struct type t = int32 end
  module Int64 = struct type t = int64 end
  module Nativeint = struct type t = nativeint end
  module Int = struct type t = int end
end
module OtherM = struct
  type custom_t = string
  type 'a same_leaf = 'a list
end
type same_leaf = string
type my_f = Float.t
type my_i32 = Stdlib.Int32.t
type my_i64 = Int64.t
type my_nat = Nativeint.t
type my_int = Int.t
type box_f = BoxF of float [@@unboxed]

external ext_qual :
  Float.t -> Stdlib.Float.t -> Stdlib.float ->
  Int32.t -> Stdlib.Int32.t -> Stdlib.int32 ->
  Int64.t -> Stdlib.Int64.t -> Stdlib.int64 ->
  Nativeint.t -> Stdlib.Nativeint.t -> Stdlib.nativeint ->
  box_f
  = "c_ext_qual_bc" "c_ext_qual" [@@unboxed] [@@noalloc]

external ext_untagged :
  (Int.t [@untagged]) -> (Stdlib.Int.t [@untagged]) -> (Stdlib.int [@untagged]) ->
  (my_int [@untagged]) -> (Float.t [@untagged]) -> (Int.t [@unboxed]) -> (string [@unboxed]) ->
  (Int32.t [@untagged]) -> (Int64.t [@untagged]) -> (Nativeint.t [@untagged]) ->
  (OtherM.custom_t [@unboxed]) -> (same_leaf [@unboxed]) -> ((Float.t as 'fa) [@unboxed]) ->
  (my_f [@unboxed])
  = "c_ext_untagged_bc" "c_ext_untagged"

let hidden_ext : int = 42
module SubArrow = struct
  external hidden_ext : (Float.t [@unboxed]) -> (Float.t [@unboxed]) -> unit = "c_hid_ext"
end

let line_anchor (x : int) : int =
  let a = x + 10 in
  let b = a * 2 in
  b - 1
"#,
    )?;
    let fn_lines = lookup_lowered_function_lines("C_abi_lines__line_anchor");
    check(
        ir.contains("c_ext_qual@@abi:f64,f64,f64,i32,i32,i32,i64,i64,i64,nat,nat,nat->f64")
            && ir.contains(
                "c_ext_untagged@@abi:untagged,untagged,untagged,untagged,val,val,val,val,val,val,val,val,f64->f64",
            )
            && fn_lines.is_some_and(|m| m.definition_line.get() >= 23),
        "qualified scalars and aliases resolve in @@abi: and line_anchor records real .ml line >= 23",
    )
}

/// Covers synthetic defensive guards on empty record `TypeDecl`s and out-of-range TMC AST handles.
///
/// # Errors
/// Returns [`OlangError`] on unexpected failure.
#[test]
fn synthetic_empty_records_and_tmc_defensive_guards_are_covered() -> OlangResult<()> {
    let mut typed = check_implementation(
        Path::new("synth_guard.ml"),
        "let seed (x : int) = x",
        &SemaConfig::default(),
        None,
    )?;
    typed.arena.register_type_decl(TypeDeclInfo {
        stamp: StampId::new(77_777),
        display_name: String::from("EmptySemRec"),
        param_vars: Vec::new(),
        variances: Vec::new(),
        injectivities: Vec::new(),
        manifest: None,
        kind: SemTypeKind::Record(Vec::new()),
        private_flag: PrivateFlag::Public,
        unboxed: UnboxedFlag::Boxed,
        local_scope_depth: None,
    });
    let sp = SourceSpan::new(ByteOffset::new(0), ByteOffset::new(1))?;
    let (spec, _) = lower_typed_module_with_ocmx(&typed, &ImportedOcmxTable::default())?;
    check(
        !spec.functions.is_empty(),
        "empty sem record decl handled cleanly",
    )?;

    let mut ast = AstArena::new();
    let empty_td = TypeDecl {
        params: Vec::new(),
        name: LowerIdent::new("empty_surf_rec")?,
        manifest: None,
        private_flag: PrivateFlag::Public,
        kind: TypeDeclKind::Record(Vec::new()),
        constraints: Vec::new(),
        attrs: Vec::new(),
        span: sp,
    };
    let e_zero = ast.alloc(Expr::Constant(Constant::Unit), sp);
    let e_bad_cons = ast.alloc(
        Expr::Construct {
            ctor: ConstructorHead::Cons(e_zero, ExprId::new(9_999)),
            arg: None,
        },
        sp,
    );
    let p_fn = ast.alloc(
        Pattern::Var(ValueName::Ident(LowerIdent::new("bad_tmc")?)),
        sp,
    );
    let p_arg = ast.alloc(Pattern::Var(ValueName::Ident(LowerIdent::new("x")?)), sp);
    let tmc_attr = Attribute {
        style: AttrStyle::ItemAt,
        name: AttrName::new("tail_mod_cons")?,
        payload: AttrPayload::Empty,
        span: sp,
    };
    let lb = LetBinding {
        pat: p_fn,
        params: vec![FuncParam::Val {
            label: ParamLabel::Nolabel,
            default: None,
            pat: p_arg,
        }],
        ty_constraint: None,
        expr: e_bad_cons,
        attrs: vec![tmc_attr],
        span: sp,
    };
    let val_ty = MlirType::Hloml(HlomlType::Val);
    let mut ctx = LowerCtx::new(&typed, &ast);
    register_type_decls_meta(&mut ctx, &[empty_td]);
    let mut fb = FunctionBuilder::new("Synth__guard", SymbolVisibility::Private, &[], &[val_ty]);
    let group_out = try_lower_tmc_rec_group(&mut ctx, &mut fb, &[lb])?;
    let zero_node = ast.get(e_zero)?.clone();
    let leaf_out = lower_tmc_leaf_expr(&mut ctx, &mut fb, e_zero, &zero_node)?;
    check(
        group_out.is_none() && matches!(leaf_out.ty, MlirType::Hloml(_)),
        "out-of-range Cons tail falls back and inactive lower_tmc_leaf_expr delegates to lower_expr",
    )?;

    let gen_ext_ir = lower_named_ml(
        "gen_type_ext.ml",
        r"
module Effect = struct type 'a t = .. end
type 'a witness = ..
let fresh_witness (type a) () : a witness =
  let module W = struct type _ witness += Tag : a witness end in
  let module E = struct type _ Effect.t += Ping : int Effect.t end in
  W.Tag
",
    )?;
    check(
        gen_ext_ir.contains("%fresh_exn_id"),
        "dynamic-scope extensible GADT constructors emit generative %fresh_exn_id stamps",
    )
}
