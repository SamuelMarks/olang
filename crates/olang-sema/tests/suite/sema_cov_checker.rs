// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Integration coverage tests for `olang_sema::checker` warning, alert, type, and `let rec` paths.
//!
//! SPEC: specs/02-language-spec.md#type-inference-and-checking

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult, warnings::WarningFilterSet};
use olang_sema::{SemaConfig, TypedModule, check_implementation};

/// Asserts `cond`, returning [`OlangError::PatternCheck`] with `msg` when `cond` is `false`.
///
/// # Arguments
/// * `cond` - Boolean predicate expected to hold.
/// * `msg` - Failure reason embedded in [`OlangError::PatternCheck`].
///
/// # Errors
/// Returns [`OlangError::PatternCheck`] if `cond` is `false`.
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::PatternCheck {
            file: PathBuf::from("sema_cov_checker.ml"),
            line: 1,
            column: 1,
            reason: msg.to_owned(),
        })
    }
}

/// Builds a [`SemaConfig`] configured with `-w` and `-warn-error` filter specs.
///
/// # Arguments
/// * `warn_spec` - OCaml `-w` warning selector string.
/// * `warn_err_spec` - OCaml `-warn-error` selector string.
///
/// # Returns
/// Configured [`SemaConfig`].
///
/// # Errors
/// Returns [`OlangError`] if any filter specification string is malformed.
fn build_config(warn_spec: &str, warn_err_spec: &str) -> OlangResult<SemaConfig> {
    let mut warning_filters = WarningFilterSet::default();
    if !warn_spec.is_empty() {
        warning_filters.apply_warning_spec(warn_spec)?;
    }
    if !warn_err_spec.is_empty() {
        warning_filters.apply_warn_error_spec(warn_err_spec)?;
    }
    Ok(SemaConfig {
        warning_filters,
        ..SemaConfig::default()
    })
}

/// Type-checks `src` under `cfg` as an `.ml` implementation unit.
///
/// # Arguments
/// * `name` - Virtual `.ml` source filename.
/// * `src` - OCaml 5.5 implementation source text.
/// * `cfg` - Active [`SemaConfig`].
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`OlangError`] on parse, type, pattern, or fatal warning/alert errors.
fn check_ml(name: &str, src: &str, cfg: &SemaConfig) -> OlangResult<TypedModule> {
    check_implementation(Path::new(name), src, cfg, None)
}

/// Verifies alert emissions, suppressions, fatal promotions, deprecations, and attribute payloads.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn alerts_deprecations_and_attribute_payload_edges() -> OlangResult<()> {
    let all_w = build_config("+A-70", "")?;
    let out = check_ml(
        "alerts_all.ml",
        r#"
        module Sub = struct
          let qval = 10 [@@alert unsafe "qual msg"]
        end
        type dep_t = int [@@deprecated]
        type rec_a = { af : int [@@deprecated "old field"] }
        type var_a = OldCtor [@deprecated] | FreshCtor
        exception OldExn [@@deprecated]
        external old_ext : int -> int = "%identity" [@@deprecated]
        let bare_alert = 1 [@@alert unsafe]
        let all_cat = 2 [@@alert all]
        let empty_alert = 3 [@@alert]
        let const_alert = 4 [@@alert 42]
        let qual_cat1 = 5 [@@alert Sub.cat]
        let qual_cat2 = 6 [@@alert Sub.cat "m"]
        let non_id_cat = 7 [@@alert (1 + 2) "m"]
        let empty_doc = 8 [@@ocaml.doc]
        let use_all (x : dep_t) =
          let r = { af = x } in
          let _ = r.af in
          let _ = OldCtor in
          let _ = OldExn in
          let _ = old_ext bare_alert in
          let _ = all_cat + Sub.qval + empty_alert + const_alert in
          let _ = qual_cat1 + qual_cat2 + non_id_cat + empty_doc in
          ((bare_alert [@alert "-unsafe"]) [@warning] [@warnerror] [@alert])
        "#,
        &all_w,
    )?;
    ensure(
        out.warnings.iter().any(|d| d.message.contains("Sub.qval")),
        "expected qualified alert diagnostic on Sub.qval",
    )?;
    ensure(
        out.warnings
            .iter()
            .any(|d| d.message.contains("deprecated: dep_t")),
        "expected bare deprecated type diagnostic",
    )?;

    let struct_payloads = check_ml(
        "attr_struct_payloads.ml",
        r#"
        let a = (1 [@warning "-26" [@@tag]])
        let b = (2 [@warning let z = 1])
        let c = (3 [@warning "x" ;; "y"])
        let _ = a + b + c
        "#,
        &SemaConfig::default(),
    )?;
    ensure(
        struct_payloads.warnings.is_empty(),
        "expected structured attribute payloads to parse cleanly",
    )
}

/// Verifies fatal warning promotion (`-warn-error +A`), fatal alerts (`@unsafe`), and bad filter specs.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn fatal_promotions_and_invalid_scoped_filter_specs() -> OlangResult<()> {
    let fatal_w = build_config("+A-70", "+A")?;
    for (fname, fsrc) in [
        ("fatal_w10.ml", "let main () = 1 + 2; ()"),
        (
            "fatal_w51.ml",
            "let id x = x\nlet f x = (id x) [@tailcall false]",
        ),
        (
            "fatal_w57.ml",
            "let f = function (Some x, None) | (None, Some x) when x > 0 -> x | _ -> 0",
        ),
        ("fatal_w16.ml", "let f ?(a = 1) = a"),
        ("fatal_w26.ml", "let f () = let unused_local = 1 in 2"),
        ("fatal_w27_param.ml", "let f unused_param = 1"),
        (
            "fatal_w27_arm.ml",
            "let f = function Some unused_arm -> 1 | None -> 0",
        ),
        ("fatal_w39.ml", "let rec not_rec x = x + 1"),
        ("fatal_w71.ml", "let f () = 1 [@@tail_mod_cons]"),
    ] {
        ensure(check_ml(fname, fsrc, &fatal_w).is_err(), fname)?;
    }

    let promoted_alert = check_ml(
        "fatal_alert.ml",
        r#"
        [@@@alert "@unsafe"]
        let danger = 1 [@@alert unsafe "boom"]
        let used = danger
        "#,
        &SemaConfig::default(),
    );
    ensure(
        matches!(promoted_alert, Err(OlangError::PatternCheck { .. })),
        "expected [@@@alert \"@unsafe\"] to promote unsafe alert to PatternCheck error",
    )?;

    let bad_w = check_ml(
        "bad_w_attr.ml",
        r#"let x = (1 [@warning "9999"])"#,
        &SemaConfig::default(),
    );
    ensure(bad_w.is_err(), "expected invalid [@warning] spec to fail")?;

    let bad_we = check_ml(
        "bad_we_attr.ml",
        r#"let x = (1 [@warnerror "9999"])"#,
        &SemaConfig::default(),
    );
    ensure(
        bad_we.is_err(),
        "expected invalid [@warnerror] spec to fail",
    )?;

    let bad_al = check_ml(
        "bad_al_attr.ml",
        r#"let x = (1 [@alert "INVALID ALERT !!!"])"#,
        &SemaConfig::default(),
    );
    ensure(bad_al.is_err(), "expected invalid [@alert] spec to fail")
}

/// Verifies `[@tailcall]`/`[@tailcall false]` (`W51`), `W5`/`W10`/`W20`/`W21`/`W53`/`W54`, and `collect_free_type_vars`.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn tailcall_expectations_statement_warnings_and_diverging_schemes() -> OlangResult<()> {
    let all_w = build_config("+A-70", "")?;
    let out = check_ml(
        "tail_and_stmt.ml",
        r#"
        module type S = sig end
        module type P = sig type t end
        let id x = x
        let tail_ok x = (id x) [@tailcall true]
        let tail_false_in_tail x = (id x) [@tailcall false]
        let tail_true_non_tail x =
          let y = (id x) [@tailcall] in
          y + 1
        let mod_fn () (module M : S) = ignore (module M : S)
        let stmt_checks () =
          mod_fn ();
          1 + 2;
          (if true then assert false else failwith "e");
          ()
        let attr_dup_misplaced = ((1 [@tailcall]) [@inline] [@inline])
        external magic_poly : 'a = "%identity"
        let use_magic = magic_poly 1
        let outer y =
          let inner x = (if false then ignore x; y) in
          inner 1
        external div_rich :
          ('a * 'a) ->
          ((module M : S) -> 'a) ->
          'a list ->
          < m : 'x. 'x -> 'a > ->
          [< `N | `S of 'a | `C of int & 'a > `N ] ->
          (module P with type t = 'a) ->
          'r = "c_div_rich"
        let call_div_rich
            (f : (module M : S) -> int)
            (o : < m : 'x. 'x -> int >)
            (p : (module P with type t = int)) =
          div_rich (1, 2) f [3] o `N p 999
        "#,
        &all_w,
    )?;
    ensure(
        out.warnings
            .iter()
            .any(|d| d.message.contains("expected non-tailcall")),
        "expected W51 for [@tailcall false] in tail position",
    )?;
    ensure(
        out.warnings
            .iter()
            .any(|d| d.message.contains("expected tailcall")),
        "expected W51 for [@tailcall] in non-tail position",
    )?;
    ensure(
        out.warnings
            .iter()
            .any(|d| d.message.contains("application is partial")),
        "expected W5 for ModArrow partial application",
    )?;
    ensure(
        out.warnings
            .iter()
            .any(|d| d.message.contains("will not be used by the function")),
        "expected W20 extra argument warning on rich diverging scheme",
    )
}

/// Verifies constrained types, `W30`, `[@@immediate64]`, forbidden `[@atomic]`, FFI unboxed attrs, and `Bivariant`.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn type_constraints_immediate_atomic_ffi_and_bivariance() -> OlangResult<()> {
    let all_w = build_config("+A-70", "")?;
    let ok_out = check_ml(
        "types_ok.ml",
        r#"
        type ('a, 'b) pair_c = 'a * 'b constraint 'a = int
        type 'a bad_arity_test = int pair_c
        let use_pair_c (p : (int, string) pair_c) = p
        type 'a non_gadt_c = CBox of 'a constraint 'a = int
        type _ gadt_c = GBox : int gadt_c constraint 'a = int
        type 'a man_eq = 'a constraint 'a = int
        type r_base = { rb : int }
        type 'a r_reexport = 'a = { rb : int } constraint 'a = r_base
        type 'a linked_non_param = 'b constraint 'b = int
        type dup_r1 = { shared_lbl : int }
        and dup_r2 = { shared_lbl : string }
        type dup_v1 = SharedCtor of int
        and dup_v2 = SharedCtor of string
        type imm_v = ImmA | ImmB [@@immediate]
        type imm64_v = Imm64A | Imm64B [@@immediate64]
        type +-'a phantom_bi = int
        external ffi_top_u : float -> float = "c_u" [@@noalloc] [@@unboxed]
        external ffi_top_t : int -> int = "c_t" [@@untagged]
        external ffi_arg_u : (float [@unboxed]) -> (float [@unboxed]) = "c_au"
        external ffi_arg_t : (int [@untagged]) -> (int [@untagged]) = "c_at"
        let ((pat_attr_v [@warning "-26"]) : int) = 42
        "#,
        &all_w,
    )?;
    ensure(
        ok_out
            .warnings
            .iter()
            .any(|d| d.message.contains("the label shared_lbl is defined in two")),
        "expected W30 duplicate record label warning",
    )?;
    ensure(
        ok_out.warnings.iter().any(|d| {
            d.message
                .contains("the constructor SharedCtor is defined in two")
        }),
        "expected W30 duplicate constructor warning",
    )?;
    ensure(
        ok_out
            .warnings
            .iter()
            .any(|d| d.message.contains("GADT cases")),
        "expected W62 constraint on GADT warning",
    )
}

/// Verifies error paths for extensions, `#cls` arity, constraints, `[@atomic]`, and `+-'a` variance violations.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn rejected_extensions_class_arity_atomic_and_bivariant_errors() -> OlangResult<()> {
    let cfg = SemaConfig::default();
    for (name, snippet) in [
        ("ext_ty.ml", "let x : [%unexpanded_ty] = 1"),
        ("ext_pat.ml", "let [%unexpanded_pat] = 1"),
        (
            "cls_arity.ml",
            "class ['a] c = object method m (x : 'a) = x end\nlet f (o : #c) = o",
        ),
        (
            "constraint_fail.ml",
            "type ('a, 'b) pc = 'a * 'b constraint 'a = int\nlet bad (x : (float, string) pc) = x",
        ),
        (
            "float_atomic.ml",
            "type bad_fl = { mutable f : float [@atomic] }",
        ),
        (
            "inline_atomic.ml",
            "type bad_inl = Inl of { mutable x : int [@atomic] }",
        ),
        ("bivar_pos.ml", "type +-'a bad_pos = 'a"),
        ("bivar_neg.ml", "type +-'a bad_neg = 'a -> int"),
    ] {
        ensure(check_ml(name, snippet, &cfg).is_err(), name)?;
    }
    Ok(())
}

/// Verifies `W6` omitted labels, `W16` erasability across nested `fun`/`function`, and call-site commutation errors.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn labeled_spine_w6_optional_erasability_w16_and_commutation() -> OlangResult<()> {
    let all_w = build_config("+A-70", "")?;
    let out = check_ml(
        "labels_w6_w16.ml",
        r#"
        let pure_lbl ~a ~b = a + b
        let opt_interleaved ?(opt = 0) ~a ~b = opt + a + b
        let mixed_lbl ~a x = a + x
        let call_w6 = pure_lbl 1 2 + opt_interleaved 3 4 + mixed_lbl ~a:5 6
        let erasable_cases ?(a = 1) = function 0 -> a | n -> n + a
        let erasable_nested ?(a = 1) =
          ((fun ~k -> fun x -> a + k + x) : k:int -> int -> int) [@inline]
        let unerasable ?(a = 1) =
          let z = a in
          z + 1
        let commuted_opt ?(a = 1) x = a + x
        let commuted_val = commuted_opt 10 ~a:20
        type 'a lfn_alias = x:'a -> 'a
        external ext_lfn : int lfn_alias = "%identity"
        let call_alias = ext_lfn ~x:7
        "#,
        &all_w,
    )?;
    ensure(
        out.warnings
            .iter()
            .any(|d| d.message.contains("label a was omitted")),
        "expected W6 omitted label warning",
    )?;
    ensure(
        out.warnings
            .iter()
            .filter(|d| d.message.contains("optional argument cannot be erased"))
            .count()
            == 2,
        "expected W16 on opt_interleaved and unerasable optional parameters",
    )?;

    let cfg = SemaConfig::default();
    for (name, snippet) in [
        (
            "pos_non_fn_constr.ml",
            "type b = Box\nlet v = Box\nlet _ = v 1",
        ),
        (
            "pos_mod_skipped_lbl.ml",
            "module type S = sig end\nmodule M = struct end\nlet f ~x (module A : S) = let _ = (module A : S) in x\nlet _ = f (module M : S)",
        ),
        (
            "pos_extra_with_later_opt.ml",
            "let f ?(a = 1) () = a\nlet _ = f () 99 ~a:2",
        ),
        (
            "lbl_non_fn_constr.ml",
            "type b = Box\nlet v = Box\nlet _ = v ~x:1",
        ),
        (
            "lbl_to_mod_arrow.ml",
            "module type S = sig end\nlet f (module A : S) = ignore (module A : S)\nlet _ = f ~x:1",
        ),
        (
            "lbl_skipped_to_var.ml",
            "let bad (g : x:int -> 'a) = g ~y:2",
        ),
    ] {
        ensure(check_ml(name, snippet, &cfg).is_err(), name)?;
    }
    Ok(())
}

/// Verifies `W9`, `W23`, `W41`/`W42`/`W44`/`W45`, and inline-record alias projections.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn records_w9_w23_open_warnings_and_inline_projections() -> OlangResult<()> {
    let all_w = build_config("+A-70", "")?;
    let out = check_ml(
        "records_only.ml",
        r"
        module M1 = struct
          type r1 = { a : int; b : int }
          let v = 1
        end
        module M2 = struct
          type r2 = { a : int; c : int }
          let v = 2
        end
        open M1
        open M2
        let _ = v
        let disambig_pat { a; b } = a + b
        let closed_w9 (r : M1.r1) = match r with { M1.a; _ } -> a
        let closed_missing (r : M1.r1) = match r with { M1.a } -> a
        type single_r = { only : int }
        let useless_single (s : single_r) = { s with only = 2 }
        let useless_multi (r : M1.r1) = { r with M1.a = 1; b = 2 }
        let genuine_with (r : M1.r1) = { r with M1.a = 9 }
        type inl_t = InlR of { ia : int; ib : int }
        let inl_proj = function
          | InlR ({ ia } as r) -> ia + r.ib
        ",
        &all_w,
    )?;
    ensure(
        out.warnings
            .iter()
            .any(|d| d.message.contains("not bound in this record pattern")),
        "expected W9 on closed record pattern missing field b",
    )?;
    ensure(
        out.warnings
            .iter()
            .filter(|d| d.message.contains("'with' clause is useless"))
            .count()
            == 2,
        "expected W23 on single-field and full multi-field record 'with'",
    )?;

    let bad_inl_proj = check_ml(
        "bad_inl_proj.ml",
        "type t = A of { ia : int }\nlet f = function A ({ ia = _ } as r) -> r.missing",
        &SemaConfig::default(),
    );
    ensure(
        bad_inl_proj.is_err(),
        "expected unknown field projection on inline record alias to fail",
    )
}

/// Verifies `W26` (`let*` / `and*`), `W27` (match arm unused var), `W35` (`for` index), and `W39` (`rec`).
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn unused_vars_w26_w27_w35_w39_and_let_ops() -> OlangResult<()> {
    let all_w = build_config("+A-70", "")?;
    let out = check_ml(
        "vars_and_loops.ml",
        r#"
        let rec _suppressed_w39 x = x + 1
        let rec triggered_w39 x = x + 1
        let _ = _suppressed_w39 1 + triggered_w39 2
        let loop_test () =
          for _ok = 0 to 1 do () done;
          for unused_idx = 0 to 1 do () done
        let arm_w27 = function
          | Some (unused_arm [@warning "+27"]) -> 0
          | None -> 1
        let ( let* ) o f = match o with Some x -> f x | None -> None
        let ( and* ) a b = match (a, b) with (Some x, Some y) -> Some (x, y) | _ -> None
        let let_op_ok =
          let* _ign = Some 1 in
          let* unused_op = Some 2 and* used_op = Some 3 in
          Some used_op
        "#,
        &all_w,
    )?;
    ensure(
        out.warnings
            .iter()
            .any(|d| d.message.contains("unused for-loop index unused_idx")),
        "expected W35 on unused_idx",
    )?;
    ensure(
        out.warnings
            .iter()
            .any(|d| d.message.contains("unused variable unused_arm")),
        "expected W27 on unused_arm",
    )?;
    ensure(
        out.warnings
            .iter()
            .any(|d| d.message.contains("unused variable unused_op")),
        "expected W26 on unused_op in let*",
    )
}

/// Verifies user-defined custom indexing operators and `Bigarray` `.{...}` 1D/2D/3D/ND dispatch.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn custom_index_operators_and_bigarray_dimensions() -> OlangResult<()> {
    let cfg = SemaConfig::default();
    let out = check_ml(
        "index_ops.ml",
        r"
        module Ops = struct
          type vec = int array
          let ( .%() ) (a : vec) i = Array.get a i
          let ( .%()<- ) (a : vec) i v = Array.set a i v
          let ( .%[] ) (a : vec) i = Array.get a i
          let ( .%{} ) (a : vec) i = Array.get a i
          let ( .%(;..) ) (a : vec) (ix : int array) = Array.get a (Array.get ix 0)
          let ( .%(;..)<- ) (a : vec) (ix : int array) v = Array.set a (Array.get ix 0) v
          let ( .() ) (a : vec) i = Array.get a i
        end
        let use_custom (v : int array) =
          let x = v.Ops.%(0) in
          v.Ops.%(0) <- x;
          let y = v.Ops.(0) in
          let open Ops in
          let a = v.%[0] + v.%{0} + v.%(0; 1) + v.(0) in
          v.%(0; 1) <- a + y;
          let ( .(;..) ) (arr : int array) (ix : int array) = Array.get arr (Array.get ix 0) in
          v.(0; 1)

        let use_bigarray
            (a1 : (float, 'b1, Bigarray.c_layout) Bigarray.Array1.t)
            (a2 : (float, 'b2, Bigarray.c_layout) Bigarray.Array2.t)
            (a3 : (float, 'b3, Bigarray.c_layout) Bigarray.Array3.t)
            (ga : (float, 'b4, Bigarray.c_layout) Bigarray.Genarray.t)
            idx =
          a1.{0} <- 1.0;
          a3.{0, 1, 2} <- 2.0;
          ga.{0, 1, 2, 3} <- 3.0;
          a1.{0} +. a2.{0, 1} +. a3.{0, 1, 2} +. ga.{[| 0; 1 |]} +. ga.{idx} +. ga.{0, 1, 2, 3}
        ",
        &cfg,
    )?;
    ensure(
        out.resolved_index_ops.len() >= 10,
        "expected custom and Bigarray index operators to record resolved_index_ops entries",
    )?;

    let fake_gen = check_ml(
        "fake_genarray.ml",
        r#"
        module Fake = struct
          module Genarray = struct
            type t
          end
        end
        external fake_ga : Fake.Genarray.t = "%identity"
        let bad idx = fake_ga.{idx}
        "#,
        &cfg,
    );
    ensure(
        fake_gen.is_err(),
        "expected non-Bigarray Fake.Genarray.t brace indexing to fail unification",
    )?;

    let bad_constr_idx = check_ml(
        "bad_constr_idx.ml",
        r"
        type idx_box = IdxBox
        let bad (a1 : (float, 'b, Bigarray.c_layout) Bigarray.Array1.t) = a1.{IdxBox}
        ",
        &cfg,
    );
    ensure(
        bad_constr_idx.is_err(),
        "expected non-array Constr index on Bigarray.Array1.t to fail unification",
    )
}

/// Verifies `let rec` constructiveness across `[@@unboxed]` records/variants, inline records, and exceptions.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn let_rec_constructiveness_unboxed_and_guarded_values() -> OlangResult<()> {
    let cfg = SemaConfig::default();
    let ok_rec = check_ml(
        "let_rec_ok.ml",
        r"
        type box_inl = BoxInl of { bi : int }
        exception LocalExn
        type ufn = { uf : int -> int } [@@unboxed]
        type uval = { uv : int } [@@unboxed]
        module SubU = struct
          type mval = { mv : int } [@@unboxed]
        end
        type 'a uinl = UInl of { uif : 'a } [@@unboxed]
        let uv = 7
        let mv = 8
        let rec _bi = BoxInl { bi = 1 }
        let rec _ex = LocalExn
        let rec rec_ufn = { uf = fun n -> rec_ufn.uf n }
        let rec _pun_ok = { uv }
        let rec _qpun_ok = { SubU.mv }
        let rec rec_uinl = UInl { uif = fun n -> let UInl { uif } = rec_uinl in uif n }
        ",
        &cfg,
    )?;
    ensure(
        ok_rec.warnings.is_empty(),
        "expected constructive let rec definitions to succeed cleanly",
    )?;

    for (name, snippet) in [
        (
            "bad_rec_tup.ml",
            "type rt = Rt of (int * rt)\nlet id x = x\nlet rec t = Rt (1, id t)",
        ),
        (
            "bad_rec_cons_hd.ml",
            "let head_zero _ = 0\nlet rec xs = (head_zero xs) :: []",
        ),
        (
            "bad_rec_uvar.ml",
            "type u = U of int [@@unboxed]\nlet rec x = U (let U v = x in v)",
        ),
        (
            "bad_rec_upun.ml",
            "type u = { y : int } [@@unboxed]\nlet rec x = { y } and y = 1",
        ),
        (
            "bad_rec_uinl.ml",
            "type 'a ui = Ui of { v : 'a } [@@unboxed]\nlet rec r = Ui { v = (let Ui { v } = r in v) }",
        ),
    ] {
        ensure(
            matches!(
                check_ml(name, snippet, &cfg),
                Err(OlangError::RecursiveModuleUnsafe { .. })
            ),
            name,
        )?;
    }
    let direct_u = check_ml(
        "bad_u_cycle.ml",
        "type u = U of (int -> int) [@@unboxed]\nlet rec f = U (let U g = f in g)",
        &cfg,
    );
    ensure(
        matches!(direct_u, Err(OlangError::RecursiveModuleUnsafe { .. })),
        "expected unboxed constructor wrapping non-lambda let to fail constructiveness",
    )
}

/// Verifies `let rec` mention analysis across local items, functors, structures, objects, and classes.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn let_rec_mentions_across_modules_functors_objects_and_classes() -> OlangResult<()> {
    let cfg = SemaConfig::default();
    let ok_complex = check_ml(
        "let_rec_complex_ok.ml",
        r"
        module type S = sig val k : int end
        module Base = struct let k = 1 end
        module IdF (X : S) = struct let k = X.k end
        module GenF () = struct let k = 2 end
        class base_cls (init_v : int) = object
          val v = init_v
          method get = v
        end
        let packed_base = (module Base : S)
        let rec _clean_mod =
          let type loc_t = int in
          let module type LocS = sig val k : int end in
          let class type loc_ct = object method get : int end in
          let exception LocE in
          let open Base in
          let class ['a] loc_c (type b) ?(d = 1) (_clean_mod : int) =
            let helper (type c) y = y + d in
            let rec rhelper z = helper z in
            fun (type e) -> fun ?(d2 = 2) -> fun w ->
              (object (self)
                inherit base_cls (rhelper w + d2)
                val mutable extra = 1
                method get_extra = extra
                initializer extra <- 2
                constraint 'a = int
                [@@@my_cls_attr]
              end : loc_ct)
          in
          let module M = struct
            type t = int
            exception E2
            module type MT = S
            class type ct = object end
            [@@@floating]
            ;;
            ignore 1
            let a (type u) p = p + 1
            let rec b q = a q
            module Sub = (IdF (Base) : S)
            module Gen = GenF ()
            module Unp = (val packed_base : S)
            module rec RM : S = struct let k = 1 end
            include Base
            open Base
            class c_in = [int] loc_c ?d:(Some 1) 10 ?d2:(Some 2) 20
            let _clean_mod = 99
            let after_shadow = _clean_mod
          end in
          let obj = object
            val x = 1
            method clone_self = {< x = 2 >}
            method m = x [@@my_field_attr]
          end in
          let p = (module M : LocS) in
          let _ = p in
          obj#m
        ",
        &cfg,
    )?;
    ensure(
        ok_complex.warnings.is_empty(),
        "expected shadowed/non-mentioning local modules and classes in let rec to pass",
    )
}

/// Verifies `let rec` rejection when unshadowed recursive names occur inside modules, objects, or classes.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn let_rec_rejected_mentions_in_modules_and_classes() -> OlangResult<()> {
    let cfg = SemaConfig::default();
    for (name, snippet) in [
        (
            "rec_in_pack.ml",
            "module type S = sig val k : int end\nlet rec r = let _ = (module struct let k = r end : S) in 1",
        ),
        (
            "rec_in_open_item.ml",
            "let rec r = let open struct let _ = r end in 1",
        ),
        (
            "rec_in_open_body.ml",
            "module M = struct end\nlet rec r = let open M in r",
        ),
        (
            "rec_in_struct_val.ml",
            "let rec r = let module M = struct let y = r end in M.y",
        ),
        (
            "rec_in_struct_submod.ml",
            "let rec r = let module M = struct module N = struct let _ = r end end in 1",
        ),
        (
            "rec_in_struct_recmod.ml",
            "module type S = sig val k : int end\nlet rec r = let module M = struct module rec R : S = struct let k = r end end in 1",
        ),
        (
            "rec_in_struct_include.ml",
            "let rec r = let module M = struct include struct let _ = r end end in 1",
        ),
        (
            "rec_in_functor_fn.ml",
            "module M = struct end\nlet rec r = let module A = (functor (_ : sig end) -> struct let _ = r end) (M) in 1",
        ),
        (
            "rec_in_functor_arg.ml",
            "module F (_ : sig end) = struct end\nlet rec r = let module A = F (struct let _ = r end) in 1",
        ),
        (
            "rec_in_imm_obj.ml",
            "let rec r = (object (self) method m = r end)#m",
        ),
        (
            "rec_in_local_cls_def.ml",
            "let rec r = let class c ?(d = r) () = object end in 1",
        ),
        (
            "rec_in_cls_fun_def.ml",
            "let rec r = let class c = fun ?(d = r) -> fun () -> object end in 1",
        ),
        (
            "rec_in_cls_let.ml",
            "let rec r = let class c = let x = r in object end in 1",
        ),
        (
            "rec_in_struct_eval.ml",
            "let rec r = let module M = struct ;; ignore r end in 1",
        ),
        (
            "rec_in_cls_apply_fn.ml",
            "let rec r = let module M = struct class c = (let _ = r in fun (_x : int) -> object end) 1 end in 1",
        ),
        (
            "rec_in_cls_apply_arg.ml",
            "class base (_x : int) = object end\nlet rec r = let module M = struct class c = base r end in 1",
        ),
    ] {
        ensure(
            matches!(
                check_ml(name, snippet, &cfg),
                Err(OlangError::RecursiveModuleUnsafe { .. })
            ),
            name,
        )?;
    }
    Ok(())
}

/// Verifies `W71` (`[@tail_mod_cons]`) across constructors, `if/else`, `match`, tuples, and records.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn tmc_w71_across_constructors_branches_and_matches() -> OlangResult<()> {
    let all_w = build_config("+A-70", "")?;
    let out = check_ml(
        "tmc_w71.ml",
        r"
        type tree = Leaf | Node of int * tree
        type rpair = { a : int; b : int }
        type rwrap = Wrap of rpair
        type _ gadt_t = GInt : int gadt_t | GBool : bool gadt_t
        let id x = x
        let rec tmc_cons = function
          | [] -> []
          | x :: rest -> x :: tmc_cons rest
        [@@tail_mod_cons]
        let rec tmc_tree n =
          if n <= 0 then Leaf else Node (n, tmc_tree (n - 1))
        [@@tail_mod_cons]
        let rec tmc_else n =
          if n > 0 then Node (n, tmc_else (n - 1)) else Leaf
        [@@tail_mod_cons]
        let tmc_rec_ok a =
          ((Wrap ({ a; b = (id a : int) } [@my_attr]) : rwrap) [@my_attr])
        [@@tail_mod_cons]
        let tmc_unused_tuple () = Node (1, Leaf) [@@tail_mod_cons]
        let tmc_unused_rec () = Wrap { a = 1; b = 2 } [@@tail_mod_cons]
        let tmc_unused_if c = (if c then ()) [@@tail_mod_cons]
        let tmc_unused_match (g : int gadt_t option) =
          match g with
          | Some GInt -> 1
          | None -> 0
          | Some GBool -> .
        [@@tail_mod_cons]
        ",
        &all_w,
    )?;
    let w71_count = out
        .warnings
        .iter()
        .filter(|d| d.message.contains("unused [@tail_mod_cons]"))
        .count();
    ensure(
        w71_count == 4,
        "expected exactly 4 W71 warnings on non-TMC functions",
    )
}

/// Verifies `W57` (asymmetric or-patterns under guards) across all structural pattern shapes.
///
/// # Errors
/// Returns [`OlangError`] if any assertion fails.
#[test]
fn guard_or_pattern_paths_w57() -> OlangResult<()> {
    let all_w = build_config("+A-70", "")?;
    let out = check_ml(
        "w57_paths.ml",
        r"
        type rpair = { a : int; b : int }
        module Sub = struct
          type box = Box of int
        end
        type _ Effect.t += Ping : int Effect.t

        let w57_symmetric = function
          | (1, x) | (2, x) when x > 0 -> x
          | _ -> 0
        let w57_asym_unreferenced_in_guard = function
          | (y, (Some x, None | None, Some x)) when y > 0 -> x + y
          | _ -> 0
        let w57_asym_triggered = function
          | [| Some x; None |] | [| None; Some x |] when x > 0 -> x
          | _ -> 0
        let w57_rich_paths (v : (int list * [ `Pv of int ] * rpair * Sub.box * int lazy_t)) =
          match v with
          | (([] as _l), `Pv p, { a = (ra : int); b }, Sub.(Box (sb [@attr])), lazy lz)
          | ((_ :: _ as _l), `Pv p, { a = (ra : int); b }, Sub.(Box (sb [@attr])), lazy lz)
            when p + ra + b + sb + lz > 0 -> 1
          | _ -> 0
        let w57_handlers f =
          match f () with
          | v -> v
          | exception (Failure s | Invalid_argument s) when String.length s > 0 -> 0
          | effect (Ping as _ep), k when true -> Effect.Deep.continue k 0
        ",
        &all_w,
    )?;
    let w57_count = out
        .warnings
        .iter()
        .filter(|d| {
            d.message
                .contains("ambiguous or-pattern variables under guard")
        })
        .count();
    ensure(
        w57_count == 2,
        "expected 2 W57 warnings when asymmetric variables are referenced in guards",
    )
}
