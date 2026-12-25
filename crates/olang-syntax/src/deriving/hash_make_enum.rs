// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `hash`, `make`, signature items, and shared `[@@deriving]` pattern/header builders.

use super::{
    ConcreteDeclRepr, DeriveCtor, DeriveCtorArgs, DerivePolyField, DeriveRecordField, DeriveType,
    DeriveTypeDecl, DeriverKind, PolyRowOpenness, syntax_err_at,
};
use crate::source_map::SourceMap;
use olang_error::OlangResult;
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Formats the standard `ppx_deriving` function name (`<base>` for `type t`, `<base>_<tname>` otherwise).
///
/// # Arguments
/// * `base` - Base function stem (`"pp"`, `"show"`, `"equal"`, `"compare"`, `"hash"`, `"make"`).
/// * `tname` - Type declaration identifier.
///
/// # Returns
/// Derived OCaml value identifier.
pub(super) fn ppx_deriving_fn_name(base: &str, tname: &str) -> String {
    if tname == "t" {
        base.to_owned()
    } else {
        format!("{base}_{tname}")
    }
}

/// Formats a possibly module-qualified `ppx_deriving`-style function reference (`pp`, `pp_foo`, `M.pp`, `M.pp_foo`).
///
/// # Arguments
/// * `module_prefix` - Optional module path string (`"M"` or `"M.N"`).
/// * `base` - Base function stem (`"pp"`, `"equal"`, `"compare"`, `"hash"`).
/// * `tname` - Target type constructor name.
///
/// # Returns
/// Qualified OCaml value reference string.
pub(super) fn qualified_ppx_fn(module_prefix: Option<&str>, base: &str, tname: &str) -> String {
    let unqualified = ppx_deriving_fn_name(base, tname);
    match module_prefix {
        None => unqualified,
        Some(mp) if mp.contains('(') => {
            format!("(let module Olang_f_ = {mp} in Olang_f_.{unqualified})")
        }
        Some(mp) => format!("{mp}.{unqualified}"),
    }
}

/// Formats a possibly module-qualified `<prefix>_<tname>` function reference (`sexp_of_t`, `M.yojson_of_foo`).
///
/// # Arguments
/// * `module_prefix` - Optional module path string (`"M"` or `"M.N"`).
/// * `prefix` - Prefix stem (`"sexp_of"` or `"yojson_of"`).
/// * `tname` - Target type constructor name.
///
/// # Returns
/// Qualified OCaml value reference string.
pub(super) fn qualified_conv_fn(module_prefix: Option<&str>, prefix: &str, tname: &str) -> String {
    let unqualified = format!("{prefix}_{tname}");
    match module_prefix {
        None => unqualified,
        Some(mp) if mp.contains('(') => {
            format!("(let module Olang_f_ = {mp} in Olang_f_.{unqualified})")
        }
        Some(mp) => format!("{mp}.{unqualified}"),
    }
}

/// Formats the applied type expression `('a, 'b) tname` (or `('g0, 'g1) tname` with locally abstract names).
///
/// # Arguments
/// * `param_tokens` - Formatted type parameter tokens (e.g. `["'a", "'b"]` or `["olang_g0", "olang_g1"]`).
/// * `tname` - Declared type name.
///
/// # Returns
/// Surface OCaml applied type string.
pub(super) fn format_applied_self_type(param_tokens: &[String], tname: &str) -> String {
    if param_tokens.is_empty() {
        tname.to_owned()
    } else {
        format!("({}) {tname}", param_tokens.join(", "))
    }
}

/// Emits `.mli` / `sig ... end` `val` specifications for all active derivers on `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `source_map` - [`SourceMap`] for error reporting when `make` is used on non-records.
///
/// # Returns
/// Newline-separated OCaml `val ...` signature items.
///
/// # Errors
/// Returns [`olang_error::OlangError::Syntax`] if `[@@deriving make]` is requested on a non-record declaration.
pub(super) fn emit_sig_items_for_decl(
    decl: &DeriveTypeDecl,
    source_map: &SourceMap,
) -> OlangResult<String> {
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let mut out = String::new();
    for deriver in &decl.derivers {
        match deriver {
            DeriverKind::Show => {
                let mut pp_arrows = String::new();
                for qp in &quoted_params {
                    let _ = write!(pp_arrows, "(Format.formatter -> {qp} -> unit) -> ");
                }
                let pp_name = ppx_deriving_fn_name("pp", &decl.name);
                let show_name = ppx_deriving_fn_name("show", &decl.name);
                let _ = writeln!(
                    out,
                    "\nval {pp_name} : {pp_arrows}Format.formatter -> {self_ty} -> unit"
                );
                let _ = writeln!(out, "val {show_name} : {pp_arrows}{self_ty} -> string");
            }
            DeriverKind::Equal => {
                let mut arrows = String::new();
                for qp in &quoted_params {
                    let _ = write!(arrows, "({qp} -> {qp} -> bool) -> ");
                }
                let fn_name = ppx_deriving_fn_name("equal", &decl.name);
                let _ = writeln!(
                    out,
                    "\nval {fn_name} : {arrows}{self_ty} -> {self_ty} -> bool"
                );
            }
            DeriverKind::Compare => {
                let mut arrows = String::new();
                for qp in &quoted_params {
                    let _ = write!(arrows, "({qp} -> {qp} -> int) -> ");
                }
                let fn_name = ppx_deriving_fn_name("compare", &decl.name);
                let _ = writeln!(
                    out,
                    "\nval {fn_name} : {arrows}{self_ty} -> {self_ty} -> int"
                );
            }
            DeriverKind::Hash => {
                let mut arrows = String::new();
                for qp in &quoted_params {
                    let _ = write!(arrows, "({qp} -> int) -> ");
                }
                let fn_name = ppx_deriving_fn_name("hash", &decl.name);
                let _ = writeln!(out, "\nval {fn_name} : {arrows}{self_ty} -> int");
            }
            DeriverKind::Make => {
                let Some(ConcreteDeclRepr::Record(ref fields)) = decl.repr else {
                    return Err(syntax_err_at(
                        source_map,
                        decl.span,
                        "record type declaration for [@@deriving make]",
                        &decl.name,
                    ));
                };
                out.push_str(&emit_make_sig_item(&decl.name, &self_ty, fields));
            }
            DeriverKind::SexpOfLite | DeriverKind::YojsonOfLite => {
                let prefix = if *deriver == DeriverKind::SexpOfLite {
                    "sexp_of"
                } else {
                    "yojson_of"
                };
                let mut arrows = String::new();
                for qp in &quoted_params {
                    let _ = write!(arrows, "({qp} -> string) -> ");
                }
                let _ = writeln!(
                    out,
                    "\nval {prefix}_{} : {arrows}{self_ty} -> string",
                    decl.name
                );
            }
        }
    }
    Ok(out)
}

/// Emits the `.mli` `val make[_<name>] : ...` specification for a record declaration.
///
/// # Arguments
/// * `tname` - Declared record type name.
/// * `self_ty` - Formatted return type (`cfg` or `('a, 'b) entry`).
/// * `fields` - Lowered [`DeriveRecordField`] slice.
///
/// # Returns
/// Formatted `val make...` signature item string.
pub(super) fn emit_make_sig_item(
    tname: &str,
    self_ty: &str,
    fields: &[DeriveRecordField],
) -> String {
    let fn_name = ppx_deriving_fn_name("make", tname);
    let mut has_optional = false;
    let mut sig = String::new();
    for rf in fields {
        if rf.default_expr.is_some() {
            has_optional = true;
            let _ = write!(sig, "?{}:({}) -> ", rf.name, rf.clean_ty_src);
        } else if let Some(ref inner_opt) = rf.option_inner_src {
            has_optional = true;
            let _ = write!(sig, "?{}:({}) -> ", rf.name, inner_opt);
        } else {
            let _ = write!(sig, "{}:({}) -> ", rf.name, rf.clean_ty_src);
        }
    }
    if has_optional {
        sig.push_str("unit -> ");
    }
    format!("\nval {fn_name} : {sig}{self_ty}\n")
}

/// Emits the `.ml` `let make[_<name>] ... = { ... }` constructor definition for a record declaration.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `fields` - Lowered [`DeriveRecordField`] slice.
///
/// # Returns
/// Formatted `let make...` implementation string.
pub(super) fn emit_make_decl_binding(
    decl: &DeriveTypeDecl,
    fields: &[DeriveRecordField],
) -> String {
    let fn_name = ppx_deriving_fn_name("make", &decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let mut has_optional = false;
    let mut params = String::new();
    let mut rec_inits = Vec::with_capacity(fields.len());
    for rf in fields {
        if let Some(ref def_src) = rf.default_expr {
            has_optional = true;
            let _ = write!(params, " ?({} = ({def_src}))", rf.name);
        } else if rf.option_inner_src.is_some() {
            has_optional = true;
            let _ = write!(params, " ?{}", rf.name);
        } else {
            let _ = write!(params, " ~{}", rf.name);
        }
        rec_inits.push(format!("{0} = {0}", rf.name));
    }
    if has_optional {
        params.push_str(" ()");
    }
    format!(
        "\nlet {fn_name}{params} : {self_ty} = {{ {} }} [@@ocaml.warning \"-32\"]\n",
        rec_inits.join("; ")
    )
}

/// Builds the parameter-variable to `_poly_<idx>` lookup map for a declaration or GADT constructor arm.
///
/// # Arguments
/// * `decl_params` - Declaration-level type parameter names.
/// * `gadt_ret` - Optional GADT constructor return [`DeriveType`].
///
/// # Returns
/// Map from active type variable names to `_poly_<idx>` function parameter identifiers.
pub(super) fn build_ctor_param_map(
    decl_params: &[String],
    gadt_ret: Option<&DeriveType>,
) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    if let Some(DeriveType::Constr { args, .. }) = gadt_ret {
        for (idx, arg) in args.iter().enumerate() {
            if let DeriveType::Var(v) = arg {
                map.entry(v.clone())
                    .or_insert_with(|| format!("_poly_{idx}"));
            }
        }
    } else {
        for (idx, pname) in decl_params.iter().enumerate() {
            map.insert(pname.clone(), format!("_poly_{idx}"));
        }
    }
    map
}

/// Formats a tuple destructuring pattern `(_t0, ~x:_t1, ...)` for unlabeled and OCaml 5.4+ labeled tuples.
///
/// # Arguments
/// * `slots` - Tuple `(optional_label, slot_type)` slice.
/// * `var_prefix` - Local binder prefix (`"_t"`, `"_a"`, or `"_b"`).
///
/// # Returns
/// Pair `(tuple_pattern, bound_var_names)`.
pub(super) fn format_tuple_destructure_pat(
    slots: &[(Option<String>, DeriveType)],
    var_prefix: &str,
) -> (String, Vec<String>) {
    let mut pat_parts = Vec::with_capacity(slots.len());
    let mut vars = Vec::with_capacity(slots.len());
    for (idx, (lbl, _)) in slots.iter().enumerate() {
        let vname = format!("{var_prefix}{idx}");
        pat_parts.push(
            lbl.as_ref()
                .map_or_else(|| vname.clone(), |l| format!("~{l}:{vname}")),
        );
        vars.push(vname);
    }
    (format!("({})", pat_parts.join(", ")), vars)
}

/// Formats a constructor destructuring pattern (`Ctor`, `Ctor _x0`, `Ctor (_x0, _x1)`, or `Ctor { f = _x0 }`).
///
/// # Arguments
/// * `ctor` - Lowered [`DeriveCtor`].
/// * `var_prefix` - Local binder prefix (`"_x"`, `"_a"`, or `"_b"`).
///
/// # Returns
/// Pair `(ctor_pattern, bound_var_names)`.
pub(super) fn format_ctor_destructure_pat(
    ctor: &DeriveCtor,
    var_prefix: &str,
) -> (String, Vec<String>) {
    match &ctor.args {
        DeriveCtorArgs::Tuple(tys) => {
            if tys.is_empty() {
                (ctor.name.clone(), Vec::new())
            } else if tys.len() == 1 {
                let v0 = format!("{var_prefix}0");
                (format!("{} {v0}", ctor.name), vec![v0])
            } else {
                let vars: Vec<String> = (0..tys.len())
                    .map(|idx| format!("{var_prefix}{idx}"))
                    .collect();
                (format!("{} ({})", ctor.name, vars.join(", ")), vars)
            }
        }
        DeriveCtorArgs::InlineRecord(fields) => {
            let mut f_pats = Vec::with_capacity(fields.len());
            let mut vars = Vec::with_capacity(fields.len());
            for (idx, rf) in fields.iter().enumerate() {
                let v = format!("{var_prefix}{idx}");
                f_pats.push(format!("{} = {v}", rf.name));
                vars.push(v);
            }
            (format!("{} {{ {} }}", ctor.name, f_pats.join("; ")), vars)
        }
    }
}

/// Formats a `let [rec]` binding header (`<name> [: type g0. ...] = fun _poly_0 ...`) handling GADT recursion.
///
/// # Arguments
/// * `fn_name` - Derived function identifier.
/// * `decl` - Enclosing [`DeriveTypeDecl`].
/// * `poly_arrow_fmt` - Callback formatting `(param_type) -> ` per locally abstract parameter (e.g. `|g| format!("({g} -> int)")`).
/// * `tail_sig_fmt` - Callback formatting `<tail>` given `<self_ty>` (e.g. `|s| format!("{s} -> int")`).
/// * `value_params_and_ret` - Trailing `fun` parameter list and `: <ret>` annotation when non-GADT (e.g. `"(_v : ('a) box) : int"`).
/// * `gadt_value_params` - Trailing `fun` parameter names without redundant type annotations when GADT (e.g. `"_v"`).
///
/// # Returns
/// Binding header string up to and including ` -> `.
pub(super) fn format_derived_binding_header(
    fn_name: &str,
    decl: &DeriveTypeDecl,
    poly_arrow_fmt: &dyn Fn(&str) -> String,
    tail_sig_fmt: &dyn Fn(&str) -> String,
    value_params_and_ret: &str,
    gadt_value_params: &str,
) -> String {
    let is_param_gadt = matches!(
        decl.repr,
        Some(ConcreteDeclRepr::Variant { is_gadt: true, .. })
    ) && !decl.params.is_empty();
    let mut poly_binders = String::new();
    for idx in 0..decl.params.len() {
        let _ = write!(poly_binders, " _poly_{idx}");
    }
    if is_param_gadt {
        let gnames: Vec<String> = (0..decl.params.len())
            .map(|idx| format!("olang_g{idx}"))
            .collect();
        let mut arrows = String::new();
        for g in &gnames {
            arrows.push_str(&poly_arrow_fmt(g));
            arrows.push_str(" -> ");
        }
        let g_self = format_applied_self_type(&gnames, &decl.name);
        let tail = tail_sig_fmt(&g_self);
        format!(
            "{fn_name} : type {}. {arrows}{tail} = fun{poly_binders} {gadt_value_params} -> ",
            gnames.join(" ")
        )
    } else {
        format!("{fn_name} = fun{poly_binders} {value_params_and_ret} -> ")
    }
}

/// Formats a 30-bit structural hash-folding expression mixing `seed_expr` and `part_exprs`.
///
/// # Arguments
/// * `seed_expr` - Initial integer hash seed expression.
/// * `part_exprs` - Ordered integer sub-hash expressions.
///
/// # Returns
/// Non-negative 30-bit OCaml integer expression.
pub(super) fn fold_hash_parts(seed_expr: &str, part_exprs: &[String]) -> String {
    let mut out = format!("let _h = {seed_expr} in ");
    for part in part_exprs {
        let _ = write!(out, "let _h = ((_h * 31) + ({part})) land 0x3fffffff in ");
    }
    out.push_str("(_h land 0x3fffffff)");
    format!("({out})")
}

/// Emits a first-class `(<ty> -> int)` structural hash function expression for `ty`.
///
/// # Arguments
/// * `ty` - Target [`DeriveType`].
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml hash function expression.
pub(super) fn emit_hash_type_fn(ty: &DeriveType, param_map: &BTreeMap<String, String>) -> String {
    match ty {
        DeriveType::Var(v) => param_map
            .get(v)
            .cloned()
            .unwrap_or_else(|| String::from("Hashtbl.hash")),
        DeriveType::Tuple(slots) => {
            let (pat, vars) = format_tuple_destructure_pat(slots, "_t");
            let parts: Vec<String> = slots
                .iter()
                .zip(vars.iter())
                .map(|((_, sub_ty), var)| format!("{} {var}", emit_hash_type_fn(sub_ty, param_map)))
                .collect();
            format!("(fun {pat} -> {})", fold_hash_parts("17", &parts))
        }
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => emit_hash_constr_fn(args, module_prefix.as_deref(), name, param_map),
        DeriveType::PolyVariant { openness, fields } => {
            emit_hash_poly_variant_fn(*openness, fields, param_map)
        }
        DeriveType::Opaque => String::from("Hashtbl.hash"),
    }
}

/// Emits a `(<constr_ty> -> int)` structural hash expression for a nominal or built-in type constructor.
///
/// # Arguments
/// * `args` - Applied type arguments.
/// * `module_prefix` - Optional qualifying module path.
/// * `name` - Type constructor identifier.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml hash function expression.
pub(super) fn emit_hash_constr_fn(
    args: &[DeriveType],
    module_prefix: Option<&str>,
    name: &str,
    param_map: &BTreeMap<String, String>,
) -> String {
    if module_prefix.is_none() && args.is_empty() {
        match name {
            "int" | "int32" | "int64" | "nativeint" | "float" | "bool" | "char" | "string"
            | "bytes" | "unit" => {
                return format!("(fun (_x : {name}) -> Hashtbl.hash _x)");
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && let [a0] = args
    {
        let h0 = emit_hash_type_fn(a0, param_map);
        match name {
            "option" => {
                return format!(
                    "(fun _opt -> match _opt with | None -> 0 | Some _v -> ((31 + ({h0} _v)) land 0x3fffffff))"
                );
            }
            "list" => {
                return format!(
                    "(fun _xs -> let rec _lp _acc = function | [] -> _acc | _h :: _tl -> _lp (((_acc * 31) + ({h0} _h)) land 0x3fffffff) _tl in _lp 17 _xs)"
                );
            }
            "array" => {
                return format!(
                    "(fun _arr -> let _r = ref 17 in for _i = 0 to Array.length _arr - 1 do _r := ((!_r * 31) + ({h0} (Array.get _arr _i))) land 0x3fffffff done; !_r)"
                );
            }
            "iarray" => {
                return format!(
                    "(fun _arr -> let _r = ref 17 in for _i = 0 to Iarray.length _arr - 1 do _r := ((!_r * 31) + ({h0} (Iarray.get _arr _i))) land 0x3fffffff done; !_r)"
                );
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && name == "result"
        && let [a0, a1] = args
    {
        let h0 = emit_hash_type_fn(a0, param_map);
        let h1 = emit_hash_type_fn(a1, param_map);
        return format!(
            "(fun _res -> match _res with | Ok _v -> ((31 + ({h0} _v)) land 0x3fffffff) | Error _e -> ((63 + ({h1} _e)) land 0x3fffffff))"
        );
    }
    let callee = qualified_ppx_fn(module_prefix, "hash", name);
    if args.is_empty() {
        callee
    } else {
        let rendered_args: Vec<String> = args
            .iter()
            .map(|a| emit_hash_type_fn(a, param_map))
            .collect();
        format!("({callee} {})", rendered_args.join(" "))
    }
}

/// Emits a `(<poly_var> -> int)` hash expression for a polymorphic variant row.
///
/// # Arguments
/// * `openness` - [`PolyRowOpenness`].
/// * `fields` - Row tag and inherited-type entries.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml hash function expression.
pub(super) fn emit_hash_poly_variant_fn(
    openness: PolyRowOpenness,
    fields: &[DerivePolyField],
    param_map: &BTreeMap<String, String>,
) -> String {
    let mut arms = Vec::with_capacity(fields.len().saturating_add(1));
    for pf in fields {
        match pf {
            DerivePolyField::Tag {
                name,
                payload: None,
            } => {
                arms.push(format!("| `{name} -> Hashtbl.hash \"{name}\""));
            }
            DerivePolyField::Tag {
                name,
                payload: Some(pty),
            } => {
                let hfn = emit_hash_type_fn(pty, param_map);
                arms.push(format!(
                    "| `{name} _pv -> (((Hashtbl.hash \"{name}\") * 31 + ({hfn} _pv)) land 0x3fffffff)"
                ));
            }
            DerivePolyField::Inherit {
                args,
                module_prefix,
                name,
            } => {
                let pat_ty = module_prefix
                    .as_deref()
                    .map_or_else(|| name.clone(), |mp| format!("{mp}.{name}"));
                let hfn = emit_hash_constr_fn(args, module_prefix.as_deref(), name, param_map);
                arms.push(format!("| (#{pat_ty} as _inh) -> {hfn} _inh"));
            }
        }
    }
    if openness == PolyRowOpenness::OpenRow || arms.is_empty() {
        arms.push(String::from(
            "| (_ [@ocaml.warning \"-11\"] as _ov) -> Hashtbl.hash _ov",
        ));
    }
    format!("(fun _pv_val -> match _pv_val with {})", arms.join(" "))
}

/// Emits the `hash[_<name>]` binding clause (without leading `let`/`and`) for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `repr` - Concrete declaration representation.
///
/// # Returns
/// Binding clause text `<hash_name> ... = fun ... [@@ocaml.warning ...]`.
pub(super) fn emit_hash_decl_binding(decl: &DeriveTypeDecl, repr: &ConcreteDeclRepr) -> String {
    let fn_name = ppx_deriving_fn_name("hash", &decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let header = format_derived_binding_header(
        &fn_name,
        decl,
        &|g| format!("({g} -> int)"),
        &|s| format!("{s} -> int"),
        &format!("(_v : {self_ty}) : int"),
        "_v",
    );
    let body = match repr {
        ConcreteDeclRepr::Variant { ctors, .. } => {
            let mut arms = Vec::with_capacity(ctors.len());
            for (idx, ctor) in ctors.iter().enumerate() {
                let pmap = build_ctor_param_map(&decl.params, ctor.gadt_ret.as_ref());
                let (pat, vars) = format_ctor_destructure_pat(ctor, "_x");
                let tys: Vec<&DeriveType> = match &ctor.args {
                    DeriveCtorArgs::Tuple(ts) => ts.iter().collect(),
                    DeriveCtorArgs::InlineRecord(fs) => fs.iter().map(|f| &f.ty).collect(),
                };
                let parts: Vec<String> = tys
                    .iter()
                    .zip(vars.iter())
                    .map(|(ty, var)| format!("{} {var}", emit_hash_type_fn(ty, &pmap)))
                    .collect();
                let seed = format!("(17 * 31 + {idx})");
                arms.push(format!("| {pat} -> {}", fold_hash_parts(&seed, &parts)));
            }
            format!("match _v with {}", arms.join(" "))
        }
        ConcreteDeclRepr::Record(fields) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            let mut f_pats = Vec::with_capacity(fields.len());
            let mut parts = Vec::with_capacity(fields.len());
            for (idx, rf) in fields.iter().enumerate() {
                let v = format!("_f{idx}");
                f_pats.push(format!("{} = {v}", rf.name));
                parts.push(format!("{} {v}", emit_hash_type_fn(&rf.ty, &pmap)));
            }
            format!(
                "let {{ {} }} = _v in {}",
                f_pats.join("; "),
                fold_hash_parts("17", &parts)
            )
        }
        ConcreteDeclRepr::Alias(ty) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            format!("{} _v", emit_hash_type_fn(ty, &pmap))
        }
    };
    format!("{header}{body} [@@ocaml.warning \"-4-8-11-26-27-32-39\"]")
}
