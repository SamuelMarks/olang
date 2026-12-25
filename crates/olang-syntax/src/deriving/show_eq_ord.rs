// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `show` / `pp`, `eq` / `equal`, and `ord` / `compare` `[@@deriving]` synthesis.

use super::hash_make_enum::{
    build_ctor_param_map, format_applied_self_type, format_ctor_destructure_pat,
    format_derived_binding_header, format_tuple_destructure_pat, ppx_deriving_fn_name,
    qualified_ppx_fn,
};
use super::{
    ConcreteDeclRepr, DeriveCtorArgs, DerivePolyField, DeriveType, DeriveTypeDecl, PolyRowOpenness,
};
use std::collections::BTreeMap;
use std::fmt::Write as _;

/// Emits a first-class `(Format.formatter -> <ty> -> unit)` printer expression for `ty`.
///
/// # Arguments
/// * `ty` - Target [`DeriveType`].
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml printer function expression.
pub(super) fn emit_pp_type_fn(ty: &DeriveType, param_map: &BTreeMap<String, String>) -> String {
    match ty {
        DeriveType::Var(v) => param_map.get(v).cloned().unwrap_or_else(|| {
            String::from("(fun _ppf _ -> Format.pp_print_string _ppf \"<poly>\")")
        }),
        DeriveType::Tuple(slots) => {
            let (pat, vars) = format_tuple_destructure_pat(slots, "_t");
            let mut steps = vec![String::from("Format.pp_print_string _ppf \"(\"")];
            for (idx, ((lbl, sub_ty), var)) in slots.iter().zip(vars.iter()).enumerate() {
                if idx > 0 {
                    steps.push(String::from("Format.pp_print_string _ppf \", \""));
                }
                if let Some(l) = lbl {
                    steps.push(format!("Format.pp_print_string _ppf \"~{l}:\""));
                }
                let sub_fn = emit_pp_type_fn(sub_ty, param_map);
                steps.push(format!("{sub_fn} _ppf {var}"));
            }
            steps.push(String::from("Format.pp_print_string _ppf \")\""));
            format!("(fun _ppf {pat} -> ({}))", steps.join("; "))
        }
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => emit_pp_constr_fn(args, module_prefix.as_deref(), name, param_map),
        DeriveType::PolyVariant { openness, fields } => {
            emit_pp_poly_variant_fn(*openness, fields, param_map)
        }
        DeriveType::Opaque => {
            String::from("(fun _ppf _ -> Format.pp_print_string _ppf \"<opaque>\")")
        }
    }
}

/// Returns the static OCaml printer expression for a zero-argument built-in scalar type, if `name` is one.
///
/// # Arguments
/// * `name` - Unqualified type constructor identifier.
///
/// # Returns
/// `Some(printer_expr)` for built-in OCaml scalar types, or `None` for user-defined types.
pub(super) fn emit_pp_prim_fn(name: &str) -> Option<&'static str> {
    match name {
        "int" => Some("Format.pp_print_int"),
        "int32" => {
            Some("(fun _ppf _x -> Format.pp_print_string _ppf (Int32.to_string _x ^ \"l\"))")
        }
        "int64" => {
            Some("(fun _ppf _x -> Format.pp_print_string _ppf (Int64.to_string _x ^ \"L\"))")
        }
        "nativeint" => {
            Some("(fun _ppf _x -> Format.pp_print_string _ppf (Nativeint.to_string _x ^ \"n\"))")
        }
        "float" => Some("Format.pp_print_float"),
        "bool" => Some("Format.pp_print_bool"),
        "char" => {
            Some("(fun _ppf _x -> Format.pp_print_string _ppf (\"'\" ^ Char.escaped _x ^ \"'\"))")
        }
        "string" => Some(
            "(fun _ppf _x -> Format.pp_print_string _ppf (\"\\\"\" ^ String.escaped _x ^ \"\\\"\"))",
        ),
        "bytes" => Some(
            "(fun _ppf _x -> Format.pp_print_string _ppf (\"\\\"\" ^ String.escaped (Bytes.to_string _x) ^ \"\\\"\"))",
        ),
        "unit" => Some("(fun _ppf () -> Format.pp_print_string _ppf \"()\")"),
        _ => None,
    }
}

/// Emits a `(Format.formatter -> <constr_ty> -> unit)` printer expression for a nominal or built-in type constructor.
///
/// # Arguments
/// * `args` - Applied type arguments.
/// * `module_prefix` - Optional qualifying module path.
/// * `name` - Type constructor identifier.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml printer function expression.
pub(super) fn emit_pp_constr_fn(
    args: &[DeriveType],
    module_prefix: Option<&str>,
    name: &str,
    param_map: &BTreeMap<String, String>,
) -> String {
    if module_prefix.is_none()
        && args.is_empty()
        && let Some(prim_expr) = emit_pp_prim_fn(name)
    {
        return String::from(prim_expr);
    }
    if module_prefix.is_none()
        && let [a0] = args
    {
        let p0 = emit_pp_type_fn(a0, param_map);
        match name {
            "option" => {
                return format!(
                    "(fun _ppf _opt -> match _opt with | None -> Format.pp_print_string _ppf \"None\" | Some _v -> (Format.pp_print_string _ppf \"Some (\"; {p0} _ppf _v; Format.pp_print_string _ppf \")\"))"
                );
            }
            "list" => {
                return format!(
                    "(fun _ppf _xs -> (Format.pp_print_string _ppf \"[\"; let rec _loop = function | [] -> () | [_h] -> {p0} _ppf _h | _h :: _tl -> ({p0} _ppf _h; Format.pp_print_string _ppf \"; \"; _loop _tl) in _loop _xs; Format.pp_print_string _ppf \"]\"))"
                );
            }
            "array" => {
                return format!(
                    "(fun _ppf _arr -> (Format.pp_print_string _ppf \"[|\"; for _i = 0 to Array.length _arr - 1 do if _i > 0 then Format.pp_print_string _ppf \"; \"; {p0} _ppf (Array.get _arr _i) done; Format.pp_print_string _ppf \"|]\"))"
                );
            }
            "iarray" => {
                return format!(
                    "(fun _ppf _arr -> (Format.pp_print_string _ppf \"[|:\"; for _i = 0 to Iarray.length _arr - 1 do if _i > 0 then Format.pp_print_string _ppf \"; \"; {p0} _ppf (Iarray.get _arr _i) done; Format.pp_print_string _ppf \":|]\"))"
                );
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && name == "result"
        && let [a0, a1] = args
    {
        let p0 = emit_pp_type_fn(a0, param_map);
        let p1 = emit_pp_type_fn(a1, param_map);
        return format!(
            "(fun _ppf _res -> match _res with | Ok _v -> (Format.pp_print_string _ppf \"Ok (\"; {p0} _ppf _v; Format.pp_print_string _ppf \")\") | Error _e -> (Format.pp_print_string _ppf \"Error (\"; {p1} _ppf _e; Format.pp_print_string _ppf \")\"))"
        );
    }
    let callee = qualified_ppx_fn(module_prefix, "pp", name);
    if args.is_empty() {
        callee
    } else {
        let rendered_args: Vec<String> =
            args.iter().map(|a| emit_pp_type_fn(a, param_map)).collect();
        format!("({callee} {})", rendered_args.join(" "))
    }
}

/// Emits a `(Format.formatter -> <poly_var> -> unit)` printer expression for a polymorphic variant row.
///
/// # Arguments
/// * `openness` - [`PolyRowOpenness`] controlling open `[>` fallback arm generation.
/// * `fields` - Row tag and inherited-type entries.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml printer function expression.
pub(super) fn emit_pp_poly_variant_fn(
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
                arms.push(format!(
                    "| `{name} -> Format.pp_print_string _ppf \"`{name}\""
                ));
            }
            DerivePolyField::Tag {
                name,
                payload: Some(pty),
            } => {
                let pfn = emit_pp_type_fn(pty, param_map);
                arms.push(format!(
                    "| `{name} _pv -> (Format.pp_print_string _ppf \"`{name} (\"; {pfn} _ppf _pv; Format.pp_print_string _ppf \")\")"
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
                let pfn = emit_pp_constr_fn(args, module_prefix.as_deref(), name, param_map);
                arms.push(format!("| (#{pat_ty} as _inh) -> {pfn} _ppf _inh"));
            }
        }
    }
    if openness == PolyRowOpenness::OpenRow || arms.is_empty() {
        arms.push(String::from(
            "| (_ [@ocaml.warning \"-11\"]) -> Format.pp_print_string _ppf \"<poly_var>\"",
        ));
    }
    format!(
        "(fun _ppf _pv_val -> match _pv_val with {})",
        arms.join(" ")
    )
}

/// Emits the `pp[_<name>]` binding clause (without leading `let`/`and`) for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `repr` - Concrete declaration representation.
///
/// # Returns
/// Binding clause text `<pp_name> ... = fun ... [@@ocaml.warning ...]`.
pub(super) fn emit_pp_decl_binding(decl: &DeriveTypeDecl, repr: &ConcreteDeclRepr) -> String {
    let pp_name = ppx_deriving_fn_name("pp", &decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let header = format_derived_binding_header(
        &pp_name,
        decl,
        &|g| format!("(Format.formatter -> {g} -> unit)"),
        &|s| format!("Format.formatter -> {s} -> unit"),
        &format!("_ppf (_v : {self_ty}) : unit"),
        "_ppf _v",
    );
    let body = match repr {
        ConcreteDeclRepr::Variant { ctors, .. } => {
            let mut arms = Vec::with_capacity(ctors.len());
            for ctor in ctors {
                let pmap = build_ctor_param_map(&decl.params, ctor.gadt_ret.as_ref());
                let (pat, vars) = format_ctor_destructure_pat(ctor, "_x");
                let rhs = match &ctor.args {
                    DeriveCtorArgs::Tuple(tys) => {
                        if tys.is_empty() {
                            format!("Format.pp_print_string _ppf \"{}\"", ctor.name)
                        } else {
                            let mut steps =
                                vec![format!("Format.pp_print_string _ppf \"{} (\"", ctor.name)];
                            for (idx, (ty, v)) in tys.iter().zip(vars.iter()).enumerate() {
                                if idx > 0 {
                                    steps.push(String::from("Format.pp_print_string _ppf \", \""));
                                }
                                let pfn = emit_pp_type_fn(ty, &pmap);
                                steps.push(format!("{pfn} _ppf {v}"));
                            }
                            steps.push(String::from("Format.pp_print_string _ppf \")\""));
                            format!("({})", steps.join("; "))
                        }
                    }
                    DeriveCtorArgs::InlineRecord(fields) => {
                        let mut steps =
                            vec![format!("Format.pp_print_string _ppf \"{} {{ \"", ctor.name)];
                        for (idx, (rf, v)) in fields.iter().zip(vars.iter()).enumerate() {
                            if idx > 0 {
                                steps.push(String::from("Format.pp_print_string _ppf \"; \""));
                            }
                            steps.push(format!("Format.pp_print_string _ppf \"{} = \"", rf.name));
                            let pfn = emit_pp_type_fn(&rf.ty, &pmap);
                            steps.push(format!("{pfn} _ppf {v}"));
                        }
                        steps.push(String::from("Format.pp_print_string _ppf \" }}\""));
                        format!("({})", steps.join("; "))
                    }
                };
                arms.push(format!("| {pat} -> {rhs}"));
            }
            format!("match _v with {}", arms.join(" "))
        }
        ConcreteDeclRepr::Record(fields) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            let mut f_pats = Vec::with_capacity(fields.len());
            let mut steps = vec![String::from("Format.pp_print_string _ppf \"{ \"")];
            for (idx, rf) in fields.iter().enumerate() {
                let v = format!("_f{idx}");
                f_pats.push(format!("{} = {v}", rf.name));
                if idx > 0 {
                    steps.push(String::from("Format.pp_print_string _ppf \"; \""));
                }
                steps.push(format!("Format.pp_print_string _ppf \"{} = \"", rf.name));
                let pfn = emit_pp_type_fn(&rf.ty, &pmap);
                steps.push(format!("{pfn} _ppf {v}"));
            }
            steps.push(String::from("Format.pp_print_string _ppf \" }\""));
            format!(
                "let {{ {} }} = _v in ({})",
                f_pats.join("; "),
                steps.join("; ")
            )
        }
        ConcreteDeclRepr::Alias(ty) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            format!("{} _ppf _v", emit_pp_type_fn(ty, &pmap))
        }
    };
    format!("{header}{body} [@@ocaml.warning \"-4-8-11-26-27-32-39\"]")
}

/// Emits the standalone `let show[_<name>] ... = Format.asprintf "%a" ...` binding for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
///
/// # Returns
/// Complete `let show...` item string.
pub(super) fn emit_show_decl_binding(decl: &DeriveTypeDecl) -> String {
    let pp_name = ppx_deriving_fn_name("pp", &decl.name);
    let show_name = ppx_deriving_fn_name("show", &decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let mut poly_args = String::new();
    for idx in 0..decl.params.len() {
        let _ = write!(poly_args, " _poly_{idx}");
    }
    let pp_applied = if decl.params.is_empty() {
        pp_name
    } else {
        format!("({pp_name}{poly_args})")
    };
    let header = format_derived_binding_header(
        &show_name,
        decl,
        &|g| format!("(Format.formatter -> {g} -> unit)"),
        &|s| format!("{s} -> string"),
        &format!("(_v : {self_ty}) : string"),
        "_v",
    );
    format!(
        "\nlet {header}Format.asprintf \"%a\" {pp_applied} _v [@@ocaml.warning \"-26-27-32\"]\n"
    )
}

/// Emits a first-class `(<ty> -> <ty> -> bool)` structural equality function expression for `ty`.
///
/// # Arguments
/// * `ty` - Target [`DeriveType`].
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml equality function expression.
pub(super) fn emit_eq_type_fn(ty: &DeriveType, param_map: &BTreeMap<String, String>) -> String {
    match ty {
        DeriveType::Var(v) => param_map.get(v).cloned().unwrap_or_else(|| {
            String::from("(fun _a _b -> (Hashtbl.hash _a) = (Hashtbl.hash _b))")
        }),
        DeriveType::Tuple(slots) => {
            let (pat_a, vars_a) = format_tuple_destructure_pat(slots, "_a");
            let (pat_b, vars_b) = format_tuple_destructure_pat(slots, "_b");
            let mut checks = Vec::with_capacity(slots.len());
            for (((_, sub_ty), va), vb) in slots.iter().zip(vars_a.iter()).zip(vars_b.iter()) {
                let sub_fn = emit_eq_type_fn(sub_ty, param_map);
                checks.push(format!("({sub_fn} {va} {vb})"));
            }
            format!("(fun {pat_a} {pat_b} -> {})", checks.join(" && "))
        }
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => emit_eq_constr_fn(args, module_prefix.as_deref(), name, param_map),
        DeriveType::PolyVariant { fields, .. } => emit_eq_poly_variant_fn(fields, param_map),
        DeriveType::Opaque => String::from("(fun _a _b -> (Hashtbl.hash _a) = (Hashtbl.hash _b))"),
    }
}

/// Emits a `(<constr_ty> -> <constr_ty> -> bool)` equality expression for a nominal or built-in type constructor.
///
/// # Arguments
/// * `args` - Applied type arguments.
/// * `module_prefix` - Optional qualifying module path.
/// * `name` - Type constructor identifier.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml equality function expression.
pub(super) fn emit_eq_constr_fn(
    args: &[DeriveType],
    module_prefix: Option<&str>,
    name: &str,
    param_map: &BTreeMap<String, String>,
) -> String {
    if module_prefix.is_none() && args.is_empty() {
        match name {
            "int" | "int32" | "int64" | "nativeint" | "bool" | "char" | "string" | "bytes" => {
                return format!("(fun (_a : {name}) (_b : {name}) -> _a = _b)");
            }
            "float" => {
                return String::from("(fun (_a : float) (_b : float) -> Float.compare _a _b = 0)");
            }
            "unit" => return String::from("(fun () () -> true)"),
            _ => {}
        }
    }
    if module_prefix.is_none()
        && let [a0] = args
    {
        let e0 = emit_eq_type_fn(a0, param_map);
        match name {
            "option" => {
                return format!(
                    "(fun _oa _ob -> match (_oa, _ob) with | (None, None) -> true | (Some _a, Some _b) -> {e0} _a _b | (_ [@ocaml.warning \"-11\"]) -> false)"
                );
            }
            "list" => {
                return format!(
                    "(let rec _eq_xs _la _lb = match (_la, _lb) with | ([], []) -> true | (_ha :: _ta, _hb :: _tb) -> {e0} _ha _hb && _eq_xs _ta _tb | (_ [@ocaml.warning \"-11\"]) -> false in _eq_xs)"
                );
            }
            "array" => {
                return format!(
                    "(fun _aa _ab -> let _na = Array.length _aa in if _na <> Array.length _ab then false else (let rec _lp _i = if _i >= _na then true else ({e0} (Array.get _aa _i) (Array.get _ab _i) && _lp (_i + 1)) in _lp 0))"
                );
            }
            "iarray" => {
                return format!(
                    "(fun _aa _ab -> let _na = Iarray.length _aa in if _na <> Iarray.length _ab then false else (let rec _lp _i = if _i >= _na then true else ({e0} (Iarray.get _aa _i) (Iarray.get _ab _i) && _lp (_i + 1)) in _lp 0))"
                );
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && name == "result"
        && let [a0, a1] = args
    {
        let e0 = emit_eq_type_fn(a0, param_map);
        let e1 = emit_eq_type_fn(a1, param_map);
        return format!(
            "(fun _ra _rb -> match (_ra, _rb) with | (Ok _a, Ok _b) -> {e0} _a _b | (Error _ea, Error _eb) -> {e1} _ea _eb | (_ [@ocaml.warning \"-11\"]) -> false)"
        );
    }
    let callee = qualified_ppx_fn(module_prefix, "equal", name);
    if args.is_empty() {
        callee
    } else {
        let rendered_args: Vec<String> =
            args.iter().map(|a| emit_eq_type_fn(a, param_map)).collect();
        format!("({callee} {})", rendered_args.join(" "))
    }
}

/// Emits a `(<poly_var> -> <poly_var> -> bool)` equality expression for a polymorphic variant row.
///
/// # Arguments
/// * `fields` - Row tag and inherited-type entries.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml equality function expression.
pub(super) fn emit_eq_poly_variant_fn(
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
                arms.push(format!("| (`{name}, `{name}) -> true"));
            }
            DerivePolyField::Tag {
                name,
                payload: Some(pty),
            } => {
                let efn = emit_eq_type_fn(pty, param_map);
                arms.push(format!("| (`{name} _a, `{name} _b) -> {efn} _a _b"));
            }
            DerivePolyField::Inherit {
                args,
                module_prefix,
                name,
            } => {
                let pat_ty = module_prefix
                    .as_deref()
                    .map_or_else(|| name.clone(), |mp| format!("{mp}.{name}"));
                let efn = emit_eq_constr_fn(args, module_prefix.as_deref(), name, param_map);
                arms.push(format!(
                    "| ((#{pat_ty} as _ia), (#{pat_ty} as _ib)) -> {efn} _ia _ib"
                ));
            }
        }
    }
    arms.push(String::from("| (_ [@ocaml.warning \"-11\"]) -> false"));
    format!("(fun _pa _pb -> match (_pa, _pb) with {})", arms.join(" "))
}

/// Emits the `equal[_<name>]` binding clause (without leading `let`/`and`) for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `repr` - Concrete declaration representation.
///
/// # Returns
/// Binding clause text `<equal_name> ... = fun ... [@@ocaml.warning ...]`.
pub(super) fn emit_eq_decl_binding(decl: &DeriveTypeDecl, repr: &ConcreteDeclRepr) -> String {
    let fn_name = ppx_deriving_fn_name("equal", &decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let header = format_derived_binding_header(
        &fn_name,
        decl,
        &|g| format!("({g} -> {g} -> bool)"),
        &|s| format!("{s} -> {s} -> bool"),
        &format!("(_lhs : {self_ty}) (_rhs : {self_ty}) : bool"),
        "_lhs _rhs",
    );
    let body = match repr {
        ConcreteDeclRepr::Variant { ctors, .. } => {
            let mut arms = Vec::with_capacity(ctors.len().saturating_add(1));
            for ctor in ctors {
                let pmap = build_ctor_param_map(&decl.params, ctor.gadt_ret.as_ref());
                let (pat_a, vars_a) = format_ctor_destructure_pat(ctor, "_a");
                let (pat_b, vars_b) = format_ctor_destructure_pat(ctor, "_b");
                let tys: Vec<&DeriveType> = match &ctor.args {
                    DeriveCtorArgs::Tuple(ts) => ts.iter().collect(),
                    DeriveCtorArgs::InlineRecord(fs) => fs.iter().map(|f| &f.ty).collect(),
                };
                let rhs = if tys.is_empty() {
                    String::from("true")
                } else {
                    let checks: Vec<String> = tys
                        .iter()
                        .zip(vars_a.iter())
                        .zip(vars_b.iter())
                        .map(|((ty, va), vb)| format!("({} {va} {vb})", emit_eq_type_fn(ty, &pmap)))
                        .collect();
                    checks.join(" && ")
                };
                arms.push(format!("| ({pat_a}, {pat_b}) -> {rhs}"));
            }
            if ctors.len() != 1 {
                arms.push(String::from("| (_ [@ocaml.warning \"-11\"]) -> false"));
            }
            format!("match (_lhs, _rhs) with {}", arms.join(" "))
        }
        ConcreteDeclRepr::Record(fields) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            let mut pats_a = Vec::with_capacity(fields.len());
            let mut pats_b = Vec::with_capacity(fields.len());
            let mut checks = Vec::with_capacity(fields.len());
            for (idx, rf) in fields.iter().enumerate() {
                let va = format!("_a{idx}");
                let vb = format!("_b{idx}");
                pats_a.push(format!("{} = {va}", rf.name));
                pats_b.push(format!("{} = {vb}", rf.name));
                checks.push(format!("({} {va} {vb})", emit_eq_type_fn(&rf.ty, &pmap)));
            }
            format!(
                "let {{ {} }} = _lhs in let {{ {} }} = _rhs in ({})",
                pats_a.join("; "),
                pats_b.join("; "),
                checks.join(" && ")
            )
        }
        ConcreteDeclRepr::Alias(ty) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            format!("{} _lhs _rhs", emit_eq_type_fn(ty, &pmap))
        }
    };
    format!("{header}{body} [@@ocaml.warning \"-4-8-11-26-27-32-39\"]")
}

/// Formats a right-nested lexicographic comparison chain over `step_exprs` (`let _c = e0 in if _c <> 0 then _c else ...`).
///
/// # Arguments
/// * `step_exprs` - Ordered integer-returning comparison expressions.
///
/// # Returns
/// Lexicographic OCaml comparison expression returning `0` when `step_exprs` is empty.
pub(super) fn chain_lexicographic_comparisons(step_exprs: &[String]) -> String {
    let mut acc = String::from("0");
    for expr in step_exprs.iter().rev() {
        if acc == "0" {
            acc.clone_from(expr);
        } else {
            acc = format!("(let _c = {expr} in if _c <> 0 then _c else {acc})");
        }
    }
    acc
}

/// Emits a first-class `(<ty> -> <ty> -> int)` total-ordering comparison expression for `ty`.
///
/// # Arguments
/// * `ty` - Target [`DeriveType`].
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml comparison function expression.
pub(super) fn emit_cmp_type_fn(ty: &DeriveType, param_map: &BTreeMap<String, String>) -> String {
    match ty {
        DeriveType::Var(v) => param_map.get(v).cloned().unwrap_or_else(|| {
            String::from(
                "(fun _a _b -> let _ha = Hashtbl.hash _a in let _hb = Hashtbl.hash _b in if _ha < _hb then -1 else if _ha > _hb then 1 else 0)",
            )
        }),
        DeriveType::Tuple(slots) => {
            let (pat_a, vars_a) = format_tuple_destructure_pat(slots, "_a");
            let (pat_b, vars_b) = format_tuple_destructure_pat(slots, "_b");
            let steps: Vec<String> = slots
                .iter()
                .zip(vars_a.iter())
                .zip(vars_b.iter())
                .map(|(((_, sub_ty), va), vb)| {
                    format!("{} {va} {vb}", emit_cmp_type_fn(sub_ty, param_map))
                })
                .collect();
            format!(
                "(fun {pat_a} {pat_b} -> {})",
                chain_lexicographic_comparisons(&steps)
            )
        }
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => emit_cmp_constr_fn(args, module_prefix.as_deref(), name, param_map),
        DeriveType::PolyVariant { fields, .. } => emit_cmp_poly_variant_fn(fields, param_map),
        DeriveType::Opaque => String::from(
            "(fun _a _b -> let _ha = Hashtbl.hash _a in let _hb = Hashtbl.hash _b in if _ha < _hb then -1 else if _ha > _hb then 1 else 0)",
        ),
    }
}

/// Emits a `(<constr_ty> -> <constr_ty> -> int)` comparison expression for a nominal or built-in type constructor.
///
/// # Arguments
/// * `args` - Applied type arguments.
/// * `module_prefix` - Optional qualifying module path.
/// * `name` - Type constructor identifier.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml comparison function expression.
pub(super) fn emit_cmp_constr_fn(
    args: &[DeriveType],
    module_prefix: Option<&str>,
    name: &str,
    param_map: &BTreeMap<String, String>,
) -> String {
    if module_prefix.is_none() && args.is_empty() {
        match name {
            "int" | "int32" | "int64" | "nativeint" | "bool" | "char" | "string" | "bytes" => {
                return format!(
                    "(fun (_a : {name}) (_b : {name}) -> if _a < _b then -1 else if _a > _b then 1 else 0)"
                );
            }
            "float" => return String::from("Float.compare"),
            "unit" => return String::from("(fun () () -> 0)"),
            _ => {}
        }
    }
    if module_prefix.is_none()
        && let [a0] = args
    {
        let c0 = emit_cmp_type_fn(a0, param_map);
        match name {
            "option" => {
                return format!(
                    "(fun _oa _ob -> match (_oa, _ob) with | (None, None) -> 0 | (None, Some _) -> -1 | (Some _, None) -> 1 | (Some _a, Some _b) -> {c0} _a _b)"
                );
            }
            "list" => {
                return format!(
                    "(let rec _cmp_xs _la _lb = match (_la, _lb) with | ([], []) -> 0 | ([], _ :: _) -> -1 | (_ :: _, []) -> 1 | (_ha :: _ta, _hb :: _tb) -> (let _c = {c0} _ha _hb in if _c <> 0 then _c else _cmp_xs _ta _tb) in _cmp_xs)"
                );
            }
            "array" => {
                return format!(
                    "(fun _aa _ab -> let _na = Array.length _aa in let _nb = Array.length _ab in let _m = if _na < _nb then _na else _nb in let rec _lp _i = if _i >= _m then (if _na < _nb then -1 else if _na > _nb then 1 else 0) else (let _c = {c0} (Array.get _aa _i) (Array.get _ab _i) in if _c <> 0 then _c else _lp (_i + 1)) in _lp 0)"
                );
            }
            "iarray" => {
                return format!(
                    "(fun _aa _ab -> let _na = Iarray.length _aa in let _nb = Iarray.length _ab in let _m = if _na < _nb then _na else _nb in let rec _lp _i = if _i >= _m then (if _na < _nb then -1 else if _na > _nb then 1 else 0) else (let _c = {c0} (Iarray.get _aa _i) (Iarray.get _ab _i) in if _c <> 0 then _c else _lp (_i + 1)) in _lp 0)"
                );
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && name == "result"
        && let [a0, a1] = args
    {
        let c0 = emit_cmp_type_fn(a0, param_map);
        let c1 = emit_cmp_type_fn(a1, param_map);
        return format!(
            "(fun _ra _rb -> match (_ra, _rb) with | (Ok _a, Ok _b) -> {c0} _a _b | (Ok _, Error _) -> -1 | (Error _, Ok _) -> 1 | (Error _ea, Error _eb) -> {c1} _ea _eb)"
        );
    }
    let callee = qualified_ppx_fn(module_prefix, "compare", name);
    if args.is_empty() {
        callee
    } else {
        let rendered_args: Vec<String> = args
            .iter()
            .map(|a| emit_cmp_type_fn(a, param_map))
            .collect();
        format!("({callee} {})", rendered_args.join(" "))
    }
}

/// Emits a `(<poly_var> -> <poly_var> -> int)` comparison expression for a polymorphic variant row.
///
/// # Arguments
/// * `fields` - Row tag and inherited-type entries.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml comparison function expression.
pub(super) fn emit_cmp_poly_variant_fn(
    fields: &[DerivePolyField],
    param_map: &BTreeMap<String, String>,
) -> String {
    let mut arms = Vec::with_capacity(fields.len().saturating_add(1));
    let mut rank_arms = Vec::with_capacity(fields.len().saturating_add(1));
    for (idx, pf) in fields.iter().enumerate() {
        match pf {
            DerivePolyField::Tag {
                name,
                payload: None,
            } => {
                arms.push(format!("| (`{name}, `{name}) -> 0"));
                rank_arms.push(format!("| `{name} -> {idx}"));
            }
            DerivePolyField::Tag {
                name,
                payload: Some(pty),
            } => {
                let cfn = emit_cmp_type_fn(pty, param_map);
                arms.push(format!("| (`{name} _a, `{name} _b) -> {cfn} _a _b"));
                rank_arms.push(format!("| `{name} _ -> {idx}"));
            }
            DerivePolyField::Inherit {
                args,
                module_prefix,
                name,
            } => {
                let pat_ty = module_prefix
                    .as_deref()
                    .map_or_else(|| name.clone(), |mp| format!("{mp}.{name}"));
                let cfn = emit_cmp_constr_fn(args, module_prefix.as_deref(), name, param_map);
                arms.push(format!(
                    "| ((#{pat_ty} as _ia), (#{pat_ty} as _ib)) -> {cfn} _ia _ib"
                ));
                rank_arms.push(format!("| #{pat_ty} -> {idx}"));
            }
        }
    }
    rank_arms.push(format!(
        "| (_ [@ocaml.warning \"-11\"]) -> {}",
        fields.len()
    ));
    arms.push(format!(
        "| (_ [@ocaml.warning \"-11\"]) -> (let _rk = function {} in let _ra = _rk _pa in let _rb = _rk _pb in if _ra < _rb then -1 else if _ra > _rb then 1 else 0)",
        rank_arms.join(" ")
    ));
    format!("(fun _pa _pb -> match (_pa, _pb) with {})", arms.join(" "))
}

/// Emits the `compare[_<name>]` binding clause (without leading `let`/`and`) for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `repr` - Concrete declaration representation.
///
/// # Returns
/// Binding clause text `<compare_name> ... = fun ... [@@ocaml.warning ...]`.
pub(super) fn emit_cmp_decl_binding(decl: &DeriveTypeDecl, repr: &ConcreteDeclRepr) -> String {
    let fn_name = ppx_deriving_fn_name("compare", &decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let header = format_derived_binding_header(
        &fn_name,
        decl,
        &|g| format!("({g} -> {g} -> int)"),
        &|s| format!("{s} -> {s} -> int"),
        &format!("(_lhs : {self_ty}) (_rhs : {self_ty}) : int"),
        "_lhs _rhs",
    );
    let body = match repr {
        ConcreteDeclRepr::Variant { is_gadt, ctors } => {
            let mut arms = Vec::with_capacity(ctors.len().saturating_add(1));
            let mut tag_arms = Vec::with_capacity(ctors.len());
            for (idx, ctor) in ctors.iter().enumerate() {
                let pmap = build_ctor_param_map(&decl.params, ctor.gadt_ret.as_ref());
                let (pat_a, vars_a) = format_ctor_destructure_pat(ctor, "_a");
                let (pat_b, vars_b) = format_ctor_destructure_pat(ctor, "_b");
                let tys: Vec<&DeriveType> = match &ctor.args {
                    DeriveCtorArgs::Tuple(ts) => ts.iter().collect(),
                    DeriveCtorArgs::InlineRecord(fs) => fs.iter().map(|f| &f.ty).collect(),
                };
                let steps: Vec<String> = tys
                    .iter()
                    .zip(vars_a.iter())
                    .zip(vars_b.iter())
                    .map(|((ty, va), vb)| format!("{} {va} {vb}", emit_cmp_type_fn(ty, &pmap)))
                    .collect();
                arms.push(format!(
                    "| ({pat_a}, {pat_b}) -> {}",
                    chain_lexicographic_comparisons(&steps)
                ));
                let wild_pat = match &ctor.args {
                    DeriveCtorArgs::Tuple(ts) if ts.is_empty() => ctor.name.clone(),
                    DeriveCtorArgs::Tuple(_) | DeriveCtorArgs::InlineRecord(_) => {
                        format!("{} _", ctor.name)
                    }
                };
                tag_arms.push(format!("| {wild_pat} -> {idx}"));
            }
            if ctors.len() != 1 {
                let tag_fn = if *is_gadt && !decl.params.is_empty() {
                    let gnames: Vec<String> = (0..decl.params.len())
                        .map(|idx| format!("olang_t{idx}"))
                        .collect();
                    let g_self = format_applied_self_type(&gnames, &decl.name);
                    format!(
                        "let _tag (type {}) (_w : {g_self}) : int = match _w with {}",
                        gnames.join(" "),
                        tag_arms.join(" ")
                    )
                } else {
                    format!("let _tag = function {}", tag_arms.join(" "))
                };
                arms.push(format!(
                    "| (_ [@ocaml.warning \"-11\"]) -> ({tag_fn} in let _ta = _tag _lhs in let _tb = _tag _rhs in if _ta < _tb then -1 else if _ta > _tb then 1 else 0)"
                ));
            }
            format!("match (_lhs, _rhs) with {}", arms.join(" "))
        }
        ConcreteDeclRepr::Record(fields) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            let mut pats_a = Vec::with_capacity(fields.len());
            let mut pats_b = Vec::with_capacity(fields.len());
            let mut steps = Vec::with_capacity(fields.len());
            for (idx, rf) in fields.iter().enumerate() {
                let va = format!("_a{idx}");
                let vb = format!("_b{idx}");
                pats_a.push(format!("{} = {va}", rf.name));
                pats_b.push(format!("{} = {vb}", rf.name));
                steps.push(format!("{} {va} {vb}", emit_cmp_type_fn(&rf.ty, &pmap)));
            }
            format!(
                "let {{ {} }} = _lhs in let {{ {} }} = _rhs in {}",
                pats_a.join("; "),
                pats_b.join("; "),
                chain_lexicographic_comparisons(&steps)
            )
        }
        ConcreteDeclRepr::Alias(ty) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            format!("{} _lhs _rhs", emit_cmp_type_fn(ty, &pmap))
        }
    };
    format!("{header}{body} [@@ocaml.warning \"-4-8-11-26-27-32-39\"]")
}
