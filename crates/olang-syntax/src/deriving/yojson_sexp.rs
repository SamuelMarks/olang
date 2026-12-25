// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `sexp_of` / `sexp_of_lite` and `yojson_of` / `yojson_of_lite` `[@@deriving]` synthesis.

use super::hash_make_enum::{
    build_ctor_param_map, format_applied_self_type, format_ctor_destructure_pat,
    format_derived_binding_header, format_tuple_destructure_pat, qualified_conv_fn,
};
use super::{
    ConcreteDeclRepr, DeriveCtorArgs, DerivePolyField, DeriveType, DeriveTypeDecl, PolyRowOpenness,
};
use std::collections::BTreeMap;

/// Emits a first-class `(<ty> -> string)` pure-`Stdlib` S-expression formatter for `ty`.
///
/// # Arguments
/// * `ty` - Target [`DeriveType`].
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml S-expression formatter function expression.
pub(super) fn emit_sexp_type_fn(ty: &DeriveType, param_map: &BTreeMap<String, String>) -> String {
    match ty {
        DeriveType::Var(v) => param_map
            .get(v)
            .cloned()
            .unwrap_or_else(|| String::from("(fun _ -> \"<poly>\")")),
        DeriveType::Tuple(slots) => {
            let (pat, vars) = format_tuple_destructure_pat(slots, "_t");
            let parts: Vec<String> = slots
                .iter()
                .zip(vars.iter())
                .map(|((lbl, sub_ty), var)| {
                    let sfn = emit_sexp_type_fn(sub_ty, param_map);
                    lbl.as_ref().map_or_else(
                        || format!("({sfn} {var})"),
                        |l| format!("(\"({l} \" ^ ({sfn} {var}) ^ \")\")"),
                    )
                })
                .collect();
            format!(
                "(fun {pat} -> \"(\" ^ ({}) ^ \")\")",
                parts.join(" ^ \" \" ^ ")
            )
        }
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => emit_sexp_constr_fn(args, module_prefix.as_deref(), name, param_map),
        DeriveType::PolyVariant { openness, fields } => {
            emit_sexp_poly_variant_fn(*openness, fields, param_map)
        }
        DeriveType::Opaque => String::from("(fun _ -> \"<opaque>\")"),
    }
}

/// Emits a `(<constr_ty> -> string)` S-expression formatter for a nominal or built-in type constructor.
///
/// # Arguments
/// * `args` - Applied type arguments.
/// * `module_prefix` - Optional qualifying module path.
/// * `name` - Type constructor identifier.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml S-expression formatter function expression.
pub(super) fn emit_sexp_constr_fn(
    args: &[DeriveType],
    module_prefix: Option<&str>,
    name: &str,
    param_map: &BTreeMap<String, String>,
) -> String {
    if module_prefix.is_none() && args.is_empty() {
        match name {
            "int" => return String::from("string_of_int"),
            "int32" => return String::from("Int32.to_string"),
            "int64" => return String::from("Int64.to_string"),
            "nativeint" => return String::from("Nativeint.to_string"),
            "float" => return String::from("Float.to_string"),
            "bool" => {
                return String::from("(fun (_x : bool) -> if _x then \"true\" else \"false\")");
            }
            "char" => {
                return String::from("(fun (_x : char) -> \"\\\"\" ^ Char.escaped _x ^ \"\\\"\")");
            }
            "string" => {
                return String::from(
                    "(fun (_x : string) -> \"\\\"\" ^ String.escaped _x ^ \"\\\"\")",
                );
            }
            "bytes" => {
                return String::from(
                    "(fun (_x : bytes) -> \"\\\"\" ^ String.escaped (Bytes.to_string _x) ^ \"\\\"\")",
                );
            }
            "unit" => return String::from("(fun () -> \"()\")"),
            _ => {}
        }
    }
    if module_prefix.is_none()
        && let [a0] = args
    {
        let s0 = emit_sexp_type_fn(a0, param_map);
        match name {
            "option" => {
                return format!(
                    "(fun _opt -> match _opt with | None -> \"()\" | Some _v -> \"(\" ^ ({s0} _v) ^ \")\")"
                );
            }
            "list" => {
                return format!(
                    "(fun _xs -> \"(\" ^ String.concat \" \" (List.map {s0} _xs) ^ \")\")"
                );
            }
            "array" => {
                return format!(
                    "(fun _arr -> let _b = Buffer.create 16 in Buffer.add_char _b '('; for _i = 0 to Array.length _arr - 1 do if _i > 0 then Buffer.add_char _b ' '; Buffer.add_string _b ({s0} (Array.get _arr _i)) done; Buffer.add_char _b ')'; Buffer.contents _b)"
                );
            }
            "iarray" => {
                return format!(
                    "(fun _arr -> let _b = Buffer.create 16 in Buffer.add_char _b '('; for _i = 0 to Iarray.length _arr - 1 do if _i > 0 then Buffer.add_char _b ' '; Buffer.add_string _b ({s0} (Iarray.get _arr _i)) done; Buffer.add_char _b ')'; Buffer.contents _b)"
                );
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && name == "result"
        && let [a0, a1] = args
    {
        let s0 = emit_sexp_type_fn(a0, param_map);
        let s1 = emit_sexp_type_fn(a1, param_map);
        return format!(
            "(fun _res -> match _res with | Ok _v -> \"(Ok \" ^ ({s0} _v) ^ \")\" | Error _e -> \"(Error \" ^ ({s1} _e) ^ \")\")"
        );
    }
    let callee = qualified_conv_fn(module_prefix, "sexp_of", name);
    if args.is_empty() {
        callee
    } else {
        let rendered_args: Vec<String> = args
            .iter()
            .map(|a| emit_sexp_type_fn(a, param_map))
            .collect();
        format!("({callee} {})", rendered_args.join(" "))
    }
}

/// Emits a `(<poly_var> -> string)` S-expression formatter for a polymorphic variant row.
///
/// # Arguments
/// * `openness` - [`PolyRowOpenness`].
/// * `fields` - Row tag and inherited-type entries.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml S-expression formatter function expression.
pub(super) fn emit_sexp_poly_variant_fn(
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
                arms.push(format!("| `{name} -> \"{name}\""));
            }
            DerivePolyField::Tag {
                name,
                payload: Some(pty),
            } => {
                let sfn = emit_sexp_type_fn(pty, param_map);
                arms.push(format!(
                    "| `{name} _pv -> \"({name} \" ^ ({sfn} _pv) ^ \")\""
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
                let sfn = emit_sexp_constr_fn(args, module_prefix.as_deref(), name, param_map);
                arms.push(format!("| (#{pat_ty} as _inh) -> {sfn} _inh"));
            }
        }
    }
    if openness == PolyRowOpenness::OpenRow || arms.is_empty() {
        arms.push(String::from(
            "| (_ [@ocaml.warning \"-11\"]) -> \"<poly_var>\"",
        ));
    }
    format!("(fun _pv_val -> match _pv_val with {})", arms.join(" "))
}

/// Emits the `sexp_of_<name>` binding clause (without leading `let`/`and`) for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `repr` - Concrete declaration representation.
///
/// # Returns
/// Binding clause text `sexp_of_<name> ... = fun ... [@@ocaml.warning ...]`.
pub(super) fn emit_sexp_decl_binding(decl: &DeriveTypeDecl, repr: &ConcreteDeclRepr) -> String {
    let fn_name = format!("sexp_of_{}", decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let header = format_derived_binding_header(
        &fn_name,
        decl,
        &|g| format!("({g} -> string)"),
        &|s| format!("{s} -> string"),
        &format!("(_v : {self_ty}) : string"),
        "_v",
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
                            format!("\"{}\"", ctor.name)
                        } else {
                            let parts: Vec<String> = tys
                                .iter()
                                .zip(vars.iter())
                                .map(|(ty, var)| {
                                    format!("({} {var})", emit_sexp_type_fn(ty, &pmap))
                                })
                                .collect();
                            format!(
                                "\"({} \" ^ ({}) ^ \")\"",
                                ctor.name,
                                parts.join(" ^ \" \" ^ ")
                            )
                        }
                    }
                    DeriveCtorArgs::InlineRecord(fields) => {
                        let parts: Vec<String> = fields
                            .iter()
                            .zip(vars.iter())
                            .map(|(rf, var)| {
                                format!(
                                    "(\"({} \" ^ ({} {var}) ^ \")\")",
                                    rf.name,
                                    emit_sexp_type_fn(&rf.ty, &pmap)
                                )
                            })
                            .collect();
                        format!("\"({} \" ^ ({}) ^ \")\"", ctor.name, parts.join(" ^ "))
                    }
                };
                arms.push(format!("| {pat} -> {rhs}"));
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
                parts.push(format!(
                    "(\"({} \" ^ ({} {v}) ^ \")\")",
                    rf.name,
                    emit_sexp_type_fn(&rf.ty, &pmap)
                ));
            }
            format!(
                "let {{ {} }} = _v in \"(\" ^ ({}) ^ \")\"",
                f_pats.join("; "),
                parts.join(" ^ ")
            )
        }
        ConcreteDeclRepr::Alias(ty) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            format!("{} _v", emit_sexp_type_fn(ty, &pmap))
        }
    };
    format!("{header}{body} [@@ocaml.warning \"-4-8-11-26-27-32-39\"]")
}

/// Pure-`Stdlib` RFC 8259 JSON string/float helper bindings scoped inside `yojson_of_<name>`.
const YOJSON_LITE_HELPERS: &str = "let _json_esc (_s : string) : string = \
let _b = Buffer.create (String.length _s + 2) in \
Buffer.add_char _b '\"'; \
for _i = 0 to String.length _s - 1 do \
let _c = String.get _s _i in \
match _c with \
| '\"' -> Buffer.add_string _b \"\\\\\\\"\" \
| '\\\\' -> Buffer.add_string _b \"\\\\\\\\\" \
| '\\n' -> Buffer.add_string _b \"\\\\n\" \
| '\\r' -> Buffer.add_string _b \"\\\\r\" \
| '\\t' -> Buffer.add_string _b \"\\\\t\" \
| '\\b' -> Buffer.add_string _b \"\\\\b\" \
| _ -> (let _k = Char.code _c in if _k < 32 then Buffer.add_string _b (Printf.sprintf \"\\\\u%04x\" _k) else Buffer.add_char _b _c) \
done; \
Buffer.add_char _b '\"'; \
Buffer.contents _b in \
let _json_flt (_f : float) : string = \
if _f <> _f || _f = Float.infinity || _f = Float.neg_infinity then \"null\" \
else (let _s = Float.to_string _f in let _n = String.length _s in if _n > 0 && String.get _s (_n - 1) = '.' then _s ^ \"0\" else _s) in ";

/// Emits a first-class `(<ty> -> string)` pure-`Stdlib` RFC 8259 JSON formatter for `ty`.
///
/// Assumes `_json_esc` and `_json_flt` from [`YOJSON_LITE_HELPERS`] are in scope.
///
/// # Arguments
/// * `ty` - Target [`DeriveType`].
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml JSON formatter function expression.
pub(super) fn emit_json_type_fn(ty: &DeriveType, param_map: &BTreeMap<String, String>) -> String {
    match ty {
        DeriveType::Var(v) => param_map
            .get(v)
            .cloned()
            .unwrap_or_else(|| String::from("(fun _ -> \"\\\"<poly>\\\"\")")),
        DeriveType::Tuple(slots) => {
            let (pat, vars) = format_tuple_destructure_pat(slots, "_t");
            let labeled_keys: Option<Vec<&str>> = slots.iter().map(|(l, _)| l.as_deref()).collect();
            labeled_keys.map_or_else(
                || {
                    let parts: Vec<String> = slots
                        .iter()
                        .zip(vars.iter())
                        .map(|((_, sub_ty), var)| {
                            format!("({} {var})", emit_json_type_fn(sub_ty, param_map))
                        })
                        .collect();
                    format!(
                        "(fun {pat} -> \"[\" ^ ({}) ^ \"]\")",
                        parts.join(" ^ \",\" ^ ")
                    )
                },
                |keys| {
                    let parts: Vec<String> = keys
                        .iter()
                        .zip(slots.iter())
                        .zip(vars.iter())
                        .map(|((key, (_, sub_ty)), var)| {
                            let jfn = emit_json_type_fn(sub_ty, param_map);
                            format!("(_json_esc \"{key}\" ^ \":\" ^ ({jfn} {var}))")
                        })
                        .collect();
                    format!(
                        "(fun {pat} -> \"{{\" ^ ({}) ^ \"}}\")",
                        parts.join(" ^ \",\" ^ ")
                    )
                },
            )
        }
        DeriveType::Constr {
            args,
            module_prefix,
            name,
        } => emit_json_constr_fn(args, module_prefix.as_deref(), name, param_map),
        DeriveType::PolyVariant { openness, fields } => {
            emit_json_poly_variant_fn(*openness, fields, param_map)
        }
        DeriveType::Opaque => String::from("(fun _ -> \"\\\"<opaque>\\\"\")"),
    }
}

/// Emits a `(<constr_ty> -> string)` JSON formatter for a nominal or built-in type constructor.
///
/// # Arguments
/// * `args` - Applied type arguments.
/// * `module_prefix` - Optional qualifying module path.
/// * `name` - Type constructor identifier.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml JSON formatter function expression.
pub(super) fn emit_json_constr_fn(
    args: &[DeriveType],
    module_prefix: Option<&str>,
    name: &str,
    param_map: &BTreeMap<String, String>,
) -> String {
    if module_prefix.is_none() && args.is_empty() {
        match name {
            "int" => return String::from("string_of_int"),
            "int32" => return String::from("Int32.to_string"),
            "int64" => return String::from("Int64.to_string"),
            "nativeint" => return String::from("Nativeint.to_string"),
            "float" => return String::from("_json_flt"),
            "bool" => {
                return String::from("(fun (_x : bool) -> if _x then \"true\" else \"false\")");
            }
            "char" => return String::from("(fun (_x : char) -> _json_esc (String.make 1 _x))"),
            "string" => return String::from("_json_esc"),
            "bytes" => return String::from("(fun (_x : bytes) -> _json_esc (Bytes.to_string _x))"),
            "unit" => return String::from("(fun () -> \"null\")"),
            _ => {}
        }
    }
    if module_prefix.is_none()
        && let [a0] = args
    {
        let j0 = emit_json_type_fn(a0, param_map);
        match name {
            "option" => {
                return format!(
                    "(fun _opt -> match _opt with | None -> \"null\" | Some _v -> {j0} _v)"
                );
            }
            "list" => {
                return format!(
                    "(fun _xs -> \"[\" ^ String.concat \",\" (List.map {j0} _xs) ^ \"]\")"
                );
            }
            "array" => {
                return format!(
                    "(fun _arr -> let _b = Buffer.create 16 in Buffer.add_char _b '['; for _i = 0 to Array.length _arr - 1 do if _i > 0 then Buffer.add_char _b ','; Buffer.add_string _b ({j0} (Array.get _arr _i)) done; Buffer.add_char _b ']'; Buffer.contents _b)"
                );
            }
            "iarray" => {
                return format!(
                    "(fun _arr -> let _b = Buffer.create 16 in Buffer.add_char _b '['; for _i = 0 to Iarray.length _arr - 1 do if _i > 0 then Buffer.add_char _b ','; Buffer.add_string _b ({j0} (Iarray.get _arr _i)) done; Buffer.add_char _b ']'; Buffer.contents _b)"
                );
            }
            _ => {}
        }
    }
    if module_prefix.is_none()
        && name == "result"
        && let [a0, a1] = args
    {
        let j0 = emit_json_type_fn(a0, param_map);
        let j1 = emit_json_type_fn(a1, param_map);
        return format!(
            "(fun _res -> match _res with | Ok _v -> \"[\\\"Ok\\\",\" ^ ({j0} _v) ^ \"]\" | Error _e -> \"[\\\"Error\\\",\" ^ ({j1} _e) ^ \"]\")"
        );
    }
    let callee = qualified_conv_fn(module_prefix, "yojson_of", name);
    if args.is_empty() {
        callee
    } else {
        let rendered_args: Vec<String> = args
            .iter()
            .map(|a| emit_json_type_fn(a, param_map))
            .collect();
        format!("({callee} {})", rendered_args.join(" "))
    }
}

/// Emits a `(<poly_var> -> string)` JSON formatter for a polymorphic variant row.
///
/// # Arguments
/// * `openness` - [`PolyRowOpenness`].
/// * `fields` - Row tag and inherited-type entries.
/// * `param_map` - Active type-variable to `_poly_<idx>` map.
///
/// # Returns
/// Parenthesized OCaml JSON formatter function expression.
pub(super) fn emit_json_poly_variant_fn(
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
                arms.push(format!("| `{name} -> \"[\\\"{name}\\\"]\""));
            }
            DerivePolyField::Tag {
                name,
                payload: Some(pty),
            } => {
                let jfn = emit_json_type_fn(pty, param_map);
                arms.push(format!(
                    "| `{name} _pv -> \"[\\\"{name}\\\",\" ^ ({jfn} _pv) ^ \"]\""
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
                let jfn = emit_json_constr_fn(args, module_prefix.as_deref(), name, param_map);
                arms.push(format!("| (#{pat_ty} as _inh) -> {jfn} _inh"));
            }
        }
    }
    if openness == PolyRowOpenness::OpenRow || arms.is_empty() {
        arms.push(String::from(
            "| (_ [@ocaml.warning \"-11\"]) -> \"\\\"<poly_var>\\\"\"",
        ));
    }
    format!("(fun _pv_val -> match _pv_val with {})", arms.join(" "))
}

/// Emits the `yojson_of_<name>` binding clause (without leading `let`/`and`) for `decl`.
///
/// # Arguments
/// * `decl` - Lowered [`DeriveTypeDecl`].
/// * `repr` - Concrete declaration representation.
///
/// # Returns
/// Binding clause text `yojson_of_<name> ... = fun ... [@@ocaml.warning ...]`.
pub(super) fn emit_json_decl_binding(decl: &DeriveTypeDecl, repr: &ConcreteDeclRepr) -> String {
    let fn_name = format!("yojson_of_{}", decl.name);
    let quoted_params: Vec<String> = decl.params.iter().map(|p| format!("'{p}")).collect();
    let self_ty = format_applied_self_type(&quoted_params, &decl.name);
    let header = format_derived_binding_header(
        &fn_name,
        decl,
        &|g| format!("({g} -> string)"),
        &|s| format!("{s} -> string"),
        &format!("(_v : {self_ty}) : string"),
        "_v",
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
                            format!("\"[\\\"{}\\\"]\"", ctor.name)
                        } else {
                            let parts: Vec<String> = tys
                                .iter()
                                .zip(vars.iter())
                                .map(|(ty, var)| {
                                    format!("({} {var})", emit_json_type_fn(ty, &pmap))
                                })
                                .collect();
                            format!(
                                "\"[\\\"{}\\\",\" ^ ({}) ^ \"]\"",
                                ctor.name,
                                parts.join(" ^ \",\" ^ ")
                            )
                        }
                    }
                    DeriveCtorArgs::InlineRecord(fields) => {
                        let parts: Vec<String> = fields
                            .iter()
                            .zip(vars.iter())
                            .map(|(rf, var)| {
                                format!(
                                    "(_json_esc \"{}\" ^ \":\" ^ ({} {var}))",
                                    rf.name,
                                    emit_json_type_fn(&rf.ty, &pmap)
                                )
                            })
                            .collect();
                        format!(
                            "\"[\\\"{}\\\",{{\" ^ ({}) ^ \"}}]\"",
                            ctor.name,
                            parts.join(" ^ \",\" ^ ")
                        )
                    }
                };
                arms.push(format!("| {pat} -> {rhs}"));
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
                parts.push(format!(
                    "(_json_esc \"{}\" ^ \":\" ^ ({} {v}))",
                    rf.name,
                    emit_json_type_fn(&rf.ty, &pmap)
                ));
            }
            format!(
                "let {{ {} }} = _v in \"{{\" ^ ({}) ^ \"}}\"",
                f_pats.join("; "),
                parts.join(" ^ \",\" ^ ")
            )
        }
        ConcreteDeclRepr::Alias(ty) => {
            let pmap = build_ctor_param_map(&decl.params, None);
            format!("{} _v", emit_json_type_fn(ty, &pmap))
        }
    };
    format!("{header}({YOJSON_LITE_HELPERS}{body}) [@@ocaml.warning \"-4-8-11-26-27-32-39\"]")
}
