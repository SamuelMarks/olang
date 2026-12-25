// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Menhir parameterized rule monomorphization, `%inline` expansion, and named-binding `$i` rewriting.

use super::lalr_and_emit::{DollarTok, transform_dollar_tokens};
use super::{
    MAX_TEMPLATE_DEPTH, PrevOcamlTok, ProductionRule, RawAlternative, RawRhsItem, RawRuleGroup,
    RuleInlineMode, SymExpr, TokenDecl, yacc_err,
};
use olang_error::OlangResult;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

/// Stored user-defined parameterized rule template `name(P1, ...): ...`.
#[derive(Clone)]
struct TemplateDef {
    /// Whether the template was marked `%inline`.
    inline_mode: RuleInlineMode,
    /// Formal parameter identifiers.
    params: Vec<String>,
    /// Template alternatives.
    alts: Vec<RawAlternative>,
}

/// Concrete (monomorphized) rule prior to `%inline` expansion.
#[derive(Clone)]
struct ConcreteRule {
    /// Whether this concrete nonterminal should be inlined.
    inline_mode: RuleInlineMode,
    /// Concrete production rule with positional `$1..$n` markers.
    prod: ProductionRule,
}

/// Lowers Menhir parameterized templates, named bindings, and `%inline` rules into concrete [`ProductionRule`]s.
///
/// # Arguments
/// * `mly_path` - `.mly` path for diagnostics.
/// * `raw_groups` - Parsed [`RawRuleGroup`] list.
/// * `starts` - Declared `%start` symbols.
/// * `tokens` - Declared `%token` list.
/// * `symbol_types` - Mutable `%type` map (updated with inferred types of built-in parameterized instances).
///
/// # Returns
/// Flattened concrete [`ProductionRule`] vector.
///
/// # Errors
/// Returns [`olang_error::OlangError::ToolGeneration`] on arity mismatch, `%start` `%inline`, or cyclic templates/inlines.
pub(super) fn lower_menhir_rules(
    mly_path: &Path,
    raw_groups: Vec<RawRuleGroup>,
    starts: &[String],
    tokens: &[TokenDecl],
    symbol_types: &mut BTreeMap<String, String>,
) -> OlangResult<Vec<ProductionRule>> {
    let mut templates: BTreeMap<String, TemplateDef> = BTreeMap::new();
    let mut non_param_groups: Vec<RawRuleGroup> = Vec::new();

    for grp in raw_groups {
        if grp.params.is_empty() {
            if grp.inline_mode == RuleInlineMode::Inline && starts.contains(&grp.lhs) {
                return Err(yacc_err(
                    mly_path,
                    grp.decl_line,
                    1,
                    format!("start symbol '{}' cannot be declared '%inline'", grp.lhs),
                ));
            }
            non_param_groups.push(grp);
        } else {
            if starts.contains(&grp.lhs) {
                return Err(yacc_err(
                    mly_path,
                    grp.decl_line,
                    1,
                    format!("start symbol '{}' cannot be parameterized", grp.lhs),
                ));
            }
            templates.insert(
                grp.lhs,
                TemplateDef {
                    inline_mode: grp.inline_mode,
                    params: grp.params,
                    alts: grp.alts,
                },
            );
        }
    }

    let mut mono = Monomorphizer {
        mly_path,
        templates: &templates,
        tokens,
        symbol_types,
        instantiated: BTreeSet::new(),
        concrete: Vec::new(),
    };
    for grp in &non_param_groups {
        for alt in &grp.alts {
            let c_rule = mono.lower_alternative(&grp.lhs, grp.inline_mode, alt, 0)?;
            mono.concrete.push(c_rule);
        }
    }
    expand_inline_rules(mly_path, mono.concrete)
}

/// Stateful monomorphizer instantiating built-in and user-defined parameterized Menhir rules.
struct Monomorphizer<'a> {
    /// `.mly` path for error reporting.
    mly_path: &'a Path,
    /// User-defined parameterized templates.
    templates: &'a BTreeMap<String, TemplateDef>,
    /// Declared `%token`s for payload type lookup.
    tokens: &'a [TokenDecl],
    /// Mutable `%type` map.
    symbol_types: &'a mut BTreeMap<String, String>,
    /// Mangled nonterminal names already instantiated or in progress.
    instantiated: BTreeSet<String>,
    /// Lowered concrete rules accumulator.
    concrete: Vec<ConcreteRule>,
}

impl Monomorphizer<'_> {
    /// Lowers one [`RawAlternative`] into a [`ConcreteRule`] with monomorphized RHS symbols and `$1..$n` actions.
    ///
    /// # Arguments
    /// * `lhs` - Concrete LHS nonterminal name.
    /// * `inline_mode` - [`RuleInlineMode`].
    /// * `alt` - Raw alternative.
    /// * `depth` - Current template instantiation depth.
    ///
    /// # Returns
    /// Lowered [`ConcreteRule`].
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::ToolGeneration`] on template errors.
    fn lower_alternative(
        &mut self,
        lhs: &str,
        inline_mode: RuleInlineMode,
        alt: &RawAlternative,
        depth: usize,
    ) -> OlangResult<ConcreteRule> {
        let mut rhs = Vec::with_capacity(alt.items.len());
        let mut binders = BTreeMap::new();
        for (idx, item) in alt.items.iter().enumerate() {
            let sym = self.resolve_sym_expr(&item.expr, alt.action_line, depth)?;
            if let Some(bname) = &item.binder {
                binders.insert(bname.clone(), idx.saturating_add(1));
            }
            rhs.push(sym);
        }
        let rewritten = rewrite_named_bindings_in_action(&alt.action_code, &binders);
        Ok(ConcreteRule {
            inline_mode,
            prod: ProductionRule {
                lhs: lhs.to_owned(),
                rhs,
                prec_token: alt.prec_token.clone(),
                action_line: alt.action_line,
                action_code: rewritten,
            },
        })
    }

    /// Resolves a [`SymExpr`] to a concrete symbol name, instantiating parameterized rules on demand.
    ///
    /// # Arguments
    /// * `expr` - Symbol expression.
    /// * `line` - Source line for diagnostics.
    /// * `depth` - Recursion depth.
    ///
    /// # Returns
    /// Concrete terminal or nonterminal name.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::ToolGeneration`] on unknown template, arity mismatch, or unbounded recursion.
    fn resolve_sym_expr(
        &mut self,
        expr: &SymExpr,
        line: usize,
        depth: usize,
    ) -> OlangResult<String> {
        if depth > MAX_TEMPLATE_DEPTH {
            return Err(yacc_err(
                self.mly_path,
                line,
                1,
                "cyclic or unbounded parameterized rule instantiation",
            ));
        }
        match expr {
            SymExpr::Sym(name) => Ok(name.clone()),
            SymExpr::App(head, raw_args) => {
                let mut concrete_args = Vec::with_capacity(raw_args.len());
                for a in raw_args {
                    concrete_args.push(self.resolve_sym_expr(a, line, depth.saturating_add(1))?);
                }
                let mangled = mangle_template_instance(head, &concrete_args);
                if self.instantiated.insert(mangled.clone()) {
                    if let Some(user_tpl) = self.templates.get(head).cloned() {
                        self.instantiate_user_template(
                            head,
                            &mangled,
                            &user_tpl,
                            &concrete_args,
                            line,
                            depth.saturating_add(1),
                        )?;
                    } else {
                        self.instantiate_builtin_template(
                            head,
                            &mangled,
                            &concrete_args,
                            line,
                            depth.saturating_add(1),
                        )?;
                    }
                }
                Ok(mangled)
            }
        }
    }

    /// Instantiates a user-defined parameterized rule template `head(P1, ...)` for `concrete_args`.
    ///
    /// # Arguments
    /// * `head` - Template rule name.
    /// * `mangled` - Concrete mangled nonterminal name.
    /// * `tpl` - [`TemplateDef`].
    /// * `concrete_args` - Resolved concrete argument symbols.
    /// * `line` - Call-site line for diagnostics.
    /// * `depth` - Recursion depth.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::ToolGeneration`] on parameter arity mismatch.
    fn instantiate_user_template(
        &mut self,
        head: &str,
        mangled: &str,
        tpl: &TemplateDef,
        concrete_args: &[String],
        line: usize,
        depth: usize,
    ) -> OlangResult<()> {
        if tpl.params.len() != concrete_args.len() {
            return Err(yacc_err(
                self.mly_path,
                line,
                1,
                format!(
                    "parameterized rule '{head}' expects {} argument(s), found {}",
                    tpl.params.len(),
                    concrete_args.len()
                ),
            ));
        }
        let subst: BTreeMap<&str, &str> = tpl
            .params
            .iter()
            .zip(concrete_args.iter())
            .map(|(p, a)| (p.as_str(), a.as_str()))
            .collect();
        for alt in &tpl.alts {
            let sub_items: Vec<RawRhsItem> = alt
                .items
                .iter()
                .map(|it| RawRhsItem {
                    binder: it.binder.clone(),
                    expr: subst_sym_expr(&it.expr, &subst),
                })
                .collect();
            let sub_alt = RawAlternative {
                items: sub_items,
                prec_token: alt.prec_token.clone(),
                action_line: alt.action_line,
                action_code: alt.action_code.clone(),
            };
            let lowered = self.lower_alternative(mangled, tpl.inline_mode, &sub_alt, depth)?;
            self.concrete.push(lowered);
        }
        Ok(())
    }

    /// Instantiates a built-in Menhir standard-library parameterized rule (`option`, `list`, `separated_list`, ...).
    ///
    /// # Arguments
    /// * `head` - Built-in template name.
    /// * `mangled` - Mangled concrete nonterminal name.
    /// * `args` - Resolved concrete argument symbols.
    /// * `line` - Call-site line number.
    /// * `depth` - Recursion depth.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::ToolGeneration`] on unknown template name or wrong argument count.
    fn instantiate_builtin_template(
        &mut self,
        head: &str,
        mangled: &str,
        args: &[String],
        line: usize,
        depth: usize,
    ) -> OlangResult<()> {
        let req_arity = match head {
            "option" | "ioption" | "boption" | "list" | "nonempty_list" => 1_usize,
            "separated_list" | "separated_nonempty_list" | "preceded" | "terminated" | "pair" => 2,
            "delimited" | "separated_pair" => 3,
            _ => {
                return Err(yacc_err(
                    self.mly_path,
                    line,
                    1,
                    format!("unknown parameterized rule '{head}'"),
                ));
            }
        };
        if args.len() != req_arity {
            return Err(yacc_err(
                self.mly_path,
                line,
                1,
                format!(
                    "built-in rule '{head}' expects {req_arity} argument(s), found {}",
                    args.len()
                ),
            ));
        }
        let a0 = args.first().cloned().unwrap_or_default();
        let a1 = args.get(1).cloned().unwrap_or_default();
        let a2 = args.get(2).cloned().unwrap_or_default();
        self.record_builtin_type(head, mangled, &a0, &a1, &a2);
        self.emit_builtin_productions(head, mangled, (&a0, &a1, &a2), line, depth)
    }

    /// Appends the concrete grammar productions for validated built-in template `head`.
    ///
    /// # Arguments
    /// * `head` - Validated built-in rule name.
    /// * `mangled` - Concrete mangled nonterminal name.
    /// * `arg_triple` - Resolved `(arg0, arg1, arg2)` symbol tuple.
    /// * `line` - Call-site line number.
    /// * `depth` - Recursion depth.
    ///
    /// # Errors
    /// Returns [`olang_error::OlangError::ToolGeneration`] if recursive helper instantiation fails.
    fn emit_builtin_productions(
        &mut self,
        head: &str,
        mangled: &str,
        arg_triple: (&str, &str, &str),
        line: usize,
        depth: usize,
    ) -> OlangResult<()> {
        let (a0, a1, a2) = (
            arg_triple.0.to_owned(),
            arg_triple.1.to_owned(),
            arg_triple.2.to_owned(),
        );
        let mut push = |imode: RuleInlineMode, rhs: Vec<String>, code: &str| {
            self.concrete.push(ConcreteRule {
                inline_mode: imode,
                prod: ProductionRule {
                    lhs: mangled.to_owned(),
                    rhs,
                    prec_token: None,
                    action_line: line,
                    action_code: code.to_owned(),
                },
            });
        };
        match head {
            "option" => {
                push(RuleInlineMode::Standard, Vec::new(), "None");
                push(RuleInlineMode::Standard, vec![a0], "Some $1");
            }
            "ioption" => {
                push(RuleInlineMode::Inline, Vec::new(), "None");
                push(RuleInlineMode::Inline, vec![a0], "Some $1");
            }
            "boption" => {
                push(RuleInlineMode::Standard, Vec::new(), "false");
                push(RuleInlineMode::Standard, vec![a0], "true");
            }
            "list" => {
                push(RuleInlineMode::Standard, Vec::new(), "[]");
                push(
                    RuleInlineMode::Standard,
                    vec![a0, mangled.to_owned()],
                    "$1 :: $2",
                );
            }
            "nonempty_list" => {
                push(RuleInlineMode::Standard, vec![a0.clone()], "[$1]");
                push(
                    RuleInlineMode::Standard,
                    vec![a0, mangled.to_owned()],
                    "$1 :: $2",
                );
            }
            "separated_nonempty_list" => {
                push(RuleInlineMode::Standard, vec![a1.clone()], "[$1]");
                push(
                    RuleInlineMode::Standard,
                    vec![a1, a0, mangled.to_owned()],
                    "$1 :: $3",
                );
            }
            "separated_list" => {
                let inner_app = SymExpr::App(
                    String::from("separated_nonempty_list"),
                    vec![SymExpr::Sym(a0), SymExpr::Sym(a1)],
                );
                let snl = self.resolve_sym_expr(&inner_app, line, depth)?;
                let mut push_sl = |rhs: Vec<String>, code: &str| {
                    self.concrete.push(ConcreteRule {
                        inline_mode: RuleInlineMode::Standard,
                        prod: ProductionRule {
                            lhs: mangled.to_owned(),
                            rhs,
                            prec_token: None,
                            action_line: line,
                            action_code: code.to_owned(),
                        },
                    });
                };
                push_sl(Vec::new(), "[]");
                push_sl(vec![snl], "$1");
            }
            "preceded" => push(RuleInlineMode::Standard, vec![a0, a1], "$2"),
            "terminated" => push(RuleInlineMode::Standard, vec![a0, a1], "$1"),
            "delimited" => push(RuleInlineMode::Standard, vec![a0, a1, a2], "$2"),
            "pair" => push(RuleInlineMode::Standard, vec![a0, a1], "($1, $2)"),
            _ => push(RuleInlineMode::Standard, vec![a0, a1, a2], "($1, $3)"),
        }
        Ok(())
    }

    /// Propagates inferred OCaml `%type` onto a built-in parameterized nonterminal when argument types are known.
    ///
    /// # Arguments
    /// * `head` - Built-in rule name.
    /// * `mangled` - Concrete mangled nonterminal name.
    /// * `a0` - First argument symbol.
    /// * `a1` - Second argument symbol.
    /// * `a2` - Third argument symbol.
    fn record_builtin_type(&mut self, head: &str, mangled: &str, a0: &str, a1: &str, a2: &str) {
        let lookup = |sym: &str, toks: &[TokenDecl], types: &BTreeMap<String, String>| {
            toks.iter()
                .find(|t| t.name == sym)
                .and_then(|t| t.payload_ty.clone())
                .or_else(|| types.get(sym).cloned())
        };
        let t0 = lookup(a0, self.tokens, self.symbol_types);
        let t1 = lookup(a1, self.tokens, self.symbol_types);
        let t2 = lookup(a2, self.tokens, self.symbol_types);
        let inferred = match head {
            "option" | "ioption" => t0.map(|t| format!("({t}) option")),
            "boption" => Some(String::from("bool")),
            "list" | "nonempty_list" => t0.map(|t| format!("({t}) list")),
            "separated_list" | "separated_nonempty_list" => t1.map(|t| format!("({t}) list")),
            "preceded" | "delimited" => t1,
            "terminated" => t0,
            "pair" => t0.zip(t1).map(|(x, y)| format!("({x}) * ({y})")),
            _ => t0.zip(t2).map(|(x, y)| format!("({x}) * ({y})")),
        };
        if let Some(ty) = inferred {
            self.symbol_types.entry(mangled.to_owned()).or_insert(ty);
        }
    }
}

/// Substitutes formal parameter symbols in `expr` using `subst`.
///
/// # Arguments
/// * `expr` - Template body [`SymExpr`].
/// * `subst` - Map `formal_param -> concrete_symbol`.
///
/// # Returns
/// Substituted [`SymExpr`].
fn subst_sym_expr(expr: &SymExpr, subst: &BTreeMap<&str, &str>) -> SymExpr {
    match expr {
        SymExpr::Sym(s) => {
            let mapped = subst.get(s.as_str()).copied().unwrap_or(s.as_str());
            SymExpr::Sym(mapped.to_owned())
        }
        SymExpr::App(h, args) => {
            let mapped_h = subst.get(h.as_str()).copied().unwrap_or(h.as_str());
            let mapped_args = args.iter().map(|a| subst_sym_expr(a, subst)).collect();
            SymExpr::App(mapped_h.to_owned(), mapped_args)
        }
    }
}

/// Builds a deterministic mangled nonterminal identifier for `head(arg1, arg2, ...)`.
///
/// # Arguments
/// * `head` - Template identifier.
/// * `args` - Concrete symbol argument slice.
///
/// # Returns
/// Valid OCaml lowercase nonterminal identifier.
fn mangle_template_instance(head: &str, args: &[String]) -> String {
    let mut out = format!("__menhir_{head}");
    for a in args {
        out.push_str("__");
        out.push_str(a);
    }
    out
}

/// Validates acyclicity of `%inline` rules and expands them into all call sites.
///
/// # Arguments
/// * `mly_path` - `.mly` path for cycle diagnostics.
/// * `rules` - Lowered [`ConcreteRule`] list.
///
/// # Returns
/// Concrete [`ProductionRule`]s with all `%inline` nonterminals eliminated.
///
/// # Errors
/// Returns [`olang_error::OlangError::ToolGeneration`] if `%inline` rules form a cycle.
fn expand_inline_rules(
    mly_path: &Path,
    rules: Vec<ConcreteRule>,
) -> OlangResult<Vec<ProductionRule>> {
    let mut inline_defs: BTreeMap<String, Vec<ProductionRule>> = BTreeMap::new();
    let mut standard_rules: Vec<ProductionRule> = Vec::new();
    for cr in rules {
        match cr.inline_mode {
            RuleInlineMode::Inline => {
                inline_defs
                    .entry(cr.prod.lhs.clone())
                    .or_default()
                    .push(cr.prod);
            }
            RuleInlineMode::Standard => standard_rules.push(cr.prod),
        }
    }
    if inline_defs.is_empty() {
        return Ok(standard_rules);
    }
    validate_no_inline_cycles(mly_path, &inline_defs)?;

    let mut uid_counter = 0_usize;
    let mut expanded_out = Vec::new();
    let mut worklist = standard_rules;
    while let Some(rule) = worklist.pop() {
        let inline_pos = rule.rhs.iter().position(|s| inline_defs.contains_key(s));
        if let Some(pos) = inline_pos {
            let inl_sym = rule.rhs.get(pos).cloned().unwrap_or_default();
            for sub in inline_defs.get(&inl_sym).map_or(&[][..], Vec::as_slice) {
                uid_counter = uid_counter.saturating_add(1);
                worklist.push(splice_inline_production(&rule, pos, sub, uid_counter));
            }
        } else {
            expanded_out.push(rule);
        }
    }
    expanded_out.reverse();
    Ok(expanded_out)
}

/// Checks that `%inline` nonterminals do not reference themselves directly or transitively.
///
/// # Arguments
/// * `mly_path` - `.mly` path for error diagnostics.
/// * `inline_defs` - Map of `%inline` nonterminal names to their productions.
///
/// # Errors
/// Returns [`olang_error::OlangError::ToolGeneration`] if a cycle exists among `%inline` rules.
fn validate_no_inline_cycles(
    mly_path: &Path,
    inline_defs: &BTreeMap<String, Vec<ProductionRule>>,
) -> OlangResult<()> {
    // Kahn topological check over the %inline-to-%inline dependency subgraph.
    let mut in_deg: BTreeMap<&str, usize> = BTreeMap::new();
    let mut rev_adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (lhs, prods) in inline_defs {
        let mut deps = BTreeSet::new();
        for p in prods {
            for sym in &p.rhs {
                if let Some((dep_k, _)) = inline_defs.get_key_value(sym.as_str()) {
                    deps.insert(dep_k.as_str());
                }
            }
        }
        in_deg.insert(lhs.as_str(), deps.len());
        for d in deps {
            rev_adj.entry(d).or_default().push(lhs.as_str());
        }
    }
    let mut ready: Vec<&str> = in_deg
        .iter()
        .filter_map(|(&k, &deg)| (deg == 0).then_some(k))
        .collect();
    let mut visited = 0_usize;
    while let Some(n) = ready.pop() {
        visited = visited.saturating_add(1);
        for &user in rev_adj.get(n).map_or(&[][..], Vec::as_slice) {
            let _ = in_deg.get_mut(user).map(|deg| {
                *deg = deg.saturating_sub(1);
                if *deg == 0 {
                    ready.push(user);
                }
            });
        }
    }
    if visited < inline_defs.len() {
        return Err(yacc_err(
            mly_path,
            1,
            1,
            "cyclic '%inline' rule definition detected",
        ));
    }
    Ok(())
}

/// Splices `%inline` production `sub` into `outer` at 0-based RHS index `pos`.
///
/// # Arguments
/// * `outer` - Host production rule containing an `%inline` call at `pos`.
/// * `pos` - 0-based index of the inlined nonterminal in `outer.rhs`.
/// * `sub` - Inlined production alternative.
/// * `uid` - Unique binder suffix avoiding identifier collisions.
///
/// # Returns
/// Spliced [`ProductionRule`].
fn splice_inline_production(
    outer: &ProductionRule,
    pos: usize,
    sub: &ProductionRule,
    uid: usize,
) -> ProductionRule {
    let k_len = sub.rhs.len();
    let mut new_rhs = Vec::with_capacity(outer.rhs.len().saturating_add(k_len));
    new_rhs.extend_from_slice(outer.rhs.get(..pos).unwrap_or(&[]));
    new_rhs.extend_from_slice(&sub.rhs);
    new_rhs.extend_from_slice(outer.rhs.get(pos.saturating_add(1)..).unwrap_or(&[]));

    let (start_pos_expr, end_pos_expr) = if k_len > 0 {
        let first_idx = pos.saturating_add(1);
        let last_idx = pos.saturating_add(k_len);
        (
            format!("$startpos(${first_idx})"),
            format!("$endpos(${last_idx})"),
        )
    } else if pos > 0 {
        (format!("$endpos(${pos})"), format!("$endpos(${pos})"))
    } else {
        (String::from("$startpos"), String::from("$startpos"))
    };

    let shifted_sub =
        shift_inline_callee_dollars(&sub.action_code, pos, &start_pos_expr, &end_pos_expr);
    let inl_var = format!("__yy_inl_{uid}");
    let shifted_outer = shift_inline_caller_dollars(
        &outer.action_code,
        pos.saturating_add(1),
        k_len,
        &inl_var,
        &start_pos_expr,
        &end_pos_expr,
    );
    let combined_action = format!("let {inl_var} = ({shifted_sub}) in ({shifted_outer})");

    ProductionRule {
        lhs: outer.lhs.clone(),
        rhs: new_rhs,
        prec_token: outer.prec_token.clone().or_else(|| sub.prec_token.clone()),
        action_line: outer.action_line,
        action_code: combined_action,
    }
}

/// Shifts positional `$j` and `$startpos`/`$endpos`/`$loc` inside an `%inline` callee action by `+offset`.
///
/// # Arguments
/// * `code` - Callee action code.
/// * `offset` - 0-based splice position in caller RHS.
/// * `whole_start` - Replacement for `$startpos` of the inlined rule.
/// * `whole_end` - Replacement for `$endpos` of the inlined rule.
///
/// # Returns
/// Shifted OCaml expression string.
fn shift_inline_callee_dollars(
    code: &str,
    offset: usize,
    whole_start: &str,
    whole_end: &str,
) -> String {
    transform_dollar_tokens(code, &mut |tok| match tok {
        DollarTok::Val(j) => format!("${}", j.saturating_add(offset)),
        DollarTok::StartPos(None) => whole_start.to_owned(),
        DollarTok::EndPos(None) => whole_end.to_owned(),
        DollarTok::Loc(None) => format!("({whole_start}, {whole_end})"),
        DollarTok::StartPos(Some(j)) => format!("$startpos(${})", j.saturating_add(offset)),
        DollarTok::EndPos(Some(j)) => format!("$endpos(${})", j.saturating_add(offset)),
        DollarTok::Loc(Some(j)) => format!("$loc(${})", j.saturating_add(offset)),
    })
}

/// Rewrites `$target_one` to `inl_var` and shifts `$d` (`d > target_one`) by `k_len - 1` in caller action `code`.
///
/// # Arguments
/// * `code` - Caller action code.
/// * `target_one` - 1-based index of the spliced `%inline` nonterminal.
/// * `k_len` - Number of RHS symbols in the spliced `%inline` production.
/// * `inl_var` - Temporary `let`-bound variable holding the inlined semantic value.
/// * `item_start` - Start-position marker for `target_one`.
/// * `item_end` - End-position marker for `target_one`.
///
/// # Returns
/// Rewritten caller action string.
fn shift_inline_caller_dollars(
    code: &str,
    target_one: usize,
    k_len: usize,
    inl_var: &str,
    item_start: &str,
    item_end: &str,
) -> String {
    let remap_idx = |idx: usize| -> usize {
        if idx < target_one {
            idx
        } else {
            idx.saturating_add(k_len).saturating_sub(1)
        }
    };
    transform_dollar_tokens(code, &mut |tok| match tok {
        DollarTok::Val(i) => {
            if i == target_one {
                inl_var.to_owned()
            } else {
                format!("${}", remap_idx(i))
            }
        }
        DollarTok::StartPos(None) => String::from("$startpos"),
        DollarTok::EndPos(None) => String::from("$endpos"),
        DollarTok::Loc(None) => String::from("$loc"),
        DollarTok::StartPos(Some(i)) => {
            if i == target_one {
                item_start.to_owned()
            } else {
                format!("$startpos(${})", remap_idx(i))
            }
        }
        DollarTok::EndPos(Some(i)) => {
            if i == target_one {
                item_end.to_owned()
            } else {
                format!("$endpos(${})", remap_idx(i))
            }
        }
        DollarTok::Loc(Some(i)) => {
            if i == target_one {
                format!("({item_start}, {item_end})")
            } else {
                format!("$loc(${})", remap_idx(i))
            }
        }
    })
}

/// Rewrites Menhir named bindings (`x`, `~x`, `{ x }`, `$startpos(x)`, `$endpos(x)`, `$loc(x)`) into positional `$i` forms.
///
/// Preserves OCaml string literals, `{|...|}` raw strings, `'c'` char literals, `'x` type variables,
/// `` `x `` polymorphic variant tags, `(* ... *)` comments, `r.x` projections, and `{ x = ... }` record labels.
///
/// # Arguments
/// * `code` - Raw semantic action string.
/// * `binders` - Map `var_name -> 1_based_rhs_index`.
///
/// # Returns
/// Action string normalized to positional `$i` markers.
fn rewrite_named_bindings_in_action(code: &str, binders: &BTreeMap<String, usize>) -> String {
    if binders.is_empty() {
        return code.to_owned();
    }
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len().saturating_add(16));
    let mut i = 0_usize;
    let mut prev_tok = PrevOcamlTok::Other;

    while let Some(&b) = bytes.get(i) {
        if let Some(next_i) = copy_ocaml_non_code_atom(code, i, &mut out) {
            i = next_i;
            continue;
        }
        if b.is_ascii_whitespace() {
            out.push(char::from(b));
            i = i.saturating_add(1);
            continue;
        }
        if (b == b'~' || b == b'?')
            && let Some((id, after_id)) = scan_ident_at(code, i.saturating_add(1))
        {
            out.push(char::from(b));
            out.push_str(id);
            if bytes.get(after_id) == Some(&b':') {
                out.push(':');
                i = after_id.saturating_add(1);
            } else {
                if let Some(&pos_idx) = binders.get(id) {
                    let _ = write!(out, ":${pos_idx}");
                }
                i = after_id;
            }
            prev_tok = PrevOcamlTok::Other;
            continue;
        }
        if b == b'$'
            && let Some((kw, arg_name, after_call)) = scan_named_pos_macro(code, i)
            && let Some(&pos_idx) = binders.get(arg_name)
        {
            let _ = write!(out, "${kw}(${pos_idx})");
            i = after_call;
            prev_tok = PrevOcamlTok::Other;
            continue;
        }
        if let Some((id, after_id)) = scan_ident_at(code, i) {
            emit_rewritten_ident(code, id, after_id, prev_tok, binders, &mut out);
            prev_tok = if id == "with" {
                PrevOcamlTok::RecordFieldStart
            } else {
                PrevOcamlTok::Ident
            };
            i = after_id;
            continue;
        }
        out.push(char::from(b));
        prev_tok = match b {
            b'.' => PrevOcamlTok::Dot,
            b'{' | b';' => PrevOcamlTok::RecordFieldStart,
            _ => PrevOcamlTok::Other,
        };
        i = i.saturating_add(1);
    }
    out
}

/// Emits an identifier `id` either verbatim, expanded for `{ id }` record punning, or rewritten to `$i`.
///
/// # Arguments
/// * `code` - Full action string for lookahead after `after_id`.
/// * `id` - Scanned identifier.
/// * `after_id` - Byte offset immediately past `id`.
/// * `prev_tok` - Preceding significant token kind.
/// * `binders` - Map `var_name -> 1_based_index`.
/// * `out` - Destination buffer.
fn emit_rewritten_ident(
    code: &str,
    id: &str,
    after_id: usize,
    prev_tok: PrevOcamlTok,
    binders: &BTreeMap<String, usize>,
    out: &mut String,
) {
    let Some(&pos_idx) = binders.get(id) else {
        out.push_str(id);
        return;
    };
    if prev_tok == PrevOcamlTok::Dot {
        out.push_str(id);
        return;
    }
    if prev_tok == PrevOcamlTok::RecordFieldStart {
        let next_non_ws = skip_ws_and_ocaml_comments_idx(code, after_id);
        let next_b = code.as_bytes().get(next_non_ws).copied();
        let next_b2 = code.as_bytes().get(next_non_ws.saturating_add(1)).copied();
        let is_single_eq = next_b == Some(b'=')
            && !next_b2.is_some_and(|c| {
                matches!(
                    c,
                    b'=' | b'<' | b'>' | b'@' | b'^' | b'|' | b'&' | b'+' | b'-' | b'*' | b'/'
                )
            });
        if is_single_eq {
            out.push_str(id);
            return;
        }
        if matches!(next_b, Some(b';' | b'}')) {
            let _ = write!(out, "{id} = ${pos_idx}");
            return;
        }
    }
    let _ = write!(out, "${pos_idx}");
}

/// Scans `$startpos(name)`, `$endpos(name)`, or `$loc(name)` starting at `idx`.
///
/// # Arguments
/// * `code` - Action string.
/// * `idx` - Byte offset of `$`.
///
/// # Returns
/// `Some((macro_kw, arg_ident, byte_offset_after_rparen))` if matched.
fn scan_named_pos_macro(code: &str, idx: usize) -> Option<(&str, &str, usize)> {
    let rest = code.get(idx.saturating_add(1)..)?;
    let kw = ["startpos", "endpos", "loc"]
        .into_iter()
        .find(|k| rest.starts_with(k))?;
    let mut cur = idx.saturating_add(1).saturating_add(kw.len());
    cur = skip_ws_and_ocaml_comments_idx(code, cur);
    if code.as_bytes().get(cur) != Some(&b'(') {
        return None;
    }
    cur = skip_ws_and_ocaml_comments_idx(code, cur.saturating_add(1));
    let (arg_id, after_arg) = scan_ident_at(code, cur)?;
    let close_idx = skip_ws_and_ocaml_comments_idx(code, after_arg);
    if code.as_bytes().get(close_idx) != Some(&b')') {
        return None;
    }
    Some((kw, arg_id, close_idx.saturating_add(1)))
}

/// Scans an OCaml identifier `[A-Za-z_][A-Za-z0-9_']*` at byte offset `idx`.
///
/// # Arguments
/// * `code` - Source string.
/// * `idx` - Starting byte offset.
///
/// # Returns
/// `Some((ident_slice, end_offset))` or `None`.
fn scan_ident_at(code: &str, idx: usize) -> Option<(&str, usize)> {
    let bytes = code.as_bytes();
    let first = *bytes.get(idx)?;
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    let mut end = idx.saturating_add(1);
    while let Some(&b) = bytes.get(end)
        && (b.is_ascii_alphanumeric() || b == b'_' || b == b'\'')
    {
        end = end.saturating_add(1);
    }
    code.get(idx..end).map(|s| (s, end))
}

/// Advances `idx` past ASCII whitespace and nested `(* ... *)` comments in `code`.
///
/// # Arguments
/// * `code` - Source string.
/// * `idx` - Starting byte index.
///
/// # Returns
/// Byte index of the next non-whitespace, non-comment byte.
pub(super) fn skip_ws_and_ocaml_comments_idx(code: &str, mut idx: usize) -> usize {
    let bytes = code.as_bytes();
    loop {
        while bytes.get(idx).is_some_and(u8::is_ascii_whitespace) {
            idx = idx.saturating_add(1);
        }
        if bytes.get(idx) == Some(&b'(') && bytes.get(idx.saturating_add(1)) == Some(&b'*') {
            idx = advance_past_ocaml_comment(code, idx.saturating_add(2));
        } else {
            return idx;
        }
    }
}

/// Copies a non-code OCaml lexical atom (`(* ... *)`, `"..."`, `{|...|}`, `'c'`, `'tyvar`, `` `tag ``) at `idx` into `out`.
///
/// # Arguments
/// * `code` - OCaml source text.
/// * `idx` - Current byte offset.
/// * `out` - Destination buffer receiving the copied slice.
///
/// # Returns
/// `Some(new_idx)` if a non-code atom started at `idx`, else `None`.
pub(super) fn copy_ocaml_non_code_atom(code: &str, idx: usize, out: &mut String) -> Option<usize> {
    let bytes = code.as_bytes();
    let b = *bytes.get(idx)?;
    let prev_ident_char = idx
        .checked_sub(1)
        .and_then(|p| bytes.get(p))
        .is_some_and(|&pb| pb.is_ascii_alphanumeric() || pb == b'_' || pb == b'\'');
    let end = if b == b'(' && bytes.get(idx.saturating_add(1)) == Some(&b'*') {
        advance_past_ocaml_comment(code, idx.saturating_add(2))
    } else if b == b'"' {
        advance_past_double_quoted(code, idx.saturating_add(1))
    } else if b == b'{'
        && let Some(raw_end) = try_advance_raw_string(code, idx.saturating_add(1))
    {
        raw_end
    } else if b == b'\'' && !prev_ident_char {
        if let Some(char_end) = try_advance_char_lit(code, idx.saturating_add(1)) {
            char_end
        } else if let Some((_, tv_end)) = scan_ident_at(code, idx.saturating_add(1)) {
            tv_end
        } else {
            return None;
        }
    } else if b == b'`' {
        if let Some((_, tag_end)) = scan_ident_at(code, idx.saturating_add(1)) {
            tag_end
        } else {
            idx.saturating_add(1)
        }
    } else {
        return None;
    };
    out.push_str(code.get(idx..end).unwrap_or(""));
    Some(end)
}

/// Advances past the closing `*)` of a nested OCaml comment starting right after `(*`.
///
/// # Arguments
/// * `code` - Source text.
/// * `idx` - Byte offset immediately after `(*`.
///
/// # Returns
/// Byte offset after the matching `*)` (or `code.len()`).
fn advance_past_ocaml_comment(code: &str, mut idx: usize) -> usize {
    let bytes = code.as_bytes();
    let mut depth = 1_usize;
    loop {
        match (depth, bytes.get(idx), bytes.get(idx.saturating_add(1))) {
            (_, None, _) | (1, Some(b'*'), Some(b')')) => {
                return idx.saturating_add(2).min(code.len());
            }
            (_, Some(b'('), Some(b'*')) => {
                depth = depth.saturating_add(1);
                idx = idx.saturating_add(2);
            }
            (_, Some(b'*'), Some(b')')) => {
                depth = depth.saturating_sub(1);
                idx = idx.saturating_add(2);
            }
            (_, Some(b'"'), _) => {
                idx = advance_past_double_quoted(code, idx.saturating_add(1));
            }
            (_, Some(_), _) => {
                idx = idx.saturating_add(1);
            }
        }
    }
}

/// Advances past the closing `"` of an OCaml string literal starting right after `"`.
///
/// # Arguments
/// * `code` - Source text.
/// * `idx` - Byte offset after opening `"`.
///
/// # Returns
/// Byte offset after closing `"`.
fn advance_past_double_quoted(code: &str, mut idx: usize) -> usize {
    let bytes = code.as_bytes();
    loop {
        match bytes.get(idx) {
            Some(b'\\') => idx = idx.saturating_add(2).min(code.len()),
            Some(b'"') | None => return idx.saturating_add(1).min(code.len()),
            Some(_) => idx = idx.saturating_add(1),
        }
    }
}

/// Checks if `after_lbrace` begins `id|...|id}` raw string body, returning offset past `|id}`.
///
/// # Arguments
/// * `code` - Source text.
/// * `after_lbrace` - Byte offset right after `{`.
///
/// # Returns
/// `Some(end_offset)` if a raw string was matched, else `None`.
fn try_advance_raw_string(code: &str, after_lbrace: usize) -> Option<usize> {
    let bytes = code.as_bytes();
    let tag_len = code
        .get(after_lbrace..)?
        .bytes()
        .take_while(|b| b.is_ascii_lowercase() || *b == b'_')
        .count();
    let k = after_lbrace.saturating_add(tag_len);
    if bytes.get(k) != Some(&b'|') {
        return None;
    }
    let tag = code.get(after_lbrace..k)?;
    let closing = format!("|{tag}}}");
    let body_start = k.saturating_add(1);
    let rel_end = code.get(body_start..)?.find(&closing)?;
    Some(
        body_start
            .saturating_add(rel_end)
            .saturating_add(closing.len()),
    )
}

/// Checks if `after_quote` begins a valid OCaml character literal `'c'` or `'\...'`.
///
/// # Arguments
/// * `code` - Source text.
/// * `after_quote` - Byte offset right after `'`.
///
/// # Returns
/// `Some(end_offset)` past closing `'`, or `None`.
fn try_advance_char_lit(code: &str, after_quote: usize) -> Option<usize> {
    let bytes = code.as_bytes();
    let first = *bytes.get(after_quote)?;
    if first == b'\\' {
        for len in [2_usize, 4, 5] {
            if bytes.get(after_quote.saturating_add(len)) == Some(&b'\'') {
                return Some(after_quote.saturating_add(len).saturating_add(1));
            }
        }
        None
    } else if first != b'\''
        && first != b'\n'
        && bytes.get(after_quote.saturating_add(1)) == Some(&b'\'')
    {
        Some(after_quote.saturating_add(2))
    } else {
        None
    }
}
