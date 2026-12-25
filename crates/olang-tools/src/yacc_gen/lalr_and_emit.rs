// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! LALR(1) `FIRST`/item-set table construction, conflict resolution, and `.ml`/`.mli` parser codegen.

use super::menhir_lower::{copy_ocaml_non_code_atom, skip_ws_and_ocaml_comments_idx};
use super::{AssocKind, END_TERM_ID, ERROR_TERM_ID, YaccGenerated, YaccSpec, yacc_err};
use olang_error::OlangResult;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::path::Path;

/// LR(0) item `(augmented_rule_idx, dot_offset)`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Lr0Item {
    /// Index into `GrammarTables::aug_rules`.
    rule_idx: usize,
    /// Dot offset in `rhs`.
    dot: usize,
}

/// Closed LALR(1) state mapping each [`Lr0Item`] to its lookahead terminal IDs.
type LalrState = BTreeMap<Lr0Item, BTreeSet<usize>>;

/// State transition table `(from_state, symbol) -> to_state`.
type TransitionMap = BTreeMap<(usize, String), usize>;

/// Action table cell in the compiled LALR(1) automaton.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ParseAction {
    /// Shift lookahead terminal and push `next_state`.
    Shift(usize),
    /// Reduce by augmented rule `rule_idx`.
    Reduce(usize),
    /// Accept augmented start production.
    Accept,
}

/// Augmented rule representation used during LALR(1) table construction.
struct AugRule {
    /// LHS nonterminal name (`"__start_0"` for synthetic start rules).
    lhs: String,
    /// RHS symbol names.
    rhs: Vec<String>,
    /// `Some(user_rule_idx)` for user productions, `None` for synthetic `__start` rules.
    user_idx: Option<usize>,
}

/// Indexed grammar metadata and `FIRST` / `NULLABLE` tables for LALR(1) construction.
struct GrammarTables {
    /// Augmented rules (`0..starts.len()` are synthetic start rules).
    aug_rules: Vec<AugRule>,
    /// Terminal set including `"$end"` (`0`), `"error"` (`1`), and `%token`s (`2..`).
    term_ids: BTreeMap<String, usize>,
    /// Ordered terminal names indexed by terminal ID.
    term_names: Vec<String>,
    /// Nonterminal set.
    nonterms: BTreeSet<String>,
    /// Nullable nonterminal set.
    nullable: BTreeSet<String>,
    /// `FIRST` terminal ID sets per symbol.
    first: BTreeMap<String, BTreeSet<usize>>,
    /// Precedence lookup `token_name -> (level 1.., AssocKind)`.
    prec_map: BTreeMap<String, (usize, AssocKind)>,
}

/// Parsed `$1`, `$startpos`, `$endpos`, or `$loc` token inside a semantic action.
pub(super) enum DollarTok {
    /// Positional semantic value `$i` (`i >= 1`).
    Val(usize),
    /// `$startpos` (`None`) or `$startpos($i)` (`Some(i)`).
    StartPos(Option<usize>),
    /// `$endpos` (`None`) or `$endpos($i)` (`Some(i)`).
    EndPos(Option<usize>),
    /// `$loc` (`None`) or `$loc($i)` (`Some(i)`).
    Loc(Option<usize>),
}

/// Transforms `$i`, `$startpos`, `$endpos`, and `$loc` tokens outside OCaml strings/chars/comments via `mapper`.
///
/// # Arguments
/// * `code` - Action source text.
/// * `mapper` - Replacement callback for each [`DollarTok`].
///
/// # Returns
/// Transformed OCaml expression string.
pub(super) fn transform_dollar_tokens(
    code: &str,
    mapper: &mut dyn FnMut(DollarTok) -> String,
) -> String {
    let bytes = code.as_bytes();
    let mut out = String::with_capacity(code.len().saturating_add(24));
    let mut i = 0_usize;
    while let Some(&b) = bytes.get(i) {
        if let Some(next_i) = copy_ocaml_non_code_atom(code, i, &mut out) {
            i = next_i;
            continue;
        }
        if b == b'$'
            && let Some((dtok, after_d)) = scan_positional_dollar_tok(code, i)
        {
            out.push_str(&mapper(dtok));
            i = after_d;
            continue;
        }
        out.push(char::from(b));
        i = i.saturating_add(1);
    }
    out
}

/// Parses `$startpos[($i)]`, `$endpos[($i)]`, `$loc[($i)]`, or `$i` (`i >= 1`) at byte index `idx`.
///
/// # Arguments
/// * `code` - Action string.
/// * `idx` - Byte offset of `$`.
///
/// # Returns
/// `Some((DollarTok, next_offset))` or `None` (for `$0` or bare `$`).
fn scan_positional_dollar_tok(code: &str, idx: usize) -> Option<(DollarTok, usize)> {
    let rest = code.get(idx.saturating_add(1)..)?;
    for (kw, kind_tag) in [
        ("symbolstartpos", 0_u8),
        ("startpos", 0),
        ("endpos", 1),
        ("sloc", 2),
        ("loc", 2),
    ] {
        if let Some(after_kw) = rest.strip_prefix(kw)
            && !after_kw
                .bytes()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_')
        {
            let kw_end = idx.saturating_add(1).saturating_add(kw.len());
            let (arg_opt, final_end) = scan_optional_dollar_arg(code, kw_end);
            let tok = match kind_tag {
                0 => DollarTok::StartPos(arg_opt),
                1 => DollarTok::EndPos(arg_opt),
                _ => DollarTok::Loc(arg_opt),
            };
            return Some((tok, final_end));
        }
    }
    let bytes = code.as_bytes();
    let mut end = idx.saturating_add(1);
    while bytes.get(end).is_some_and(u8::is_ascii_digit) {
        end = end.saturating_add(1);
    }
    let n = code
        .get(idx.saturating_add(1)..end)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    if n >= 1 {
        Some((DollarTok::Val(n), end))
    } else {
        None
    }
}

/// Scans an optional `($i)` or `(i)` positional argument immediately following `$startpos` / `$endpos` / `$loc`.
///
/// # Arguments
/// * `code` - Action string.
/// * `kw_end` - Offset right after the macro name.
///
/// # Returns
/// `(Some(index), after_rparen)` if a valid positive index argument follows, else `(None, kw_end)`.
fn scan_optional_dollar_arg(code: &str, kw_end: usize) -> (Option<usize>, usize) {
    let bytes = code.as_bytes();
    let open = skip_ws_and_ocaml_comments_idx(code, kw_end);
    if bytes.get(open) != Some(&b'(') {
        return (None, kw_end);
    }
    let mut cur = skip_ws_and_ocaml_comments_idx(code, open.saturating_add(1));
    if bytes.get(cur) == Some(&b'$') {
        cur = cur.saturating_add(1);
    }
    let num_start = cur;
    while bytes.get(cur).is_some_and(u8::is_ascii_digit) {
        cur = cur.saturating_add(1);
    }
    let Some(n) = code
        .get(num_start..cur)
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&v| v >= 1)
    else {
        return (None, kw_end);
    };
    let close = skip_ws_and_ocaml_comments_idx(code, cur);
    if bytes.get(close) != Some(&b')') {
        return (None, kw_end);
    }
    (Some(n), close.saturating_add(1))
}

/// Builds LALR(1) tables and renders `.ml`, `.mli`, and `.output` for `spec`.
///
/// # Arguments
/// * `mly_path` - Originating `.mly` path.
/// * `spec` - Validated [`YaccSpec`].
///
/// # Returns
/// [`YaccGenerated`] output bundle.
///
/// # Errors
/// Returns [`olang_error::OlangError::ToolGeneration`] if a rule references an undeclared terminal.
pub(super) fn build_lalr_and_render(
    mly_path: &Path,
    spec: &YaccSpec,
) -> OlangResult<YaccGenerated> {
    let g = build_grammar_tables(mly_path, spec)?;
    let (states_lr1, transitions) = build_merged_lalr_states(&g);
    let mut action_table: Vec<BTreeMap<usize, ParseAction>> =
        vec![BTreeMap::new(); states_lr1.len()];
    let mut goto_table: Vec<BTreeMap<String, usize>> = vec![BTreeMap::new(); states_lr1.len()];
    let mut sr_conflicts: usize = 0;
    let mut rr_conflicts: usize = 0;

    for (&(st, ref sym), &dst) in &transitions {
        if let Some(&tid) = g.term_ids.get(sym) {
            let _ = action_table
                .get_mut(st)
                .map(|row| row.insert(tid, ParseAction::Shift(dst)));
        } else {
            let _ = goto_table
                .get_mut(st)
                .map(|grow| grow.insert(sym.clone(), dst));
        }
    }

    for (sid, items) in states_lr1.iter().enumerate() {
        let _ = action_table.get_mut(sid).map(|arow| {
            for (item, lookaheads) in items {
                let _ = g.aug_rules.get(item.rule_idx).map(|arule| {
                    if item.dot >= arule.rhs.len() {
                        if arule.user_idx.is_none() {
                            for &la in lookaheads {
                                arow.entry(la).or_insert(ParseAction::Accept);
                            }
                        } else {
                            for &la in lookaheads {
                                resolve_action_cell(
                                    arow,
                                    la,
                                    item.rule_idx,
                                    spec,
                                    &g,
                                    &mut sr_conflicts,
                                    &mut rr_conflicts,
                                );
                            }
                        }
                    }
                });
            }
        });
    }

    let rendered_iface = render_yacc_mli(spec);
    let rendered_impl = render_yacc_ml(mly_path, spec, &g, &action_table, &goto_table);
    let report_output = render_yacc_report(
        spec,
        &g,
        &states_lr1,
        &action_table,
        &goto_table,
        sr_conflicts,
        rr_conflicts,
    );
    Ok(YaccGenerated {
        ml_source: rendered_impl,
        mli_source: rendered_iface,
        report_output,
        shift_reduce_conflicts: sr_conflicts,
        reduce_reduce_conflicts: rr_conflicts,
    })
}

/// Resolves a candidate `Reduce(rule_idx)` against any existing action in `arow[la]`.
///
/// # Arguments
/// * `arow` - State's action map `term_id -> ParseAction`.
/// * `la` - Lookahead terminal ID.
/// * `rule_idx` - Augmented rule index.
/// * `spec` - [`YaccSpec`].
/// * `g` - [`GrammarTables`].
/// * `sr_conflicts` - Shift/reduce conflict counter.
/// * `rr_conflicts` - Reduce/reduce conflict counter.
fn resolve_action_cell(
    arow: &mut BTreeMap<usize, ParseAction>,
    la: usize,
    rule_idx: usize,
    spec: &YaccSpec,
    g: &GrammarTables,
    sr_conflicts: &mut usize,
    rr_conflicts: &mut usize,
) {
    let Some(&existing) = arow.get(&la) else {
        arow.insert(la, ParseAction::Reduce(rule_idx));
        return;
    };
    match existing {
        ParseAction::Shift(shift_dst) => {
            let tok_name = g.term_names.get(la).map_or("", String::as_str);
            let tok_prec = g.prec_map.get(tok_name).copied();
            let r_prec = rule_precedence(rule_idx, spec, g);
            if let (Some((rl, _)), Some((tl, tassoc))) = (r_prec, tok_prec) {
                match rl.cmp(&tl) {
                    std::cmp::Ordering::Greater => {
                        arow.insert(la, ParseAction::Reduce(rule_idx));
                    }
                    std::cmp::Ordering::Less => {
                        arow.insert(la, ParseAction::Shift(shift_dst));
                    }
                    std::cmp::Ordering::Equal => match tassoc {
                        AssocKind::Left => {
                            arow.insert(la, ParseAction::Reduce(rule_idx));
                        }
                        AssocKind::Right => {
                            arow.insert(la, ParseAction::Shift(shift_dst));
                        }
                        AssocKind::NonAssoc => {
                            arow.remove(&la);
                        }
                    },
                }
            } else {
                *sr_conflicts = sr_conflicts.saturating_add(1);
            }
        }
        ParseAction::Reduce(prev_r) => {
            *rr_conflicts = rr_conflicts.saturating_add(1);
            arow.insert(la, ParseAction::Reduce(prev_r.min(rule_idx)));
        }
        ParseAction::Accept => {}
    }
}

/// Determines the precedence `(level, AssocKind)` of augmented rule `rule_idx` via `%prec` or its rightmost terminal.
///
/// # Arguments
/// * `rule_idx` - Augmented rule index.
/// * `spec` - [`YaccSpec`].
/// * `g` - [`GrammarTables`].
///
/// # Returns
/// `Some((level, assoc))` if defined.
fn rule_precedence(
    rule_idx: usize,
    spec: &YaccSpec,
    g: &GrammarTables,
) -> Option<(usize, AssocKind)> {
    let uidx = g.aug_rules.get(rule_idx)?.user_idx?;
    let urule = spec.rules.get(uidx)?;
    if let Some(ptok) = &urule.prec_token {
        return g.prec_map.get(ptok).copied();
    }
    urule
        .rhs
        .iter()
        .rev()
        .find(|s| g.term_ids.contains_key(*s))
        .and_then(|t| g.prec_map.get(t).copied())
}

/// Validates grammar symbols (registering reserved `"$end"` = `0` and `"error"` = `1`) and computes `NULLABLE` and `FIRST`.
///
/// # Arguments
/// * `mly_path` - `.mly` path for error diagnostics.
/// * `spec` - [`YaccSpec`].
///
/// # Returns
/// Populated [`GrammarTables`].
///
/// # Errors
/// Returns [`olang_error::OlangError::ToolGeneration`] if any RHS symbol is neither a `%token`, `error`, nor a defined nonterminal.
fn build_grammar_tables(mly_path: &Path, spec: &YaccSpec) -> OlangResult<GrammarTables> {
    let mut term_ids = BTreeMap::new();
    let mut term_names = vec![String::from("$end"), String::from("error")];
    term_ids.insert(String::from("$end"), END_TERM_ID);
    term_ids.insert(String::from("error"), ERROR_TERM_ID);
    for t in &spec.tokens {
        if !term_ids.contains_key(&t.name) {
            let id = term_names.len();
            term_ids.insert(t.name.clone(), id);
            term_names.push(t.name.clone());
        }
    }

    let mut nonterms = BTreeSet::new();
    let mut aug_rules = Vec::new();
    for (sidx, st) in spec.starts.iter().enumerate() {
        let sname = format!("__start_{sidx}");
        nonterms.insert(sname.clone());
        aug_rules.push(AugRule {
            lhs: sname,
            rhs: vec![st.clone()],
            user_idx: None,
        });
    }
    for r in &spec.rules {
        nonterms.insert(r.lhs.clone());
    }
    for (uidx, r) in spec.rules.iter().enumerate() {
        for sym in &r.rhs {
            if !term_ids.contains_key(sym) && !nonterms.contains(sym) {
                return Err(yacc_err(
                    mly_path,
                    r.action_line,
                    1,
                    format!("undeclared symbol '{sym}' in production for '{}'", r.lhs),
                ));
            }
        }
        aug_rules.push(AugRule {
            lhs: r.lhs.clone(),
            rhs: r.rhs.clone(),
            user_idx: Some(uidx),
        });
    }

    let mut prec_map = BTreeMap::new();
    for (idx, (assoc, toks)) in spec.precedences.iter().enumerate() {
        let lvl = idx.saturating_add(1);
        for tk in toks {
            prec_map.insert(tk.clone(), (lvl, *assoc));
        }
    }

    let (nullable, first) = compute_nullable_and_first(&aug_rules, &term_ids, &nonterms);
    Ok(GrammarTables {
        aug_rules,
        term_ids,
        term_names,
        nonterms,
        nullable,
        first,
        prec_map,
    })
}

/// Fixed-point computation of `NULLABLE` nonterminals and `FIRST` terminal sets.
///
/// # Arguments
/// * `aug_rules` - Augmented rule slice.
/// * `term_ids` - Terminal symbol IDs.
/// * `nonterms` - Nonterminal names.
///
/// # Returns
/// `(nullable_set, first_map)`.
fn compute_nullable_and_first(
    aug_rules: &[AugRule],
    term_ids: &BTreeMap<String, usize>,
    nonterms: &BTreeSet<String>,
) -> (BTreeSet<String>, BTreeMap<String, BTreeSet<usize>>) {
    let mut nullable = BTreeSet::new();
    let mut changed = true;
    while changed {
        changed = false;
        for r in aug_rules {
            if r.rhs.iter().all(|s| nullable.contains(s)) && nullable.insert(r.lhs.clone()) {
                changed = true;
            }
        }
    }

    let mut first: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    for (tname, &tid) in term_ids {
        first.insert(tname.clone(), BTreeSet::from([tid]));
    }
    for nt in nonterms {
        first.entry(nt.clone()).or_default();
    }

    let mut fchanged = true;
    while fchanged {
        fchanged = false;
        for r in aug_rules {
            let mut add_set = BTreeSet::new();
            for sym in &r.rhs {
                let _ = first.get(sym).map(|sfirst| {
                    add_set.extend(sfirst.iter().copied());
                });
                if !nullable.contains(sym) {
                    break;
                }
            }
            let _ = first.get_mut(&r.lhs).map(|lhs_first| {
                let prev_len = lhs_first.len();
                lhs_first.extend(add_set);
                if lhs_first.len() > prev_len {
                    fchanged = true;
                }
            });
        }
    }
    (nullable, first)
}

/// Builds LALR(1) states (`0..starts.len()` are initial states seeded strictly with `{$end}`) by merging LR(0) cores.
///
/// # Arguments
/// * `g` - [`GrammarTables`].
///
/// # Returns
/// `(lalr_states, transitions)`.
fn build_merged_lalr_states(g: &GrammarTables) -> (Vec<LalrState>, TransitionMap) {
    let end_only_lookahead = BTreeSet::from([END_TERM_ID]);
    let mut states: Vec<LalrState> = Vec::new();
    let mut core_to_id: BTreeMap<BTreeSet<Lr0Item>, usize> = BTreeMap::new();
    let mut transitions: TransitionMap = BTreeMap::new();

    for (ridx, arule) in g.aug_rules.iter().enumerate() {
        if arule.user_idx.is_none() {
            let mut seed = LalrState::new();
            seed.insert(
                Lr0Item {
                    rule_idx: ridx,
                    dot: 0,
                },
                end_only_lookahead.clone(),
            );
            let closed = lr1_closure(&seed, g);
            let core: BTreeSet<Lr0Item> = closed.keys().copied().collect();
            let sid = states.len();
            core_to_id.insert(core, sid);
            states.push(closed);
        }
    }

    let mut worklist: Vec<usize> = (0..states.len()).collect();
    while let Some(sid) = worklist.pop() {
        let cur_state = states.get(sid).cloned().unwrap_or_default();
        let mut next_syms = BTreeSet::new();
        for item in cur_state.keys() {
            if let Some(sym) = g
                .aug_rules
                .get(item.rule_idx)
                .and_then(|r| r.rhs.get(item.dot))
            {
                next_syms.insert(sym.clone());
            }
        }
        for sym in next_syms {
            let goto_st = lr1_goto(&cur_state, &sym, g);
            let core: BTreeSet<Lr0Item> = goto_st.keys().copied().collect();
            let target_id = if let Some(&existing_id) = core_to_id.get(&core) {
                let mut grew = false;
                let _ = states.get_mut(existing_id).map(|target_st| {
                    for (it, las) in goto_st {
                        let entry = target_st.entry(it).or_default();
                        let before = entry.len();
                        entry.extend(las);
                        if entry.len() > before {
                            grew = true;
                        }
                    }
                });
                if grew && !worklist.contains(&existing_id) {
                    worklist.push(existing_id);
                }
                existing_id
            } else {
                let new_id = states.len();
                core_to_id.insert(core, new_id);
                states.push(goto_st);
                worklist.push(new_id);
                new_id
            };
            transitions.insert((sid, sym), target_id);
        }
    }
    (states, transitions)
}

/// Computes the LR(1) item-set closure of `seed`.
///
/// # Arguments
/// * `seed` - Kernel LR(1) items.
/// * `g` - [`GrammarTables`].
///
/// # Returns
/// Closed [`LalrState`].
fn lr1_closure(seed: &LalrState, g: &GrammarTables) -> LalrState {
    let mut closed = seed.clone();
    let mut changed = true;
    while changed {
        changed = false;
        let snapshot: Vec<(Lr0Item, BTreeSet<usize>)> =
            closed.iter().map(|(&k, v)| (k, v.clone())).collect();
        for (item, las) in snapshot {
            let Some((arule, next_sym)) = g
                .aug_rules
                .get(item.rule_idx)
                .and_then(|r| r.rhs.get(item.dot).map(|s| (r, s)))
            else {
                continue;
            };
            if !g.nonterms.contains(next_sym) {
                continue;
            }
            let tail = arule.rhs.get(item.dot.saturating_add(1)..).unwrap_or(&[]);
            let follow_las = first_of_sequence_with_lookahead(tail, &las, g);
            for (cand_idx, cand_rule) in g.aug_rules.iter().enumerate() {
                if &cand_rule.lhs == next_sym {
                    let entry = closed
                        .entry(Lr0Item {
                            rule_idx: cand_idx,
                            dot: 0,
                        })
                        .or_default();
                    let prev = entry.len();
                    entry.extend(follow_las.iter().copied());
                    if entry.len() > prev {
                        changed = true;
                    }
                }
            }
        }
    }
    closed
}

/// Computes `FIRST(beta ++ lookaheads)`.
///
/// # Arguments
/// * `beta` - Trailing symbol slice after a nonterminal.
/// * `lookaheads` - Inherited lookahead terminal IDs.
/// * `g` - [`GrammarTables`].
///
/// # Returns
/// Lookahead terminal ID set.
fn first_of_sequence_with_lookahead(
    beta: &[String],
    lookaheads: &BTreeSet<usize>,
    g: &GrammarTables,
) -> BTreeSet<usize> {
    let mut out = BTreeSet::new();
    for sym in beta {
        let _ = g.first.get(sym).map(|f| out.extend(f.iter().copied()));
        if !g.nullable.contains(sym) {
            return out;
        }
    }
    out.extend(lookaheads.iter().copied());
    out
}

/// Computes `GOTO(state, sym)` closed over LR(1) items.
///
/// # Arguments
/// * `state` - Source [`LalrState`].
/// * `sym` - Transition symbol.
/// * `g` - [`GrammarTables`].
///
/// # Returns
/// Target [`LalrState`].
fn lr1_goto(state: &LalrState, sym: &str, g: &GrammarTables) -> LalrState {
    let mut kernel = LalrState::new();
    for (item, las) in state {
        if g.aug_rules
            .get(item.rule_idx)
            .and_then(|r| r.rhs.get(item.dot))
            .is_some_and(|s| s == sym)
        {
            let advanced = Lr0Item {
                rule_idx: item.rule_idx,
                dot: item.dot.saturating_add(1),
            };
            kernel
                .entry(advanced)
                .or_default()
                .extend(las.iter().copied());
        }
    }
    lr1_closure(&kernel, g)
}

/// Renders the `.mli` interface signature for `spec` (wrapping in `module Make (...) : sig ... end` when parameterized).
///
/// # Arguments
/// * `spec` - [`YaccSpec`].
///
/// # Returns
/// Valid OCaml `.mli` text.
fn render_yacc_mli(spec: &YaccSpec) -> String {
    let mut out = String::from("(* Generated by olang-yacc *)\n");
    if !spec.parameters.is_empty() {
        out.push_str("module Make");
        for param in &spec.parameters {
            let _ = write!(out, " ({param})");
        }
        out.push_str(" : sig\n");
    }
    out.push_str("type token =\n");
    for t in &spec.tokens {
        if let Some(ty) = &t.payload_ty {
            let _ = writeln!(out, "  | {} of ({ty})", t.name);
        } else {
            let _ = writeln!(out, "  | {}", t.name);
        }
    }
    out.push_str("\nexception Error\nexception Parse_error\n\n");
    for st in &spec.starts {
        let ret_ty = spec.symbol_types.get(st).map_or("unit", String::as_str);
        let _ = writeln!(
            out,
            "val {st} : (Lexing.lexbuf -> token) -> Lexing.lexbuf -> {ret_ty}"
        );
    }
    if !spec.parameters.is_empty() {
        out.push_str("end\n");
    }
    out
}

/// Renders the complete `.ml` LALR(1) parser implementation for `spec`.
///
/// # Arguments
/// * `mly_path` - `.mly` path for `#line` directives.
/// * `spec` - [`YaccSpec`].
/// * `g` - [`GrammarTables`].
/// * `action_table` - Per-state action table.
/// * `goto_table` - Per-state nonterminal goto table.
///
/// # Returns
/// Valid OCaml `.ml` implementation source string.
fn render_yacc_ml(
    mly_path: &Path,
    spec: &YaccSpec,
    g: &GrammarTables,
    action_table: &[BTreeMap<usize, ParseAction>],
    goto_table: &[BTreeMap<String, usize>],
) -> String {
    let file_str = mly_path
        .display()
        .to_string()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let mut out = String::from("(* Generated by olang-yacc *)\n");
    if !spec.parameters.is_empty() {
        out.push_str("module Make");
        for param in &spec.parameters {
            let _ = write!(out, " ({param})");
        }
        out.push_str(" = struct\n");
    }
    emit_yacc_parsing_position_preamble(&mut out);
    if let Some((hline, hcode)) = &spec.header {
        let _ = writeln!(out, "# {hline} \"{file_str}\"\n{hcode}");
    }
    out.push_str("type token =\n");
    for t in &spec.tokens {
        if let Some(ty) = &t.payload_ty {
            let _ = writeln!(out, "  | {} of ({ty})", t.name);
        } else {
            let _ = writeln!(out, "  | {}", t.name);
        }
    }
    out.push_str(
        "\nexception Error = Parsing.Parse_error\n\
         exception Parse_error = Parsing.Parse_error\n\
         type __yy_obj\n\
         external __yy_box : 'a -> __yy_obj = \"%identity\"\n\
         external __yy_unbox : __yy_obj -> 'a = \"%identity\"\n\n\
         let __yy_token_info (__t : token) : int * __yy_obj =\n  \
         match __t with\n",
    );
    for t in &spec.tokens {
        let tid = g.term_ids.get(&t.name).copied().unwrap_or(2);
        if t.payload_ty.is_some() {
            let _ = writeln!(out, "  | {} __v -> ({tid}, __yy_box __v)", t.name);
        } else {
            let _ = writeln!(out, "  | {} -> ({tid}, __yy_box ())", t.name);
        }
    }
    emit_yacc_tables_and_driver(&mut out, &file_str, spec, g, action_table, goto_table);
    if let Some((tline, tcode)) = &spec.trailer {
        let _ = writeln!(out, "# {tline} \"{file_str}\"\n{tcode}");
    }
    if !spec.parameters.is_empty() {
        out.push_str("end\n");
    }
    out
}

/// Emits active reduction position registers and the local `Parsing` module shadow providing exact positions and `yyclearin`.
///
/// # Arguments
/// * `out` - Destination OCaml code buffer.
fn emit_yacc_parsing_position_preamble(out: &mut String) {
    out.push_str(
        "let __yy_cur_lhs_start : Lexing.position ref = ref Lexing.dummy_pos\n\
         let __yy_cur_lhs_end : Lexing.position ref = ref Lexing.dummy_pos\n\
         let __yy_cur_rhs_starts : Lexing.position array ref = ref [||]\n\
         let __yy_cur_rhs_ends : Lexing.position array ref = ref [||]\n\
         let __yy_clear_lookahead : bool ref = ref false\n\n\
         module Parsing = struct\n  \
         include Parsing\n  \
         let symbol_start_pos () : Lexing.position = !__yy_cur_lhs_start\n  \
         let symbol_end_pos () : Lexing.position = !__yy_cur_lhs_end\n  \
         let rhs_start_pos (n : int) : Lexing.position =\n    \
         let arr = !__yy_cur_rhs_starts in\n    \
         if n < 1 || n > Array.length arr then Lexing.dummy_pos else Array.get arr (n - 1)\n  \
         let rhs_end_pos (n : int) : Lexing.position =\n    \
         let arr = !__yy_cur_rhs_ends in\n    \
         if n < 1 || n > Array.length arr then Lexing.dummy_pos else Array.get arr (n - 1)\n  \
         let symbol_start () : int = (!__yy_cur_lhs_start).Lexing.pos_cnum\n  \
         let symbol_end () : int = (!__yy_cur_lhs_end).Lexing.pos_cnum\n  \
         let rhs_start (n : int) : int = (rhs_start_pos n).Lexing.pos_cnum\n  \
         let rhs_end (n : int) : int = (rhs_end_pos n).Lexing.pos_cnum\n  \
         let yyclearin () : unit = __yy_clear_lookahead := true\n\
         end\n\n",
    );
}

/// Appends the LALR(1) action/goto/reduction helpers and `%start` entrypoints to `out`.
///
/// # Arguments
/// * `out` - Destination OCaml buffer.
/// * `file_str` - Escaped `.mly` filename.
/// * `spec` - [`YaccSpec`].
/// * `g` - [`GrammarTables`].
/// * `action_table` - Action table.
/// * `goto_table` - Goto table.
fn emit_yacc_tables_and_driver(
    out: &mut String,
    file_str: &str,
    spec: &YaccSpec,
    g: &GrammarTables,
    action_table: &[BTreeMap<usize, ParseAction>],
    goto_table: &[BTreeMap<String, usize>],
) {
    let mut nt_ids = BTreeMap::new();
    for (idx, nt) in g.nonterms.iter().enumerate() {
        nt_ids.insert(nt.clone(), idx);
    }

    out.push_str("\nlet __yy_is_immediate_accept (__st : int) : bool =\n  match __st with\n");
    for (sid, row) in action_table.iter().enumerate() {
        let has_accept = row.values().any(|&a| a == ParseAction::Accept);
        let has_shift = row.values().any(|a| matches!(a, ParseAction::Shift(_)));
        if has_accept && !has_shift {
            let _ = writeln!(out, "  | {sid} -> true");
        }
    }
    out.push_str("  | _ -> false\n\n");

    // States whose sole valid action is an `$end` (`0`) reduction (reduces without reading past EOF).
    out.push_str("let __yy_default_end_reduce (__st : int) : int =\n  match __st with\n");
    for (sid, row) in action_table.iter().enumerate() {
        if row.len() == 1
            && let Some(&ParseAction::Reduce(ridx)) = row.get(&END_TERM_ID)
        {
            let _ = writeln!(out, "  | {sid} -> -{}", ridx.saturating_add(1));
        }
    }
    out.push_str("  | _ -> 0\n\n");

    // Action lookup: `0` = error, `1` = accept, `2 + dst` = shift, `-(rule_idx + 1)` = reduce.
    out.push_str(
        "let __yy_action (__st : int) (__tok : int) : int =\n  match (__st, __tok) with\n",
    );
    for (sid, row) in action_table.iter().enumerate() {
        for (&tid, &act) in row {
            let code = match act {
                ParseAction::Accept => String::from("1"),
                ParseAction::Shift(dst) => format!("{}", dst.saturating_add(2)),
                ParseAction::Reduce(ridx) => format!("-{}", ridx.saturating_add(1)),
            };
            let _ = writeln!(out, "  | ({sid}, {tid}) -> {code}");
        }
    }
    out.push_str("  | _ -> 0\n\n");

    out.push_str("let __yy_goto (__st : int) (__nt : int) : int =\n  match (__st, __nt) with\n");
    for (sid, grow) in goto_table.iter().enumerate() {
        for (nt_name, &dst) in grow {
            let nt_id = nt_ids.get(nt_name).copied().unwrap_or(0);
            let _ = writeln!(out, "  | ({sid}, {nt_id}) -> {dst}");
        }
    }
    out.push_str("  | _ -> 0\n\n");

    emit_yacc_reduce_fn(out, file_str, spec, g, &nt_ids);
    emit_yacc_driver_and_starts(out, spec);
}

/// Emits `__yy_prep_positions` and `__yy_reduce` evaluating semantic actions with `#line` directives.
///
/// # Arguments
/// * `out` - Destination OCaml buffer.
/// * `file_str` - Escaped `.mly` filename.
/// * `spec` - [`YaccSpec`].
/// * `g` - [`GrammarTables`].
/// * `nt_ids` - Nonterminal integer ID map.
fn emit_yacc_reduce_fn(
    out: &mut String,
    file_str: &str,
    spec: &YaccSpec,
    g: &GrammarTables,
    nt_ids: &BTreeMap<String, usize>,
) {
    out.push_str(
        "let rec __yy_drop (n : int) (xs : 'a list) : 'a list =\n  \
         if n <= 0 then xs else match xs with _ :: tl -> __yy_drop (n - 1) tl | [] -> []\n\n\
         let rec __yy_nth (xs : 'a list) (i : int) : 'a =\n  \
         match xs with h :: tl -> if i <= 0 then h else __yy_nth tl (i - 1) | [] -> raise Error\n\n\
         let __yy_prep_positions (__m : int) (__pstack : (Lexing.position * Lexing.position) list) (__cur_p : Lexing.position) : Lexing.position * Lexing.position =\n  \
         if __m <= 0 then begin\n    \
         let __ep = match __pstack with (_, ep) :: _ -> ep | [] -> __cur_p in\n    \
         __yy_cur_lhs_start := __ep;\n    \
         __yy_cur_lhs_end := __ep;\n    \
         __yy_cur_rhs_starts := [||];\n    \
         __yy_cur_rhs_ends := [||];\n    \
         (__ep, __ep)\n  \
         end else begin\n    \
         let __sp_arr = Array.make __m Lexing.dummy_pos in\n    \
         let __ep_arr = Array.make __m Lexing.dummy_pos in\n    \
         let rec __fill (__idx : int) (__ps : (Lexing.position * Lexing.position) list) : unit =\n      \
         if __idx >= 0 then\n        \
         match __ps with\n        \
         | (sp, ep) :: tl ->\n          \
         Array.set __sp_arr __idx sp;\n          \
         Array.set __ep_arr __idx ep;\n          \
         __fill (__idx - 1) tl\n        \
         | [] -> ()\n    \
         in\n    \
         __fill (__m - 1) __pstack;\n    \
         let __lhs_s = Array.get __sp_arr 0 in\n    \
         let __lhs_e = Array.get __ep_arr (__m - 1) in\n    \
         __yy_cur_lhs_start := __lhs_s;\n    \
         __yy_cur_lhs_end := __lhs_e;\n    \
         __yy_cur_rhs_starts := __sp_arr;\n    \
         __yy_cur_rhs_ends := __ep_arr;\n    \
         (__lhs_s, __lhs_e)\n  \
         end\n\n\
         let __yy_reduce (__rule : int) (__vstack : __yy_obj list) (__pstack : (Lexing.position * Lexing.position) list) (__cur_p : Lexing.position) : int * int * __yy_obj * (Lexing.position * Lexing.position) =\n  \
         match __rule with\n",
    );
    let token_types: BTreeMap<&str, Option<&str>> = spec
        .tokens
        .iter()
        .map(|t| (t.name.as_str(), t.payload_ty.as_deref()))
        .collect();

    for (ridx, arule) in g.aug_rules.iter().enumerate() {
        let Some(urule) = arule.user_idx.and_then(|u| spec.rules.get(u)) else {
            continue;
        };
        let nt_id = nt_ids.get(&urule.lhs).copied().unwrap_or(0);
        let m = urule.rhs.len();
        let (rewritten, used_indices) = rewrite_action_dollars(&urule.action_code, m);
        let _ = writeln!(out, "  | {ridx} ->");
        let _ = writeln!(
            out,
            "    let __lhs_loc = __yy_prep_positions {m} __pstack __cur_p in"
        );
        for (pos, sym) in urule.rhs.iter().enumerate() {
            let one_based = pos.saturating_add(1);
            if !used_indices.contains(&one_based) {
                continue;
            }
            let stack_depth = m.saturating_sub(one_based);
            let known_ty = token_types
                .get(sym.as_str())
                .copied()
                .flatten()
                .or_else(|| spec.symbol_types.get(sym).map(String::as_str));
            if let Some(ty_annot) = known_ty {
                let _ = writeln!(
                    out,
                    "    let __yy_{one_based} : ({ty_annot}) = __yy_unbox (__yy_nth __vstack {stack_depth}) in"
                );
            } else {
                let _ = writeln!(
                    out,
                    "    let __yy_{one_based} = __yy_unbox (__yy_nth __vstack {stack_depth}) in"
                );
            }
        }
        let _ = writeln!(out, "# {} \"{file_str}\"", urule.action_line);
        if let Some(lhs_ty) = spec.symbol_types.get(&urule.lhs) {
            let _ = writeln!(out, "    let __res : ({lhs_ty}) = ({rewritten}) in");
        } else {
            let _ = writeln!(out, "    let __res = ({rewritten}) in");
        }
        let _ = writeln!(out, "    ({nt_id}, {m}, __yy_box __res, __lhs_loc)");
    }
    out.push_str("  | _ -> raise Error\n\n");
}

/// Emits the shift-reduce-recover stack loop `__yy_run` and public `%start` entrypoints.
///
/// # Arguments
/// * `out` - Destination OCaml buffer.
/// * `spec` - [`YaccSpec`].
fn emit_yacc_driver_and_starts(out: &mut String, spec: &YaccSpec) {
    out.push_str(
        "let __yy_run (__init_state : int) (lexfun : Lexing.lexbuf -> token) (lexbuf : Lexing.lexbuf) : __yy_obj =\n  \
         let __read_tok () : int * __yy_obj * Lexing.position * Lexing.position =\n    \
         let (__id, __v) = __yy_token_info (lexfun lexbuf) in\n    \
         (__id, __v, lexbuf.Lexing.lex_start_p, lexbuf.Lexing.lex_curr_p)\n  \
         in\n  \
         let rec __loop (__sstack : int list) (__vstack : __yy_obj list) (__pstack : (Lexing.position * Lexing.position) list) (__look : (int * __yy_obj * Lexing.position * Lexing.position) option) : __yy_obj =\n    \
         let __st = match __sstack with h :: _ -> h | [] -> raise Error in\n    \
         if __yy_is_immediate_accept __st then\n      \
         match __vstack with v :: _ -> v | [] -> __yy_box ()\n    \
         else\n      \
         let __def_red = match __look with None -> __yy_default_end_reduce __st | Some _ -> 0 in\n      \
         if __def_red < 0 then\n        \
         __apply_reduce ((-__def_red) - 1) __sstack __vstack __pstack None\n      \
         else begin\n        \
         let (__tok_id, __tok_val, __tok_sp, __tok_ep) = match __look with\n          \
         | Some quad -> quad\n          \
         | None -> __read_tok ()\n        \
         in\n        \
         let __act = __yy_action __st __tok_id in\n        \
         if __act = 1 then\n          \
         match __vstack with v :: _ -> v | [] -> __yy_box ()\n        \
         else if __act >= 2 then\n          \
         let __next_st = __act - 2 in\n          \
         __loop (__next_st :: __sstack) (__tok_val :: __vstack) ((__tok_sp, __tok_ep) :: __pstack) None\n        \
         else if __act < 0 then\n          \
         __apply_reduce ((-__act) - 1) __sstack __vstack __pstack (Some (__tok_id, __tok_val, __tok_sp, __tok_ep))\n        \
         else\n          \
         __recover __sstack __vstack __pstack (__tok_id, __tok_val, __tok_sp, __tok_ep)\n      \
         end\n  \
         and __apply_reduce (__rule : int) (__sstack : int list) (__vstack : __yy_obj list) (__pstack : (Lexing.position * Lexing.position) list) (__saved_look : (int * __yy_obj * Lexing.position * Lexing.position) option) : __yy_obj =\n    \
         __yy_clear_lookahead := false;\n    \
         let (__nt, __len, __sem, __lhs_loc) = __yy_reduce __rule __vstack __pstack lexbuf.Lexing.lex_curr_p in\n    \
         let __next_look = if !__yy_clear_lookahead then (__yy_clear_lookahead := false; None) else __saved_look in\n    \
         let __sstack' = __yy_drop __len __sstack in\n    \
         let __vstack' = __yy_drop __len __vstack in\n    \
         let __pstack' = __yy_drop __len __pstack in\n    \
         let __top_st = match __sstack' with h :: _ -> h | [] -> raise Error in\n    \
         let __goto_st = __yy_goto __top_st __nt in\n    \
         __loop (__goto_st :: __sstack') (__sem :: __vstack') (__lhs_loc :: __pstack') __next_look\n  \
         and __recover (__sstack : int list) (__vstack : __yy_obj list) (__pstack : (Lexing.position * Lexing.position) list) (__err_look : int * __yy_obj * Lexing.position * Lexing.position) : __yy_obj =\n    \
         let (_, _, __esp, __eep) = __err_look in\n    \
         match __sstack with\n    \
         | [] -> raise Error\n    \
         | __top :: __stl ->\n      \
         let __eact = __yy_action __top 1 in\n      \
         if __eact >= 2 then\n        \
         let __err_dst = __eact - 2 in\n        \
         __discard_until_valid __err_dst (__err_dst :: __sstack) ((__yy_box ()) :: __vstack) ((__esp, __eep) :: __pstack) __err_look\n      \
         else\n        \
         __recover __stl (__yy_drop 1 __vstack) (__yy_drop 1 __pstack) __err_look\n  \
         and __discard_until_valid (__err_dst : int) (__sstack : int list) (__vstack : __yy_obj list) (__pstack : (Lexing.position * Lexing.position) list) (__cand : int * __yy_obj * Lexing.position * Lexing.position) : __yy_obj =\n    \
         if __yy_is_immediate_accept __err_dst || __yy_default_end_reduce __err_dst < 0 then\n      \
         __loop __sstack __vstack __pstack None\n    \
         else\n      \
         let (__cid, _, _, _) = __cand in\n      \
         if __yy_action __err_dst __cid <> 0 then\n        \
         __loop __sstack __vstack __pstack (Some __cand)\n      \
         else begin\n        \
         let __prev_ofs = lexbuf.Lexing.lex_abs_pos + lexbuf.Lexing.lex_curr_pos in\n        \
         let __nxt = __read_tok () in\n        \
         let (__nid, _, _, _) = __nxt in\n        \
         let __new_ofs = lexbuf.Lexing.lex_abs_pos + lexbuf.Lexing.lex_curr_pos in\n        \
         if __yy_action __err_dst __nid <> 0 then\n          \
         __loop __sstack __vstack __pstack (Some __nxt)\n        \
         else if __new_ofs <= __prev_ofs && __nid = __cid then\n          \
         raise Error\n        \
         else\n          \
         __discard_until_valid __err_dst __sstack __vstack __pstack __nxt\n      \
         end\n  \
         in\n  \
         __loop [__init_state] [] [] None\n\n",
    );
    for (sidx, st) in spec.starts.iter().enumerate() {
        let ret_ty = spec.symbol_types.get(st).map_or("unit", String::as_str);
        let _ = writeln!(
            out,
            "let {st} (lexfun : Lexing.lexbuf -> token) (lexbuf : Lexing.lexbuf) : {ret_ty} =\n  \
             __yy_unbox (__yy_run {sidx} lexfun lexbuf)"
        );
    }
}

/// Rewrites `$1..$max_n`, `$startpos`, `$endpos`, and `$loc` markers into OCaml runtime expressions.
///
/// # Arguments
/// * `action_code` - Canonical semantic action string.
/// * `max_n` - RHS symbol count.
///
/// # Returns
/// `(rewritten_ocaml_expr, used_1_based_value_indices)`.
fn rewrite_action_dollars(action_code: &str, max_n: usize) -> (String, BTreeSet<usize>) {
    let mut used = BTreeSet::new();
    let rewritten = transform_dollar_tokens(action_code, &mut |tok| match tok {
        DollarTok::Val(n) => {
            if n <= max_n {
                used.insert(n);
                format!("__yy_{n}")
            } else {
                format!("${n}")
            }
        }
        DollarTok::StartPos(None) => String::from("(Parsing.symbol_start_pos ())"),
        DollarTok::EndPos(None) => String::from("(Parsing.symbol_end_pos ())"),
        DollarTok::Loc(None) => {
            String::from("(Parsing.symbol_start_pos (), Parsing.symbol_end_pos ())")
        }
        DollarTok::StartPos(Some(n)) => format!("(Parsing.rhs_start_pos {n})"),
        DollarTok::EndPos(Some(n)) => format!("(Parsing.rhs_end_pos {n})"),
        DollarTok::Loc(Some(n)) => {
            format!("(Parsing.rhs_start_pos {n}, Parsing.rhs_end_pos {n})")
        }
    });
    (rewritten, used)
}

/// Renders the human-readable `.output` LALR(1) automaton state and conflict report.
///
/// # Arguments
/// * `spec` - [`YaccSpec`].
/// * `g` - [`GrammarTables`].
/// * `states` - Closed [`LalrState`] table.
/// * `action_table` - Action table.
/// * `goto_table` - Goto table.
/// * `sr_conflicts` - Shift/reduce conflict count.
/// * `rr_conflicts` - Reduce/reduce conflict count.
///
/// # Returns
/// Formatted `.output` report string.
fn render_yacc_report(
    spec: &YaccSpec,
    g: &GrammarTables,
    states: &[LalrState],
    action_table: &[BTreeMap<usize, ParseAction>],
    goto_table: &[BTreeMap<String, usize>],
    sr_conflicts: usize,
    rr_conflicts: usize,
) -> String {
    let mut out = String::new();
    if sr_conflicts > 0 || rr_conflicts > 0 {
        let _ = writeln!(
            out,
            "Conflicts: {sr_conflicts} shift/reduce, {rr_conflicts} reduce/reduce\n"
        );
    }
    for (ridx, r) in g.aug_rules.iter().enumerate() {
        let rhs_s = if r.rhs.is_empty() {
            String::from("/* empty */")
        } else {
            r.rhs.join(" ")
        };
        let _ = writeln!(out, "Rule {ridx}: {} -> {rhs_s}", r.lhs);
    }
    let _ = writeln!(
        out,
        "\nTerminals ({}), Nonterminals ({}), States ({})\n",
        spec.tokens.len(),
        g.nonterms.len(),
        states.len()
    );
    for (sid, items) in states.iter().enumerate() {
        let _ = writeln!(out, "State {sid}:");
        for item in items.keys() {
            let _ = g.aug_rules.get(item.rule_idx).map(|r| {
                let pre = r.rhs.get(..item.dot).unwrap_or(&[]).join(" ");
                let post = r.rhs.get(item.dot..).unwrap_or(&[]).join(" ");
                let _ = writeln!(out, "  {} : {pre} . {post}", r.lhs);
            });
        }
        let _ = action_table.get(sid).map(|arow| {
            for (&tid, &act) in arow {
                let tname = g.term_names.get(tid).map_or("?", String::as_str);
                match act {
                    ParseAction::Shift(d) => {
                        let _ = writeln!(out, "    {tname}  shift, and enter state {d}");
                    }
                    ParseAction::Reduce(r) => {
                        let _ = writeln!(out, "    {tname}  reduce using rule {r}");
                    }
                    ParseAction::Accept => {
                        let _ = writeln!(out, "    {tname}  accept");
                    }
                }
            }
        });
        let _ = goto_table.get(sid).map(|grow| {
            for (nt, &d) in grow {
                let _ = writeln!(out, "    {nt}  goto state {d}");
            }
        });
        out.push('\n');
    }
    out
}
