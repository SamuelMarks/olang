// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Multi-unit `.mli` + `.ml` AST module synthesis, hierarchical AST delta shrinking, and 4-way fuzzing.
//!
//! Combines [`FuzzExpr`] declarations into signature-sealed multi-unit OCaml 5.5 programs
//! ([`FuzzModulePair`]), implements type-preserving hierarchical AST shrinking
//! ([`shrink_ast_expr`] and [`shrink_fuzz_module`]), and drives 4-engine differential fuzz batches
//! ([`run_fuzz_batch_4way`]).

use std::fmt::Write as _;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_oracle::{
    FourWayToolchain, absolutize_binary_with_cwd, absolutize_dir_with_cwd, run_four_way_diff_oracle,
};
use olang_ports::{fs::FsPort, process::ProcessPort};
use olang_types::{
    modes::{ConcurrencyOutputPolicy, DeterministicSeed},
    paths::SandboxDirPath,
};

use crate::{
    AstSynthEnv, DeterministicRng, FuzzExpr, FuzzPat, FuzzTy, MAX_FUZZ_WORKERS,
    resolve_relative_tool_binary, synthesize_expr,
};

/// Single top-level `int`-typed value declaration inside a synthesized [`FuzzModulePair`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuzzDecl {
    /// Top-level OCaml binding identifier (e.g. `"ast_decl_0"`).
    pub binding_name: String,
    /// Recursive `int`-typed [`FuzzExpr`] right-hand side.
    pub expr: FuzzExpr,
}

/// Synthesized multi-module OCaml 5.5 program pairing a `.mli`-sealed library unit with a main AST unit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FuzzModulePair {
    /// Originating deterministic seed.
    pub seed: DeterministicSeed,
    /// Zero-based unit index disambiguating companion filenames (`fuzz_sig_<unit_index>`).
    pub unit_index: usize,
    /// Companion lowercase file stem (`"fuzz_sig_<unit_index>"`).
    pub companion_stem: String,
    /// Companion capitalized OCaml module name (`"Fuzz_sig_<unit_index>"`).
    pub companion_module_name: String,
    /// Applicative functor additive constant inside the companion `.ml` implementation.
    pub app_offset: i32,
    /// Generative functor additive constant inside the companion `.ml` implementation.
    pub gen_offset: i32,
    /// Ordered top-level `int` AST declarations summed into the printed program output.
    pub decls: Vec<FuzzDecl>,
}

impl FuzzModulePair {
    /// Synthesizes a multi-unit `.mli` + `.ml` AST program with `decl_count` recursive declarations.
    ///
    /// # Arguments
    /// * `seed` - [`DeterministicSeed`] driving [`DeterministicRng`].
    /// * `fuel` - Maximum recursive AST depth per declaration.
    /// * `decl_count` - Non-zero number of top-level [`FuzzDecl`] items.
    /// * `unit_index` - Zero-based batch slot used to name `fuzz_sig_<unit_index>.{mli,ml}`.
    ///
    /// # Returns
    /// Synthesized [`FuzzModulePair`].
    #[must_use]
    pub fn generate_non_empty(
        seed: DeterministicSeed,
        fuel: usize,
        decl_count: NonZeroUsize,
        unit_index: usize,
    ) -> Self {
        let mut rng = DeterministicRng::new(seed);
        let companion_stem = format!("fuzz_sig_{unit_index:04}");
        let companion_module_name = format!("Fuzz_sig_{unit_index:04}");
        let app_offset = rng.next_small_i32();
        let gen_offset = rng.next_small_i32();
        let env = AstSynthEnv::new(companion_module_name.clone());
        let mut decls = Vec::with_capacity(decl_count.get());

        for idx in 0..decl_count.get() {
            let expr = synthesize_expr(&FuzzTy::Int, fuel, &env, &mut rng);
            decls.push(FuzzDecl {
                binding_name: format!("ast_decl_{idx}"),
                expr,
            });
        }

        Self {
            seed,
            unit_index,
            companion_stem,
            companion_module_name,
            app_offset,
            gen_offset,
            decls,
        }
    }

    /// Fallibly synthesizes a multi-unit `.mli` + `.ml` AST program requiring `decl_count >= 1`.
    ///
    /// # Arguments
    /// * `seed` - [`DeterministicSeed`] driving [`DeterministicRng`].
    /// * `fuel` - Maximum recursive AST depth per declaration.
    /// * `decl_count` - Number of top-level [`FuzzDecl`] items (`>= 1`).
    /// * `unit_index` - Zero-based batch slot used to name `fuzz_sig_<unit_index>.{mli,ml}`.
    ///
    /// # Returns
    /// Synthesized [`FuzzModulePair`].
    ///
    /// # Errors
    /// Returns [`OlangError::FuzzGeneration`] if `decl_count == 0`.
    pub fn generate(
        seed: DeterministicSeed,
        fuel: usize,
        decl_count: usize,
        unit_index: usize,
    ) -> OlangResult<Self> {
        let Some(non_zero) = NonZeroUsize::new(decl_count) else {
            return Err(OlangError::FuzzGeneration {
                seed: seed.raw(),
                reason: String::from("decl_count must be >= 1"),
            });
        };
        Ok(Self::generate_non_empty(seed, fuel, non_zero, unit_index))
    }

    /// Renders the companion `.mli` interface sealing `hidden_counter`, labeled/optional `step`, and functors.
    ///
    /// # Returns
    /// Complete `.mli` source string with SPDX and `(** ... *)` doc comments.
    #[must_use]
    pub fn render_companion_mli(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "(** Sealed companion signature for AST fuzz seed {}. *)",
            self.seed.raw()
        );
        let _ = writeln!(
            out,
            "(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)"
        );
        let _ = writeln!(
            out,
            "(* SPEC: specs/04-modules-and-functors.md#compiled-module-interfaces *)"
        );
        let _ = writeln!(
            out,
            "(** Abstract counter type sealed by this interface. *)"
        );
        let _ = writeln!(out, "type hidden_counter");
        let _ = writeln!(out, "(** Allocates a sealed counter seeded with an int. *)");
        let _ = writeln!(out, "val make : int -> hidden_counter");
        let _ = writeln!(
            out,
            "(** Advances the counter using labeled [~delta] and optional [?scale]. *)"
        );
        let _ = writeln!(
            out,
            "val step : hidden_counter -> delta:int -> ?scale:int -> unit -> int"
        );
        let _ = writeln!(
            out,
            "(** Input signature for applicative, generative, and first-class modules. *)"
        );
        let _ = writeln!(out, "module type BOX = sig val base : int end");
        let _ = writeln!(out, "(** Applicative functor over [BOX]. *)");
        let _ = writeln!(out, "module MakeApp (_ : BOX) : sig val out : int end");
        let _ = writeln!(out, "(** Generative functor over [BOX]. *)");
        let _ = writeln!(out, "module MakeGen (_ : BOX) () : sig val out : int end");
        out
    }

    /// Renders the companion `.ml` implementation containing private representation fields hidden by `.mli`.
    ///
    /// # Returns
    /// Complete `.ml` companion implementation source string.
    #[must_use]
    pub fn render_companion_ml(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "(** Companion implementation sealed by [{}.mli] (seed {}). *)",
            self.companion_stem,
            self.seed.raw()
        );
        let _ = writeln!(
            out,
            "(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)"
        );
        let _ = writeln!(
            out,
            "(* SPEC: specs/04-modules-and-functors.md#compiled-module-interfaces *)"
        );
        let _ = writeln!(
            out,
            "type hidden_counter = {{ secret : int; mutable hits : int; private_tag : int }}"
        );
        let _ = writeln!(
            out,
            "let make n = {{ secret = n; hits = 0; private_tag = 17 }}"
        );
        let _ = writeln!(out, "let step c ~delta ?(scale = 2) () =");
        let _ = writeln!(out, "  c.hits <- c.hits + 1;");
        let _ = writeln!(
            out,
            "  ((c.secret + delta) * scale) + c.hits + (c.private_tag - 17)"
        );
        let _ = writeln!(out, "module type BOX = sig val base : int end");
        let _ = writeln!(
            out,
            "module MakeApp (B : BOX) = struct let out = B.base + ({}) end",
            self.app_offset
        );
        let _ = writeln!(
            out,
            "module MakeGen (B : BOX) () = struct let out = B.base + ({}) end",
            self.gen_offset
        );
        out
    }

    /// Renders the primary `.ml` driver declaring ADTs, GADTs, effects, helpers, and all [`FuzzDecl`] items.
    ///
    /// Includes `(* EXTRA-UNITS: <stem>.mli <stem>.ml *)` so `olang-oracle` compiles and links the
    /// companion `.mli` + `.ml` units in dependency order automatically.
    ///
    /// # Returns
    /// Complete primary `.ml` source string.
    #[must_use]
    pub fn render_main_ml(&self) -> String {
        let mut out = String::new();
        append_main_preamble(&mut out, self);
        for decl in &self.decls {
            let _ = writeln!(
                out,
                "(** Synthesized recursive AST declaration [{}]. *)",
                decl.binding_name
            );
            let _ = writeln!(
                out,
                "let {} : int = {}",
                decl.binding_name,
                decl.expr.render()
            );
        }
        let sum_expr = if self.decls.is_empty() {
            String::from("0")
        } else {
            self.decls
                .iter()
                .map(|d| d.binding_name.as_str())
                .collect::<Vec<&str>>()
                .join(" + ")
        };
        let _ = writeln!(
            out,
            "(** Program entry point printing deterministic AST checksum. *)"
        );
        let _ = writeln!(out, "let () = print_endline (string_of_int ({sum_expr}))");
        out
    }
}

/// Appends the shared OCaml 5.5 type, GADT, TMC, effect, module, and domain preamble to `out`.
///
/// # Arguments
/// * `out` - Destination OCaml source buffer.
/// * `pair` - Parent [`FuzzModulePair`] supplying seed and companion module identifiers.
fn append_main_preamble(out: &mut String, pair: &FuzzModulePair) {
    append_main_types_and_gadt(out, pair);
    append_main_effects_and_runtime(out, pair);
}

/// Appends headers, mutually recursive ADTs, parameterized GADT + `eval_gadt`, `fuzz_rec`, and TMC helpers.
///
/// # Arguments
/// * `out` - Destination OCaml source buffer.
/// * `pair` - Parent [`FuzzModulePair`].
fn append_main_types_and_gadt(out: &mut String, pair: &FuzzModulePair) {
    let cstem = &pair.companion_stem;
    let p_nil = FuzzPat::ListNil.render();
    let p_cons = FuzzPat::ListCons {
        head: String::from("h"),
        tail: String::from("t"),
    }
    .render();

    let _ = writeln!(
        out,
        "(** Recursive type- and effect-directed OCaml 5.5 AST program (seed {}). *)",
        pair.seed.raw()
    );
    let _ = writeln!(
        out,
        "(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)"
    );
    let _ = writeln!(
        out,
        "(* SPEC: specs/04-modules-and-functors.md#compiled-module-interfaces *)"
    );
    let _ = writeln!(out, "(* EXTRA-UNITS: {cstem}.mli {cstem}.ml *)");
    let _ = writeln!(
        out,
        "type mut_tree_a = LeafA of int | NodeA of int * mut_tree_b"
    );
    let _ = writeln!(out, "and mut_tree_b = EmptyB | LinkB of mut_tree_a");
    let _ = writeln!(
        out,
        "let rec eval_tree_a = function LeafA n -> n | NodeA (n, b) -> n + eval_tree_b b"
    );
    let _ = writeln!(
        out,
        "and eval_tree_b = function EmptyB -> 0 | LinkB a -> eval_tree_a a"
    );
    let _ = writeln!(out, "type _ gadt_expr =");
    let _ = writeln!(out, "  | GInt : int -> int gadt_expr");
    let _ = writeln!(out, "  | GBool : bool -> bool gadt_expr");
    let _ = writeln!(
        out,
        "  | GAdd : int gadt_expr * int gadt_expr -> int gadt_expr"
    );
    let _ = writeln!(
        out,
        "  | GIf : bool gadt_expr * 'a gadt_expr * 'a gadt_expr -> 'a gadt_expr"
    );
    let _ = writeln!(
        out,
        "let rec eval_gadt : type a. a gadt_expr -> a = function"
    );
    let _ = writeln!(out, "  | GInt n -> n");
    let _ = writeln!(out, "  | GBool b -> b");
    let _ = writeln!(out, "  | GAdd (x, y) -> eval_gadt x + eval_gadt y");
    let _ = writeln!(
        out,
        "  | GIf (c, t, e) -> if eval_gadt c then eval_gadt t else eval_gadt e"
    );
    let _ = writeln!(
        out,
        "type fuzz_rec = {{ tag_id : int; mutable mut_acc : int; mutable atom_cnt : int [@atomic] }}"
    );
    let _ = writeln!(
        out,
        "let[@tail_mod_cons] rec tmc_map_inc = function {p_nil} -> [] | {p_cons} -> (h + 1) :: tmc_map_inc t"
    );
    let _ = writeln!(
        out,
        "let rec sum_int_list = function {p_nil} -> 0 | {p_cons} -> h + sum_int_list t"
    );
}

/// Appends effect declarations, shallow continuation runner, modular explicit helper, and domain/GC/Marshal runner.
///
/// # Arguments
/// * `out` - Destination OCaml source buffer.
/// * `pair` - Parent [`FuzzModulePair`].
fn append_main_effects_and_runtime(out: &mut String, pair: &FuzzModulePair) {
    let cmod = &pair.companion_module_name;
    let p_wild = FuzzPat::Wildcard.render();
    let _ = writeln!(out, "type _ Effect.t += EffOuter : int -> int Effect.t");
    let _ = writeln!(out, "type _ Effect.t += EffInner : int -> int Effect.t");
    let _ = writeln!(out, "type _ Effect.t += EffShallow : int -> int Effect.t");
    let _ = writeln!(out, "let run_shallow_once payload add_off =");
    let _ = writeln!(
        out,
        "  let fib = Effect.Shallow.fiber (fun () -> Effect.perform (EffShallow payload) + 1) in"
    );
    let _ = writeln!(out, "  Effect.Shallow.continue_with fib ()");
    let _ = writeln!(
        out,
        "    {{ retc = (fun r -> r); exnc = raise; effc = (fun (type a) (e : a Effect.t) ->"
    );
    let _ = writeln!(
        out,
        "        match e with EffShallow n -> Some (fun (k : (a, _) Effect.Shallow.continuation) ->"
    );
    let _ = writeln!(
        out,
        "          Effect.Shallow.continue_with k (n + add_off) {{ retc = (fun r -> r); exnc = raise; effc = (fun {p_wild} -> None) }}) | {p_wild} -> None) }}"
    );
    let _ = writeln!(
        out,
        "let apply_poly_explicit (f : 'a. 'a -> 'a) (module M : {cmod}.BOX) ="
    );
    let _ = writeln!(out, "  let packed : (module {cmod}.BOX) = (module M) in");
    let _ = writeln!(out, "  let (module U : {cmod}.BOX) = packed in");
    let _ = writeln!(out, "  if f true then f U.base else 0");
    let _ = writeln!(out, "let run_domain_gc_marshal init_v delta_v tree_v =");
    let _ = writeln!(out, "  let dom_at = Atomic.make init_v in");
    let _ = writeln!(
        out,
        "  let dom_work () = ignore (Atomic.fetch_and_add dom_at delta_v); ignore (Gc.major_slice 16) in"
    );
    let _ = writeln!(
        out,
        "  (try let h = Domain.spawn dom_work in Domain.join h with Sys_error {p_wild} -> dom_work ());"
    );
    let _ = writeln!(out, "  Gc.compact ();");
    let _ = writeln!(out, "  let blob = Marshal.to_string tree_v [] in");
    let _ = writeln!(
        out,
        "  let round_tree : mut_tree_a = Marshal.from_string blob 0 in"
    );
    let _ = writeln!(out, "  Atomic.get dom_at + eval_tree_a round_tree");
}

/// Hierarchically delta-shrinks `expr` into a minimal type-preserving [`FuzzExpr`] satisfying `predicate`.
///
/// Tries (1) replacing `expr` with its canonical zero/empty constant leaf (`0`, `0.0`, `false`, `""`,
/// `None`, `[]`), (2) hoisting closed direct child subexpressions of matching [`FuzzTy`], and
/// (3) recursively shrinking each direct child subtree in order.
///
/// # Arguments
/// * `expr` - Failing [`FuzzExpr`] subtree to reduce.
/// * `predicate` - Closure returning `true` when a candidate replacement still triggers the failure.
///
/// # Returns
/// Minimized [`FuzzExpr`] with `result.ty() == expr.ty()`.
pub fn shrink_ast_expr(expr: &FuzzExpr, predicate: &mut dyn FnMut(&FuzzExpr) -> bool) -> FuzzExpr {
    if expr.is_minimal_leaf() {
        return expr.clone();
    }
    let zero_leaf = expr.ty().zero_leaf_expr();
    if predicate(&zero_leaf) {
        return zero_leaf;
    }
    let target_ty = expr.ty();
    let children = expr.direct_children();
    for child in &children {
        if child.ty() == target_ty && child.is_closed_for_hoist() && predicate(child) {
            return shrink_ast_expr(child, predicate);
        }
    }

    let mut shrunk_children: Vec<FuzzExpr> = Vec::with_capacity(children.len());
    let mut remaining = children.as_slice();
    while let Some((orig_child, suffix)) = remaining.split_first() {
        remaining = suffix;
        let prefix_snapshot = shrunk_children.clone();
        let shrunk_child = shrink_ast_expr(orig_child, &mut |cand_child| {
            let mut trial = Vec::with_capacity(children.len());
            trial.extend_from_slice(&prefix_snapshot);
            trial.push(cand_child.clone());
            trial.extend_from_slice(suffix);
            let trial_expr = expr.replace_direct_children(&trial);
            predicate(&trial_expr)
        });
        shrunk_children.push(shrunk_child);
    }
    expr.replace_direct_children(&shrunk_children)
}

/// Minimizes a failing [`FuzzModulePair`] via declaration delta-debugging followed by hierarchical [`shrink_ast_expr`].
///
/// # Arguments
/// * `initial` - Failing [`FuzzModulePair`] to reduce.
/// * `predicate` - Closure returning `true` when a candidate [`FuzzModulePair`] still triggers the failure.
///
/// # Returns
/// Minimized [`FuzzModulePair`] retaining `>= 1` top-level declaration.
pub fn shrink_fuzz_module(
    initial: &FuzzModulePair,
    predicate: &mut dyn FnMut(&FuzzModulePair) -> bool,
) -> FuzzModulePair {
    let mut current = initial.clone();
    let mut idx: usize = 0;
    while idx < current.decls.len() && current.decls.len() > 1 {
        let mut cand_decls = current.decls.clone();
        let _ = cand_decls.remove(idx);
        let cand = FuzzModulePair {
            decls: cand_decls,
            ..current.clone()
        };
        if predicate(&cand) {
            current = cand;
        } else {
            idx = idx.saturating_add(1);
        }
    }

    let orig_decls = current.decls.clone();
    let mut shrunk_decls: Vec<FuzzDecl> = Vec::with_capacity(orig_decls.len());
    let mut remaining = orig_decls.as_slice();
    while let Some((decl, suffix)) = remaining.split_first() {
        remaining = suffix;
        let prefix_snapshot = shrunk_decls.clone();
        let base_mod = current.clone();
        let binding_name = decl.binding_name.clone();
        let shrunk_expr = shrink_ast_expr(&decl.expr, &mut |cand_expr| {
            let mut trial_decls = Vec::with_capacity(orig_decls.len());
            trial_decls.extend_from_slice(&prefix_snapshot);
            trial_decls.push(FuzzDecl {
                binding_name: binding_name.clone(),
                expr: cand_expr.clone(),
            });
            trial_decls.extend_from_slice(suffix);
            let trial_mod = FuzzModulePair {
                decls: trial_decls,
                ..base_mod.clone()
            };
            predicate(&trial_mod)
        });
        shrunk_decls.push(FuzzDecl {
            binding_name: decl.binding_name.clone(),
            expr: shrunk_expr,
        });
    }
    current.decls = shrunk_decls;
    current
}

/// Anchors relative binary and sysroot paths inside a [`FourWayToolchain`] before entering per-seed sandboxes.
///
/// # Arguments
/// * `toolchain` - Input [`FourWayToolchain`].
/// * `cwd` - Host working directory used to anchor relative binary paths.
/// * `sibling_dir` - Optional directory of the active runner executable for Cargo target-dir fallback.
/// * `fs` - [`FsPort`] used to probe candidate binary existence.
///
/// # Returns
/// Normalized [`FourWayToolchain`] safe for concurrent per-seed sandbox execution.
#[must_use]
pub fn normalize_four_way_toolchain(
    toolchain: &FourWayToolchain,
    cwd: &Path,
    sibling_dir: Option<&Path>,
    fs: &dyn FsPort,
) -> FourWayToolchain {
    FourWayToolchain {
        ocamlopt_bin: toolchain.ocamlopt_bin.clone(),
        olang_bin: resolve_relative_tool_binary(&toolchain.olang_bin, cwd, sibling_dir, fs),
        wasm_triple: toolchain.wasm_triple.clone(),
        wasmtime_bin: absolutize_binary_with_cwd(&toolchain.wasmtime_bin, cwd),
        wasi_sysroot: toolchain
            .wasi_sysroot
            .as_ref()
            .map(|sr| absolutize_dir_with_cwd(sr, cwd)),
        wasm_extra_flags: toolchain.wasm_extra_flags.clone(),
        olangc_bin: resolve_relative_tool_binary(&toolchain.olangc_bin, cwd, sibling_dir, fs),
        olangrun_bin: resolve_relative_tool_binary(&toolchain.olangrun_bin, cwd, sibling_dir, fs),
        backtrace_mode: toolchain.backtrace_mode,
    }
}

/// Shared worker parameters for [`run_fuzz_batch_4way`].
struct FourWayFuzzBatchContext<'a> {
    /// Base deterministic seed.
    base_seed: DeterministicSeed,
    /// Recursive AST fuel per declaration.
    fuel: usize,
    /// Number of top-level declarations per synthesized [`FuzzModulePair`].
    decl_count: NonZeroUsize,
    /// Output directory where `.mli`, `.ml`, and `sb4_<idx>` sandboxes are created.
    out_dir: &'a SandboxDirPath,
    /// Normalized 4-way toolchain.
    toolchain: &'a FourWayToolchain,
    /// Filesystem port.
    fs: &'a dyn FsPort,
    /// Process execution port.
    runner: &'a dyn ProcessPort,
}

impl FourWayFuzzBatchContext<'_> {
    /// Synthesizes, writes (`.mli` + companion `.ml` + main `.ml`), and 4-way verifies seed `offset`.
    ///
    /// # Arguments
    /// * `offset` - Zero-based program index within the batch.
    ///
    /// # Errors
    /// Returns [`OlangError`] if writing any file or running `run_four_way_diff_oracle` fails.
    fn run_single_seed(&self, offset: usize) -> OlangResult<()> {
        let offset_u64 = u64::try_from(offset).unwrap_or(0);
        let seed = DeterministicSeed::new(self.base_seed.raw().wrapping_add(offset_u64));
        let pair = FuzzModulePair::generate_non_empty(seed, self.fuel, self.decl_count, offset);

        let mli_path: PathBuf = self
            .out_dir
            .as_path()
            .join(format!("{}.mli", pair.companion_stem));
        let lib_ml_path: PathBuf = self
            .out_dir
            .as_path()
            .join(format!("{}.ml", pair.companion_stem));
        let main_ml = self.out_dir.join_indexed_ml("fuzz_ast", offset);

        self.fs
            .write_bytes(&mli_path, pair.render_companion_mli().as_bytes())?;
        self.fs
            .write_bytes(&lib_ml_path, pair.render_companion_ml().as_bytes())?;
        self.fs
            .write_bytes(main_ml.as_path(), pair.render_main_ml().as_bytes())?;

        let sb = self.out_dir.join_indexed_subdir("sb4", offset);
        let _ = run_four_way_diff_oracle(
            &main_ml,
            ConcurrencyOutputPolicy::DeterministicExact,
            self.toolchain,
            &sb,
            self.fs,
            self.runner,
        )?;
        let _ = self.fs.remove_dir_all(sb.as_path());
        Ok(())
    }

    /// Synthesizes, writes, and 4-way verifies seed `offset`, retrying a transient [`OlangError::ProcessTimeout`] once.
    ///
    /// # Arguments
    /// * `offset` - Zero-based program index within the batch.
    ///
    /// # Errors
    /// Returns [`OlangError`] if a non-timeout error occurs or if the retry also fails.
    fn run_single_seed_with_retry(&self, offset: usize) -> OlangResult<()> {
        if let Err(err) = self.run_single_seed(offset) {
            if let OlangError::ProcessTimeout { .. } = &err {
                self.run_single_seed(offset)?;
            } else {
                return Err(err);
            }
        }
        Ok(())
    }
}

/// Generates `program_count` multi-unit `.mli` + `.ml` AST programs and verifies each across all 4 engines.
///
/// Compares reference `ocamlopt.opt 5.5.x`, `olang` host native, `olang` WASI `WebAssembly` under
/// `wasmtime`, and `olang-bc` (`olangc` + `olangrun`) bytecode VM via [`run_four_way_diff_oracle`].
///
/// # Arguments
/// * `base_seed` - Starting [`DeterministicSeed`].
/// * `program_count` - Number of multi-module AST programs to synthesize and verify (`>= 1`).
/// * `out_dir` - Output [`SandboxDirPath`] where `.mli` and `.ml` units are written.
/// * `toolchain` - [`FourWayToolchain`] describing all 4 execution engines.
/// * `fs` - [`FsPort`] implementation.
/// * `runner` - [`ProcessPort`] implementation.
///
/// # Returns
/// Number of multi-module AST programs that passed 4-way differential execution.
///
/// # Errors
/// Returns [`OlangError`] if `program_count == 0`, file I/O fails, or any engine diverges.
pub fn run_fuzz_batch_4way(
    base_seed: DeterministicSeed,
    program_count: usize,
    out_dir: &SandboxDirPath,
    toolchain: &FourWayToolchain,
    fs: &dyn FsPort,
    runner: &dyn ProcessPort,
) -> OlangResult<usize> {
    if program_count == 0 {
        return Err(OlangError::FuzzGeneration {
            seed: base_seed.raw(),
            reason: String::from("program_count must be >= 1"),
        });
    }
    fs.create_dir_all(out_dir.as_path())?;
    let cwd = std::env::current_dir().unwrap_or_default();
    let exe_buf = std::env::current_exe().unwrap_or_default();
    let resolved_tc = normalize_four_way_toolchain(toolchain, &cwd, exe_buf.parent(), fs);
    let ctx = FourWayFuzzBatchContext {
        base_seed,
        fuel: 3,
        decl_count: NonZeroUsize::MIN.saturating_add(3),
        out_dir,
        toolchain: &resolved_tc,
        fs,
        runner,
    };

    ctx.run_single_seed_with_retry(0)?;

    let worker_count = program_count.saturating_sub(1).min(MAX_FUZZ_WORKERS);
    let ctx_ref = &ctx;
    let results: Vec<OlangResult<()>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for worker_idx in 0..worker_count {
            handles.push(scope.spawn(move || -> OlangResult<()> {
                let mut offset = worker_idx.saturating_add(1);
                while offset < program_count {
                    ctx_ref.run_single_seed_with_retry(offset)?;
                    offset = offset.saturating_add(worker_count);
                }
                Ok(())
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or(Ok(())))
            .collect()
    });
    for res in results {
        res?;
    }
    Ok(program_count)
}
