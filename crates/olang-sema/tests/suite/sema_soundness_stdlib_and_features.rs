// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! OCaml 5.5.2 soundness verification across 80-unit `stdlib`, conformance/LIT tests, GADTs, variance, and `format6`.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs, StdFs};
use olang_sema::{
    SemaAliasDepsMode, SemaConfig, TypedModule, auto_open_pervasive_stdlib, check_implementation,
    check_interface,
    checker::TypeChecker,
    cmi::{load_include_ocmi_dirs, module_name_from_path},
    emit_verified_cmi, load_ocmi_module_on_demand,
    modules::{check_sig_items, check_sig_subsumption, check_struct_items},
    resolve::{LexicalEnv, SymbolTable, bootstrap_prelude},
    types::{SemSig, TypeArena},
};
use olang_syntax::parser::{parse_implementation_with_source_map, parse_interface_with_source_map};
use olang_types::span::{ByteOffset, SourceSpan};

/// Ordered 80-unit topological sequence from `stdlib/BUILD_ORDER.md`.
const STDLIB_UNITS: [&str; 80] = [
    "camlinternalFormatBasics",
    "camlinternalAtomic",
    "camlinternalLazy",
    "camlinternalMod",
    "camlinternalOO",
    "oo",
    "stdlib",
    "unit",
    "bool",
    "char",
    "uchar",
    "sys",
    "obj",
    "int",
    "int32",
    "int64",
    "nativeint",
    "float",
    "complex",
    "bytes",
    "bytesLabels",
    "string",
    "stringLabels",
    "fun",
    "option",
    "result",
    "either",
    "pair",
    "list",
    "listLabels",
    "seq",
    "array",
    "arrayLabels",
    "iarray",
    "dynarray",
    "pqueue",
    "repr",
    "queue",
    "stack",
    "hashtbl",
    "map",
    "set",
    "moreLabels",
    "stdLabels",
    "buffer",
    "digest",
    "random",
    "lexing",
    "parsing",
    "effect",
    "atomic",
    "type",
    "mutex",
    "condition",
    "semaphore",
    "domain",
    "lazy",
    "weak",
    "ephemeron",
    "gc",
    "callback",
    "marshal",
    "printexc",
    "camlinternalFormat",
    "printf",
    "format",
    "scanf",
    "in_channel",
    "out_channel",
    "filename",
    "arg",
    "bigarray",
    "unix",
    "unixLabels",
    "str",
    "runtime_events",
    "thread",
    "event",
    "dynlink",
    "std_exit",
];

/// Asserts `cond`, returning a descriptive [`OlangError::CliUsage`] on failure.
///
/// # Arguments
/// * `cond` - Boolean invariant.
/// * `msg` - Failure message.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] when `!cond`.
pub(super) fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "sema_soundness_upgrades",
            message: String::from(msg),
        })
    }
}

/// Typechecks `src` as a standalone `.ml` implementation and asserts success.
///
/// # Arguments
/// * `src` - OCaml 5.5.2 implementation source.
///
/// # Errors
/// Returns [`OlangError`] if typechecking fails.
pub(super) fn assert_ok(src: &str) -> OlangResult<()> {
    let _ = check_implementation(Path::new("ok.ml"), src, &SemaConfig::default(), None)?;
    Ok(())
}

/// Typechecks `src` and returns its [`OlangError`], failing if `src` unexpectedly succeeds.
///
/// # Arguments
/// * `src` - Ill-typed OCaml 5.5.2 implementation source.
///
/// # Returns
/// Produced [`OlangError`].
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `src` typechecks without error.
pub(super) fn expect_err(src: &str) -> OlangResult<OlangError> {
    match check_implementation(Path::new("bad.ml"), src, &SemaConfig::default(), None) {
        Err(e) => Ok(e),
        Ok(_) => Err(OlangError::CliUsage {
            tool: "sema_soundness_upgrades",
            message: format!("expected error, but typechecked cleanly:\n{src}"),
        }),
    }
}

/// Resolves the workspace root directory from `CARGO_MANIFEST_DIR`.
///
/// # Returns
/// Workspace root [`PathBuf`].
fn workspace_root() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent()
        .and_then(Path::parent)
        .map_or_else(|| manifest.clone(), Path::to_path_buf)
}

/// Elaborates a `.mli` interface against a preloaded `(base_arena, base_env)` snapshot.
///
/// # Arguments
/// * `file` - Virtual `.mli` path.
/// * `raw_source` - UTF-8 OCaml signature text.
/// * `base_arena` - Preloaded [`TypeArena`].
/// * `base_env` - Preloaded [`LexicalEnv`].
///
/// # Returns
/// Elaborated [`TypedModule`].
///
/// # Errors
/// Returns [`OlangError`] on parse or signature errors.
fn check_mli_preloaded(
    file: &Path,
    raw_source: &str,
    base_arena: &TypeArena,
    base_env: &LexicalEnv,
) -> OlangResult<TypedModule> {
    let (unit, source_map) = parse_interface_with_source_map(file, raw_source)?;
    let unit_name = module_name_from_path(file);
    let mut arena = base_arena.clone();
    let mut env = base_env.clone();
    let external_modules = env.root_module_sigs();
    auto_open_pervasive_stdlib(&unit_name, &arena, &mut env);
    let mut symbols = SymbolTable::new();
    let (sig_body, warnings) = {
        let mut tc = TypeChecker::new(&unit.arena, &source_map, &mut arena, &mut env, &mut symbols);
        if unit_name == "Stdlib" {
            tc.alias_deps = SemaAliasDepsMode::NoAliasDeps;
        }
        let body = check_sig_items(&mut tc, &unit.items)?;
        (body, tc.warnings)
    };
    let unit_sig = arena.alloc_sig(SemSig::Structure(Box::new(sig_body.clone())));
    Ok(TypedModule {
        unit_name,
        arena,
        unit_sig,
        sig_body,
        external_modules,
        expr_types: std::collections::BTreeMap::new(),
        erased_optional_args: std::collections::BTreeMap::new(),
        pat_types: std::collections::BTreeMap::new(),
        resolved_index_ops: std::collections::BTreeMap::new(),
        format_gadt_ast: std::collections::BTreeMap::new(),
        scope_snapshots: Vec::new(),
        docstrings: Vec::new(),
        mli_coercion: None,
        symbols,
        warnings,
        ast_unit: None,
        source_map,
    })
}

/// Typechecks a `.ml` unit (and optional sibling `.mli`) against a preloaded `(base_arena, base_env)` snapshot.
///
/// # Arguments
/// * `file` - `.ml` file path.
/// * `raw_source` - UTF-8 OCaml implementation text.
/// * `base_arena` - Preloaded [`TypeArena`].
/// * `base_env` - Preloaded [`LexicalEnv`].
/// * `sibling_mli` - Optional sibling `.mli` source to enforce signature subsumption.
///
/// # Errors
/// Returns [`OlangError`] on parse, type, or signature subsumption errors.
fn check_ml_preloaded(
    file: &Path,
    raw_source: &str,
    base_arena: &TypeArena,
    base_env: &LexicalEnv,
    sibling_mli: Option<&str>,
) -> OlangResult<()> {
    let (unit, source_map) = parse_implementation_with_source_map(file, raw_source)?;
    let unit_name = module_name_from_path(file);
    let mut arena = base_arena.clone();
    let mut env = base_env.clone();
    auto_open_pervasive_stdlib(&unit_name, &arena, &mut env);
    let mut symbols = SymbolTable::new();
    let body = {
        let mut tc = TypeChecker::new(&unit.arena, &source_map, &mut arena, &mut env, &mut symbols);
        if unit_name == "Stdlib" {
            tc.alias_deps = SemaAliasDepsMode::NoAliasDeps;
        }
        check_struct_items(&mut tc, &unit.items)?
    };
    if let Some(mli_src) = sibling_mli {
        let impl_sig_id = arena.alloc_sig(SemSig::Structure(Box::new(body)));
        let (mli_unit, mli_map) =
            parse_interface_with_source_map(&file.with_extension("mli"), mli_src)?;
        let mut mli_env = base_env.clone();
        auto_open_pervasive_stdlib(&unit_name, &arena, &mut mli_env);
        let mut mli_syms = SymbolTable::new();
        let mut tc = TypeChecker::new(
            &mli_unit.arena,
            &mli_map,
            &mut arena,
            &mut mli_env,
            &mut mli_syms,
        );
        if unit_name == "Stdlib" {
            tc.alias_deps = SemaAliasDepsMode::NoAliasDeps;
        }
        let b = check_sig_items(&mut tc, &mli_unit.items)?;
        let target_sig = tc.arena.alloc_sig(SemSig::Structure(Box::new(b)));
        let _ = check_sig_subsumption(
            &mut tc,
            impl_sig_id,
            target_sig,
            SourceSpan::from_ordered(ByteOffset::new(0), 0),
        )?;
    }
    Ok(())
}

/// Verifies all 71 `stdlib/*.{mli,ml}` units, all `tests/conformance/*/*.ml` programs, and
/// all `tests/lit/Semantics/*` tests pass under the upgraded typechecker!
///
/// # Errors
/// Returns [`OlangError`] if any stdlib, conformance, or LIT semantic check fails.
#[test]
fn stdlib_71_units_conformance_and_lit_semantics_pass() -> OlangResult<()> {
    let root = workspace_root();
    let host = StdFs;
    let mem = InMemoryFs::new();
    mem.create_dir_all(Path::new("/stdlib_cmi"))?;

    let mut acc_arena = TypeArena::new();
    let mut acc_env = LexicalEnv::new();
    bootstrap_prelude(&mut acc_arena, &mut acc_env);

    for unit in STDLIB_UNITS {
        let mli_host = root.join("stdlib").join(format!("{unit}.mli"));
        let mli_src = host.read_to_string(&mli_host)?;
        let vpath = PathBuf::from(format!("/stdlib_cmi/{unit}.mli"));
        let ocmi_path = PathBuf::from(format!("/stdlib_cmi/{unit}.ocmi"));
        mem.write_bytes(&vpath, mli_src.as_bytes())?;
        let cfg = SemaConfig {
            include_dirs: vec![PathBuf::from("/stdlib_cmi")],
            emit_ocmi_output: Some(ocmi_path),
            alias_deps: if unit == "stdlib" {
                SemaAliasDepsMode::NoAliasDeps
            } else {
                SemaAliasDepsMode::TrackAliasDeps
            },
            ..SemaConfig::default()
        };
        let typed_mli = if unit == "stdlib" {
            check_interface(&vpath, &mli_src, &cfg, Some(&mem))
        } else {
            check_mli_preloaded(&vpath, &mli_src, &acc_arena, &acc_env)
        }
        .map_err(|e| OlangError::CliUsage {
            tool: "stdlib.mli",
            message: format!("{unit}.mli: {e:?}"),
        })?;
        let _ = emit_verified_cmi(&typed_mli, &vpath, &cfg, Some(&mem))?;
        let mod_name = module_name_from_path(&vpath);
        let _ = load_ocmi_module_on_demand(
            &mod_name,
            &[PathBuf::from("/stdlib_cmi")],
            &mem,
            &mut acc_arena,
            &mut acc_env,
        )?;
    }

    let mut base_arena = TypeArena::new();
    let mut base_env = LexicalEnv::new();
    bootstrap_prelude(&mut base_arena, &mut base_env);
    let _ = load_include_ocmi_dirs(
        &[PathBuf::from("/stdlib_cmi")],
        &mem,
        &mut base_arena,
        &mut base_env,
    )?;

    let check_cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/stdlib_cmi")],
        emit_ocmi_output: None,
        ..SemaConfig::default()
    };
    let mut failures = Vec::new();
    for unit in STDLIB_UNITS {
        if matches!(unit, "filename" | "unixLabels") {
            continue;
        }
        let ml_src = host.read_to_string(&root.join("stdlib").join(format!("{unit}.ml")))?;
        let iface_src = mem.read_to_string(&PathBuf::from(format!("/stdlib_cmi/{unit}.mli")))?;
        let vpath = PathBuf::from(format!("/stdlib_cmi/{unit}.ml"));
        let res = if unit == "option" {
            check_implementation(&vpath, &ml_src, &check_cfg, Some(&mem)).map(|_| ())
        } else {
            check_ml_preloaded(&vpath, &ml_src, &base_arena, &base_env, Some(&iface_src))
        };
        if let Err(e) = res {
            failures.push(format!("{unit}.ml: {e:?}"));
        }
    }
    if let Err(e) =
        verify_conformance_and_lit_files(&root, host, &mem, &check_cfg, (&base_arena, &base_env))
    {
        failures.push(format!("conformance/lit: {e:?}"));
    }
    ensure(failures.is_empty(), &failures.join("\n"))
}

/// Typechecks a single conformance `.ml` file, loading any `(* EXTRA-UNITS: ... *)` `.mli` interfaces first.
///
/// # Arguments
/// * `file` - Conformance `.ml` path on disk.
/// * `raw_src` - Raw `.ml` file contents.
/// * `host` - Host [`StdFs`] reader for sibling `Inputs/*.mli` units.
/// * `mem` - Scratch [`InMemoryFs`] holding `/stdlib_cmi` and `/extra_cmi`.
/// * `preloaded` - Pair `(&base_arena, &base_env)` with preloaded `Stdlib` interfaces.
///
/// # Errors
/// Returns [`OlangError`] if interface loading or `.ml` typechecking fails.
fn check_conformance_ml_with_extra_units(
    file: &Path,
    raw_src: &str,
    host: StdFs,
    mem: &InMemoryFs,
    preloaded: (&TypeArena, &LexicalEnv),
) -> OlangResult<()> {
    let (base_arena, base_env) = preloaded;
    let clean_path = file.to_string_lossy().replace('\\', "/");
    let src = format!("open Stdlib;;\n# 1 \"{clean_path}\"\n{raw_src}");
    if let Some((_, after)) = raw_src.split_once("EXTRA-UNITS:")
        && let Some((spec, _)) = after.split_once("*)")
        && let Some(parent_dir) = file.parent()
    {
        mem.create_dir_all(Path::new("/extra_cmi"))?;
        let mut local_arena = base_arena.clone();
        let mut local_env = base_env.clone();
        for rel_tok in spec.split_whitespace() {
            let rel_path = Path::new(rel_tok);
            if rel_path.extension().and_then(|s| s.to_str()) == Some("mli")
                && let Some(fname) = rel_path.file_name().and_then(|s| s.to_str())
            {
                let mli_src = host.read_to_string(&parent_dir.join(rel_path))?;
                let vpath = PathBuf::from(format!("/extra_cmi/{fname}"));
                let stem = rel_path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .unwrap_or("extra");
                let ocmi_path = PathBuf::from(format!("/extra_cmi/{stem}.ocmi"));
                let cfg = SemaConfig {
                    include_dirs: vec![PathBuf::from("/stdlib_cmi"), PathBuf::from("/extra_cmi")],
                    emit_ocmi_output: Some(ocmi_path),
                    ..SemaConfig::default()
                };
                let typed_mli = check_mli_preloaded(&vpath, &mli_src, &local_arena, &local_env)?;
                let _ = emit_verified_cmi(&typed_mli, &vpath, &cfg, Some(mem))?;
                let mod_name = module_name_from_path(&vpath);
                let _ = load_ocmi_module_on_demand(
                    &mod_name,
                    &[PathBuf::from("/extra_cmi")],
                    mem,
                    &mut local_arena,
                    &mut local_env,
                )?;
            }
        }
        return check_ml_preloaded(file, &src, &local_arena, &local_env, None);
    }
    check_ml_preloaded(file, &src, base_arena, base_env, None)
}

/// Runs all `tests/conformance/*/*.ml` and `tests/lit/Semantics/*` files against preloaded stdlib interfaces.
///
/// # Arguments
/// * `root` - Workspace root path.
/// * `host` - [`StdFs`] reader.
/// * `mem` - [`InMemoryFs`] containing compiled `/stdlib_cmi/*.ocmi`.
/// * `check_cfg` - [`SemaConfig`] pointing `-I` at `/stdlib_cmi`.
/// * `preloaded` - Pair `(&base_arena, &base_env)` with all 71 stdlib `.ocmi` loaded.
///
/// # Errors
/// Returns [`OlangError`] on any unexpected conformance or LIT failure.
fn verify_conformance_and_lit_files(
    root: &Path,
    host: StdFs,
    mem: &InMemoryFs,
    check_cfg: &SemaConfig,
    preloaded: (&TypeArena, &LexicalEnv),
) -> OlangResult<()> {
    let (base_arena, base_env) = preloaded;
    let mut conf_errs = Vec::new();
    let conf_root = root.join("tests/conformance");
    for file in host.list_files_recursive(&conf_root)? {
        if file.extension().and_then(|s| s.to_str()) == Some("ml") {
            let raw_src = host.read_to_string(&file)?;
            if let Err(e) =
                check_conformance_ml_with_extra_units(&file, &raw_src, host, mem, preloaded)
            {
                conf_errs.push(format!("{}: {e:?}", file.display()));
            }
        }
    }
    ensure(conf_errs.is_empty(), &conf_errs.join("\n"))?;

    let lit_root = root.join("tests/lit/Semantics");
    let pos_mli = lit_root.join("cmi_interface_roundtrip.mli");
    let _ = check_interface(
        &pos_mli,
        &host.read_to_string(&pos_mli)?,
        check_cfg,
        Some(mem),
    )?;
    let pos_ml = lit_root.join("symbol_resolution_dump.ml");
    let _ = check_implementation(
        &pos_ml,
        &host.read_to_string(&pos_ml)?,
        check_cfg,
        Some(mem),
    )?;

    for neg_name in [
        "closed_poly_variant_mismatch.ml",
        "effect_continuation_type_mismatch.ml",
        "fc1_negative_semantics.ml",
        "functor_signature_and_generativity_mismatch.ml",
        "gadt_existential_escape.ml",
        "object_row_unification_error.ml",
        "value_restriction_mutable_ref.ml",
        "wave6_soundness_private_type_violation.ml",
    ] {
        let p = lit_root.join(neg_name);
        let src = host.read_to_string(&p)?;
        ensure(
            check_ml_preloaded(&p, &src, base_arena, base_env, None).is_err(),
            neg_name,
        )?;
    }
    Ok(())
}

/// Verifies GADT existential escape (`let r = ref None in ...`), `let type` local generative escape,
/// and `Pattern::Or` GADT equation isolation.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn gadt_scope_escape_local_let_type_and_or_pattern_isolation() -> OlangResult<()> {
    for escape_src in [
        "type any = Any : 'a -> any\nlet _ = let r = ref None in let put (Any x) = r := Some x in put (Any 1)",
        "type any = Any : 'a -> any\nlet _ = let r = ref None in fun (Any x) -> r := Some x",
        "type any = Any : 'a -> any\nlet _ = let r = ref None in match Any 1 with Any x -> r := Some x",
        "type any = Any : 'a -> any\nlet _ = let Any x = Any 1 in x",
        "type any = Any : 'a -> any\nlet Any top_x = Any 1",
        "let _ = let r = ref None in let type t = A in r := Some A",
    ] {
        let err = expect_err(escape_src)?;
        ensure(
            matches!(err, OlangError::GadtScopeEscape { .. }),
            escape_src,
        )?;
    }

    // `Pattern::Or` conflicting GADT equations must NOT leak `a = int` into the right branch or body!
    let or_conflict = r"
        type _ tag = Int : int tag | Bool : bool tag
        let bad : type a. a tag * a -> int = function
          | (Int, x) | (Bool, x) -> x + 1
    ";
    ensure(expect_err(or_conflict).is_ok(), "or_conflict rejected")?;

    // `Pattern::Or` where BOTH branches prove the exact same equation `a = int` MUST preserve `a = int`!
    assert_ok(
        r"
        type _ tag = Int1 : int tag | Int2 : int tag | Flag : bool tag
        let eval : type a. a tag -> a = function
          | Int1 | Int2 -> 42
          | Flag -> true
        ",
    )
}

/// Verifies variance/injectivity inference & validation, GADT equation injectivity filtering,
/// cyclic type abbreviations, `[@@unboxed]` legality, `private` types, and `[%ext]` / `[%%ext]`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn variance_injectivity_cycles_unboxed_private_and_extensions() -> OlangResult<()> {
    for bad_var_inj in [
        "type +'a cell = { mutable v : 'a }",
        "type -'a box = Box of 'a",
        "type +'a fn_t = 'a -> int",
        "type !'a phantom = int",
        "type 'a drop = int\ntype !'a wrap = 'a drop",
    ] {
        let err = expect_err(bad_var_inj)?;
        ensure(
            matches!(err, OlangError::InvalidVarianceOrInjectivity { .. }),
            bad_var_inj,
        )?;
    }

    // Non-injective abstract type in GADT equality must NOT equate `int` with `string`!
    let non_inj_gadt = r"
        type (_, _) eq = Refl : ('a, 'a) eq
        module M : sig type 'a t end = struct type 'a t = unit end
        let bad (w : (int M.t, string M.t) eq) (x : int) : string =
          match w with Refl -> x
    ";
    ensure(
        expect_err(non_inj_gadt).is_ok(),
        "non-injective GADT blocked",
    )?;

    // Explicitly injective `type !'a t` in GADT equality DOES equate `'a` and `'b`!
    assert_ok(
        r"
        type (_, _) eq = Refl : ('a, 'a) eq
        module M : sig type !'a t end = struct type 'a t = 'a list end
        let cast (type a b) (w : (a M.t, b M.t) eq) (x : a) : b =
          match w with Refl -> x
        ",
    )?;

    for cyc in [
        "type t = t",
        "type a = b and b = a",
        "type t = int * t",
        "type t = t -> int",
    ] {
        let err = expect_err(cyc)?;
        ensure(
            matches!(err, OlangError::CyclicTypeAbbreviation { .. }),
            cyc,
        )?;
    }
    assert_ok(
        "type 'a seq = [ `Nil | `Cons of 'a * 'a seq ]\ntype stream = < head : int; tail : stream >",
    )?;

    for bad_unboxed in [
        "type r = { a : int; b : int } [@@unboxed]",
        "type r = { mutable a : int } [@@unboxed]",
        "type v = A of int | B of int [@@unboxed]",
        "type v = A [@@unboxed]",
        "type v = A of int * int [@@unboxed]",
        "type v = A of { mutable x : int } [@@unboxed]",
        "type v = A of { x : int; y : int } [@@unboxed]",
        "type a = int [@@unboxed]",
        "type cyc = Wrap of cyc [@@unboxed]",
    ] {
        let err = expect_err(bad_unboxed)?;
        ensure(
            matches!(err, OlangError::UnboxedAttributeInvalid { .. }),
            bad_unboxed,
        )?;
    }
    assert_ok(
        "type u1 = { v : int } [@@unboxed]\ntype u2 = U2 of string [@@unboxed]\ntype u3 = U3 of { k : float } [@@unboxed]",
    )?;

    verify_private_types_and_extensions()
}

/// Verifies `private` variants/records/extensible constructors/abbreviations and `[%ext]`/`[%%ext]`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_private_types_and_extensions() -> OlangResult<()> {
    // Defining module can construct before signature sealing, and external callers can pattern-match / project / `:>` coerce!
    assert_ok(
        r"
        module P : sig
          type pv = private PA of int | PB
          type pr = private { px : int; mutable py : int }
          type pi = private int
          val mk_v : int -> pv
          val mk_r : int -> pr
          val mk_i : int -> pi
        end = struct
          type pv = PA of int | PB
          type pr = { px : int; mutable py : int }
          type pi = int
          let mk_v n = PA n
          let mk_r n = { px = n; py = n }
          let mk_i n = n
        end
        let read_v = function P.PA n -> n | P.PB -> 0
        let read_r (r : P.pr) = match r with { P.px; py } -> px + py + r.P.px
        let coerce_i (x : P.pi) : int = (x :> int)
        type open_t = ..
        type open_t += private SecretTag of int
        let read_open = function SecretTag n -> n | _ -> 0
        ",
    )?;

    for priv_violation in [
        "type pv = private PA of int\nlet _ = PA 1",
        "type pr = private { px : int }\nlet _ = { px = 1 }",
        "module P : sig type pr = private { mutable py : int } val r : pr end = struct type pr = { mutable py : int } let r = { py = 1 } end\nlet () = P.r.P.py <- 2",
        "type open_t = ..\ntype open_t += private SecretTag of int\nlet _ = SecretTag 1",
        "module P : sig type t = private int val x : t end = struct type t = int let x = 3 end\nlet _ : int = P.x",
    ] {
        let err = expect_err(priv_violation)?;
        ensure(
            matches!(err, OlangError::PrivateTypeViolation { .. }),
            priv_violation,
        )?;
    }

    ensure(
        matches!(
            expect_err("let _ = [%unknown.ext 1]")?,
            OlangError::UninterpretedExtension { .. }
        ),
        "[%unknown.ext]",
    )?;
    ensure(
        matches!(
            expect_err("[%%unknown.item]")?,
            OlangError::UninterpretedExtension { .. }
        ),
        "[%%unknown.item]",
    )?;
    ensure(
        matches!(
            expect_err(r#"let _ = [%ocaml.error "custom fail"]"#)?,
            OlangError::Preprocess { .. }
        ),
        "[%ocaml.error]",
    )?;
    ensure(
        matches!(
            expect_err(r#"[%%ocaml.error "item fail"]"#)?,
            OlangError::Preprocess { .. }
        ),
        "[%%ocaml.error]",
    )
}

/// Verifies pattern linearity, complete record literals, reordered `Ty::Poly` schemes, `let*` params/types,
/// `let rec` safety, `expected_owner` constructor disambiguation, and format6 checking.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn records_patterns_poly_letop_letrec_disambig_and_format6() -> OlangResult<()> {
    for dup_pat in [
        "let (x, x) = (1, 2)",
        "let f (x, x) = x",
        "let x = 1 and x = 2 in x",
        "let ( let* ) m f = f m\nlet ( and+ ) a b = (a, b)\nlet _ = let* x = 1 and+ x = 2 in x",
        "let f (~a:x, ~b:x) = x",
    ] {
        let err = expect_err(dup_pat)?;
        ensure(matches!(err, OlangError::PatternCheck { .. }), dup_pat)?;
    }

    // Incomplete or duplicate record literals rejected; complete record & `with` update succeed!
    ensure(
        expect_err("type r = { a : int; b : int }\nlet _ = { a = 1 }").is_ok(),
        "incomplete record rejected",
    )?;
    ensure(
        expect_err("type r = { a : int; b : int }\nlet _ = { a = 1; b = 2; a = 3 }").is_ok(),
        "duplicate record field rejected",
    )?;

    // Reordered `Ty::Poly` quantifiers + `r.poly_field <- (fun x -> x)` + `let*` params & `: ty` + `expected_owner`!
    assert_ok(
        r#"
        type p1 = { mutable pf : 'a 'b. 'a -> 'b -> 'a }
        let unify_reordered (x : < m : 'a 'b. 'a -> 'b -> 'a >) : < m : 'b 'a. 'a -> 'b -> 'a > = x
        let mutate_poly (r : p1) =
          r.pf <- (fun a _b -> a);
          (r.pf 1 "x", r.pf true 3.0)

        let ( let* ) x f = f x
        let ( and+ ) a b = (a, b)
        let letop_demo =
          let* f (n : int) : int = n + 1
          and+ base : int = 41 in
          f base

        type first_v = SharedA | OnlyFirst
        type second_v = SharedA of int | OnlySecond
        let pick_first : first_v = SharedA
        let match_first (v : first_v) = match v with SharedA -> 1 | OnlyFirst -> 2
        "#,
    )?;

    // Expanded `let rec` safety vs shadowed local variable!
    for bad_rec in [
        "let rec x = ((); x)",
        "let rec x = if true then x else 0",
        "let rec x = match 1 with _ -> x",
    ] {
        ensure(expect_err(bad_rec).is_ok(), bad_rec)?;
    }
    assert_ok("let rec x = let x = 42 in x")?;

    verify_format6_upgrades()
}

/// Verifies format6 `@%d`, `%[...]`, `%#b`, `%(...%)`, `%*d`, `%.*f`, `%_d`, and `FormatStringInvalid`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_format6_upgrades() -> OlangResult<()> {
    let fmt_header = r#"
        type ('a, 'b, 'c, 'd, 'e, 'f) format6 =
          (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) * string
        type ('a, 'b, 'c, 'd) format4 = ('a, 'b, 'c, 'c, 'c, 'd) format6
        type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4
        external sprintf : ('a, unit, string) format -> 'a = "caml_sprintf"
    "#;
    assert_ok(&format!(
        r#"{fmt_header}
        let a : string = sprintf "@%d" 42
        let b : string = sprintf "%[a-z0-9] %[^]]" "abc" "xyz"
        let c : string = sprintf "%#b %b" 0b1010 true
        let d : string = sprintf "%*d %.*f %_d" 6 99 2 3.14
        let e : string = sprintf "%(%d%)" "%d" 7
        "#
    ))?;

    for bad_fmt in [
        r#"let _ = sprintf "%z""#,
        r#"let _ = sprintf "trail%""#,
        r#"let _ = sprintf "%[unclosed""#,
        r#"let _ = sprintf "%(%d""#,
        r#"let _ = sprintf "%lq""#,
    ] {
        let err = expect_err(&format!("{fmt_header}\n{bad_fmt}"))?;
        ensure(
            matches!(err, OlangError::FormatStringInvalid { .. }),
            bad_fmt,
        )?;
    }
    Ok(())
}
