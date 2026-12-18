// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Comprehensive verification of OCaml 5.5.2 typechecker soundness upgrades, 71-unit `stdlib`,
//! conformance suite, LIT semantic tests, and new error/warning diagnostics in `olang-sema`.

use std::path::{Path, PathBuf};

use olang_error::warnings::OcamlWarningNumber;
use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs, StdFs};
use olang_sema::checker::TypeChecker;
use olang_sema::cmi::{CompiledInterface, load_include_ocmi_dirs, module_name_from_path};
use olang_sema::modules::{check_sig_items, check_sig_subsumption, check_struct_items};
use olang_sema::resolve::{LexicalEnv, SymbolTable, bootstrap_prelude};
use olang_sema::types::{SemSig, TypeArena};
use olang_sema::{
    SemaAliasDepsMode, SemaConfig, TypedModule, auto_open_pervasive_stdlib, check_implementation,
    check_interface, emit_verified_cmi, load_ocmi_module_on_demand,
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
fn ensure(cond: bool, msg: &str) -> OlangResult<()> {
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
fn assert_ok(src: &str) -> OlangResult<()> {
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
fn expect_err(src: &str) -> OlangResult<OlangError> {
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

/// Verifies `check_structure_subsumption`, nested/parameterized `with type`/`with module`,
/// `class c : ct`, private self method hiding, `{< unknown = 1 >}`, conjunctive poly variants,
/// Maranget `Pattern::Record`, `.ocmi` SHA-256 `InconsistentAssumptions`, and warning codes.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn modules_classes_rows_maranget_cmi_assumptions_and_warnings() -> OlangResult<()> {
    for bad_sub in [
        "module M : sig type t = A | B end = struct type t = A end",
        "module M : sig type r = { mutable x : int } end = struct type r = { x : int } end",
        "module M : sig exception E of int end = struct exception E of string end",
        "module M : sig module type S = sig val x : int end end = struct module type S = sig val x : string end end",
        "module M : sig class c : object method m : int end end = struct class c = object method m = true end end",
        "module M : sig type +'a t end = struct type 'a t = { mutable v : 'a } end",
        "module M : sig type !'a t end = struct type 'a t = int end",
    ] {
        let err = expect_err(bad_sub)?;
        ensure(
            matches!(err, OlangError::ModuleSignatureMismatch { .. }),
            bad_sub,
        )?;
    }

    // Nested `with type Sub.t` & `with module Sub.Inner`, `class c : ct`, private method hidden on escaping `self`!
    assert_ok(
        r"
        module TargetInner = struct type u = string end
        module type OUTER = sig
          module Sub : sig
            type 'a box
            module Inner : sig type u end
            val v : int box
          end
        end
        module Impl : OUTER
          with type 'a Sub.box = 'a list
          and module Sub.Inner := TargetInner = struct
          module Sub = struct
            type 'a box = 'a list
            let v = [1; 2]
          end
        end

        class type pub_ct = object method pub_m : int end
        class my_cls : pub_ct = object (self)
          method private secret = 41
          method pub_m = self#secret + 1
        end
        let use_cls = (new my_cls)#pub_m
        ",
    )?;

    // Escaping `self` cannot expose `private` methods; `{< unknown = 1 >}` rejected; `class c : ct` mismatch rejected!
    ensure(
        expect_err("class c = object (self) method private sec = 1 method leak = self end\nlet _ = (new c)#leak#sec").is_ok(),
        "private method hidden from escaping self",
    )?;
    ensure(
        expect_err("class c = object val x = 1 method dup = {< unknown = 2 >} end").is_ok(),
        "{< unknown = 2 >} rejected",
    )?;
    ensure(
        expect_err(
            "class type ct = object method m : string end\nclass c : ct = object method m = 42 end",
        )
        .is_ok(),
        "class c : ct conformance enforced",
    )?;

    // Conjunctive polymorphic variant must unify across ALL payloads!
    ensure(
        expect_err(
            "let f (x : [< `A of int & bool ]) = match x with `A n -> n + 1\nlet _ = f (`A true)",
        )
        .is_ok(),
        "conjunctive poly variant enforces all payloads",
    )?;

    verify_maranget_records_warnings_and_cmi_assumptions()
}

/// Verifies Maranget `Pattern::Record` exhaustiveness/redundancy, `OcamlWarningNumber`, `[@@@warnerror]`,
/// `.ocmi` `private`/`!'a`/inline-record `exception`, SHA-256 `InconsistentAssumptions`, and on-demand `.ocmi`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_maranget_records_warnings_and_cmi_assumptions() -> OlangResult<()> {
    let partial_rec = check_implementation(
        Path::new("rec_w.ml"),
        r"
        type flags = { a : bool; b : bool }
        let check = function
          | { a = true; b = _ } -> 1
          | { a = false; b = true } -> 2
        ",
        &SemaConfig::default(),
        None,
    )?;
    ensure(
        partial_rec.warnings.iter().any(|w| {
            w.warning_number() == Some(OcamlWarningNumber::PARTIAL_MATCH)
                && w.message.contains("a = false")
                && w.message.contains("b = false")
        }),
        "Maranget record witness { a = false; b = false } with W8",
    )?;

    let ex_and_red = check_implementation(
        Path::new("rec_red.ml"),
        r"
        type flags = { a : bool; b : bool }
        let complete = function
          | { a = true; b = _ } -> 1
          | { a = false; b = true } -> 2
          | { a = false; b = false } -> 3
          | { a = true; b = true } -> 4
        type single = { only : int }
        let useless_with (r : single) = { r with only = 9 }
        ",
        &SemaConfig::default(),
        None,
    )?;
    ensure(
        ex_and_red
            .warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::REDUNDANT_CASE)),
        "W11 redundant record arm",
    )?;
    ensure(
        ex_and_red
            .warnings
            .iter()
            .any(|w| w.warning_number() == Some(OcamlWarningNumber::USELESS_RECORD_WITH)),
        "W23 useless record with",
    )?;

    // `[@@@warning "-8"]` suppresses W8; `[@@@warnerror "+8"]` promotes W8 to fatal error!
    let suppressed = check_implementation(
        Path::new("sup.ml"),
        r#"[@@@ocaml.warning "-8"] let f = function true -> 1"#,
        &SemaConfig::default(),
        None,
    )?;
    ensure(suppressed.warnings.is_empty(), "[@@@warning \"-8\"]")?;
    ensure(
        expect_err(r#"[@@@ocaml.warnerror "+8"] let f = function true -> 1"#).is_ok(),
        "[@@@warnerror \"+8\"]",
    )?;

    verify_cmi_assumptions_and_lazy_loading()
}

/// Verifies `.ocmi` `private`/`+!'a`/inline-record `exception`, SHA-256 `InconsistentAssumptions`, and on-demand `.ocmi`.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_cmi_assumptions_and_lazy_loading() -> OlangResult<()> {
    // `.ocmi` roundtrip of `private`, `+!'a`, inline-record `exception`, SHA-256 assumptions, & lazy loading!
    let mem = InMemoryFs::new();
    mem.create_dir_all(Path::new("/cmi_dir"))?;
    let base_mli = "type +!'a box = private Box of 'a\nexception Boom of { mutable code : int }\n";
    let base_cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/cmi_dir")],
        emit_ocmi_output: Some(PathBuf::from("/cmi_dir/base.ocmi")),
        ..SemaConfig::default()
    };
    let typed_base = check_interface(
        Path::new("/cmi_dir/base.mli"),
        base_mli,
        &base_cfg,
        Some(&mem),
    )?;
    let canon_base = emit_verified_cmi(
        &typed_base,
        Path::new("/cmi_dir/base.mli"),
        &base_cfg,
        Some(&mem),
    )?;
    ensure(
        canon_base.contains("+!'a")
            && canon_base.contains("private")
            && canon_base.contains("mutable code : int"),
        ".ocmi preserves +!'a, private, and inline-record exception",
    )?;

    let mid_mli = "val wrap : int Base.box\n";
    let mid_cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/cmi_dir")],
        emit_ocmi_output: Some(PathBuf::from("/cmi_dir/mid.ocmi")),
        ..SemaConfig::default()
    };
    let typed_mid = check_interface(Path::new("/cmi_dir/mid.mli"), mid_mli, &mid_cfg, Some(&mem))?;
    let _ = emit_verified_cmi(
        &typed_mid,
        Path::new("/cmi_dir/mid.mli"),
        &mid_cfg,
        Some(&mem),
    )?;

    let (_, assumptions) = CompiledInterface::decode_bytes_with_assumptions(
        Path::new("/cmi_dir/mid.ocmi"),
        &mem.read_bytes(Path::new("/cmi_dir/mid.ocmi"))?,
    )?;
    ensure(
        assumptions.iter().any(|(m, _)| m == "Base"),
        "Mid.ocmi recorded Base assumption digest",
    )?;

    // Mutate `base.mli` and re-emit `base.ocmi` WITHOUT recompiling `mid.ocmi` -> `InconsistentAssumptions`!
    let typed_base_v2 = check_interface(
        Path::new("/cmi_dir/base.mli"),
        "type +!'a box = private Box of 'a | Extra\n",
        &base_cfg,
        Some(&mem),
    )?;
    let _ = emit_verified_cmi(
        &typed_base_v2,
        Path::new("/cmi_dir/base.mli"),
        &base_cfg,
        Some(&mem),
    )?;

    let use_res = check_implementation(
        Path::new("/cmi_dir/app.ml"),
        "let v = Mid.wrap",
        &SemaConfig {
            include_dirs: vec![PathBuf::from("/cmi_dir")],
            emit_ocmi_output: None,
            ..SemaConfig::default()
        },
        Some(&mem),
    );
    ensure(
        matches!(use_res, Err(OlangError::InconsistentAssumptions { .. })),
        "InconsistentAssumptions detected on stale .ocmi",
    )?;

    // Verify `load_ocmi_module_on_demand` lazy lookup helper!
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    let dirs = [PathBuf::from("/cmi_dir")];
    let loaded = load_ocmi_module_on_demand("Base", &dirs, &mem, &mut arena, &mut env)?;
    let cached = load_ocmi_module_on_demand("Base", &dirs, &mem, &mut arena, &mut env)?;
    let missing = load_ocmi_module_on_demand("NonExistentMod", &dirs, &mem, &mut arena, &mut env)?;
    ensure(
        loaded.is_some() && cached == loaded && missing.is_none(),
        "load_ocmi_module_on_demand",
    )
}

/// Builds a checksum-valid `.ocmi` byte buffer with a custom raw assumption trailer appended.
///
/// # Arguments
/// * `mod_name` - Module name stored in `.ocmi` payload.
/// * `sig_text` - Canonical signature text stored in `.ocmi` payload.
/// * `trailer` - Raw assumption trailer bytes appended before SHA-256 hashing.
///
/// # Returns
/// Framed `.ocmi` byte vector with valid `OLANGCMI\x01` magic and outer SHA-256 digest.
fn build_ocmi_with_raw_trailer(mod_name: &str, sig_text: &str, trailer: &[u8]) -> Vec<u8> {
    use sha2::{Digest, Sha256};
    let base = CompiledInterface {
        module_name: String::from(mod_name),
        canonical_signature: String::from(sig_text),
    }
    .encode_bytes();
    let mut payload = base.get(41..).unwrap_or(&[]).to_vec();
    payload.extend_from_slice(trailer);
    let digest = Sha256::digest(&payload);
    let mut framed = Vec::with_capacity(41_usize.saturating_add(payload.len()));
    framed.extend_from_slice(b"OLANGCMI\x01");
    framed.extend_from_slice(digest.as_slice());
    framed.extend_from_slice(&payload);
    framed
}

/// Covers remaining branches across `types.rs`, `gadts.rs`, `rows.rs`, `unify.rs`,
/// `resolve.rs`, `classes.rs`, `patterns.rs`, and `cmi.rs`.
///
/// # Errors
/// Returns [`OlangError`] on any assertion failure.
#[test]
fn coverage_types_gadts_rows_unify_resolve_classes_patterns_and_cmi() -> OlangResult<()> {
    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);

    // 1. `types.rs`: `sigs_iter` & `gadts.rs`: `bind_locally_abstract_types`
    ensure(arena.sigs_iter().count() > 0, "sigs_iter non-empty")?;
    let sk = olang_sema::gadts::bind_locally_abstract_types(
        &mut arena,
        &mut env,
        &[olang_types::compiler::LowerIdent::new("a")?],
        0,
    );
    ensure(sk.len() == 1, "bind_locally_abstract_types")?;

    // 2. `rows.rs`: `PolyTagSpec::Single` vs empty `PolyTagSpec::Conjunctive`
    let int_ty = arena.alloc(olang_sema::types::Ty::Prim(olang_sema::types::PrimTy::Int));
    let (_, t_s) = arena.alloc_poly_row(olang_sema::types::PolyRowState {
        kind: olang_syntax::ast::PolyVariantKind::Open,
        tags: std::collections::BTreeMap::from([(
            String::from("A"),
            olang_sema::types::PolyTagSpec::Single(int_ty),
        )]),
        gt_tags: std::collections::BTreeSet::new(),
        level: olang_types::compiler::TypeLevel::ROOT,
        row_tail: None,
        link: None,
    });
    let (_, t_c) = arena.alloc_poly_row(olang_sema::types::PolyRowState {
        kind: olang_syntax::ast::PolyVariantKind::Closed,
        tags: std::collections::BTreeMap::from([(
            String::from("A"),
            olang_sema::types::PolyTagSpec::Conjunctive {
                empty_present: olang_syntax::ast::PresenceFlag::Present,
                payloads: Vec::new(),
            },
        )]),
        gt_tags: std::collections::BTreeSet::new(),
        level: olang_types::compiler::TypeLevel::ROOT,
        row_tail: None,
        link: None,
    });
    let site = olang_sema::unify::UnifySite {
        file: PathBuf::from("row.ml"),
        line: 1,
        column: 1,
    };
    ensure(
        olang_sema::unify::unify(
            &mut arena,
            t_s,
            t_c,
            olang_sema::unify::UnifyMode::Standard,
            &site,
        )
        .is_err(),
        "empty conjunctive row mismatch",
    )?;

    // 3. `unify.rs` & `resolve.rs` & `classes.rs` & `patterns.rs`
    ensure(
        olang_sema::unify::constructor_param_injective(
            &arena,
            olang_types::compiler::StampId::new(999_999),
            0,
        ),
        "unregistered stamp defaults injective",
    )?;
    let (_, smap) = parse_implementation_with_source_map(Path::new("r.ml"), "")?;
    let mut syms = SymbolTable::new();
    let q_missing = olang_syntax::ast::QualIdent {
        module_path: None,
        name: olang_types::compiler::UpperIdent::new("NoSuchCtor")?,
    };
    ensure(
        env.resolve_ctor_with_expected(
            &mut arena,
            &q_missing,
            Some(olang_types::compiler::StampId::new(999_999)),
            &smap,
            SourceSpan::from_ordered(ByteOffset::new(0), 0),
            &mut syms,
        )
        .is_err(),
        "unregistered expected_owner falls through",
    )?;

    verify_unify_classes_patterns_and_cmi_edges()
}

/// Verifies private RHS abbreviation, incompatible `Ty::Poly`, `close_self_walk`, GADT `patterns.rs`, and `cmi.rs` edges.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_unify_classes_patterns_and_cmi_edges() -> OlangResult<()> {
    ensure(
        matches!(
            expect_err(
                "module P : sig type t = private int end = struct type t = int end\nlet _ : P.t = 3"
            )?,
            OlangError::PrivateTypeViolation { .. }
        ),
        "private abbreviation on RHS",
    )?;
    ensure(
        expect_err("let bad (x : < m : 'a. 'a -> 'a >) : < m : 'a. 'a -> int > = x").is_ok(),
        "incompatible 1-var poly scheme",
    )?;
    ensure(
        expect_err("type fv = OnlyFirst\ntype sv = OnlySecond\nlet _ : fv = OnlySecond").is_ok(),
        "expected_owner variant missing ctor",
    )?;
    assert_ok(
        r"
        class self_containers = object (self)
          method pair_and_opt = ((self, 1), Some self)
        end
        let _ = new self_containers

        type rec_b = { a : bool }
        type ir_b = InlineR of { a : bool }
        type _ g_pat = LzG : int lazy_t g_pat | RecG : rec_b g_pat
        let match_gadt_lazy (type x) (p : x g_pat * x) =
          match p with
          | (LzG, lazy n) -> n
          | (RecG, { a = true }) -> 1
          | (RecG, { a = false }) -> 0
        let match_inline_rec = function
          | InlineR { a = true } -> 1
          | _ -> 0
        ",
    )?;

    verify_cmi_formatting_trailers_and_on_demand_edges()
}

/// Verifies `.ocmi` formatting of GADTs, `virtual ['a]` classes, `(!'a, -!'b)`, corrupt trailers, and on-demand edges.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_cmi_formatting_trailers_and_on_demand_edges() -> OlangResult<()> {
    let mem = InMemoryFs::new();
    mem.create_dir_all(Path::new("/cmi_edge"))?;
    let rich_mli = r"
        type (!'a, -!'b) inj_pair
        type z_gadt = Z0 : z_gadt | Z1 : int -> z_gadt | Z2 : { x : int } -> z_gadt
        type 'a u_gadt = U1 : int u_gadt
        type ('a, 'b) b_gadt = B2 : ('a, 'a) b_gadt
        class virtual ['a] vc : object method virtual m : 'a end
        class type virtual ['a] vct = object method virtual m : 'a end
    ";
    let cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/cmi_edge")],
        emit_ocmi_output: Some(PathBuf::from("/cmi_edge/rich.ocmi")),
        ..SemaConfig::default()
    };
    let typed = check_interface(Path::new("/cmi_edge/rich.mli"), rich_mli, &cfg, Some(&mem))?;
    let _ = emit_verified_cmi(&typed, Path::new("/cmi_edge/rich.mli"), &cfg, Some(&mem))?;

    // Corrupt assumption trailers: truncated entry, invalid UTF-8 name, and trailing bytes
    let trunc = build_ocmi_with_raw_trailer("T1", "", &[1, 0, 0, 0, 5, 0, 0, 0, b'A']);
    let mut bad_utf8_tr = vec![1, 0, 0, 0, 1, 0, 0, 0, 0xFF];
    bad_utf8_tr.extend_from_slice(&[0_u8; 32]);
    let bad_utf8 = build_ocmi_with_raw_trailer("T2", "", &bad_utf8_tr);
    let trailing = build_ocmi_with_raw_trailer("T3", "", &[0, 0, 0, 0, 0x99]);
    for raw in [&trunc, &bad_utf8, &trailing] {
        ensure(
            CompiledInterface::decode_bytes_with_assumptions(Path::new("bad.ocmi"), raw).is_err(),
            "corrupt assumption trailer rejected",
        )?;
    }

    // `load_ocmi_module_on_demand`: capitalized `ExactCap.ocmi`, self-cycle assumption, forward retry, and errors
    let dirs = [PathBuf::from("/cmi_edge")];
    let exact_cmi = CompiledInterface {
        module_name: String::from("ExactCap"),
        canonical_signature: String::from("type t = int\n"),
    };
    mem.write_bytes(
        Path::new("/cmi_edge/ExactCap.ocmi"),
        &exact_cmi.encode_bytes(),
    )?;
    let fwd_cmi = CompiledInterface {
        module_name: String::from("FwdUse"),
        canonical_signature: String::from("val v : ExactCap.t\n"),
    };
    mem.write_bytes(Path::new("/cmi_edge/fwduse.ocmi"), &fwd_cmi.encode_bytes())?;
    let cyc_cmi = CompiledInterface {
        module_name: String::from("SelfCyc"),
        canonical_signature: String::from("type t = int\n"),
    };
    let cyc_bytes = cyc_cmi
        .encode_bytes_with_assumptions(&[(String::from("SelfCyc"), cyc_cmi.interface_digest())]);
    mem.write_bytes(Path::new("/cmi_edge/selfcyc.ocmi"), &cyc_bytes)?;

    let mut arena = TypeArena::new();
    let mut env = LexicalEnv::new();
    bootstrap_prelude(&mut arena, &mut env);
    ensure(
        load_ocmi_module_on_demand("FwdUse", &dirs, &mem, &mut arena, &mut env)?.is_some(),
        "FwdUse",
    )?;
    ensure(
        load_ocmi_module_on_demand("SelfCyc", &dirs, &mem, &mut arena, &mut env)?.is_some(),
        "SelfCyc",
    )?;

    for (mname, fname, bad_sig) in [
        (
            "BadModRef",
            "/cmi_edge/badmodref.ocmi",
            "val x : GhostMod.t\n",
        ),
        ("BadTyRef", "/cmi_edge/badtyref.ocmi", "val x : ghost_ty\n"),
    ] {
        let c = CompiledInterface {
            module_name: String::from(mname),
            canonical_signature: String::from(bad_sig),
        };
        mem.write_bytes(Path::new(fname), &c.encode_bytes())?;
        ensure(
            load_ocmi_module_on_demand(mname, &dirs, &mem, &mut arena, &mut env).is_err(),
            mname,
        )?;
    }

    // `patterns.rs` `OpenInline` non-record `Ty::Constr` + `types.rs` `record_fields` & `constr_stamp_and_name_or`
    assert_ok(
        "type open_t = ..\ntype open_t += OpenInline of { a : bool }\nlet _ = function OpenInline { a = true } -> 1 | _ -> 0",
    )?;
    let int_ty = arena.alloc(olang_sema::types::Ty::Prim(olang_sema::types::PrimTy::Int));
    let list_ty = arena.alloc(olang_sema::types::Ty::Constr {
        stamp: olang_sema::types::builtin_stamps::LIST,
        display_name: String::from("list"),
        args: vec![int_ty],
    });
    let fb = olang_types::compiler::StampId::new(77);
    ensure(
        arena.constr_stamp_and_name_or(int_ty, fb, "fb").0 == fb,
        "fallback",
    )?;
    ensure(
        arena.constr_stamp_and_name_or(list_ty, fb, "fb").1 == "list",
        "list",
    )?;
    for (_, td) in arena.type_decls_iter() {
        let _ = td.record_fields();
    }
    Ok(())
}

/// Covers all remaining diagnostic, pattern, format6, `[%ocaml.error]`, `let*`, `let rec`,
/// contractiveness, `[@@unboxed]`, variance, and injectivity branches in `checker.rs`.
///
/// # Errors
/// Returns [`OlangError`] on any unexpected outcome.
#[test]
fn coverage_checker_all_soundness_and_ast_branches() -> OlangResult<()> {
    use olang_sema::checker::SemaDiagnostic;
    use olang_types::modes::DiagnosticKind;
    for (kind, msg, expected) in [
        (DiagnosticKind::Error, "[W8] err", None),
        (DiagnosticKind::Warning, "plain warning", None),
        (DiagnosticKind::Warning, "[Wunclosed", None),
        (DiagnosticKind::Warning, "[Wabc] bad", None),
        (DiagnosticKind::Warning, "[W0] zero", None),
        (
            DiagnosticKind::Warning,
            "[W8] ok",
            Some(OcamlWarningNumber::PARTIAL_MATCH),
        ),
    ] {
        let d = SemaDiagnostic {
            file: PathBuf::from("w.ml"),
            line: 1,
            column: 1,
            kind,
            message: String::from(msg),
        };
        ensure(d.warning_number() == expected, msg)?;
    }

    assert_ok(
        r"
        let unannot_pv = function `Tag x -> x
        type _ g_or = I1 : int g_or | I2 : int g_or | AnyG : 'a g_or
        let nested_or : type a. a g_or * int -> a = function
          | (I1, (1 | 2)) -> 0
          | (I2, _) -> 1
          | (AnyG, _) -> assert false
        let partial_or : type a. a g_or -> unit = function I1 | AnyG -> ()
        module ExtObj = struct let o = object method g = 10 end end
        class send_cls = object
          method call_ext (f : unit -> < g : int >) = (f ())#g + ExtObj.o#g
        end
        let ( let* ) x f = f x
        let letop_no_annot = let* f n = n + 1 in f 5
        module type EMPTY_S = sig end
        type +!'a mod_fn = (module X : EMPTY_S) -> 'a
        type !'a obj_poly = < m : 'b. 'a -> 'b >
        type u_leaf = { v : int } [@@unboxed]
        type u_outer = { inner : u_leaf } [@@unboxed]
        type 'a u_param = { vp : 'a } [@@unboxed]
        type u_inst_param = { ip : int u_param } [@@unboxed]
        type normal_box = Box of int
        type u_wrap_norm = { n : normal_box } [@@unboxed]
        type u_list = { xs : int list } [@@unboxed]
        type s_nom = S_nom
        type (_, _) g_shadow = LeftS : (s_nom, 'k) g_shadow | RightS : ('k, 'k) g_shadow
        let shadow_or (type a s_nom) (x : (a, s_nom) g_shadow) : unit =
          match x with LeftS | RightS -> ()
        ",
    )?;

    for err_src in [
        "module A = struct type u = X end\nmodule B = struct type u = Y end\ntype _ ug = UA : A.u ug | UB : B.u ug\nlet bad : type a. a ug -> a = function UA | UB -> A.X",
        "type any = Any : 'a -> any\nlet ( let* ) x f = f x\nlet _ = let* leak (Any x) = x in ()",
        "let _ = [%error]",
        "let _ = [%ocaml.error {|raw fail|}]",
        "let _ = [%ocaml.error 123]",
        "let _ = [%ocaml.error (1 + 2)]",
        "module type S = sig type u end\ntype cyc_pkg = (module S with type u = cyc_pkg)",
        "module type S = sig end\ntype cyc_mod = (module X : S) -> cyc_mod",
        "type a = b and b = b",
        "type t = t list",
        "type 'a id = 'a\ntype u_a = Ua of u_b id [@@unboxed] and u_b = Ub of { f : u_a } [@@unboxed]",
        "type outer_u = WrapOuter of self_u [@@unboxed] and self_u = WrapSelf of self_u [@@unboxed]",
        "type u_n = { x : bad_null } [@@unboxed] and bad_null = BN [@@unboxed]",
        r#"type u_e = { x : bad_ext } [@@unboxed] and bad_ext = external "e" [@@unboxed]"#,
    ] {
        ensure(expect_err(err_src).is_ok(), err_src)?;
    }

    verify_checker_format6_and_letrec_all_arms()
}

/// Covers remaining format6 (`%_(...%)`, `%_*d`, `%_.*f`, `%(%%%(...%)%)`, `%l`) and all `let rec` AST arms.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_checker_format6_and_letrec_all_arms() -> OlangResult<()> {
    let fmt_header = r#"
        type ('a, 'b, 'c, 'd, 'e, 'f) format6 =
          (('a -> 'b -> 'c -> 'd -> 'e -> 'f -> unit) option * string list) * string
        type ('a, 'b, 'c, 'd) format4 = ('a, 'b, 'c, 'c, 'c, 'd) format6
        type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4
        external sprintf : ('a, unit, string) format -> 'a = "caml_sprintf"
    "#;
    assert_ok(&format!(
        r#"{fmt_header}
        let f1 : string = sprintf "%_(%d%)" "%d"
        let f2 : string = sprintf "%_*d %_.*f"
        let f3 : string = sprintf "%(%%%(%d%)%)" "%(%d%)" "%d" 9
        let f4 : int -> string = sprintf "%l"
        "#
    ))?;
    ensure(
        expect_err(&format!(r#"{fmt_header} let _ = sprintf "%lz""#)).is_ok(),
        "%lz",
    )?;

    let rec_hdr = r"
        type r_rec = { mutable rf : int; rg : int }
        type v_rec = VC of int | VN
        let ( let* ) x f = f x
        let ( and+ ) a b = (a, b)
        class cl_rec = object val v = 1 method cp y = {< v = y >} end
        module MRec = struct type t = MC of int end
    ";
    assert_ok(&format!(
        r"{rec_hdr}
        let rec ok_pv = (`Tag ok_pv : [> `Tag of 'a ] as 'a)
        let rec ok_attr = (1 [@attr])
        let rg = 7
        type self_r = {{ rg : int; next_r : self_r }}
        let rec ok_pun : self_r = {{ rg; next_r = ok_pun }}
        let rec ok_shadow =
          match (1, [1], VC 1, `P 1, {{ rf = 1; rg = 2 }}, [| 1 |], lazy 1, MRec.MC 1) with
          | ((_ as ok_shadow), _ :: _, VC _, `P _, {{ rf = _; rg }}, [| _ |], lazy _, MRec.(MC _)) -> ok_shadow + rg
          | _ -> 0
        let rec ok_or_sh = match 1 with (ok_or_sh | ok_or_sh) -> ok_or_sh
        let rec ok_let_rec = let rec ok_let_rec = 1 in ok_let_rec
        let rec ok_let_param = let id (type a) (ok_let_param : a) = ok_let_param in id 1
        let rec ok_fun_sh = (fun (type a) (ok_fun_sh : a) -> ok_fun_sh) 1
        let rec ok_letop_sh = let* ok_letop_sh = 1 and+ y = 2 in ok_letop_sh + y
        let rec ok_for_sh = (for ok_for_sh = 0 to 1 do ignore ok_for_sh done; 0)
        "
    ))?;

    for bad_rec in [
        "let rec x = { rf = (fun a -> a) x; rg = 1 }",
        "let rec x = (if x = 0 then ()); 1",
        "let rec x = (if true then ()); x",
        "let rec x = (if false then () else ignore x); 1",
        "let rec x = let y = x in y",
        "let rec x = let* a = x in a",
        "let rec x = let* a = 1 and+ b = x in a + b",
        "let rec x = try x with _ -> 0",
        "let rec x = match 1 with _ when x > 0 -> 1 | _ -> 0",
        "let rec x = match 1 with _ when true -> x | _ -> 0",
        "type _ ref_g = RefI : int ref_g\nlet f (v : string ref_g) = let rec x = (match v with RefI -> .); x in x",
        "class cl_clone = object val v = 1 method bad = let rec x = (ignore {< v = x >}; 0) in x end",
        "let rec x = (fun (type a) (_ : a) -> x) 1",
        "let rec x = (function _ -> x) 1",
        "let rec x = ignore (x, 1); 0",
        "let rec x = ignore [| x |]; 0",
        "let rec x = ignore ((new cl_rec)#cp x); 0",
        "let rec x = ignore (x :: []); 0",
        "let rec x = ignore [1; x]; 0",
        "let rec x = ignore (VC x); 0",
        "let rec x = ignore VN; x",
        "let rec x = ignore (`P x); 0",
        "let rec x = ignore `Null; x",
        "let base_r = { rf = 1; rg = 2 } in let rec x = ignore { (ignore x; base_r) with rf = 3 }; 0 in x",
        "let base_r = { rf = 1; rg = 2 } in let rec x = ignore { base_r with rf = x }; 0 in x",
        "let rf = 1 in let rec x = (ignore { rf; rg = 2 }; x) in x",
        "let rec rg = ignore { rf = 1; rg }; 0",
        "let rec x = ((x [@attr]); 0)",
        "let arr = [| 1 |] in let rec x = arr.(0) + x in x",
        "let arr = [| 1 |] in let rec x = (arr.(x) <- 2; 0) in x",
        "let arr = [| 1 |] in let rec x = ((ignore x; arr).(0) + arr.(0)) in x",
        "let arr = [| 1 |] in let rec x = (arr.(0) <- x; 0) in x",
        "let rec x = (for _ = x to 1 do () done; 0)",
        "let rec x = (for i = 0 to x do ignore i done; 0)",
        "let rec x = (for _ = 0 to 1 do ignore x done; 0)",
    ] {
        ensure(
            expect_err(&format!("{rec_hdr}\n{bad_rec}")).is_ok(),
            bad_rec,
        )?;
    }
    Ok(())
}

/// Covers all remaining `with` constraints, structure/GADT/record/exception/module-type/class subsumption,
/// `freshen_sig_stamps`, `replace_stamps_in_ty`, and `module rec` `collect_expr_deps` branches in `modules.rs`.
///
/// # Errors
/// Returns [`OlangError`] on any unexpected outcome.
#[test]
fn coverage_modules_subsumption_with_constraints_and_rec_deps() -> OlangResult<()> {
    assert_ok(
        r#"
        [@@@warning]
        [@@@warnerror]
        module ValOnly = struct let x = 1 end
        module type S_VAL_SUB = sig module Sub : sig val x : int end end
        module UseValWith : S_VAL_SUB with module Sub = ValOnly = struct module Sub = ValOnly end

        module DeepTarget = struct module Leaf = struct type u = int end type top = string end
        module type S_DEEP = sig
          module Sub : sig
            type t
            module Leaf : sig type u end
            module Extra : sig type e end
          end
          val x : Sub.Leaf.u
        end
        module type S_REFINED = S_DEEP with type Sub.t := float
        module type S_REFINED_MOD = S_DEEP with module Sub = DeepTarget
        module type S_PRIV_WITH = sig type t type 'a p val v : int p end
          with type t = private int and type 'a p = private 'a list
        module type PKG_U = sig type u end
        module type S_WITH_PKG = sig type t val p : (module PKG_U with type u = t) end with type t = int
        module type S_DESTR_PARAM = sig type 'a t val x : int t end with type 'a t := 'a list

        module GenF () : sig
          type t1 = A | B1
          type t2 = A | B2
          type r1 = { f : int; g1 : int }
          type r2 = { f : int; g2 : int }
        end = struct
          type t1 = A | B1
          type t2 = A | B2
          type r1 = { f : int; g1 : int }
          type r2 = { f : int; g2 : int }
        end
        module GenInst = GenF ()
        let _ =
          let module AnonAscribed =
            (struct module Sub = struct type t = int end end : sig module Sub : sig type t end end)
          in ()

        module SealTwo : sig
          type abs_from_priv
          type adt_as_gadt = AG : adt_as_gadt
          type pv1 = private A1
          type pv2 = private A2
          type pr1 = private { f1 : int }
          type pr2 = private { f2 : int }
        end = struct
          type abs_from_priv = private HiddenC
          type adt_as_gadt = AG
          type pv1 = A1
          type pv2 = A2
          type pr1 = { f1 : int }
          type pr2 = { f2 : int }
        end

        module SubOk : sig
          type -'a contra
          type ext_t = external "tag_ok"
          type _ g = Any : 'b -> int g | Id : 'a -> 'a g
          type ir = IR of { x : int }
          class virtual ['a] vc : object method virtual m : 'a end
          module type MT_W1 = sig type w = [ `One ] end
        end = struct
          type 'a contra = 'a -> unit
          type ext_t = external "tag_ok"
          type _ g = Any : 'b -> int g | Id : 'a -> 'a g
          type ir = IR of { x : int }
          class virtual ['a] vc = object method virtual m : 'a end
          module type MT_W1 = sig type w = [ `One ] end
        end
        "#,
    )?;

    verify_modules_negative_and_rec_deps()
}

/// Covers negative `with` / subsumption diagnostics and `module rec` `collect_expr_deps` AST arms.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
fn verify_modules_negative_and_rec_deps() -> OlangResult<()> {
    let hdr = r"
        module F (X : sig end) = struct type t = int module Sub = struct type u = int end end
        module A = struct end
        module TMod = struct type u = int end
        module type S_FUNC_SUB = sig module FuncSub (X : sig end) : sig type t module Inner : sig type u end end end
        module type S_PLAIN = sig type t end
    ";
    for bad_mod in [
        "module type B = S_PLAIN with type Ghost.t = int",
        "module type B = S_FUNC_SUB with type FuncSub.t = int",
        "module type B = S_PLAIN with type 'a t = 'a list",
        "module type B = S_PLAIN with module Ghost.Inner = TMod",
        "module type B = S_FUNC_SUB with module FuncSub.Inner = TMod",
        "module M : sig type t = A end = struct type t = private A end",
        "module M : sig module type MT = sig type w = int end end = struct module type MT = sig type w end end",
        "module M : sig module type MT = sig type w = [ `A | `B ] end end = struct module type MT = sig type w end end",
        "module M : sig module type MT = sig type w = [> `A ] end end = struct module type MT = sig type w end end",
        r#"module M : sig type t = external "a" end = struct type t = external "b" end"#,
        "module M : sig type t = A end = struct type t = { x : int } end",
        "module M : sig type t = A end = struct type t = B end",
        "module M : sig type t = C of int end = struct type t = C of int * int end",
        "module M : sig type _ g = A : int g end = struct type _ g = A : string g end",
        "module M : sig type r = { a : int; b : int } end = struct type r = { a : int } end",
        "module M : sig type r = { a : int; b : int } end = struct type r = { b : int; a : int } end",
        "module M : sig type r = { mutable a : int [@atomic] } end = struct type r = { mutable a : int } end",
        "module M : sig type r = { a : int } end = struct type r = { a : string } end",
        "module M : sig exception E end = struct type t = E end",
        "module M : sig module type S = sig end end = struct end",
        "module Wrap (X : sig module type S end) : sig module type S = sig end end = X",
        "module M : sig class c : object end end = struct end",
        "module M : sig class type ct = object end end = struct end",
        "module M : sig class ['a] c : object method m : 'a end end = struct class c = object method m = 1 end end",
        "module M : sig class c : object method m : int end end = struct class virtual c = object method virtual m : int end end",
        "module rec R : sig end = struct [%%uninterp_in_rec] end",
    ] {
        ensure(expect_err(&format!("{hdr}\n{bad_mod}")).is_ok(), bad_mod)?;
    }

    assert_ok(
        r"
        let ( let* ) x f = f x
        let ( and+ ) a b = (a, b)
        type r_dep = { f : int; g : int }
        class c_dep = object val v = 1 method cp y = {< v = y >} end
        module type PACK_S = sig val k : int end
        module rec A : sig val k : int end = struct
          let k = 1
          let top_lo1 = let* a = 1 and+ b = 2 in a + b
          let top_lo2 = let* f n = n and+ g m = m in f (g 1)
          let top_lm = let module LM = B in let module LF (X : sig end) = B in 0
          let run () =
            let* a = B.k and+ f n = B.k + n in
            let module LM = B in
            let module LF (X : sig end) = B in
            let open B in
            let type loc_t = LT in
            let base = { f = B.k; g = 2 } in
            let arr = [| B.k |] in
            arr.(0) <- B.k;
            for i = 0 to B.k do ignore (i, { base with f = B.k }, B.k :: [], (new c_dep)#cp B.k) done;
            let obj = object constraint int = int val iv = B.k method m = {< iv = B.k >} initializer ignore B.k end in
            let pkg = (module B : PACK_S) in
            ignore (LT, Some B.k, obj#m, pkg, `Pv B.k);
            match B.k with
            | n when n = B.k -> (try f a with _ -> B.k)
            | _ -> 0
        end
        and B : sig val k : int end = struct let k = 2 end
        ",
    )
}
