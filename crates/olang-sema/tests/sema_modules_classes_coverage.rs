// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Module calculus, functors, `module rec`, `.ocmi` codec, classes, objects, and `:>` subtyping coverage tests.

use std::path::{Path, PathBuf};

use olang_error::{OlangError, OlangResult};
use olang_ports::fs::{FsPort, InMemoryFs};
use olang_sema::{
    SemaConfig, check_implementation, check_interface, cmi::CompiledInterface,
    dump_symbols_implementation, dump_symbols_interface, emit_verified_cmi,
};

/// Non-panicking boolean assertion helper.
///
/// # Arguments
/// * `cond` - Expected `true` predicate.
/// * `msg` - Failure label.
///
/// # Errors
/// Returns [`OlangError::CliUsage`] if `cond` is `false`.
fn check(cond: bool, msg: &str) -> OlangResult<()> {
    if cond {
        Ok(())
    } else {
        Err(OlangError::CliUsage {
            tool: "sema_modules_classes_coverage",
            message: msg.to_owned(),
        })
    }
}

/// Checks `src` as `.ml` and asserts zero errors and zero warnings.
///
/// # Arguments
/// * `src` - OCaml 5.5.2 implementation source.
///
/// # Errors
/// Returns [`OlangError`] on failure.
fn ok_ml(src: &str) -> OlangResult<()> {
    let typed = check_implementation(Path::new("m.ml"), src, &SemaConfig::default(), None)?;
    check(typed.warnings.is_empty(), "expected zero warnings")
}

/// Asserts that `src` fails semantic analysis with an error containing `substr`.
///
/// # Arguments
/// * `src` - Ill-typed OCaml 5.5.2 source.
/// * `substr` - Expected error message substring.
///
/// # Errors
/// Returns [`OlangError`] if `src` unexpectedly succeeds or misses `substr`.
fn err_ml(src: &str, substr: &str) -> OlangResult<()> {
    let Err(err) = check_implementation(Path::new("m_err.ml"), src, &SemaConfig::default(), None)
    else {
        return check(false, &format!("expected error '{substr}' in: {src}"));
    };
    let rendered = err
        .format_compiler_diagnostic()
        .unwrap_or_else(|| err.to_string());
    check(
        rendered.contains(substr),
        &format!("expected '{substr}', got '{rendered}'"),
    )
}

/// Exercises structures, signatures, `with` sharing & destructive `:=`, `include`, `open`,
/// applicative/generative functors, first-class modules, and OCaml 5.5 `(module M : S) -> ...`!
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn modules_functors_with_constraints_and_first_class_covered() -> OlangResult<()> {
    ok_ml(
        r#"
        [@@@ocaml.text "module header"]
        module type S = sig
          type t
          type 'a box = 'a list
          val zero : t
          val bump : t -> int
          exception E of int
          module Sub : sig type u val x : int end
          module type Inner
          class c : object method m : int end
          class type ct = object method m : int end
        end

        module ConcreteSub = struct
          type u = string
          let x = 7
        end

        module Raw = struct
          let helper = 99
          type t = int
          type 'a box = 'a list
          exception E of int
          let zero = 0
          let bump n = n + helper
          module Sub = ConcreteSub
          module type Inner = sig end
          class c = object method m = 1 end
          class type ct = object method m : int end
        end

        module Ascribed : S with type t = int and module Sub = ConcreteSub = Raw
        module Erased : S with type t := int and module Sub := ConcreteSub = struct
          type 'a box = 'a list
          let zero = 0
          let bump n = n + 1
          exception E of int
          module type Inner = sig end
          class c = object method m = 2 end
          class type ct = object method m : int end
        end

        module Included = struct
          include Ascribed
          open ConcreteSub
          let total = bump zero + x
        end

        module type Recovered = module type of Raw
        module type AliasSig = sig module SubAlias = ConcreteSub end
        "#,
    )?;

    ok_ml(
        r"
        module type Seed = sig
          type t
          val x : t
        end

        module AppId (X : Seed) = struct
          type out = X.t option
          let wrap = Some X.x
        end

        module IntSeed = struct
          type t = int
          let x = 42
        end

        module A1 = AppId (IntSeed)
        module A2 = AppId (IntSeed)
        let same_applicative : A1.out = A2.wrap
        let path_proj (v : AppId(IntSeed).out) : A1.out = v

        module GenMake () : sig type t val v : t end = struct
          type t = int
          let v = 0
        end
        module G = GenMake ()

        let pack_and_unpack flag =
          let p1 = (module IntSeed : Seed with type t = int) in
          let p2 : (module Seed with type t = int) =
            if flag then p1 else (module struct type t = int let x = 9 end)
          in
          let anon = (module IntSeed) in
          let module U1 = (val p2 : Seed with type t = int) in
          let module U2 = (val anon) in
          let extract (module M : Seed with type t = int) = M.x in
          U1.x + extract p2 + (let _ = U2.x in 0)

        let dep_fn (module M : Seed) (y : M.t) : M.t = y
        let dep_res : int = dep_fn (module IntSeed) 123
        ",
    )
}

/// Exercises `module rec` safe initialization vs static Tarjan SCC cycle rejection and negative module errors.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn recursive_modules_and_negative_module_diagnostics_covered() -> OlangResult<()> {
    ok_ml(
        r"
        module type MutS = sig
          module rec A : sig val f : int -> int end
          and B : sig val g : int -> int end
        end

        module rec SafeA : sig
          val f : int -> int
        end = struct
          let f n = if n <= 0 then 0 else SafeB.g (n - 1)
        end
        and SafeB : sig
          val g : int -> int
        end = struct
          let g n = SafeA.f n + 1
        end
        ",
    )?;

    for (src, expected) in [
        (
            "module rec A : sig val x : int end = struct let x = B.x end\nand B : sig val x : int end = struct let x = A.x end",
            "unsafe recursive definition",
        ),
        (
            "module rec A : sig val x : int end = A",
            "unsafe recursive definition",
        ),
        (
            "module M : sig val missing : int end = struct end",
            "missing",
        ),
        (
            "module M : sig val x : string end = struct let x = 42 end",
            "signature mismatch",
        ),
        ("module M : sig type t end = struct end", "missing"),
        (
            "module type S = sig end with type missing_t = int",
            "unbound type in 'with type'",
        ),
        (
            "module type S = sig end with type missing_t := int",
            "unbound type in 'with type :='",
        ),
        (
            "module Concrete = struct end\nmodule type S = sig end with module M = Concrete",
            "unbound module in 'with module'",
        ),
        (
            "module Concrete = struct end\nmodule type S = sig end with module M := Concrete",
            "unbound module in 'with module :='",
        ),
        (
            "module Plain = struct end\nmodule Bad = Plain ()",
            "not a functor",
        ),
        (
            "module F () = struct end\nmodule Arg = struct end\nmodule Bad = F (Arg)",
            "functor argument mismatch",
        ),
        ("module Bad = (val 42)", "first-class module package type"),
        (
            "module type S = sig type t end\nlet f (module M : S) = ()\nlet () = f 42",
            "expected (module M) argument",
        ),
    ] {
        err_ml(src, expected)?;
    }
    Ok(())
}

/// Exercises immediate objects, classes, multiple inheritance, virtual/private guards, and `:>` subtyping.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn objects_classes_inheritance_and_subtyping_covered() -> OlangResult<()> {
    ok_ml(
        r#"
        class virtual base_counter (init_v : int) = object (self)
          val count_imm = init_v
          val mutable count_mut = init_v
          method virtual step : int
          method private helper = count_imm + self#step
          method bump = count_mut <- count_mut + self#helper; count_mut
          method cloned n = {< count_mut = n >}
          initializer count_mut <- count_mut + 1
        end

        class extra_mixin = object
          method tag = "mix"
        end

        class ['a] concrete_box (item : 'a) = object
          inherit base_counter 0 as super_c
          inherit extra_mixin
          val held : 'a = item
          method step = 2
          method get_item = held
          method via_super = super_c#bump
        end

        class fun_cls = fun (x : int) -> object method v = x end
        class applied_cls = fun_cls 10
        class let_cls = let base = 5 in object method v = base end

        class type ['a] view_ct = object
          method get_item : 'a
          method tag : string
        end

        class constrained_cls = (concrete_box : int -> [int] view_ct)

        let exercise_oop () =
          let b = new concrete_box 42 in
          let _ = (b#bump, b#via_super, b#tag, b#get_item, (b#cloned 9)#bump) in
          let imm = object (self)
            val mutable s = 1
            method get = s
            method inc = s <- self#get + 1
            constraint int = int
          end in
          imm#inc;
          let wide : < get : int > = (imm :> < get : int >) in
          let fn_sub : (< a : int; b : int > -> [ `A ]) =
            ((fun (o : < a : int >) -> `A) : (< a : int > -> [ `A ]) :> (< a : int; b : int > -> [> `A ]))
          in
          let _ = fn_sub in
          let use_class_row (x : #extra_mixin) = x#tag in
          (wide#get, use_class_row b)
        "#,
    )?;

    for (src, expected) in [
        (
            "class virtual vc = object method virtual m : int end\nlet x = new vc",
            "virtual",
        ),
        (
            "class bad = object method virtual m : int end",
            "virtual member",
        ),
        (
            "let o = object method virtual m : int end",
            "virtual member",
        ),
        (
            "let o = object val x = 1 method bad = x <- 2 end",
            "immutable instance variable",
        ),
        ("let f () = missing_ivar <- 1", "unbound instance variable"),
        ("let x = (42 :> string)", "not compatible"),
    ] {
        err_ml(src, expected)?;
    }
    Ok(())
}

/// Exercises `.ocmi` binary serialization/corruption, `-I` separate compilation, sibling `.mli`, and symbol dumps.
///
/// # Errors
/// Returns [`OlangError`] on test failure.
#[test]
fn cmi_codec_separate_compilation_and_symbol_dumps_covered() -> OlangResult<()> {
    let rich_mli = r#"
        type abstract_t
        type +'a alias_t = 'a list
        type color = Red | Rgb of int * int * int | Named of { label : string }
        type rec_t = { a : int } [@@unboxed]
        type rec_mut_t = { ma : int; mutable mb : string }
        type open_t = ..
        type 'a open_reexp = 'a Effect.t = ..
        type ext_t = external "ext_tag"
        val zero : abstract_t
        exception Boom of string
        module Sub : sig val k : int end
        module F (X : sig type t end) : sig type out = X.t list end
        module Gen () : sig type g end
        module type AbstractMT
        module type ManifestMT = sig val z : int end
        class c : int -> object val mutable x : int method m : int end
        class type ct = object method m : int end
    "#;

    let mem = InMemoryFs::new();
    mem.create_dir_all(Path::new("/inc"))?;
    let cfg = SemaConfig {
        include_dirs: vec![PathBuf::from("/inc")],
        emit_ocmi_output: Some(PathBuf::from("/inc/rich.ocmi")),
        ..SemaConfig::default()
    };
    let typed_mli = check_interface(Path::new("/inc/rich.mli"), rich_mli, &cfg, Some(&mem))?;
    let canonical = emit_verified_cmi(&typed_mli, Path::new("/inc/rich.mli"), &cfg, Some(&mem))?;
    check(
        canonical.contains("type abstract_t")
            && canonical.contains("module F")
            && mem.exists(Path::new("/inc/rich.ocmi")),
        "rich .ocmi emitted",
    )?;

    // Separate compilation consumer loading `/inc/rich.ocmi` + sibling `consumer.mli` conformance!
    mem.write_bytes(Path::new("/inc/other.txt"), b"ignored non-ocmi")?;
    mem.write_bytes(
        Path::new("/inc/consumer.mli"),
        b"val imported : Rich.abstract_t\n",
    )?;
    let consumer_src = "let helper = 1\nlet imported = Rich.zero\n";
    let typed_consumer = check_implementation(
        Path::new("/inc/consumer.ml"),
        consumer_src,
        &cfg,
        Some(&mem),
    )?;
    check(
        typed_consumer.mli_coercion.is_some() && !format!("{typed_consumer:?}").is_empty(),
        "sibling .mli coercion computed",
    )?;

    let (sym_ml, _) = dump_symbols_implementation(
        Path::new("/inc/consumer.ml"),
        consumer_src,
        &cfg,
        Some(&mem),
    )?;
    let (sym_mli, _) = dump_symbols_interface(
        Path::new("/inc/consumer.mli"),
        "val imported : Rich.abstract_t\n",
        &cfg,
        Some(&mem),
    )?;
    check(
        sym_ml.contains("DEF") && sym_mli.contains("imported"),
        "dump_symbols ml and mli",
    )?;

    // Corrupt `.ocmi` envelopes rejected cleanly
    let valid_bytes = mem.read_bytes(Path::new("/inc/rich.ocmi"))?;
    let mut bad_hash = valid_bytes;
    if let Some(last) = bad_hash.last_mut() {
        *last ^= 0xFF;
    }
    for bad in [
        b"short".to_vec(),
        b"BADMAGIC\x010000000000000000000000000000000000000000".to_vec(),
        bad_hash,
    ] {
        check(
            CompiledInterface::decode_bytes(Path::new("bad.ocmi"), &bad).is_err(),
            "corrupted .ocmi rejected",
        )?;
    }
    Ok(())
}
