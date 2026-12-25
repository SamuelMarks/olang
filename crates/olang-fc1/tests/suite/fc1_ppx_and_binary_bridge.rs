// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Nested module deriving, PPX JSON location/cookie envelopes, and `Caml1999M`/`N` binary AST bridge tests.

use super::fc1_deriving_suite::{
    check, clone_val, compile_derived_pair_to_llvm_dialect, populate_stdlib_ocmis_for_deriving,
};
use olang_error::OlangError;
use olang_error::OlangResult;
use olang_fc1::Fc1Command;
use olang_fc1::PpxBinaryBridgePolicy;
use olang_fc1::PpxInputOrigin;
use olang_fc1::PpxLocationDirective;
use olang_fc1::PpxStageOptions;
use olang_fc1::PpxSyntaxKind;
use olang_fc1::convert_binary_ast_to_source;
use olang_fc1::convert_binary_ast_to_source_with_bridge;
use olang_fc1::decode_ppx_output_payload;
use olang_fc1::detect_binary_ast_magic;
use olang_fc1::execute_fc1_with_ports;
use olang_fc1::expand_builtin_deriving;
use olang_fc1::is_binary_ast_magic_rejection;
use olang_fc1::load_filtered_source;
use olang_fc1::load_filtered_source_with_cookies;
use olang_fc1::parse_ppx_cookie;
use olang_fc1::resolve_ocaml_ast_bridge_cmd;
use olang_fc1::resolve_ppx_binary_bridge_policy;
use olang_fc1::run_ppx_pipeline_with_cookies;
use olang_fc1::run_ppx_pipeline_with_options;
use olang_mlir::MeliorBackend;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_ports::fs::current_process_nonce;
use olang_ports::process::CommandOutput;
use olang_ports::process::OSProcessRunner;
use olang_ports::process::RecordedProcessRunner;
use olang_types::modes::ProcessExitCode;
use std::path::Path;
use std::path::PathBuf;

/// Enqueues a synthetic [`CommandOutput`] on `runner`.
///
/// # Arguments
/// * `runner` - Target [`RecordedProcessRunner`].
/// * `code` - Process exit status code.
/// * `stdout` - Raw stdout bytes.
/// * `stderr` - Raw stderr bytes.
fn push_proc(runner: &RecordedProcessRunner, code: i32, stdout: &[u8], stderr: &[u8]) {
    runner.push_response(Ok(CommandOutput {
        exit_code: ProcessExitCode::new(code),
        raw_stdout: stdout.to_vec(),
        raw_stderr: stderr.to_vec(),
        duration_ms: 1,
    }));
}

/// Covers all nested module, functor, recursive-module, module-type, `with`, `module type of`, and `include` paths.
///
/// # Errors
/// Returns [`OlangError`] if any nested module or signature deriving expansion fails.
#[test]
fn builtin_deriving_nested_modules_functors_and_signatures_covered() -> OlangResult<()> {
    let impl_nested = r"
let top_val = 1
module PlainAlias = List
module Sub = struct
  type t = A [@@deriving eq]
end
module F (X : sig type t [@@deriving eq, sexp_of_lite] end) () : sig type u [@@deriving eq, sexp_of_lite] end = struct
  type u = U of F(Sub).t [@@deriving eq, sexp_of_lite]
end
type 'b explicit_gadt =
  | RichEx : type e. Sub.t * e list * int * e * [ `Empty | `One of e | e Sub.pv ] * (e -> e) * 'b -> 'b explicit_gadt
  | InlineEx : type e. { ex_val : e; ex_plain : int } -> 'b explicit_gadt
[@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
module MF = functor (X : sig type t [@@deriving eq] end) -> functor () ->
  (struct type r = R [@@deriving eq] end : sig type r [@@deriving eq] end)
module AppNamed = (functor (X : sig end) -> struct type a = A [@@deriving eq] end) (struct type b = B [@@deriving eq] end)
module AppUnit = (functor () -> struct type a = A [@@deriving eq] end) ()
module rec R1 : sig type t [@@deriving eq] end = struct type t = R [@@deriving eq] end
module type SConcrete = sig type t [@@deriving eq] end
module type SAbstract
include struct type inc_t = Inc [@@deriving eq] end
";
    let expanded_impl = expand_builtin_deriving(
        Path::new("nested.ml"),
        PpxSyntaxKind::Implementation,
        impl_nested,
        &[],
    )?;
    check(
        expanded_impl.contains("let rec equal_inc_t")
            && expanded_impl.contains("val equal_u")
            && expanded_impl.contains("let module Olang_f_ = F(Sub) in Olang_f_.equal")
            && expanded_impl.contains("let module Olang_f_ = F(Sub) in Olang_f_.sexp_of_t")
            && expanded_impl.contains("equal_explicit_gadt")
            && !expanded_impl.contains("deriving"),
        "nested .ml structures and functors expanded",
    )?;

    let intf_nested = r"
val top_val : int
module Sub : sig
  type t [@@deriving eq]
end
module F (X : sig type t [@@deriving eq] end) () : sig type u [@@deriving eq] end
module MF : functor (X : sig type t [@@deriving eq] end) -> functor () -> sig type r [@@deriving eq] end
module rec R1 : sig type t [@@deriving eq] end
module type SConcrete = sig type t [@@deriving eq] end
module type SAbstract
module type SAlias = SConcrete
module type SWith = sig type t type w [@@deriving eq] end with type t = int
module type SOf = module type of struct type m = M [@@deriving eq] end
include sig type inc_s [@@deriving eq] end
type abs_ok [@@deriving show]
type open_ok = .. [@@deriving eq]
";
    let expanded_intf = expand_builtin_deriving(
        Path::new("nested.mli"),
        PpxSyntaxKind::Interface,
        intf_nested,
        &[],
    )?;
    check(
        expanded_intf.contains("val equal_inc_s")
            && expanded_intf.contains("val equal_w")
            && expanded_intf.contains("let rec equal_m")
            && expanded_intf.contains("val pp_abs_ok")
            && expanded_intf.contains("val equal_open_ok")
            && !expanded_intf.contains("deriving"),
        "nested .mli signatures, ModType::With, and ModuleTypeOf expanded",
    )
}

/// Covers `serde_json` location envelopes, `--cookie`, `detect_binary_ast_magic`, and `Caml1999M`/`N` bridges.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
#[test]
fn json_locations_cookies_and_binary_ast_bridge_fully_covered() -> OlangResult<()> {
    exercise_json_locations_and_cookie_parsing()?;
    exercise_binary_magic_and_ast_conversion_helpers()?;
    exercise_as_ppx_binary_bridge_and_filtered_loader()
}

/// Covers `PpxLocationDirective` JSON envelopes, `parse_ppx_cookie`, and `--cookie` CLI commands.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
fn exercise_json_locations_and_cookie_parsing() -> OlangResult<()> {
    let loc_dir = PpxLocationDirective {
        line: 1,
        file: String::from("orig.ml"),
        source_line: Some(10),
    };
    let pol = PpxBinaryBridgePolicy::default();
    let st_opts = PpxStageOptions::default();
    check(
        loc_dir == clone_val(&loc_dir)
            && pol == clone_val(&pol)
            && pol == PpxBinaryBridgePolicy::AutoDetect
            && st_opts == clone_val(&st_opts)
            && !format!("{loc_dir:?}{pol:?}{st_opts:?}").is_empty(),
        "PPX location and bridge option traits",
    )?;

    let env_json = r#"{
      "source": "let a = 1\nlet b = 2",
      "locations": [
        {"line": 0, "file": "gen0.ml"},
        {"line": 2, "file": "gen2.ml", "source_line": 25},
        {"line": 9, "file": "tail.ml"}
      ]
    }"#;
    let decoded = decode_ppx_output_payload(Path::new("u.ml"), env_json)?;
    check(
        decoded.contains("# 1 \"gen0.ml\"\nlet a = 1")
            && decoded.contains("# 25 \"gen2.ml\"\nlet b = 2")
            && decoded.contains("# 9 \"tail.ml\""),
        "JSON locations directive splicing",
    )?;

    check(
        parse_ppx_cookie("olang-fc1", " library-name = \"my_lib\" ")?
            == (String::from("library-name"), String::from("\"my_lib\"")),
        "valid parse_ppx_cookie",
    )?;
    for bad_cookie in ["no_eq", "=val", "key=", "bad key=1"] {
        check(
            parse_ppx_cookie("olang-fc1", bad_cookie).is_err(),
            "invalid cookie rejected",
        )?;
    }

    for bad_args in [
        vec![String::from("--cookie")],
        vec![
            String::from("--cookie"),
            String::from("bad"),
            String::from("a.ml"),
        ],
        vec![String::from("--cookie=bad"), String::from("a.ml")],
    ] {
        check(
            Fc1Command::parse(&bad_args).is_err(),
            "bad --cookie CLI rejected",
        )?;
    }

    let fs = InMemoryFs::new();
    fs.write_bytes(
        Path::new("/ck/lib.ml"),
        b"type t = A | B [@@deriving eq, ord]\nlet ok = equal A A && compare A B < 0\n",
    )?;
    let cmd = Fc1Command::parse(&[
        String::from("--cookie"),
        String::from("library-name=\"my_lib\""),
        String::from("--cookie=version=1"),
        String::from("-emit-llvm-dialect"),
        String::from("/ck/lib.ml"),
    ])?;
    let mut be = MeliorBackend::new();
    let exec = execute_fc1_with_ports(&cmd, &fs, &OSProcessRunner, &mut be)?;
    check(
        exec.stdout.contains("llvm.func") && exec.stderr.is_empty(),
        "--cookie + built-in [@@deriving] lowered end-to-end",
    )
}

/// Covers `detect_binary_ast_magic`, policy/bridge resolvers, and `convert_binary_ast_to_source*`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
fn exercise_binary_magic_and_ast_conversion_helpers() -> OlangResult<()> {
    check(
        detect_binary_ast_magic(b"Caml1999M035\x00\x01") == Some(PpxSyntaxKind::Implementation)
            && detect_binary_ast_magic(b"Caml1999N035\x00\x01") == Some(PpxSyntaxKind::Interface)
            && detect_binary_ast_magic(b"Caml1999Q035").is_none()
            && detect_binary_ast_magic(b"let x = 1").is_none()
            && detect_binary_ast_magic(b"").is_none(),
        "detect_binary_ast_magic",
    )?;
    check(
        resolve_ppx_binary_bridge_policy(Some("1")) == PpxBinaryBridgePolicy::ForceBinaryBridge
            && resolve_ppx_binary_bridge_policy(Some(" TRUE "))
                == PpxBinaryBridgePolicy::ForceBinaryBridge
            && resolve_ppx_binary_bridge_policy(Some("0")) == PpxBinaryBridgePolicy::AutoDetect
            && resolve_ppx_binary_bridge_policy(None) == PpxBinaryBridgePolicy::AutoDetect,
        "resolve_ppx_binary_bridge_policy",
    )?;
    check(
        resolve_ocaml_ast_bridge_cmd(None)? == vec![String::from("ocamlc")]
            && resolve_ocaml_ast_bridge_cmd(Some("   "))? == vec![String::from("ocamlc")]
            && resolve_ocaml_ast_bridge_cmd(Some("mock-ocamlc -rectypes"))?
                == vec![String::from("mock-ocamlc"), String::from("-rectypes")]
            && resolve_ocaml_ast_bridge_cmd(Some("'unclosed")).is_err(),
        "resolve_ocaml_ast_bridge_cmd",
    )?;
    check(
        is_binary_ast_magic_rejection("Error: Ast_io.Not_a_binary_ast")
            && is_binary_ast_magic_rejection("File is a source file, expected a binary AST")
            && !is_binary_ast_magic_rejection("Error: Syntax error"),
        "is_binary_ast_magic_rejection",
    )?;

    let fs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let impl_file = Path::new("/bin_ast/unit\"q.ml");
    let intf_file = Path::new("/bin_ast/unit.mli");

    push_proc(&runner, 0, b"let x = 42\n", b"");
    let s1 = convert_binary_ast_to_source_with_bridge(
        impl_file,
        PpxSyntaxKind::Implementation,
        b"Caml1999M035payload",
        Some("mock-ocamlc -I /inc"),
        &fs,
        &runner,
    )?;
    push_proc(&runner, 0, b"# 1 \"kept.ml\"\nlet x = 9\n", b"");
    let s2 = convert_binary_ast_to_source(
        impl_file,
        PpxSyntaxKind::Implementation,
        b"Caml1999M035payload",
        &fs,
        &runner,
    )?;
    push_proc(&runner, 0, b"   ", b"val x : int\n");
    let s3 = convert_binary_ast_to_source_with_bridge(
        intf_file,
        PpxSyntaxKind::Interface,
        b"Caml1999N035payload",
        None,
        &fs,
        &runner,
    )?;
    check(
        s1.starts_with("# 1 \"/bin_ast/unit'q.ml\"\nlet x = 42")
            && s2.starts_with("# 1 \"kept.ml\"")
            && s3.contains("val x : int"),
        "convert_binary_ast_to_source stdout, # header, and stderr fallback",
    )?;

    exercise_convert_binary_ast_error_paths(&fs, &runner, impl_file)
}

/// Exercises all failure branches in [`convert_binary_ast_to_source_with_bridge`].
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] test double.
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `impl_file` - Logical `.ml` path.
///
/// # Errors
/// Returns [`OlangError`] if any expected error path succeeds.
fn exercise_convert_binary_ast_error_paths(
    fs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    impl_file: &Path,
) -> OlangResult<()> {
    let k = PpxSyntaxKind::Implementation;
    check(
        convert_binary_ast_to_source_with_bridge(
            impl_file,
            k,
            b"Caml1999M",
            Some("'bad"),
            fs,
            runner,
        )
        .is_err(),
        "bad bridge cmd rejected",
    )?;
    runner.push_response(Err(OlangError::CliUsage {
        tool: "ocamlc",
        message: String::from("spawn err"),
    }));
    check(
        convert_binary_ast_to_source_with_bridge(impl_file, k, b"Caml1999M", None, fs, runner)
            .is_err(),
        "runner spawn error",
    )?;
    push_proc(runner, 2, b"", b"corrupt binary ast");
    check(
        convert_binary_ast_to_source_with_bridge(impl_file, k, b"Caml1999M", None, fs, runner)
            .is_err(),
        "non-zero exit UTF-8 stderr",
    )?;
    push_proc(runner, 2, b"", &[0xFF]);
    check(
        convert_binary_ast_to_source_with_bridge(impl_file, k, b"Caml1999M", None, fs, runner)
            .is_err(),
        "non-zero exit non-UTF-8 stderr",
    )?;
    push_proc(runner, 0, &[0xFF], b"");
    check(
        convert_binary_ast_to_source_with_bridge(impl_file, k, b"Caml1999M", None, fs, runner)
            .is_err(),
        "zero exit non-UTF-8 stdout",
    )?;
    push_proc(runner, 0, b"", &[0xFF]);
    check(
        convert_binary_ast_to_source_with_bridge(impl_file, k, b"Caml1999M", None, fs, runner)
            .is_err(),
        "zero exit non-UTF-8 fallback stderr",
    )?;

    let pid = current_process_nonce();
    let fail_f = Path::new("/bin_fail/u.ml");
    fs.inject_io_failure(format!("/bin_fail/.olang_bin_ast_{pid}.ml"));
    check(
        convert_binary_ast_to_source_with_bridge(fail_f, k, b"Caml1999M", None, fs, runner)
            .is_err(),
        "staged binary AST write failure",
    )
}

/// Covers `--as-ppx` binary-AST output/fallback, `ForceBinaryBridge`, cookie deduplication, and `load_filtered_source_with_cookies`.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
fn exercise_as_ppx_binary_bridge_and_filtered_loader() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    let runner = RecordedProcessRunner::new();
    let fp_ml = Path::new("/bridge/m.ml");
    let fp_mli = Path::new("/bridge/m.mli");
    let pid = current_process_nonce();
    let out0_ml = PathBuf::from(format!("/bridge/.olang_ppx_out_{pid}_0.ml"));
    let cookies = vec![
        (String::from("library-name"), String::from("'my_lib'")),
        (String::from("pre"), String::from("1")),
        (String::from("eqk"), String::from("2")),
    ];
    let ppx_as = [String::from("my_ppx --as-ppx pre=9 --cookie=eqk=8")];

    // 1. AutoDetect --as-ppx producing binary Caml1999M035 output file -> converted via bridge:
    fs.write_bytes(&out0_ml, b"Caml1999M035\x00\x99")?;
    push_proc(&runner, 0, b"", b"");
    push_proc(&runner, 0, b"", b"let bridged = 101\n");
    let auto_bin = run_ppx_pipeline_with_cookies(
        fp_ml,
        PpxSyntaxKind::Implementation,
        "let bridged = 1",
        &ppx_as,
        &cookies,
        PpxInputOrigin::DirectSourceFile,
        (&fs, &runner),
    )?;
    check(
        auto_bin.contains("let bridged = 101") && runner.calls().len() == 2,
        "AutoDetect --as-ppx binary Caml1999M035 output bridged",
    )?;

    // 2. AutoDetect --as-ppx rejecting text magic -> automatic retry via ocamlc -ppx bridge:
    push_proc(&runner, 1, b"", b"Ast_io.Not_a_binary_ast");
    push_proc(&runner, 0, b"let retried = 202\n", b"");
    let retried = run_ppx_pipeline_with_options(
        fp_ml,
        PpxSyntaxKind::Implementation,
        "let retried = 1",
        &ppx_as,
        PpxInputOrigin::DirectSourceFile,
        PpxStageOptions {
            cookies: &cookies,
            bridge_policy: PpxBinaryBridgePolicy::AutoDetect,
            bridge_override: Some("mock-ocamlc -g"),
        },
        (&fs, &runner),
    )?;
    check(
        retried.contains("let retried = 202"),
        "AutoDetect magic-rejection fallback to bridge succeeded",
    )?;

    exercise_force_bridge_and_loader_branches(&fs, &runner, fp_ml, fp_mli, &out0_ml)
}

/// Covers `ForceBinaryBridge`, staged I/O faults, and `load_filtered_source_with_cookies` binary/UTF-8 inputs.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] test double.
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `fp_ml` - `.ml` test path.
/// * `fp_mli` - `.mli` test path.
/// * `out0_ml` - `--as-ppx` stage-0 output path.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
fn exercise_force_bridge_and_loader_branches(
    fs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    fp_ml: &Path,
    fp_mli: &Path,
    out0_ml: &Path,
) -> OlangResult<()> {
    let as_ppx = [String::from("drv --as-ppx")];
    let plain_ppx = [String::from("drv_stdout")];
    let force_opts = PpxStageOptions {
        cookies: &[],
        bridge_policy: PpxBinaryBridgePolicy::ForceBinaryBridge,
        bridge_override: Some("mock-ocamlc -g"),
    };

    // ForceBinaryBridge on .ml, .mli, and non-as-ppx stdout filter:
    push_proc(runner, 0, b"let f = 1\n", b"");
    push_proc(runner, 0, b"val f : int\n", b"");
    push_proc(runner, 0, b"let plain = 2\n", b"");
    check(
        run_ppx_pipeline_with_options(
            fp_ml,
            PpxSyntaxKind::Implementation,
            "let f = 0",
            &as_ppx,
            PpxInputOrigin::DirectSourceFile,
            force_opts,
            (fs, runner),
        )?
        .contains("let f = 1")
            && run_ppx_pipeline_with_options(
                fp_mli,
                PpxSyntaxKind::Interface,
                "val f : int",
                &as_ppx,
                PpxInputOrigin::DirectSourceFile,
                force_opts,
                (fs, runner),
            )?
            .contains("val f : int")
            && run_ppx_pipeline_with_options(
                fp_ml,
                PpxSyntaxKind::Implementation,
                "let plain = 0",
                &plain_ppx,
                PpxInputOrigin::DirectSourceFile,
                force_opts,
                (fs, runner),
            )?
            .contains("let plain = 2"),
        "ForceBinaryBridge .ml, .mli, and non-as-ppx stdout modes",
    )?;

    exercise_ppx_bridge_and_loader_error_branches(fs, runner, fp_ml, out0_ml)
}

/// Exercises remaining error branches in `ForceBinaryBridge` and `--as-ppx` direct stages.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] test double.
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `fp_ml` - `.ml` test path.
/// * `out0_ml` - `--as-ppx` stage-0 output path.
///
/// # Errors
/// Returns [`OlangError`] if any expected branch behaves unexpectedly.
fn exercise_ppx_bridge_and_loader_error_branches(
    fs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    fp_ml: &Path,
    out0_ml: &Path,
) -> OlangResult<()> {
    let k_ml = PpxSyntaxKind::Implementation;
    let o_dir = PpxInputOrigin::DirectSourceFile;
    let as_ppx = [String::from("drv --as-ppx")];
    let force_bad_cmd = PpxStageOptions {
        cookies: &[],
        bridge_policy: PpxBinaryBridgePolicy::ForceBinaryBridge,
        bridge_override: Some("'unterminated"),
    };
    check(
        run_ppx_pipeline_with_options(
            fp_ml,
            k_ml,
            "let x = 1",
            &as_ppx,
            o_dir,
            force_bad_cmd,
            (fs, runner),
        )
        .is_err(),
        "ForceBinaryBridge bad bridge cmd",
    )?;

    let force_ok = PpxStageOptions {
        cookies: &[],
        bridge_policy: PpxBinaryBridgePolicy::ForceBinaryBridge,
        bridge_override: None,
    };
    runner.push_response(Err(OlangError::CliUsage {
        tool: "ocamlc",
        message: String::from("bridge spawn err"),
    }));
    push_proc(runner, 1, b"", b"bridge exit err");
    push_proc(runner, 1, b"", &[0xFF]);
    push_proc(runner, 0, &[0xFF], b"");
    for _ in 0..4 {
        check(
            run_ppx_pipeline_with_options(
                fp_ml,
                k_ml,
                "let x = 1",
                &as_ppx,
                o_dir,
                force_ok,
                (fs, runner),
            )
            .is_err(),
            "ForceBinaryBridge subprocess/utf8 failures",
        )?;
    }

    push_proc(runner, 1, b"", b"Ast_io.Not_a_binary_ast");
    push_proc(runner, 1, b"", b"bridge also failed");
    check(
        run_ppx_pipeline_with_cookies(fp_ml, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "AutoDetect magic-rejection fallback bridge failure",
    )?;
    fs.write_bytes(out0_ml, b"Caml1999M035\x00")?;
    push_proc(runner, 0, b"", b"");
    push_proc(runner, 1, b"", b"dsource failed");
    check(
        run_ppx_pipeline_with_cookies(fp_ml, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "AutoDetect binary output dsource failure",
    )?;
    exercise_as_ppx_io_and_binary_loader_errors(fs, runner, fp_ml, out0_ml)
}

/// Exercises `--as-ppx` file/UTF-8/JSON faults and [`load_filtered_source_with_cookies`] binary-input paths.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] test double.
/// * `runner` - [`RecordedProcessRunner`] queue.
/// * `fp_ml` - `.ml` test path.
/// * `out0_ml` - `--as-ppx` stage-0 output path.
///
/// # Errors
/// Returns [`OlangError`] if any expected branch behaves unexpectedly.
fn exercise_as_ppx_io_and_binary_loader_errors(
    fs: &InMemoryFs,
    runner: &RecordedProcessRunner,
    fp_ml: &Path,
    out0_ml: &Path,
) -> OlangResult<()> {
    let k_ml = PpxSyntaxKind::Implementation;
    let o_dir = PpxInputOrigin::DirectSourceFile;
    let as_ppx = [String::from("drv --as-ppx")];
    push_proc(runner, 1, b"", &[0xFF]);
    check(
        run_ppx_pipeline_with_cookies(fp_ml, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "--as-ppx non-UTF-8 stderr",
    )?;
    fs.write_bytes(out0_ml, &[0xFF, 0xFE])?;
    push_proc(runner, 0, b"", b"");
    check(
        run_ppx_pipeline_with_cookies(fp_ml, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "--as-ppx non-UTF-8 output file",
    )?;
    fs.write_bytes(out0_ml, b"{\"source\": 99}")?;
    push_proc(runner, 0, b"", b"");
    check(
        run_ppx_pipeline_with_cookies(fp_ml, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "--as-ppx malformed JSON output file",
    )?;
    fs.write_bytes(out0_ml, b"let x = 2")?;
    fs.inject_io_failure(out0_ml);
    push_proc(runner, 0, b"", b"");
    check(
        run_ppx_pipeline_with_cookies(fp_ml, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "--as-ppx output file read I/O failure",
    )?;

    let pid = current_process_nonce();
    let io_f = Path::new("/io_in/m.ml");
    fs.inject_io_failure(format!("/io_in/.olang_ppx_in_{pid}_0.ml"));
    check(
        run_ppx_pipeline_with_cookies(io_f, k_ml, "let x = 1", &as_ppx, &[], o_dir, (fs, runner))
            .is_err(),
        "staged input write I/O failure",
    )?;
    exercise_binary_source_file_loading(fs, runner)
}

/// Exercises [`load_filtered_source_with_cookies`] on `Caml1999M035`, `Caml1999N035`, and non-UTF-8 files.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`] test double.
/// * `runner` - [`RecordedProcessRunner`] queue.
///
/// # Errors
/// Returns [`OlangError`] on unexpected test outcomes.
fn exercise_binary_source_file_loading(
    fs: &InMemoryFs,
    runner: &RecordedProcessRunner,
) -> OlangResult<()> {
    let k_ml = PpxSyntaxKind::Implementation;
    let bin_ml = Path::new("/load_bin/a.ml");
    let bin_mli = Path::new("/load_bin/a.mli");
    let bad_utf8 = Path::new("/load_bin/bad.ml");
    fs.write_bytes(bin_ml, b"Caml1999M035\x01\x02")?;
    fs.write_bytes(bin_mli, b"Caml1999N035\x01\x02")?;
    fs.write_bytes(bad_utf8, &[0xFF, 0xFE, 0xFD])?;

    push_proc(runner, 0, b"type t = A [@@deriving eq]\n", b"");
    let loaded_ml = load_filtered_source_with_cookies(
        bin_ml,
        k_ml,
        None,
        &[],
        &[(String::from("library-name"), String::from("\"demo\""))],
        fs,
        runner,
    )?;
    push_proc(runner, 0, b"type t = A [@@deriving eq]\n", b"");
    let loaded_mli =
        load_filtered_source(bin_mli, PpxSyntaxKind::Interface, None, &[], fs, runner)?;
    push_proc(runner, 1, b"", b"bad bin ast");
    check(
        loaded_ml.contains("let rec equal")
            && loaded_ml.contains("__olang_ppx_cookie_library_name")
            && loaded_mli.contains("val equal")
            && load_filtered_source(bin_ml, k_ml, None, &[], fs, runner).is_err()
            && load_filtered_source(bad_utf8, k_ml, None, &[], fs, runner).is_err(),
        "load_filtered_source_with_cookies binary AST, deriving, and error branches",
    )
}

/// Covers remaining `deriving.rs` branches: `ModPath::Dot`, explicit GADT tuple vars, empty `[@@deriving]`,
/// `Stdlib.<non-option>`, parameterized `[@@deriving make]` + `.mli` `[@default]`, unary `result`, and empty closed poly-variant arms.
///
/// # Errors
/// Returns [`OlangError`] if `.ml` or `.mli` built-in deriving expansion fails.
#[test]
fn deriving_remaining_branches_and_closures_covered() -> OlangResult<()> {
    let impl_source = r"
type empty_deriving = int [@@immediate] [@@deriving]
type nested_mod_ref = A.B.t [@@deriving show]
type stdlib_non_opt = Stdlib.int [@@deriving show]
type _ exp_tuple_gadt =
  | ExpTup : type a. (a * int) -> a exp_tuple_gadt
[@@deriving show]
type 'a param_make_rec = {
  pm_x : 'a;
  pm_y : int [@default 7];
} [@@deriving make]
type 'a result = OneRes of 'a [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
type unary_res_use = int result [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
type 'a closed_empty_pv = [ 'a ] [@@deriving show, hash, sexp_of_lite, yojson_of_lite]
";
    let expanded_impl = expand_builtin_deriving(
        Path::new("deriving_extra.ml"),
        PpxSyntaxKind::Implementation,
        impl_source,
        &[],
    )?;
    let intf_source = r"
type 'a param_make_rec = {
  pm_x : 'a;
  pm_y : int [@default 7];
} [@@deriving make]
";
    let expanded_intf = expand_builtin_deriving(
        Path::new("deriving_extra.mli"),
        PpxSyntaxKind::Interface,
        intf_source,
        &[],
    )?;
    check(
        expanded_impl.contains("A.B.pp")
            && expanded_impl.contains("make_param_make_rec")
            && expanded_intf.contains("?pm_y:")
            && expanded_intf.contains("unit ->"),
        "all remaining deriving.rs branches and closures expanded as expected",
    )
}

/// Verifies all built-in derivers on scalar primitives, OCaml 5.4+ tuples, containers, aliases, and opaque types.
///
/// # Errors
/// Returns [`OlangError`] if `.mli` or `.ml` deriving, typechecking, or MLIR lowering fails.
#[test]
fn builtin_deriving_primitives_tuples_and_containers_typecheck_and_lower() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    populate_stdlib_ocmis_for_deriving(&fs)?;
    let intf_src = build_prim_suite_intf();
    let impl_src = build_prim_suite_impl();
    let (intf_exec, _) =
        compile_derived_pair_to_llvm_dialect(&fs, "prim_suite", intf_src, impl_src)?;
    check(
        intf_exec.stdout.contains("val pp :")
            && intf_exec.stdout.contains("val show_containers :")
            && intf_exec.stdout.contains("val yojson_of_t_alias :"),
        "expected derived signature items in .ocmi dump",
    )
}

/// Returns the `.mli` interface source for [`builtin_deriving_primitives_tuples_and_containers_typecheck_and_lower`].
///
/// # Returns
/// Static `.mli` source text.
const fn build_prim_suite_intf() -> &'static str {
    r"
type t = {
  i : int;
  i32 : int32;
  i64 : int64;
  ni : nativeint;
  fl : float;
  bo : bool;
  ch : char;
  st : string;
  by : bytes;
  un : unit;
} [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

type ('a, 'b) containers = {
  tup_plain : int * string;
  tup_all_lbl : x:int * y:string;
  tup_mixed : x:int * string;
  opt_v : 'a option;
  lst_v : 'a list;
  arr_v : 'a array;
  iarr_v : int iarray;
  res_v : ('a, 'b) result;
  aliased : int as 'k;
  fn_opaque : int -> int;
  poly_fn : 'x. 'x -> 'x;
  base_ref : t;
} [@@ocaml.deriving show { with_path = false }, equal, compare, hash, sexp_of, yojson_of]

type nonrec t_alias = t [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]
"
}

/// Returns the `.ml` implementation source for [`builtin_deriving_primitives_tuples_and_containers_typecheck_and_lower`].
///
/// # Returns
/// Static `.ml` source text.
const fn build_prim_suite_impl() -> &'static str {
    r#"
type t = {
  i : int;
  i32 : int32;
  i64 : int64;
  ni : nativeint;
  fl : float;
  bo : bool;
  ch : char;
  st : string;
  by : bytes;
  un : unit;
} [@@deriving show, eq, equal, ord, compare, hash, sexp_of_lite, yojson_of_lite]

type ('a, 'b) containers = {
  tup_plain : int * string;
  tup_all_lbl : x:int * y:string;
  tup_mixed : x:int * string;
  opt_v : 'a option;
  lst_v : 'a list;
  arr_v : 'a array;
  iarr_v : int iarray;
  res_v : ('a, 'b) result;
  aliased : int as 'k;
  fn_opaque : int -> int;
  poly_fn : 'x. 'x -> 'x;
  base_ref : t;
} [@@ocaml.deriving show { with_path = false }, equal, compare, hash, sexp_of, yojson_of]

type nonrec t_alias = t [@@deriving show, eq, ord, hash, sexp_of_lite, yojson_of_lite]

let sample_t : t = {
  i = 7; i32 = 3l; i64 = 9L; ni = 5n; fl = 1.5;
  bo = true; ch = 'z'; st = "ok"; by = Bytes.of_string "b"; un = ();
}

let check_use =
  let _s = show sample_t in
  let _e = equal sample_t sample_t in
  let _c = compare sample_t sample_t in
  let _h = hash sample_t in
  let _sx = sexp_of_t sample_t in
  let _js = yojson_of_t sample_t in
  let _al = show_t_alias sample_t in
  (_s, _e, _c, _h, _sx, _js, _al)
"#
}
