// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Phase 4C `olang-dep` alias maps, `.ocmt`/`.cmxs`/`.ocma` `olang-objinfo`, and CLI flag matrix tests.

use super::p4c_gen_lex_yacc_and_fmt::{push_str_u32, verify};
use olang_error::OlangResult;
use olang_ports::fs::FsPort;
use olang_ports::fs::InMemoryFs;
use olang_sema::CompiledTypedArtifact;
use olang_sema::OCMT_V2_MAGIC;
use olang_sema::SemaConfig;
use olang_sema::check_implementation;
use olang_tools::CMXS_PLUGIN_MAGIC;
use olang_tools::DepAliasDepsPolicy;
use olang_tools::DepAllMode;
use olang_tools::DepAsMapMode;
use olang_tools::DepConfig;
use olang_tools::DepFileKind;
use olang_tools::DepLineStyle;
use olang_tools::DepOutputMode;
use olang_tools::DepSharedMode;
use olang_tools::DepSlashStyle;
use olang_tools::DepTargetFilter;
use olang_tools::OCMO_MAGIC;
use olang_tools::OCMT_V1_MAGIC;
use olang_tools::ObjInfoOutputFormat;
use olang_tools::ObjInfoSummary;
use olang_tools::ToolsCliExecution;
use olang_tools::YaccReportMode;
use olang_tools::analyze_dependencies;
use olang_tools::execute_tools_from_env_args;
use olang_tools::extract_module_alias_map;
use olang_tools::format_objinfo_summary;
use olang_tools::inspect_artifact_file;
use olang_tools::parse_tools_env_args;
use olang_tools::summarize_artifact_bytes;
use olang_tools::summarize_artifact_file;
use olang_tools::summarize_artifact_units_bytes;
use olang_tools::summarize_artifact_units_file;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use std::path::PathBuf;

/// Populates `fs` with non-recursive `-I`/`-H` fixtures, `.cmi`/`.ocmi` artifacts, and Dune alias maps.
///
/// # Arguments
/// * `fs` - Target [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on write or map-extraction failure.
fn seed_dep_alias_and_include_fixtures(fs: &InMemoryFs) -> OlangResult<()> {
    fs.write_bytes(Path::new("inc/pre_only.cmi"), b"cmi")?;
    fs.write_bytes(Path::new("inc/ocmi_only.ocmi"), b"ocmi")?;
    fs.write_bytes(Path::new("inc/sub/nested.ml"), b"let v = 1\n")?;
    fs.write_bytes(Path::new("hid/hidden_u.ml"), b"let h = 1\n")?;
    fs.write_bytes(Path::new("hid/hidden_u.mli"), b"val h : int\n")?;
    fs.write_bytes(Path::new("root_dep.ml"), b"let r = 1\n")?;
    fs.write_bytes(Path::new("./dot_dep.rei"), b"val d : int\n")?;
    let map_ml = "module ShortA = My_pkg__a\nmodule ShortSelf = My_pkg__self\nmodule NotAliasStruct = struct end\nmodule NotAliasAscribed : sig end = My_pkg__x\nmodule NotAliasFun (X : sig end) = My_pkg__x\nmodule _ = My_pkg__anon\nmodule NotAliasProj = Outer.Inner\nlet helper = 1\n";
    let map_mli = "module ShortI = My_pkg__i\nmodule NotAliasSig : sig end\nmodule NotAliasFunSig (X : sig end) : sig end\nmodule _ : sig end\nmodule NotAliasProjSig = Outer.Inner\nval v : int\n";
    fs.write_bytes(Path::new("my_pkg.ml"), map_ml.as_bytes())?;
    fs.write_bytes(Path::new("my_pkg_sig.mli"), map_mli.as_bytes())?;
    fs.write_bytes(Path::new("inc/my_pkg__a.ml"), b"let x = 1\n")?;
    fs.write_bytes(Path::new("inc/my_pkg__a.mli"), b"val x : int\n")?;
    fs.write_bytes(
        Path::new("my_pkg__self.ml"),
        b"module LocalUsed = Hidden_u\nmodule LocalUnused = Ignored_mod\nlet y = ShortA.x + LocalUsed.h + Pre_only.v + Ocmi_only.v + Nested.v + Root_dep.r + Dot_dep.d\n",
    )?;
    fs.write_bytes(
        Path::new("my_pkg__self.rei"),
        b"module LocalI = Pre_only\nmodule UnusedI = Ignored_i\ntype t = LocalI.t * My_pkg_sig.ShortI.t\n",
    )?;
    let impl_alias_map =
        extract_module_alias_map(Path::new("my_pkg.ml"), map_ml, DepFileKind::Implementation)?;
    let intf_alias_map =
        extract_module_alias_map(Path::new("my_pkg_sig.mli"), map_mli, DepFileKind::Interface)?;
    verify(
        impl_alias_map
            .get("ShortA")
            .is_some_and(|v| v == "My_pkg__a")
            && intf_alias_map
                .get("ShortI")
                .is_some_and(|v| v == "My_pkg__i")
            && extract_module_alias_map(Path::new("bad.ml"), "let =", DepFileKind::Implementation)
                .is_err()
            && extract_module_alias_map(Path::new("bad.mli"), "val =", DepFileKind::Interface)
                .is_err(),
        "extract_module_alias_map .ml/.mli and syntax errors",
    )
}

/// Tests `olang-dep` non-recursive `-I`/`-H`, precompiled `.cmi`/`.ocmi`, `-all`, `-as-map`, `-map`,
/// `-no-alias-deps`, `-impl`, `-intf`, `-intf-suffix`, `-slash`, and `-shared`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unexpected failure.
#[test]
fn dep_non_recursive_include_cmi_alias_maps_and_flags() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    seed_dep_alias_and_include_fixtures(&fs)?;

    fs.write_bytes(Path::new("pure_alias.ml"), b"module ShortA = My_pkg__a\n")?;
    let pure_as_map = analyze_dependencies(
        &[PathBuf::from("pure_alias.ml")],
        &DepConfig {
            mode: DepOutputMode::Modules,
            as_map_mode: DepAsMapMode::AsMap,
            ..DepConfig::default()
        },
        &fs,
    )?;
    let as_map_out = analyze_dependencies(
        &[PathBuf::from("my_pkg.ml")],
        &DepConfig {
            mode: DepOutputMode::Modules,
            as_map_mode: DepAsMapMode::AsMap,
            ..DepConfig::default()
        },
        &fs,
    )?;
    let as_map_mods: Vec<&str> = as_map_out.split_whitespace().collect();
    verify(
        pure_as_map.trim() == "pure_alias.ml:"
            && !as_map_mods.contains(&"My_pkg__a")
            && !as_map_mods.contains(&"My_pkg__self")
            && as_map_mods.contains(&"Outer"),
        "-as-map omits alias targets while retaining non-alias module references",
    )?;

    let mk_cfg = DepConfig {
        mode: DepOutputMode::Makefile {
            targets: DepTargetFilter::Both,
            line_style: DepLineStyle::OneLine,
        },
        include_dirs: vec![
            PathBuf::from("inc"),
            PathBuf::from("."),
            PathBuf::from(""),
            PathBuf::from("nonexistent_dir"),
        ],
        hidden_include_dirs: vec![PathBuf::from("hid")],
        implicit_opens: vec![
            String::from("My_pkg"),
            String::from("My_pkg__self"),
            String::from("ExtraOpen"),
        ],
        all_mode: DepAllMode::AllDependencies,
        as_map_mode: DepAsMapMode::Disabled,
        map_files: vec![PathBuf::from("my_pkg.ml"), PathBuf::from("my_pkg_sig.mli")],
        alias_deps: DepAliasDepsPolicy::NoAliasDeps,
        pp_command: Some(String::from("cat")),
        ppx_commands: vec![String::from("ppx_test")],
        file_kind_overrides: BTreeMap::new(),
        intf_suffix: Some(String::from(".rei")),
        slash_style: DepSlashStyle::ForwardSlash,
        shared_mode: DepSharedMode::SharedPlugin,
    };
    let mk_out = analyze_dependencies(
        &[
            PathBuf::from("my_pkg__self.rei"),
            PathBuf::from("my_pkg__self.ml"),
        ],
        &mk_cfg,
        &fs,
    )?;
    verify(
        mk_out.contains("inc/pre_only.cmi")
            && mk_out.contains("inc/ocmi_only.cmi")
            && mk_out.contains("inc/my_pkg__a.cmi inc/my_pkg__a.cmx")
            && mk_out.contains("hid/hidden_u.cmi hid/hidden_u.cmx")
            && mk_out.contains("my_pkg__self.cmxs :")
            && !mk_out.contains("nested")
            && !mk_out.contains("Ignored_mod"),
        "non-recursive -I, precompiled .cmi/.ocmi, -H, -all, -shared, -map, and -no-alias-deps verified",
    )?;

    verify_dep_overrides_and_errors(&fs, &mk_cfg)
}

/// Covers `-map` with `TrackAliasDeps`, `-impl`/`-intf` overrides, `-slash` backslash normalization, and dep errors.
///
/// # Arguments
/// * `fs` - Populated [`InMemoryFs`].
/// * `base_cfg` - Base [`DepConfig`] for trait/clone coverage.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
fn verify_dep_overrides_and_errors(fs: &InMemoryFs, base_cfg: &DepConfig) -> OlangResult<()> {
    let mut track_cfg = base_cfg.clone();
    verify(
        track_cfg == *base_cfg && !format!("{track_cfg:?}").is_empty(),
        "DepConfig Clone/Debug/PartialEq",
    )?;
    track_cfg.alias_deps = DepAliasDepsPolicy::TrackAliasDeps;
    track_cfg.mode = DepOutputMode::Modules;
    let tracked_mods = analyze_dependencies(&[PathBuf::from("my_pkg__self.ml")], &track_cfg, fs)?;
    verify(
        tracked_mods.contains("My_pkg") && tracked_mods.contains("My_pkg__a"),
        "TrackAliasDeps keeps opened map module and resolved target",
    )?;

    fs.write_bytes(Path::new(r"win\raw_impl"), b"let x = ExtMod.v\n")?;
    fs.write_bytes(Path::new(r"win\raw_intf"), b"val x : ExtMod.t\n")?;
    let mut overrides = BTreeMap::new();
    overrides.insert(PathBuf::from(r"win\raw_impl"), DepFileKind::Implementation);
    overrides.insert(PathBuf::from(r"win\raw_intf"), DepFileKind::Interface);
    let slash_cfg = DepConfig {
        mode: DepOutputMode::TopologicalSort,
        file_kind_overrides: overrides,
        slash_style: DepSlashStyle::ForwardSlash,
        intf_suffix: Some(String::new()),
        ..DepConfig::default()
    };
    verify(
        !slash_cfg.is_interface_extension(Path::new("no_ext_file"))
            && !slash_cfg.is_interface_extension(Path::new("plain.ml")),
        "is_interface_extension false branches",
    )?;
    let sorted_slash = analyze_dependencies(
        &[
            PathBuf::from(r"win\raw_impl"),
            PathBuf::from(r"win\raw_intf"),
        ],
        &slash_cfg,
        fs,
    )?;
    verify(
        sorted_slash.contains("win/raw_intf") && sorted_slash.contains("win/raw_impl"),
        "-impl/-intf without extension and -slash forward-slash normalization",
    )?;

    // Missing map file and missing input file I/O errors.
    let bad_map_cfg = DepConfig {
        map_files: vec![PathBuf::from("missing_map.ml")],
        ..DepConfig::default()
    };
    verify(
        analyze_dependencies(&[PathBuf::from("my_pkg.ml")], &bad_map_cfg, fs).is_err()
            && analyze_dependencies(
                &[PathBuf::from("missing_src.ml")],
                &DepConfig::default(),
                fs,
            )
            .is_err(),
        "missing map/source file returns Io error",
    )?;
    Ok(())
}

/// Tests `olang-objinfo` on `.ocmt` v2 & v1, `.cmxs` shared plugins, and multi-unit `.ocma` containers.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unexpected failure.
#[test]
fn objinfo_ocmt_v1_v2_cmxs_plugins_and_multi_unit_ocma() -> OlangResult<()> {
    let fs = InMemoryFs::new();

    // 1. Real OLANGCMT\x02 (.ocmt v2) via olang-sema + CompiledTypedArtifact.
    let typed = check_implementation(
        Path::new("typed_demo.ml"),
        "let add x y = x + y\nlet six = add 2 4\n",
        &SemaConfig::default(),
        Some(&fs),
    )?;
    let cmt_v2_bytes =
        CompiledTypedArtifact::from_typed_module(&typed, Path::new("typed_demo.ml")).encode_bytes();
    verify(
        cmt_v2_bytes.starts_with(OCMT_V2_MAGIC),
        "OLANGCMT v2 magic header",
    )?;
    fs.write_bytes(Path::new("typed_demo.ocmt"), &cmt_v2_bytes)?;
    let cmt2_sum = summarize_artifact_file(Path::new("typed_demo.ocmt"), &fs)?;
    let cmt2_txt = inspect_artifact_file(Path::new("typed_demo.ocmt"), &fs)?;
    verify(
        cmt2_sum.format == "ocmt"
            && cmt2_sum.unit_name == "Typed_demo"
            && cmt2_sum.typed_symbols >= 2
            && cmt2_sum.typed_spans >= 2
            && cmt2_txt.contains("Typed symbols:")
            && cmt2_txt.contains("Typed spans:"),
        ".ocmt v2 summary and text report",
    )?;

    // 2. OLANGCMT\x01 (.ocmt v1) envelope + error paths.
    let mut v1_payload = Vec::new();
    push_str_u32(&mut v1_payload, "Legacy_u");
    push_str_u32(&mut v1_payload, "legacy_u.ml");
    push_str_u32(&mut v1_payload, "val id : (module M : S) -> int\n");
    push_str_u32(&mut v1_payload, "DEF id\nREF x\nNOTE ignored\n");
    let v1_sha: [u8; 32] = Sha256::digest(&v1_payload).into();
    let mut v1_bytes = OCMT_V1_MAGIC.to_vec();
    v1_bytes.extend_from_slice(&v1_sha);
    v1_bytes.extend_from_slice(&v1_payload);
    let cmt1_sum = summarize_artifact_bytes(Path::new("legacy_u.cmt"), &v1_bytes, None)?;
    verify(
        cmt1_sum.unit_name == "Legacy_u"
            && cmt1_sum.typed_symbols == 1
            && cmt1_sum.typed_spans == 1
            && cmt1_sum
                .exported_functions
                .contains(&(String::from("id"), 1)),
        ".ocmt v1 summary and ModArrow arity",
    )?;

    verify_cmxs_and_multi_unit_ocma(&fs)
}

/// Variant selector for synthetic `.cmxs` `OLANGDYN\x02` descriptor generation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SyntheticCmxsKind {
    /// Minimal 0-unit, 0-flag raw descriptor at offset `0`.
    Minimal,
    /// Mach-O-prefixed descriptor with all 5 flag bits (`0x1F`) and 2 exported units.
    RichAllSections,
}

/// Exercises `.cmxs` `OLANGDYN\x02` shared-plugin inspection and multi-unit `.ocma` full bytecode skipping.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] on failure.
fn verify_cmxs_and_multi_unit_ocma(fs: &InMemoryFs) -> OlangResult<()> {
    // 1. Embedded OLANGDYN\x02 inside simulated Mach-O `.cmxs` with all 5 flag bits (0x1F) + empty-unit raw descriptor.
    let full_cmxs = build_synthetic_cmxs_bytes(SyntheticCmxsKind::RichAllSections);
    fs.write_bytes(Path::new("plug.cmxs"), &full_cmxs)?;
    let plug_sum = summarize_artifact_file(Path::new("plug.cmxs"), fs)?;
    verify(
        plug_sum.format == "cmxs"
            && plug_sum.unit_name == "PlugA, PlugB"
            && plug_sum
                .exported_functions
                .contains(&(String::from("PlugA__init"), 1))
            && plug_sum
                .exported_functions
                .contains(&(String::from("__olang_plugin_init"), 0))
            && !plug_sum.inlineable_symbols.is_empty(),
        ".cmxs full plugin descriptor summary",
    )?;
    let min_cmxs = build_synthetic_cmxs_bytes(SyntheticCmxsKind::Minimal);
    let min_sum = summarize_artifact_bytes(Path::new("bare_plug.cmxs"), &min_cmxs, None)?;
    verify(
        min_sum.unit_name == "bare_plug",
        "0-unit .cmxs falls back to file stem",
    )?;

    // 2. Multi-unit .ocma with 2 units (`Alpha` with rich consts/instrs/patterns, and `Beta`).
    let ocma_bytes = build_two_unit_ocma_bytes();
    fs.write_bytes(Path::new("bundle.ocma"), &ocma_bytes)?;
    let per_unit = summarize_artifact_units_file(Path::new("bundle.ocma"), fs)?;
    let agg = summarize_artifact_file(Path::new("bundle.ocma"), fs)?;
    let human = inspect_artifact_file(Path::new("bundle.ocma"), fs)?;
    let _ = format_objinfo_summary(Path::new("bundle.ocma"), &ObjInfoSummary::default());
    verify(
        per_unit.len() == 2
            && agg.unit_name == "Alpha, Beta"
            && agg.assumptions.len() == 2
            && agg
                .exported_functions
                .contains(&(String::from("Alpha.fa"), 1))
            && agg
                .exported_functions
                .contains(&(String::from("Beta.fb"), 2))
            && human.contains("Unit name: Alpha")
            && human.contains("Unit name: Beta"),
        "multi-unit .ocma decodes all units without truncating after unit 0",
    )?;

    verify_objinfo_corruption_branches()
}

/// Builds a synthetic `.cmxs` byte buffer containing an `OLANGDYN\x02` descriptor.
///
/// # Arguments
/// * `kind` - [`SyntheticCmxsKind`] selecting minimal vs full-section Mach-O-prefixed descriptor.
///
/// # Returns
/// Framed `.cmxs` bytes.
fn build_synthetic_cmxs_bytes(kind: SyntheticCmxsKind) -> Vec<u8> {
    let rich = kind == SyntheticCmxsKind::RichAllSections;
    let mut body = Vec::new();
    if rich {
        body.extend_from_slice(&1_u32.to_le_bytes()); // 1 c iface
        push_str_u32(&mut body, "caml_c_stub");
        body.extend_from_slice(&2_u32.to_le_bytes()); // 2 exported units
        push_str_u32(&mut body, "PlugA");
        body.extend_from_slice(&[0x11_u8; 32]);
        push_str_u32(&mut body, "PlugB");
        body.extend_from_slice(&[0x22_u8; 32]);
        body.extend_from_slice(&1_u32.to_le_bytes()); // 1 imported unit
        push_str_u32(&mut body, "BaseMod");
        body.extend_from_slice(&[0x33_u8; 32]);
        body.extend_from_slice(&[0xAA_u8; 48]); // bits 1, 2, 4 -> 3 * 16B digests
        body.extend_from_slice(&[0xBB_u8; 16]); // bit 8 code digest
        body.extend_from_slice(&2_u32.to_le_bytes()); // 2 code entries
        body.extend_from_slice(&[0_u8; 16]);
        body.extend_from_slice(&1_u32.to_le_bytes()); // 1 gc root
        body.extend_from_slice(&[0_u8; 8]);
        body.extend_from_slice(&[0_u8; 8]); // bit 16 init_fn
    } else {
        body.extend_from_slice(&0_u32.to_le_bytes());
        body.extend_from_slice(&0_u32.to_le_bytes());
        body.extend_from_slice(&0_u32.to_le_bytes());
        body.extend_from_slice(&0_u32.to_le_bytes());
    }
    let flags: u16 = if rich { 0x001F } else { 0 };
    let total_len = u32::try_from(body.len().saturating_add(16)).unwrap_or(16);
    let mut out = if rich {
        vec![0xCF, 0xFA, 0xED, 0xFE, 0, 1, 2, 3]
    } else {
        Vec::new()
    };
    out.extend_from_slice(CMXS_PLUGIN_MAGIC);
    out.push(0); // safety = 0
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&total_len.to_le_bytes());
    out.extend_from_slice(&body);
    if rich {
        out.extend_from_slice(&[0_u8; 8]); // trailing ELF/Mach-O section padding after total_len
    }
    out
}

/// Builds a 2-unit `OLANGBC\x01` `.ocma` container exercising all constant tags `0..=8`, instruction widths, and patterns `0..=9`.
///
/// # Returns
/// `SHA-256`-framed `.ocma` bytes.
fn build_two_unit_ocma_bytes() -> Vec<u8> {
    let mut p = vec![2_u8]; // kind = 2 (.ocma)
    p.extend_from_slice(&2_u32.to_le_bytes()); // 2 units

    // Unit 0: Alpha
    push_str_u32(&mut p, "Alpha");
    push_str_u32(&mut p, "alpha.ml");
    push_str_u32(&mut p, "val fa : int -> int");
    p.extend_from_slice(&1_u32.to_le_bytes()); // 1 assumption (SharedStd)
    push_str_u32(&mut p, "SharedStd");
    p.extend_from_slice(&[0x55_u8; 32]);
    p.extend_from_slice(&1_u32.to_le_bytes()); // 1 export
    push_str_u32(&mut p, "fa");
    p.extend_from_slice(&1_u16.to_le_bytes());
    // 9 constants covering tags 0..=8:
    p.extend_from_slice(&9_u32.to_le_bytes());
    p.push(0); // Unit
    p.extend_from_slice(&[1, 1]); // Bool
    p.push(2);
    p.extend_from_slice(&42_i64.to_le_bytes()); // Int
    p.push(3);
    p.extend_from_slice(&1.5_f64.to_bits().to_le_bytes()); // Float
    p.extend_from_slice(&[4, b'x']); // Char
    p.push(5);
    push_str_u32(&mut p, "hello"); // String
    p.push(6);
    p.extend_from_slice(&7_i32.to_le_bytes()); // Int32
    p.push(7);
    p.extend_from_slice(&8_i64.to_le_bytes()); // Int64
    p.push(8);
    p.extend_from_slice(&9_i64.to_le_bytes()); // Nativeint
    // 1 function with 6 instructions (0B, 1B, 2B, 4B, 6B, 8B), 1 line entry, 10 patterns (tags 0..=9), 1 local:
    p.extend_from_slice(&1_u32.to_le_bytes());
    push_str_u32(&mut p, "fa");
    p.extend_from_slice(&1_u16.to_le_bytes());
    p.extend_from_slice(&6_u32.to_le_bytes()); // 6 instructions
    p.push(1); // 0B
    p.extend_from_slice(&[13, 0]); // 1B
    p.extend_from_slice(&[3, 0, 0]); // 2B
    p.extend_from_slice(&[0, 0, 0, 0, 0]); // 4B
    p.extend_from_slice(&[8, 0, 0, 0, 0, 0, 0]); // 6B
    p.extend_from_slice(&[29, 0, 0, 0, 0, 0, 0, 0, 0]); // 8B
    p.extend_from_slice(&1_u32.to_le_bytes()); // 1 line_table entry (4B)
    p.extend_from_slice(&1_u32.to_le_bytes());
    append_all_bc_patterns(&mut p);
    p.extend_from_slice(&1_u32.to_le_bytes()); // 1 local_name
    p.extend_from_slice(&0_u16.to_le_bytes());
    push_str_u32(&mut p, "arg_x");

    // Unit 1: Beta (shares SharedStd + adds Alpha assumption)
    push_str_u32(&mut p, "Beta");
    push_str_u32(&mut p, "beta.ml");
    push_str_u32(&mut p, "val fb : int -> int -> int");
    p.extend_from_slice(&2_u32.to_le_bytes());
    push_str_u32(&mut p, "SharedStd");
    p.extend_from_slice(&[0x55_u8; 32]);
    push_str_u32(&mut p, "Alpha");
    p.extend_from_slice(&[0x66_u8; 32]);
    p.extend_from_slice(&1_u32.to_le_bytes());
    push_str_u32(&mut p, "fb");
    p.extend_from_slice(&2_u16.to_le_bytes());
    p.extend_from_slice(&0_u32.to_le_bytes()); // 0 consts
    p.extend_from_slice(&0_u32.to_le_bytes()); // 0 fns

    let sha: [u8; 32] = Sha256::digest(&p).into();
    let mut out = OCMO_MAGIC.to_vec();
    out.extend_from_slice(&sha);
    out.extend_from_slice(&p);
    out
}

/// Appends 12 `BcPattern` records exercising every wire tag `0..=10` (including both `0` and `1` payload flags on tags `6` and `10`).
///
/// # Arguments
/// * `p` - Destination bytecode buffer.
fn append_all_bc_patterns(p: &mut Vec<u8>) {
    p.extend_from_slice(&12_u32.to_le_bytes());
    p.push(0); // Wildcard
    p.extend_from_slice(&[1, 0, 0]); // Var(0)
    p.extend_from_slice(&[2, 0, 1, 0]); // Alias(Wildcard, 1)
    p.extend_from_slice(&[3, 0]); // Const(Unit)
    p.extend_from_slice(&[4, 4, b'a', 4, b'z']); // Range('a', 'z')
    p.push(5); // Tuple([Wildcard])
    p.extend_from_slice(&1_u32.to_le_bytes());
    p.push(0);
    p.push(6); // Variant("None", None)
    push_str_u32(p, "None");
    p.push(0);
    p.push(6); // Variant("Some", Some(Wildcard))
    push_str_u32(p, "Some");
    p.extend_from_slice(&[1, 0]);
    p.push(7); // Record([("f", Wildcard)])
    p.extend_from_slice(&1_u32.to_le_bytes());
    push_str_u32(p, "f");
    p.push(0);
    // Tag 8 (Array([Or(Wildcard, Wildcard)])): covers both 8 and 9!
    p.push(8);
    p.extend_from_slice(&1_u32.to_le_bytes());
    p.extend_from_slice(&[9, 0, 0]);
    p.push(10); // ExtVariant("Ex0", 0, None)
    push_str_u32(p, "Ex0");
    p.extend_from_slice(&0_u16.to_le_bytes());
    p.push(0);
    p.push(10); // ExtVariant("Ex1", 1, Some(Wildcard))
    push_str_u32(p, "Ex1");
    p.extend_from_slice(&1_u16.to_le_bytes());
    p.extend_from_slice(&[1, 0]);
}

/// Builds corrupt `OLANGBC\x01` payloads with invalid constant, opcode, pattern, and trailing bytes.
///
/// # Returns
/// Four `SHA-256`-framed corrupt `OLANGBC\x01` byte vectors.
fn build_corrupt_bc_samples() -> [Vec<u8>; 4] {
    let wrap_bc = |payload: &[u8]| -> Vec<u8> {
        let sha: [u8; 32] = Sha256::digest(payload).into();
        let mut out = OCMO_MAGIC.to_vec();
        out.extend_from_slice(&sha);
        out.extend_from_slice(payload);
        out
    };
    let mut base = vec![1_u8];
    for _ in 0..3 {
        push_str_u32(&mut base, "");
    }
    base.extend_from_slice(&0_u32.to_le_bytes());
    base.extend_from_slice(&0_u32.to_le_bytes());
    let mut bad_const = base.clone();
    let mut bad_op = base.clone();
    let mut bad_pat = base.clone();
    let mut trailing = base;

    bad_const.extend_from_slice(&1_u32.to_le_bytes());
    bad_const.push(99);

    bad_op.extend_from_slice(&0_u32.to_le_bytes());
    bad_op.extend_from_slice(&1_u32.to_le_bytes());
    push_str_u32(&mut bad_op, "f");
    bad_op.extend_from_slice(&1_u16.to_le_bytes());
    bad_op.extend_from_slice(&1_u32.to_le_bytes());
    bad_op.push(99);

    bad_pat.extend_from_slice(&0_u32.to_le_bytes());
    bad_pat.extend_from_slice(&1_u32.to_le_bytes());
    push_str_u32(&mut bad_pat, "f");
    bad_pat.extend_from_slice(&1_u16.to_le_bytes());
    bad_pat.extend_from_slice(&0_u32.to_le_bytes());
    bad_pat.extend_from_slice(&0_u32.to_le_bytes());
    bad_pat.extend_from_slice(&1_u32.to_le_bytes());
    bad_pat.push(99);

    trailing.extend_from_slice(&0_u32.to_le_bytes());
    trailing.extend_from_slice(&0_u32.to_le_bytes());
    trailing.push(0xEE);
    [
        wrap_bc(&bad_const),
        wrap_bc(&bad_op),
        wrap_bc(&bad_pat),
        wrap_bc(&trailing),
    ]
}

/// Verifies error diagnostics across corrupt `.ocmt` v1/v2, `.cmxs`, and `OLANGBC\x01` unit bodies.
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any corrupt artifact unexpectedly decodes.
fn verify_objinfo_corruption_branches() -> OlangResult<()> {
    let mut cmt1_trailing = Vec::new();
    for s in ["U", "u.ml", "", ""] {
        push_str_u32(&mut cmt1_trailing, s);
    }
    cmt1_trailing.push(0xFF);
    let cmt1_sha: [u8; 32] = Sha256::digest(&cmt1_trailing).into();
    let mut wrapped_cmt1_trailing = OCMT_V1_MAGIC.to_vec();
    wrapped_cmt1_trailing.extend_from_slice(&cmt1_sha);
    wrapped_cmt1_trailing.extend_from_slice(&cmt1_trailing);

    let [bc_c, bc_o, bc_p, bc_t] = build_corrupt_bc_samples();
    let mut cmxs_trailing = build_synthetic_cmxs_bytes(SyntheticCmxsKind::Minimal);
    cmxs_trailing.push(0x99);
    let new_len = u32::try_from(cmxs_trailing.len())
        .unwrap_or(0)
        .to_le_bytes();
    let _ = cmxs_trailing
        .get_mut(12..16)
        .map(|s| s.copy_from_slice(&new_len));

    for bad in [
        b"OLANGCMT\x02short".to_vec(),
        b"OLANGCMT\x01short".to_vec(),
        [OCMT_V1_MAGIC.as_slice(), &[0_u8; 33]].concat(),
        wrapped_cmt1_trailing,
        CMXS_PLUGIN_MAGIC.to_vec(),
        [CMXS_PLUGIN_MAGIC.as_slice(), &[2_u8]].concat(),
        [CMXS_PLUGIN_MAGIC.as_slice(), &[0_u8, 0x20, 0]].concat(),
        [CMXS_PLUGIN_MAGIC.as_slice(), &[0_u8, 0, 0, 8, 0, 0, 0]].concat(),
        [CMXS_PLUGIN_MAGIC.as_slice(), &[0_u8, 0, 0, 20, 0, 0, 0]].concat(),
        cmxs_trailing,
        bc_c,
        bc_o,
        bc_p,
        bc_t,
    ] {
        verify(
            summarize_artifact_units_bytes(Path::new("corrupt.bin"), &bad, None).is_err(),
            "corrupt artifact rejected",
        )?;
    }
    Ok(())
}

/// Tests all new `cli.rs` flags, `argv[0]` OCaml tool aliases, subcommands, and CLI usage errors.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on unexpected failure.
#[test]
fn cli_all_new_fmt_dep_objinfo_flags_aliases_and_errors() -> OlangResult<()> {
    let fs = InMemoryFs::new();
    fs.write_bytes(Path::new("a.mll"), b"rule r = parse | 'a' { 1 }\n")?;
    fs.write_bytes(
        Path::new("a.mly"),
        b"%token A\n%start <int> s\n%%\ns: A { 1 };\n",
    )?;
    fs.write_bytes(Path::new("f.ml"), b"let   x  =  1\n")?;
    fs.write_bytes(Path::new("f.mli"), b"val   x :  int\n")?;
    fs.write_bytes(Path::new("map.ml"), b"module A = Pkg__a\n")?;
    fs.write_bytes(Path::new("raw_i.pp"), b"val x : int\n")?;
    fs.write_bytes(Path::new("raw_m.pp"), b"let x = 1\n")?;
    fs.write_bytes(
        Path::new("plug.cmxs"),
        &build_synthetic_cmxs_bytes(SyntheticCmxsKind::RichAllSections),
    )?;

    for ok_argv in [
        vec!["ocamllex", "a.mll"],
        vec!["ocamlyacc", "a.mly"],
        vec![
            "ocamldep",
            "-all",
            "-shared",
            "-slash",
            "-no-alias-deps",
            "-H",
            ".",
            "-map",
            "map.ml",
            "-pp",
            "cat",
            "-ppx",
            "ppx1",
            "-intf-suffix",
            ".rei",
            "-impl",
            "raw_m.pp",
            "-intf",
            "raw_i.pp",
            "f.ml",
        ],
        vec!["ocamldep", "-as-map", "map.ml"],
        vec!["ocamlobjinfo", "plug.cmxs"],
        vec!["ocamlobjinfo", "--json", "plug.cmxs"],
        vec![
            "ocamlformat",
            "--inplace",
            "--margin",
            "70",
            "--profile",
            "default",
            "--enable-outside-detected-project",
            "f.ml",
        ],
        vec![
            "olang-fmt",
            "-i",
            "-m",
            "80",
            "--profile=janestreet",
            "f.ml",
        ],
        vec![
            "olang-fmt",
            "--margin=85",
            "--profile=ocamlformat",
            "--impl",
            "raw_m.pp",
        ],
        vec!["olang-fmt", "--profile=conventional", "--intf", "raw_i.pp"],
        vec!["olang-tools", "olang-lex", "a.mll"],
        vec!["olang-tools", "olang-yacc", "a.mly"],
        vec!["olang-tools", "olang-dep", "-modules", "f.ml"],
        vec!["olang-tools", "olang-objinfo", "plug.cmxs"],
        vec!["olang-tools", "olang-fmt", "--name", "virt.mli"],
        vec!["olang-tools", "olang-fmt", "--name=virt.mli"],
        vec!["ocamldoc", "f.mli"],
        vec!["olang-tools", "olang-doc", "f.mli"],
    ] {
        let args: Vec<String> = ok_argv.into_iter().map(str::to_owned).collect();
        let _ = execute_tools_from_env_args(&args, b"val s : int\n", &fs)?;
    }

    let exit_msg = r#"{"jsonrpc":"2.0","method":"exit"}"#;
    let framed = format!("Content-Length: {}\r\n\r\n{exit_msg}", exit_msg.len());
    for lsp_argv in [
        vec![String::from("ocamllsp"), String::from("--stdio")],
        vec![String::from("olang-tools"), String::from("olang-lsp")],
    ] {
        let _ = execute_tools_from_env_args(&lsp_argv, framed.as_bytes(), &fs)?;
    }

    verify_cli_error_matrix_and_traits(&fs)
}

/// Verifies CLI flag conflict/missing-value errors and `cli.rs` derived traits.
///
/// # Arguments
/// * `fs` - [`InMemoryFs`].
///
/// # Errors
/// Returns [`olang_error::OlangError`] if any invalid CLI invocation succeeds.
fn verify_cli_error_matrix_and_traits(fs: &InMemoryFs) -> OlangResult<()> {
    let cmd = parse_tools_env_args(&[String::from("olang-fmt"), String::from("f.ml")])?;
    let exec = ToolsCliExecution::default();
    let ym = YaccReportMode::default();
    let ofmt = ObjInfoOutputFormat::default();
    verify(
        cmd.clone() == cmd
            && exec.clone() == exec
            && ym == YaccReportMode::Quiet
            && ofmt == ObjInfoOutputFormat::Human
            && !format!("{cmd:?}{exec:?}{ym:?}{ofmt:?}").is_empty(),
        "cli.rs public type traits",
    )?;

    for bad_argv in [
        vec!["olang-fmt", "--check", "--inplace", "f.ml"],
        vec!["olang-fmt", "-i", "--check", "f.ml"],
        vec!["olang-fmt", "--impl", "--intf", "f.ml"],
        vec!["olang-fmt", "--intf", "--impl", "f.ml"],
        vec!["olang-fmt", "--margin"],
        vec!["olang-fmt", "--margin", "abc", "f.ml"],
        vec!["olang-fmt", "--margin=12", "f.ml"],
        vec!["olang-fmt", "--name"],
        vec!["olang-fmt", "--name="],
        vec!["olang-fmt", "--profile"],
        vec!["olang-fmt", "--profile=nope", "f.ml"],
        vec!["olang-fmt", "--inplace"],
        vec!["olang-dep", "-H"],
        vec!["olang-dep", "-I"],
        vec!["olang-dep", "-open"],
        vec!["olang-dep", "-map"],
        vec!["olang-dep", "-pp"],
        vec!["olang-dep", "-ppx"],
        vec!["olang-dep", "-impl"],
        vec!["olang-dep", "-intf"],
        vec!["olang-dep", "-intf-suffix"],
        vec!["olang-yacc", "-b"],
        vec!["olang-doc", "-o"],
        vec!["olang-lsp", "-I"],
    ] {
        let args: Vec<String> = bad_argv.into_iter().map(str::to_owned).collect();
        verify(
            execute_tools_from_env_args(&args, b"", fs).is_err(),
            "expected CLI error",
        )?;
    }
    Ok(())
}
