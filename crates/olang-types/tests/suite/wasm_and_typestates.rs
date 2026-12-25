// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Coverage tests for `wasm.rs`, `ArtifactExtensionPolicy`, `ArbitraryRootBitmap`, `Utf16Span`, `VmStepFuel`, `typestates`, and `OcamlStandard`.

use olang_error::OlangResult;
use olang_types::{
    ArbitraryRootBitmap, ArtifactExtensionPolicy, CAbiBlockTag, OcamlStandard, PackModulePrefix,
    PointerBitWidth, TargetAbiEnv, TargetArchFamily, TargetCpuPolicy, Utf16LineCol, Utf16Span,
    VmFuelTracker, VmStepFuel, WASM_PAGE_SIZE_BYTES, WASM32_MAX_PAGES, WASM64_MAX_PAGES,
    WasmBindingsMode, WasmEhMode, WasmExecModel, WasmFeatureFlag, WasmFeatureSet, WasmFiberMode,
    WasmMemoryBounds, WasmMemorySharing, WasmOptMode, WasmPageCount, WasmStackBytes,
    compiler::{OptimizationLevel, TargetTriple, UpperIdent},
    ocaml_abi::BlockTag,
    span::{ByteOffset, SourceSpan},
    typestates::{
        AssumptionsVerifiedCmiState, ChecksumVerifiedCmiState, FiberClaimedByTargetDomainState,
        FiberDomainPtrRefreshedState, FiberUnclaimedState, HydratedCmiState,
        MajorGcConcurrentMarkSatbState, MajorGcConcurrentSweepState,
        MajorGcEphemeronRemarkStwState, MajorGcEvacuatingCompactionState, MajorGcIdleState,
        MajorGcRootSnapshotStwState, PluginDigestsVerifiedState, PluginInitializedState,
        PluginRawPathState, PluginSectionsRegisteredState, RawCmiState,
    },
};

use crate::common::{check_attr_enum_domain, check_ord_hash, clone_val, from_bool_check as check};

/// Exercises `PointerBitWidth`, `WasmExecModel`, and `WasmPageCount` validation and bounds.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn wasm_pointer_exec_model_and_page_count_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    let b32 = TargetArchFamily::Wasm32.pointer_bit_width();
    let b64 = TargetArchFamily::Wasm64.pointer_bit_width();
    let mut ptr_hasher = std::collections::hash_map::DefaultHasher::new();
    b32.hash(&mut ptr_hasher);
    b64.hash(&mut ptr_hasher);
    let _ = ptr_hasher.finish();
    check(
        b32 == PointerBitWidth::Bits32
            && b32 == clone_val(&b32)
            && b32 != b64
            && b32.bit_width() == 32
            && b32.byte_width() == 4
            && b64.bit_width() == 64
            && b64.byte_width() == 8
            && TargetArchFamily::X86_64.pointer_bit_width() == PointerBitWidth::Bits64
            && !format!("{b32:?}{b64:?}").is_empty(),
        "PointerBitWidth traits and sizes",
    )?;

    check_attr_enum_domain(
        &[
            (WasmExecModel::Command, "command"),
            (WasmExecModel::Reactor, "reactor"),
        ],
        WasmExecModel::as_attr_str,
        WasmExecModel::from_attr_str,
    )?;
    check(
        WasmExecModel::default_for_abi(TargetAbiEnv::WasmFreestanding) == WasmExecModel::Reactor
            && WasmExecModel::default_for_abi(TargetAbiEnv::WasiPreview1) == WasmExecModel::Command
            && WasmExecModel::default_for_abi(TargetAbiEnv::WasiPreview2) == WasmExecModel::Command
            && WasmExecModel::from_cli_value("command")? == WasmExecModel::Command
            && WasmExecModel::from_cli_value("reactor")? == WasmExecModel::Reactor
            && WasmExecModel::from_cli_value("invalid").is_err(),
        "WasmExecModel CLI and ABI defaults",
    )?;

    let p1 = WasmPageCount::new_for_arch(1, TargetArchFamily::Wasm32)?;
    let p_max32 = WasmPageCount::from_exact_bytes(
        u64::from(WASM32_MAX_PAGES) * WASM_PAGE_SIZE_BYTES,
        TargetArchFamily::Wasm32,
    )?;
    let p_w64 = WasmPageCount::new_for_arch(WASM32_MAX_PAGES + 1, TargetArchFamily::Wasm64)?;
    let mut page_hasher = std::collections::hash_map::DefaultHasher::new();
    p1.hash(&mut page_hasher);
    let _ = page_hasher.finish();
    check(
        p1.pages() == 1
            && p1.byte_len() == WASM_PAGE_SIZE_BYTES
            && p1 < p_max32
            && p1 <= p_max32
            && p1 == clone_val(&p1)
            && !format!("{p1:?}{p_w64:?}").is_empty()
            && WasmPageCount::new_for_arch(0, TargetArchFamily::Wasm32).is_err()
            && WasmPageCount::new_for_arch(WASM32_MAX_PAGES + 1, TargetArchFamily::Wasm32).is_err()
            && WasmPageCount::new_for_arch(WASM64_MAX_PAGES + 1, TargetArchFamily::Wasm64).is_err()
            && WasmPageCount::from_exact_bytes(0, TargetArchFamily::Wasm32).is_err()
            && WasmPageCount::from_exact_bytes(1024, TargetArchFamily::Wasm32).is_err()
            && WasmPageCount::from_exact_bytes(
                (u64::from(u32::MAX) + 2) * WASM_PAGE_SIZE_BYTES,
                TargetArchFamily::Wasm64,
            )
            .is_err(),
        "WasmPageCount validation and bounds",
    )
}

/// Exercises `WasmStackBytes`, `WasmMemorySharing`, and `WasmMemoryBounds` invariants.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn wasm_stack_bytes_and_memory_bounds_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    let p1 = WasmPageCount::new_for_arch(1, TargetArchFamily::Wasm32)?;
    let p_max32 = WasmPageCount::new_for_arch(WASM32_MAX_PAGES, TargetArchFamily::Wasm32)?;
    let stk_def = WasmStackBytes::default();
    let stk_min = WasmStackBytes::new(WasmStackBytes::MIN_BYTES)?;
    let mut stack_hasher = std::collections::hash_map::DefaultHasher::new();
    stk_def.hash(&mut stack_hasher);
    let _ = stack_hasher.finish();
    check(
        stk_def.bytes() == WasmStackBytes::DEFAULT_BYTES
            && stk_min < stk_def
            && stk_def == clone_val(&stk_def)
            && !format!("{stk_def:?}").is_empty()
            && WasmStackBytes::new(0).is_err()
            && WasmStackBytes::new(WasmStackBytes::MIN_BYTES + 16).is_err()
            && WasmStackBytes::new(WasmStackBytes::MAX_BYTES + WASM_PAGE_SIZE_BYTES).is_err(),
        "WasmStackBytes validation",
    )?;

    let mb_def = WasmMemoryBounds::default();
    let mb_unshared = WasmMemoryBounds::new(Some(p1), Some(p_max32), WasmMemorySharing::Unshared)?;
    let mb_shared =
        WasmMemoryBounds::new(Some(p1), Some(p_max32), WasmMemorySharing::SharedThreads)?;
    let mut bounds_hasher = std::collections::hash_map::DefaultHasher::new();
    mb_def.hash(&mut bounds_hasher);
    mb_shared.hash(&mut bounds_hasher);
    let _ = bounds_hasher.finish();
    check(
        mb_def.initial().is_none()
            && mb_def.maximum().is_none()
            && mb_def.sharing() == WasmMemorySharing::default()
            && mb_unshared.initial() == Some(p1)
            && mb_unshared.maximum() == Some(p_max32)
            && mb_shared.sharing() == WasmMemorySharing::SharedThreads
            && mb_unshared != mb_shared
            && mb_shared == clone_val(&mb_shared)
            && !format!("{mb_def:?}{mb_shared:?}").is_empty()
            && WasmMemoryBounds::new(Some(p_max32), Some(p1), WasmMemorySharing::Unshared).is_err()
            && WasmMemoryBounds::new(Some(p1), None, WasmMemorySharing::SharedThreads).is_err(),
        "WasmMemoryBounds invariants",
    )
}

/// Exercises `WasmFeatureFlag` LLVM/Binaryen tokens, aliases, and ordering.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn wasm_feature_flags_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    let all_flags = [
        (WasmFeatureFlag::Simd128, "simd128", "--enable-simd"),
        (
            WasmFeatureFlag::RelaxedSimd,
            "relaxed-simd",
            "--enable-relaxed-simd",
        ),
        (WasmFeatureFlag::TailCall, "tail-call", "--enable-tail-call"),
        (
            WasmFeatureFlag::BulkMemory,
            "bulk-memory",
            "--enable-bulk-memory",
        ),
        (
            WasmFeatureFlag::MutableGlobals,
            "mutable-globals",
            "--enable-mutable-globals",
        ),
        (WasmFeatureFlag::SignExt, "sign-ext", "--enable-sign-ext"),
        (
            WasmFeatureFlag::NonTrappingFpToInt,
            "nontrapping-fptoint",
            "--enable-nontrapping-float-to-int",
        ),
        (
            WasmFeatureFlag::ReferenceTypes,
            "reference-types",
            "--enable-reference-types",
        ),
        (
            WasmFeatureFlag::MultiValue,
            "multivalue",
            "--enable-multivalue",
        ),
        (
            WasmFeatureFlag::ExtendedConst,
            "extended-const",
            "--enable-extended-const",
        ),
        (
            WasmFeatureFlag::ExceptionHandling,
            "exception-handling",
            "--enable-exception-handling",
        ),
        (WasmFeatureFlag::Atomics, "atomics", "--enable-threads"),
        (WasmFeatureFlag::Memory64, "memory64", "--enable-memory64"),
        (
            WasmFeatureFlag::WideArithmetic,
            "wide-arithmetic",
            "--enable-wide-arithmetic",
        ),
    ];
    for &(flag, llvm_tok, bin_tok) in &all_flags {
        let mut flag_hasher = std::collections::hash_map::DefaultHasher::new();
        flag.hash(&mut flag_hasher);
        let _ = flag_hasher.finish();
        check(
            flag.llvm_feature_name() == llvm_tok
                && flag.binaryen_enable_flag() == bin_tok
                && WasmFeatureFlag::from_name(llvm_tok) == Some(flag)
                && flag == clone_val(&flag)
                && !format!("{flag:?}").is_empty(),
            "WasmFeatureFlag roundtrip",
        )?;
    }
    check(
        WasmFeatureFlag::from_name("simd") == Some(WasmFeatureFlag::Simd128)
            && WasmFeatureFlag::from_name("threads") == Some(WasmFeatureFlag::Atomics)
            && WasmFeatureFlag::from_name("unknown-prop").is_none()
            && WasmFeatureFlag::Simd128 < WasmFeatureFlag::WideArithmetic,
        "WasmFeatureFlag aliases and Ord",
    )
}

/// Exercises `WasmFeatureSet` presets, modifiers, target selection, and cache keys.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn wasm_feature_sets_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    let fs_mvp = WasmFeatureSet::empty_mvp();
    let fs_def = WasmFeatureSet::default();
    let fs_rel = WasmFeatureSet::max_performance_relaxed_simd();
    let fs_thr = WasmFeatureSet::multicore_shared_threads();
    let fs_m64 = WasmFeatureSet::memory64_modern();
    let fs_mod = fs_def
        .clone()
        .with_enabled(WasmFeatureFlag::WideArithmetic)
        .with_disabled(WasmFeatureFlag::TailCall);
    let t_thr = TargetTriple::new("wasm32-wasip1-threads")?;
    let t_w64 = TargetTriple::new("wasm64-unknown-unknown")?;
    let t_p1 = TargetTriple::new("wasm32-wasip1")?;
    let fs_for_thr = WasmFeatureSet::for_target_and_cpu(&t_thr, &TargetCpuPolicy::GenericBaseline);
    let fs_for_w64 = WasmFeatureSet::for_target_and_cpu(&t_w64, &TargetCpuPolicy::WasmRelaxedSimd);
    let fs_for_p1 =
        WasmFeatureSet::for_target_and_cpu(&t_p1, &TargetCpuPolicy::WasmSimd128TailCall);
    let mut set_hasher = std::collections::hash_map::DefaultHasher::new();
    fs_def.hash(&mut set_hasher);
    let _ = set_hasher.finish();
    check(
        fs_mvp.to_llvm_features_string().is_empty()
            && fs_mvp.cache_key_token() == "mvp"
            && fs_mvp.to_binaryen_flags().is_empty()
            && fs_def.contains(WasmFeatureFlag::Simd128)
            && !fs_def.contains(WasmFeatureFlag::RelaxedSimd)
            && fs_rel.contains(WasmFeatureFlag::RelaxedSimd)
            && fs_thr.contains(WasmFeatureFlag::Atomics)
            && fs_m64.contains(WasmFeatureFlag::Memory64)
            && fs_mod.contains(WasmFeatureFlag::WideArithmetic)
            && !fs_mod.contains(WasmFeatureFlag::TailCall)
            && fs_for_thr.contains(WasmFeatureFlag::Atomics)
            && fs_for_w64.contains(WasmFeatureFlag::Memory64)
            && fs_for_w64.contains(WasmFeatureFlag::RelaxedSimd)
            && !fs_for_p1.contains(WasmFeatureFlag::Atomics)
            && fs_def.to_llvm_features_string().contains("+simd128")
            && fs_def.to_binaryen_flags().contains(&"--enable-tail-call")
            && !fs_def.cache_key_token().is_empty()
            && fs_def != fs_mvp
            && !format!("{fs_def:?}").is_empty(),
        "WasmFeatureSet builders and formatting",
    )
}

/// Exercises `WasmEhMode` and `WasmFiberMode` CLI parsers and derived traits.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn wasm_eh_and_fiber_modes_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    let eh_def = WasmEhMode::default();
    let eh_async = WasmEhMode::AsyncifyUnwind;
    let mut eh_hasher = std::collections::hash_map::DefaultHasher::new();
    eh_def.hash(&mut eh_hasher);
    let _ = eh_hasher.finish();
    check(
        eh_def == WasmEhMode::NativeWasmTag
            && eh_def.as_attr_str() == "native"
            && eh_async.as_attr_str() == "asyncify"
            && WasmEhMode::from_cli_value("native")? == eh_def
            && WasmEhMode::from_cli_value("asyncify")? == eh_async
            && WasmEhMode::from_cli_value("bad").is_err()
            && eh_def == clone_val(&eh_def)
            && eh_def != eh_async
            && !format!("{eh_def:?}{eh_async:?}").is_empty(),
        "WasmEhMode coverage",
    )?;

    let fib_modes = [
        (WasmFiberMode::default(), "auto"),
        (WasmFiberMode::AlwaysAsyncify, "asyncify"),
        (WasmFiberMode::WasmFxCont, "wasmfx"),
        (WasmFiberMode::DisabledTrap, "trap"),
    ];
    for &(fm, tok) in &fib_modes {
        let mut fiber_hasher = std::collections::hash_map::DefaultHasher::new();
        fm.hash(&mut fiber_hasher);
        let _ = fiber_hasher.finish();
        check(
            fm.as_attr_str() == tok
                && WasmFiberMode::from_cli_value(tok)? == fm
                && fm == clone_val(&fm)
                && !format!("{fm:?}").is_empty(),
            "WasmFiberMode roundtrip",
        )?;
    }
    check(
        WasmFiberMode::from_cli_value("bad").is_err()
            && WasmFiberMode::AutoDemandAsyncify != WasmFiberMode::WasmFxCont,
        "WasmFiberMode error and ne",
    )
}

/// Exercises `WasmOptMode` and `WasmBindingsMode` CLI parsing, level resolution, and state transitions.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn wasm_opt_and_bindings_modes_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    let opt_pairs = [
        ("O2", WasmOptMode::O2, Some("-O2")),
        ("-O2", WasmOptMode::O2, Some("-O2")),
        ("O3", WasmOptMode::O3, Some("-O3")),
        ("-O3", WasmOptMode::O3, Some("-O3")),
        ("O4", WasmOptMode::O4, Some("-O4")),
        ("-O4", WasmOptMode::O4, Some("-O4")),
        ("Os", WasmOptMode::Os, Some("-Os")),
        ("-Os", WasmOptMode::Os, Some("-Os")),
        ("Oz", WasmOptMode::Oz, Some("-Oz")),
        ("-Oz", WasmOptMode::Oz, Some("-Oz")),
        ("off", WasmOptMode::Disabled, None),
        ("none", WasmOptMode::Disabled, None),
        ("disabled", WasmOptMode::Disabled, None),
    ];
    for &(raw, exp, exp_flag) in &opt_pairs {
        let parsed = WasmOptMode::from_cli_value(raw)?;
        let mut opt_hasher = std::collections::hash_map::DefaultHasher::new();
        parsed.hash(&mut opt_hasher);
        let _ = opt_hasher.finish();
        check(
            parsed == exp
                && parsed.resolve_binaryen_level_flag(OptimizationLevel::O3) == exp_flag
                && parsed == clone_val(&parsed)
                && !format!("{parsed:?}").is_empty(),
            "WasmOptMode parse and resolve",
        )?;
    }
    let auto_opt = WasmOptMode::default();
    check(
        auto_opt == WasmOptMode::AutoByOptLevel
            && auto_opt
                .resolve_binaryen_level_flag(OptimizationLevel::O0)
                .is_none()
            && auto_opt
                .resolve_binaryen_level_flag(OptimizationLevel::O1)
                .is_none()
            && auto_opt
                .resolve_binaryen_level_flag(OptimizationLevel::O2)
                .is_none()
            && auto_opt.resolve_binaryen_level_flag(OptimizationLevel::O3) == Some("-O2")
            && auto_opt != WasmOptMode::Oz
            && WasmOptMode::from_cli_value("O9").is_err(),
        "WasmOptMode auto and error",
    )?;

    let bm_dis = WasmBindingsMode::default();
    let bm_js = bm_dis.with_esm_ts();
    let bm_wit = bm_dis.with_wit();
    let bm_both1 = bm_js.with_wit();
    let bm_both2 = bm_wit.with_esm_ts();
    let mut bind_hasher = std::collections::hash_map::DefaultHasher::new();
    bm_both1.hash(&mut bind_hasher);
    let _ = bind_hasher.finish();
    check(
        bm_dis == WasmBindingsMode::Disabled
            && !bm_dis.emits_esm_ts()
            && !bm_dis.emits_wit()
            && bm_js == WasmBindingsMode::EsmAndTypeScript
            && bm_js.with_esm_ts() == bm_js
            && bm_js.emits_esm_ts()
            && !bm_js.emits_wit()
            && bm_wit == WasmBindingsMode::WitOnly
            && bm_wit.with_wit() == bm_wit
            && !bm_wit.emits_esm_ts()
            && bm_wit.emits_wit()
            && bm_both1 == WasmBindingsMode::EsmTypeScriptAndWit
            && bm_both1 == bm_both2
            && bm_both1.with_esm_ts() == bm_both1
            && bm_both1.with_wit() == bm_both1
            && bm_both1.emits_esm_ts()
            && bm_both1.emits_wit()
            && bm_dis != bm_both1
            && bm_both1 == clone_val(&bm_both1)
            && !format!("{bm_dis:?}{bm_both1:?}").is_empty(),
        "WasmBindingsMode transitions",
    )
}

/// Exercises `ArtifactExtensionPolicy`, `PackModulePrefix`, and `CAbiBlockTag`.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn phase1a_artifact_pack_and_cabi_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    let std_pol = ArtifactExtensionPolicy::default();
    let ol_pol = ArtifactExtensionPolicy::ExplicitOlangExtensions;
    let mut pol_hasher = std::collections::hash_map::DefaultHasher::new();
    std_pol.hash(&mut pol_hasher);
    ol_pol.hash(&mut pol_hasher);
    let _ = pol_hasher.finish();
    check(
        std_pol == ArtifactExtensionPolicy::StandardOcamlExtensions
            && std_pol.cmi_extension() == "cmi"
            && std_pol.cmx_extension() == "cmx"
            && std_pol.cmxa_extension() == "cmxa"
            && std_pol.cmxs_extension() == "cmxs"
            && std_pol.cmt_extension() == "cmt"
            && std_pol.cmti_extension() == "cmti"
            && std_pol.cmo_extension() == "cmo"
            && std_pol.cma_extension() == "cma"
            && std_pol.cmi_lookup_order() == ["cmi", "ocmi"]
            && std_pol.cmx_lookup_order() == ["cmx", "ocmx"]
            && ol_pol.cmi_extension() == "ocmi"
            && ol_pol.cmx_extension() == "ocmx"
            && ol_pol.cmxa_extension() == "ocmxa"
            && ol_pol.cmxs_extension() == "cmxs"
            && ol_pol.cmt_extension() == "ocmt"
            && ol_pol.cmti_extension() == "ocmti"
            && ol_pol.cmo_extension() == "ocmo"
            && ol_pol.cma_extension() == "ocma"
            && ol_pol.cmi_lookup_order() == ["ocmi", "cmi"]
            && ol_pol.cmx_lookup_order() == ["ocmx", "cmx"]
            && clone_val(&std_pol) != ol_pol
            && !format!("{std_pol:?}{ol_pol:?}").is_empty(),
        "ArtifactExtensionPolicy",
    )?;

    let pack_single = PackModulePrefix::new("Mylib")?;
    let pack_nested = PackModulePrefix::new("Outer.Inner")?;
    let helper = UpperIdent::new("Helper")?;
    check_ord_hash(&pack_single, &pack_nested)?;
    check(
        pack_single.as_dotted_str() == "Mylib"
            && pack_single.as_mangled_prefix() == "Mylib"
            && pack_nested.as_dotted_str() == "Outer.Inner"
            && pack_nested.as_mangled_prefix() == "Outer__Inner"
            && pack_nested.qualify_unit(&helper) == "Outer__Inner__Helper",
        "PackModulePrefix",
    )?;
    for bad_pack in ["", "lower", "Outer..Inner", "Outer.lower", ".Top", "Top."] {
        check(PackModulePrefix::new(bad_pack).is_err(), bad_pack)?;
    }

    check(CAbiBlockTag::new(256).is_err(), "tag_t > 255 rejected")?;
    let c_tag0 = CAbiBlockTag::new(0)?;
    let c_tag_dbl = CAbiBlockTag::from_block_tag(BlockTag::Double);
    check_ord_hash(&c_tag0, &c_tag_dbl)?;
    check(
        c_tag0.as_c_uint() == 0
            && c_tag0.to_byte() == 0
            && c_tag0.to_block_tag() == BlockTag::Structured(0)
            && c_tag_dbl.as_c_uint() == 253
            && c_tag_dbl.to_block_tag() == BlockTag::Double,
        "CAbiBlockTag",
    )
}

/// Exercises `ArbitraryRootBitmap` inline (`< 64`) and spilled (`>= 64`) root slot operations.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn phase1a_arbitrary_root_bitmap_covers_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    let mut bm = ArbitraryRootBitmap::new();
    check(
        bm.is_empty()
            && bm.count_ones() == 0
            && bm.to_words_le() == vec![0]
            && ArbitraryRootBitmap::from_words_le(&[]).is_empty(),
        "empty ArbitraryRootBitmap",
    )?;
    bm.clear_slot(500);
    bm.set_slot(0);
    bm.set_slot(63);
    check(
        !bm.is_empty()
            && bm.contains_slot(0)
            && bm.contains_slot(63)
            && !bm.contains_slot(1)
            && !bm.contains_slot(64),
        "inline ArbitraryRootBitmap",
    )?;
    bm.set_slot(130);
    bm.set_slot(65);
    let mut bm_hasher = std::collections::hash_map::DefaultHasher::new();
    bm.hash(&mut bm_hasher);
    let _ = bm_hasher.finish();
    check(
        bm.count_ones() == 4
            && bm.contains_slot(65)
            && bm.contains_slot(130)
            && !bm.contains_slot(66)
            && !bm.contains_slot(300)
            && bm.set_slots() == vec![0, 63, 65, 130],
        "spilled ArbitraryRootBitmap >= 64 slots",
    )?;
    let words = bm.to_words_le();
    let roundtrip = ArbitraryRootBitmap::from_words_le(&words);
    check(
        roundtrip == bm && clone_val(&bm) == roundtrip && !format!("{bm:?}").is_empty(),
        "ArbitraryRootBitmap words roundtrip",
    )?;
    bm.clear_slot(63);
    bm.clear_slot(130);
    bm.clear_slot(65);
    bm.clear_slot(0);
    let trimmed_from_trailing = ArbitraryRootBitmap::from_words_le(&[0, 0, 0]);
    check(
        bm.is_empty() && bm == trimmed_from_trailing && bm != roundtrip,
        "ArbitraryRootBitmap canonical trim",
    )
}

/// Exercises `Utf16LineCol` and `Utf16Span` UTF-8 <-> UTF-16 conversions across BMP and astral codepoints.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn phase1a_utf16_spans_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    let doc = "aλ🦀\r\nz";
    let p0 = Utf16LineCol::default();
    let p_crab_after = Utf16LineCol::from_utf8_offset(doc, ByteOffset::new(7))?;
    let p_line2_end = Utf16LineCol::from_utf8_offset(doc, ByteOffset::new(doc.len()))?;
    check_ord_hash(&p0, &p_crab_after)?;
    check(
        p0 == Utf16LineCol::new(0, 0)
            && p_crab_after == Utf16LineCol::new(0, 4)
            && p_crab_after.line() == 0
            && p_crab_after.character_utf16() == 4
            && p_line2_end == Utf16LineCol::new(1, 1)
            && p0.to_utf8_offset(doc)? == ByteOffset::new(0)
            && p_crab_after.to_utf8_offset(doc)? == ByteOffset::new(7)
            && p_line2_end.to_utf8_offset(doc)? == ByteOffset::new(doc.len()),
        "Utf16LineCol <-> ByteOffset with BMP, astral surrogate, and CRLF",
    )?;
    check(
        Utf16LineCol::from_utf8_offset(doc, ByteOffset::new(2)).is_err()
            && Utf16LineCol::from_utf8_offset(doc, ByteOffset::new(99)).is_err()
            && Utf16LineCol::new(0, 3).to_utf8_offset(doc).is_err()
            && Utf16LineCol::new(0, 9).to_utf8_offset(doc).is_err()
            && Utf16LineCol::new(1, 9).to_utf8_offset(doc).is_err()
            && Utf16LineCol::new(5, 0).to_utf8_offset(doc).is_err(),
        "Utf16LineCol invalid boundary errors",
    )?;

    let empty_u16 = Utf16Span::default();
    let u16_span = Utf16Span::from_utf8_span(
        doc,
        SourceSpan::new(ByteOffset::new(1), ByteOffset::new(10))?,
    )?;
    let mut u16_hasher = std::collections::hash_map::DefaultHasher::new();
    u16_span.hash(&mut u16_hasher);
    let _ = u16_hasher.finish();
    check(
        empty_u16.is_empty()
            && Utf16Span::new(Utf16LineCol::new(0, 2), Utf16LineCol::new(0, 4))?.start()
                == Utf16LineCol::new(0, 2)
            && !Utf16Span::new(Utf16LineCol::new(0, 2), Utf16LineCol::new(0, 4))?.is_empty()
            && !u16_span.is_empty()
            && u16_span.end() == Utf16LineCol::new(1, 1)
            && u16_span.to_utf8_span(doc)?
                == SourceSpan::new(ByteOffset::new(1), ByteOffset::new(10))?
            && clone_val(&u16_span) != empty_u16
            && Utf16Span::new(p_line2_end, p0).is_err()
            && Utf16Span::from_utf8_span(
                doc,
                SourceSpan::new(ByteOffset::new(2), ByteOffset::new(7))?,
            )
            .is_err()
            && Utf16Span::from_utf8_span(
                doc,
                SourceSpan::new(ByteOffset::new(0), ByteOffset::new(99))?,
            )
            .is_err()
            && Utf16Span::new(Utf16LineCol::new(0, 3), Utf16LineCol::new(0, 4))?
                .to_utf8_span(doc)
                .is_err()
            && Utf16Span::new(Utf16LineCol::new(0, 0), Utf16LineCol::new(0, 9))?
                .to_utf8_span(doc)
                .is_err()
            && !format!("{u16_span:?}").is_empty(),
        "Utf16Span conversions and error branches",
    )
}

/// Exercises `VmStepFuel`, `VmFuelTracker`, and zero-sized phantom typestate markers.
///
/// # Errors
/// Returns an [`olang_error::OlangError`] on unexpected test results.
#[test]
fn phase1a_vm_fuel_and_typestates_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    check(VmStepFuel::bounded(0).is_err(), "0 fuel rejected")?;
    let unb = VmStepFuel::default();
    let bnd = VmStepFuel::bounded(2)?;
    let mut fuel_hasher = std::collections::hash_map::DefaultHasher::new();
    unb.hash(&mut fuel_hasher);
    bnd.hash(&mut fuel_hasher);
    let _ = fuel_hasher.finish();
    check(
        unb == VmStepFuel::Unbounded
            && unb.max_steps().is_none()
            && bnd.max_steps() == Some(2)
            && clone_val(&unb) != bnd
            && !format!("{unb:?}{bnd:?}").is_empty(),
        "VmStepFuel",
    )?;
    let mut tr_unb = VmFuelTracker::from_policy(unb);
    tr_unb.consume_step("repl")?;
    let mut tr_bnd = VmFuelTracker::from_policy(bnd);
    tr_bnd.consume_step("prog.cmo")?;
    tr_bnd.consume_step("prog.cmo")?;
    check(
        tr_unb.steps_executed() == 1
            && tr_bnd.steps_executed() == 2
            && clone_val(&tr_unb) != tr_bnd
            && tr_bnd.consume_step("prog.cmo").is_err()
            && !format!("{tr_bnd:?}").is_empty(),
        "VmFuelTracker bounded exhaustion",
    )?;

    macro_rules! verify_zst_marker {
        ($t:ty) => {{
            let m = <$t>::default();
            let mut h = std::collections::hash_map::DefaultHasher::new();
            m.hash(&mut h);
            let _ = h.finish();
            check(
                m == clone_val(&m) && !format!("{m:?}").is_empty(),
                stringify!($t),
            )?;
        }};
    }
    verify_zst_marker!(RawCmiState);
    verify_zst_marker!(ChecksumVerifiedCmiState);
    verify_zst_marker!(AssumptionsVerifiedCmiState);
    verify_zst_marker!(HydratedCmiState);
    verify_zst_marker!(MajorGcIdleState);
    verify_zst_marker!(MajorGcRootSnapshotStwState);
    verify_zst_marker!(MajorGcConcurrentMarkSatbState);
    verify_zst_marker!(MajorGcEphemeronRemarkStwState);
    verify_zst_marker!(MajorGcConcurrentSweepState);
    verify_zst_marker!(MajorGcEvacuatingCompactionState);
    verify_zst_marker!(FiberUnclaimedState);
    verify_zst_marker!(FiberClaimedByTargetDomainState);
    verify_zst_marker!(FiberDomainPtrRefreshedState);
    verify_zst_marker!(PluginRawPathState);
    verify_zst_marker!(PluginDigestsVerifiedState);
    verify_zst_marker!(PluginSectionsRegisteredState);
    verify_zst_marker!(PluginInitializedState);
    Ok(())
}

/// Covers all 6 [`OcamlStandard`] variants, tokens, version helpers, and stdlib era mappings.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on any assertion failure.
#[test]
fn ocaml_standard_tokens_ordering_and_stdlib_eras_cover_all_branches() -> OlangResult<()> {
    use std::hash::{Hash as _, Hasher as _};

    check(
        OcamlStandard::default() == OcamlStandard::V5_5,
        "OcamlStandard::default is V5_5",
    )?;

    let expected = [
        (OcamlStandard::V5_0, "ocaml5.0", "5.0", "OCaml 5.0", 0_u8),
        (OcamlStandard::V5_1, "ocaml5.1", "5.1", "OCaml 5.1", 1_u8),
        (OcamlStandard::V5_2, "ocaml5.2", "5.2", "OCaml 5.2", 2_u8),
        (OcamlStandard::V5_3, "ocaml5.3", "5.3", "OCaml 5.3", 3_u8),
        (OcamlStandard::V5_4, "ocaml5.4", "5.4", "OCaml 5.4", 4_u8),
        (OcamlStandard::V5_5, "ocaml5.5", "5.5", "OCaml 5.5", 5_u8),
    ];
    for (idx, (std_ver, tok, short_tok, disp, minor)) in expected.into_iter().enumerate() {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std_ver.hash(&mut hasher);
        let _ = hasher.finish();
        check(
            OcamlStandard::ALL.get(idx) == Some(&std_ver)
                && OcamlStandard::parse_token(tok)? == std_ver
                && OcamlStandard::parse_token(short_tok)? == std_ver
                && std_ver.as_token() == tok
                && std_ver.to_string() == tok
                && std_ver.display_version() == disp
                && std_ver.minor_version() == minor
                && std_ver == clone_val(&std_ver)
                && !format!("{std_ver:?}").is_empty()
                && std_ver.supports(std_ver)
                && std_ver.supports(OcamlStandard::V5_0),
            "OcamlStandard per-variant roundtrip",
        )?;
    }
    check(
        OcamlStandard::parse_token(" 5.5.2 ")? == OcamlStandard::V5_5
            && OcamlStandard::parse_token("OCAML5.5.2")? == OcamlStandard::V5_5
            && OcamlStandard::parse_token("ocaml4.14").is_err()
            && !OcamlStandard::V5_0.supports(OcamlStandard::V5_1)
            && OcamlStandard::V5_0 < OcamlStandard::V5_5
            && OcamlStandard::stdlib_module_min_standard("List") == OcamlStandard::V5_0
            && OcamlStandard::stdlib_module_min_standard("Type") == OcamlStandard::V5_1
            && OcamlStandard::stdlib_module_min_standard("Dynarray") == OcamlStandard::V5_2
            && OcamlStandard::stdlib_module_min_standard("Iarray") == OcamlStandard::V5_4
            && OcamlStandard::stdlib_module_min_standard("Pair") == OcamlStandard::V5_4
            && OcamlStandard::stdlib_module_min_standard("Pqueue") == OcamlStandard::V5_4
            && OcamlStandard::stdlib_module_min_standard("Repr") == OcamlStandard::V5_5,
        "OcamlStandard aliases, rejection, ordering, and stdlib eras",
    )
}
