// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Block allocation, string/immutable globals, exception/effect packets, and checked integer div/rem.

use super::{
    FnLowerState, MAX_YOUNG_WOSIZE, OBJECT_SLOT_TAG, cast_type, emit_box_float,
    emit_const_block_global, emit_header_tag, emit_header_wosize, emit_llvm_i64_binop,
    emit_unbox_float, emit_val_unit, ensure_oml_value, is_provably_immediate_hloml_ty,
};
use olang_error::OlangResult;
use olang_lower_hloml::compute_tag_hash_i64;
use olang_mlir::builder::AttrFlag;
use olang_mlir::builder::BuiltinScalarType;
use olang_mlir::builder::FunctionBuilder;
use olang_mlir::builder::HlomlType;
use olang_mlir::builder::LlvmIntBinOp;
use olang_mlir::builder::MlirAttr;
use olang_mlir::builder::MlirType;
use olang_mlir::builder::OmlType;
use olang_mlir::builder::SsaVal;
use olang_mlir::llvm_builder::LlvmIcmpPred;
use olang_types::BoundsCheckMode;
use olang_types::ocaml_abi::BlockTag;

/// Emits `llvm.icmp` comparing `lhs` and `rhs` (`i64`) under `pred`, returning `i1`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `pred` - [`LlvmIcmpPred`] comparison predicate.
/// * `lhs` - Left `i64` [`SsaVal`].
/// * `rhs` - Right `i64` [`SsaVal`].
///
/// # Returns
/// `i1` comparison result [`SsaVal`].
pub(super) fn emit_llvm_icmp(
    fb: &mut FunctionBuilder,
    pred: LlvmIcmpPred,
    lhs: SsaVal,
    rhs: SsaVal,
) -> SsaVal {
    fb.emit_op1(
        "llvm.icmp",
        &[lhs, rhs],
        vec![(String::from("predicate"), MlirAttr::I64(pred.code()))],
        MlirType::Builtin(BuiltinScalarType::I1),
    )
}

/// Tests `val == 0 : i64` returning `i1` via `llvm.icmp "eq"`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `val` - 64-bit integer [`SsaVal`].
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `val == 0`.
pub(super) fn emit_i64_eq_zero(fb: &mut FunctionBuilder, val: SsaVal) -> SsaVal {
    let zero = fb.arith_const_i64(0);
    emit_llvm_icmp(fb, LlvmIcmpPred::Eq, val, zero)
}

/// Tests `lhs == rhs : i64` returning `i1` via `llvm.icmp "eq"`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `lhs` - Left `i64` [`SsaVal`].
/// * `rhs` - Right `i64` [`SsaVal`].
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `lhs == rhs`.
pub(super) fn emit_i64_eq(fb: &mut FunctionBuilder, lhs: SsaVal, rhs: SsaVal) -> SsaVal {
    emit_llvm_icmp(fb, LlvmIcmpPred::Eq, lhs, rhs)
}

/// Tests `lhs != rhs : i64` returning `i1` via `llvm.icmp "ne"`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `lhs` - Left `i64` [`SsaVal`].
/// * `rhs` - Right `i64` [`SsaVal`].
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `lhs != rhs`.
pub(super) fn emit_i64_ne(fb: &mut FunctionBuilder, lhs: SsaVal, rhs: SsaVal) -> SsaVal {
    emit_llvm_icmp(fb, LlvmIcmpPred::Ne, lhs, rhs)
}

/// Tests unsigned `idx >=u len : i64` (covers both `idx < 0` and `idx >= len` in one `uge` check).
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `idx` - Candidate 0-based index `i64`.
/// * `len` - Unsigned length `i64`.
///
/// # Returns
/// `i1` [`SsaVal`] equal to `1` iff `idx` is out of bounds (`idx < 0 || idx >= len`).
pub(super) fn emit_i64_uge_bounds_fail(
    fb: &mut FunctionBuilder,
    idx: SsaVal,
    len: SsaVal,
) -> SsaVal {
    emit_llvm_icmp(fb, LlvmIcmpPred::Uge, idx, len)
}

/// Allocates a uniform heap block with `tag_val` and initializes its payload words with `oml.store_init`.
///
/// Uses `oml.alloc_small` for `fields.len() <= 256` and `oml.alloc_shr` for larger blocks.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state` [`SsaVal`].
/// * `tag_val` - `i64` block tag byte [`SsaVal`].
/// * `fields` - Payload `!oml.value` [`SsaVal`] slice.
///
/// # Returns
/// Initialized `!oml.value` heap block pointer.
pub(super) fn emit_alloc_and_init_block(
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    tag_val: SsaVal,
    fields: &[SsaVal],
) -> SsaVal {
    let wosize_i64 = i64::try_from(fields.len()).unwrap_or(0);
    let wosize_v = fb.arith_const_i64(wosize_i64);
    let hdr = fb.oml().make_header(wosize_v, tag_val);
    let blk = if wosize_i64 <= MAX_YOUNG_WOSIZE {
        fb.oml().alloc_small(domain, hdr)
    } else {
        fb.emit_op1(
            "oml.alloc_shr",
            &[domain, hdr],
            Vec::new(),
            MlirType::Oml(OmlType::Value),
        )
    };
    for (idx, &f_val) in fields.iter().enumerate() {
        let idx_v = fb.arith_const_i64(i64::try_from(idx).unwrap_or(0));
        let ensured = ensure_oml_value(fb, f_val);
        fb.oml().store_init(blk, idx_v, ensured);
    }
    blk
}

/// Materializes a static OCaml `String_tag` (`252`) constant global for `text`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`] supplying function-unique symbol numbering.
/// * `fb` - Active [`FunctionBuilder`].
/// * `text` - String literal payload.
///
/// # Returns
/// `!oml.value` [`SsaVal`] pointing to Field 0 of the static `String_tag` block.
pub(super) fn emit_string_literal_global(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    text: &str,
) -> SsaVal {
    let idx = state.inline_slot_counter;
    state.inline_slot_counter = state.inline_slot_counter.saturating_add(1);
    let sym = format!("olang_str_{}_{idx}", state.fn_sym);
    fb.emit_op1(
        "oml.const_block_global",
        &[],
        vec![
            (String::from("sym_name"), MlirAttr::Str(sym)),
            (String::from("string_value"), MlirAttr::Str(text.to_owned())),
        ],
        MlirType::Oml(OmlType::Value),
    )
}

/// Atomically mints a fresh monotonically increasing tagged OCaml `int` (`> 2^30`) from `@__olang_oo_id_block`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
///
/// # Returns
/// Fresh tagged `!oml.value` integer (`Val_int(1_500_000_001 + k)`).
pub(super) fn emit_fresh_runtime_id_tagged(fb: &mut FunctionBuilder) -> SsaVal {
    let val_ty = MlirType::Oml(OmlType::Value);
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let base_hdr = emit_const_block_global(fb, "__olang_oo_id_block");
    let base_i64 = cast_type(fb, base_hdr, i64_ty);
    let eight = fb.arith_const_i64(8);
    let cell_i64 = fb.emit_op1("llvm.add", &[base_i64, eight], Vec::new(), i64_ty);
    let cell = cast_type(fb, cell_i64, val_ty);
    let one = fb.arith_const_i64(1);
    let tagged_one = fb.oml().tag_int(one);
    fb.emit_op1(
        "oml.atomic_faa_seqcst",
        &[cell, tagged_one],
        Vec::new(),
        val_ty,
    )
}

/// Copies all `0..wo` fields from `src_blk` into freshly allocated `dst_blk`.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `src_blk` - Source `!oml.value` heap block.
/// * `dst_blk` - Destination `!oml.value` heap block.
/// * `wo` - `i64` payload word count (`wosize`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block transitions.
pub(super) fn emit_copy_block_fields(
    fb: &mut FunctionBuilder,
    src_blk: SsaVal,
    dst_blk: SsaVal,
    wo: SsaVal,
) -> OlangResult<()> {
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let c0 = fb.arith_const_i64(0);
    let c1 = fb.arith_const_i64(1);
    let (hdr_blk, hdr_args) = fb.create_block(&[i64_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (exit_blk, _) = fb.create_block(&[]);
    fb.cf_br(hdr_blk, &[c0]);
    fb.switch_to_block(hdr_blk)?;
    let idx = hdr_args.first().copied().unwrap_or(c0);
    let keep_going = emit_llvm_icmp(fb, LlvmIcmpPred::Slt, idx, wo);
    fb.cf_cond_br(keep_going, body_blk, &[], exit_blk, &[]);
    fb.switch_to_block(body_blk)?;
    let v = fb.oml().load_field(src_blk, idx);
    fb.oml().store_init(dst_blk, idx, v);
    let next_idx = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, idx, c1);
    fb.cf_br(hdr_blk, &[next_idx]);
    fb.switch_to_block(exit_blk)
}

/// Allocates a standard OCaml 5 extensible exception/effect value:
/// - Nullary (`payload.is_empty()`): 2-word `Object_tag` (`248`) slot `[name_str, tagged_hash]`.
/// - Parameterized: `(1 + payload.len())`-word tag-`0` block `[slot, arg_0, ..., arg_{k-1}]`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `tag_name` - Exception or effect constructor name.
/// * `payload` - Lowered `!oml.value` payload slice.
/// * `explicit_tag` - Optional runtime `!oml.value` tagged stamp overriding the static hash.
///
/// # Returns
/// Allocated `!oml.value` exception or effect packet.
pub(super) fn emit_exn_or_eff_packet_ext(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    tag_name: &str,
    payload: &[SsaVal],
    explicit_tag: Option<SsaVal>,
) -> SsaVal {
    let unqualified = tag_name.rsplit('.').next().unwrap_or(tag_name);
    let tagged_hash = explicit_tag.unwrap_or_else(|| {
        let hc = fb.arith_const_i64(compute_tag_hash_i64(unqualified));
        fb.oml().tag_int(hc)
    });
    let name_str = emit_string_literal_global(state, fb, tag_name);
    let obj_tag = fb.arith_const_i64(OBJECT_SLOT_TAG);
    let slot = emit_alloc_and_init_block(fb, state.domain, obj_tag, &[name_str, tagged_hash]);
    if payload.is_empty() {
        return slot;
    }
    let mut words = Vec::with_capacity(payload.len().saturating_add(1));
    words.push(slot);
    words.extend_from_slice(payload);
    let tag0 = fb.arith_const_i64(0);
    emit_alloc_and_init_block(fb, state.domain, tag0, &words)
}

/// Allocates a standard OCaml 5 extensible exception/effect packet with a static 31-bit constructor hash.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `tag_name` - Exception or effect constructor name.
/// * `payload` - Lowered `!oml.value` payload slice.
///
/// # Returns
/// Allocated `!oml.value` packet block.
pub(super) fn emit_exn_or_eff_packet(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    tag_name: &str,
    payload: &[SsaVal],
) -> SsaVal {
    emit_exn_or_eff_packet_ext(state, fb, tag_name, payload, None)
}

/// Closed sorted table of built-in `Stdlib` and `olang-rt` `caml_*` runtime primitives routed
/// through `@olang_rt_stdlib_prim` (excluding direct C-ABI symbols and third-party FFI stubs).
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
pub(super) const ROUTED_STDLIB_CAML_PRIMS: &[&str] = &[
    "caml_acos_float",
    "caml_acosh_float",
    "caml_alloc_shallow_fiber",
    "caml_alloc_stack",
    "caml_asin_float",
    "caml_asinh_float",
    "caml_atan2_float",
    "caml_atan_float",
    "caml_atanh_float",
    "caml_atomic_make_contended",
    "caml_ba_blit",
    "caml_ba_change_layout",
    "caml_ba_create",
    "caml_ba_dim",
    "caml_ba_fill",
    "caml_ba_get_1",
    "caml_ba_get_2",
    "caml_ba_get_3",
    "caml_ba_get_generic",
    "caml_ba_kind",
    "caml_ba_layout",
    "caml_ba_num_dims",
    "caml_ba_reshape",
    "caml_ba_set_1",
    "caml_ba_set_2",
    "caml_ba_set_3",
    "caml_ba_set_generic",
    "caml_ba_size_in_bytes",
    "caml_ba_slice",
    "caml_ba_sub",
    "caml_ba_uint8_size_in_bytes",
    "caml_backtrace_status",
    "caml_blit_bytes",
    "caml_blit_string",
    "caml_bytes_get",
    "caml_bytes_of_string",
    "caml_bytes_set",
    "caml_bytes_unsafe_get",
    "caml_bytes_unsafe_set",
    "caml_cbrt_float",
    "caml_ceil_float",
    "caml_channel_descriptor",
    "caml_continuation_use",
    "caml_copysign_float",
    "caml_cos_float",
    "caml_cosh_float",
    "caml_create_bytes",
    "caml_create_local_bytes",
    "caml_domain_dls_get",
    "caml_domain_dls_set",
    "caml_domain_join",
    "caml_domain_register_hooks",
    "caml_domain_self",
    "caml_domain_spawn",
    "caml_dynlink_allow_unsafe_modules",
    "caml_dynlink_default_available_units",
    "caml_dynlink_get_main_units",
    "caml_dynlink_is_native",
    "caml_dynlink_load_shared",
    "caml_dynlink_prohibit_units",
    "caml_dynlink_public_dynamically_loaded_units",
    "caml_dynlink_register_main_unit",
    "caml_dynlink_set_allowed_units",
    "caml_effect_register_exns",
    "caml_ephemeron_blit_data",
    "caml_ephemeron_blit_key",
    "caml_ephemeron_check_data",
    "caml_ephemeron_check_key",
    "caml_ephemeron_create",
    "caml_ephemeron_get_data",
    "caml_ephemeron_get_data_copy",
    "caml_ephemeron_get_key",
    "caml_ephemeron_get_key_copy",
    "caml_ephemeron_set_data",
    "caml_ephemeron_set_key",
    "caml_ephemeron_unset_data",
    "caml_ephemeron_unset_key",
    "caml_erf_float",
    "caml_erfc_float",
    "caml_eventlog_pause",
    "caml_eventlog_resume",
    "caml_exp2_float",
    "caml_exp_float",
    "caml_expm1_float",
    "caml_fill_bytes",
    "caml_final_register",
    "caml_final_register_called_without_value",
    "caml_final_release",
    "caml_float_of_string",
    "caml_floatarray_create",
    "caml_floatarray_get",
    "caml_floatarray_set",
    "caml_floor_float",
    "caml_fma_float",
    "caml_fmod_float",
    "caml_format_float",
    "caml_format_int",
    "caml_frexp_float",
    "caml_gc_compaction",
    "caml_gc_counters",
    "caml_gc_full_major",
    "caml_gc_get",
    "caml_gc_major",
    "caml_gc_major_slice",
    "caml_gc_major_slice_mode",
    "caml_gc_minor",
    "caml_gc_minor_words",
    "caml_gc_quick_stat",
    "caml_gc_ramp_down",
    "caml_gc_ramp_up_begin",
    "caml_gc_ramp_up_end",
    "caml_gc_set",
    "caml_gc_stat",
    "caml_gc_tweak_get",
    "caml_gc_tweak_list_active",
    "caml_gc_tweak_set",
    "caml_get_continuation_callstack",
    "caml_get_current_callstack",
    "caml_get_exception_raw_backtrace",
    "caml_get_minor_free",
    "caml_hashtbl_ctl",
    "caml_hypot_float",
    "caml_input_value",
    "caml_install_signal_handler",
    "caml_int32_bits_of_float",
    "caml_int32_float_of_bits",
    "caml_int32_format",
    "caml_int32_of_float",
    "caml_int32_of_string",
    "caml_int32_to_float",
    "caml_int64_bits_of_float",
    "caml_int64_float_of_bits",
    "caml_int64_format",
    "caml_int64_of_float",
    "caml_int64_of_int32",
    "caml_int64_of_nativeint",
    "caml_int64_of_string",
    "caml_int64_to_float",
    "caml_int64_to_int32",
    "caml_int64_to_nativeint",
    "caml_int_of_string",
    "caml_lazy_force_block",
    "caml_lazy_force_val_block",
    "caml_lazy_from_val",
    "caml_lazy_is_val",
    "caml_lazy_make_block",
    "caml_lazy_make_forward",
    "caml_ldexp_float",
    "caml_log10_float",
    "caml_log1p_float",
    "caml_log2_float",
    "caml_log_float",
    "caml_make_float_vect",
    "caml_make_vect",
    "caml_marshal_string_data_size",
    "caml_memprof_discard",
    "caml_memprof_start",
    "caml_memprof_stop",
    "caml_memprof_stop_checked",
    "caml_ml_binary_mode",
    "caml_ml_bytes_length",
    "caml_ml_channel_size",
    "caml_ml_channel_size_64",
    "caml_ml_close_channel",
    "caml_ml_condition_broadcast",
    "caml_ml_condition_new",
    "caml_ml_condition_signal",
    "caml_ml_condition_wait",
    "caml_ml_domain_cpu_relax",
    "caml_ml_enable_runtime_warnings",
    "caml_ml_flush",
    "caml_ml_input",
    "caml_ml_input_char",
    "caml_ml_input_int",
    "caml_ml_input_scan_line_full",
    "caml_ml_is_binary_mode",
    "caml_ml_is_buffered",
    "caml_ml_isatty",
    "caml_ml_mutex_lock",
    "caml_ml_mutex_new",
    "caml_ml_mutex_try_lock",
    "caml_ml_mutex_unlock",
    "caml_ml_open_descriptor_in",
    "caml_ml_open_descriptor_out",
    "caml_ml_out_channels_list",
    "caml_ml_output",
    "caml_ml_output_bytes",
    "caml_ml_output_char",
    "caml_ml_output_int",
    "caml_ml_pos_in",
    "caml_ml_pos_in_64",
    "caml_ml_pos_out",
    "caml_ml_pos_out_64",
    "caml_ml_runtime_warnings_enabled",
    "caml_ml_seek_in",
    "caml_ml_seek_in_64",
    "caml_ml_seek_out",
    "caml_ml_seek_out_64",
    "caml_ml_set_binary_mode",
    "caml_ml_set_buffered",
    "caml_ml_string_length",
    "caml_mod_alloc_slots",
    "caml_mod_get_slot",
    "caml_mod_overwrite_block",
    "caml_mod_set_slot",
    "caml_modf_float",
    "caml_nativeint_format",
    "caml_nativeint_of_float",
    "caml_nativeint_of_int32",
    "caml_nativeint_of_string",
    "caml_nativeint_to_float",
    "caml_nativeint_to_int32",
    "caml_nextafter_float",
    "caml_obj_add_offset",
    "caml_obj_block",
    "caml_obj_dup",
    "caml_obj_raw_field",
    "caml_obj_reachable_words",
    "caml_obj_set_raw_field",
    "caml_obj_tag",
    "caml_obj_truncate",
    "caml_obj_with_tag",
    "caml_oo_alloc_object",
    "caml_oo_clone_object",
    "caml_oo_is_null_self",
    "caml_output_value",
    "caml_pin_immortal_const",
    "caml_power_float",
    "caml_recommended_domain_count",
    "caml_record_backtrace",
    "caml_register_named_value",
    "caml_resolve_raw_backtrace_slot",
    "caml_round_float",
    "caml_runtime_parameters",
    "caml_runtime_variant",
    "caml_shallow_continue",
    "caml_shallow_continue_bc",
    "caml_sin_float",
    "caml_sinh_float",
    "caml_sqrt_float",
    "caml_string_get",
    "caml_string_of_bytes",
    "caml_string_unsafe_get",
    "caml_sys_argv",
    "caml_sys_chdir",
    "caml_sys_close",
    "caml_sys_const_big_endian",
    "caml_sys_const_int_size",
    "caml_sys_const_ostype_cygwin",
    "caml_sys_const_ostype_unix",
    "caml_sys_const_ostype_win32",
    "caml_sys_const_word_size",
    "caml_sys_enable_runtime_warnings",
    "caml_sys_executable_name",
    "caml_sys_exit",
    "caml_sys_file_exists",
    "caml_sys_get_argv",
    "caml_sys_get_config",
    "caml_sys_getcwd",
    "caml_sys_getenv",
    "caml_sys_is_directory",
    "caml_sys_is_regular_file",
    "caml_sys_isatty",
    "caml_sys_mkdir",
    "caml_sys_open",
    "caml_sys_random_seed",
    "caml_sys_read_directory",
    "caml_sys_remove",
    "caml_sys_rename",
    "caml_sys_rmdir",
    "caml_sys_runtime_warnings_enabled",
    "caml_sys_system_command",
    "caml_sys_time",
    "caml_sys_unsafe_getenv_opt",
    "caml_tan_float",
    "caml_tanh_float",
    "caml_thread_id",
    "caml_thread_initialize",
    "caml_thread_join",
    "caml_thread_new",
    "caml_thread_self",
    "caml_thread_yield",
    "caml_trunc_float",
    "caml_unix_accept",
    "caml_unix_access",
    "caml_unix_alarm",
    "caml_unix_bind",
    "caml_unix_chdir",
    "caml_unix_chmod",
    "caml_unix_chown",
    "caml_unix_chroot",
    "caml_unix_clear_close_on_exec",
    "caml_unix_clear_nonblock",
    "caml_unix_close",
    "caml_unix_closedir",
    "caml_unix_connect",
    "caml_unix_create_process",
    "caml_unix_create_process_bc",
    "caml_unix_create_process_native",
    "caml_unix_dup",
    "caml_unix_dup2",
    "caml_unix_environment",
    "caml_unix_environment_unsafe",
    "caml_unix_error_message",
    "caml_unix_execv",
    "caml_unix_execve",
    "caml_unix_execvp",
    "caml_unix_execvpe",
    "caml_unix_exit",
    "caml_unix_fchmod",
    "caml_unix_fchown",
    "caml_unix_fork",
    "caml_unix_fstat",
    "caml_unix_fstat_64",
    "caml_unix_fsync",
    "caml_unix_ftruncate",
    "caml_unix_ftruncate_64",
    "caml_unix_getaddrinfo",
    "caml_unix_getcwd",
    "caml_unix_getegid",
    "caml_unix_geteuid",
    "caml_unix_getgid",
    "caml_unix_getgrgid",
    "caml_unix_getgrnam",
    "caml_unix_getgroups",
    "caml_unix_gethostbyaddr",
    "caml_unix_gethostbyname",
    "caml_unix_gethostname",
    "caml_unix_getitimer",
    "caml_unix_getlogin",
    "caml_unix_getnameinfo",
    "caml_unix_getpeername",
    "caml_unix_getpid",
    "caml_unix_getppid",
    "caml_unix_getprotobyname",
    "caml_unix_getprotobynumber",
    "caml_unix_getpwnam",
    "caml_unix_getpwuid",
    "caml_unix_getservbyname",
    "caml_unix_getservbyport",
    "caml_unix_getsockname",
    "caml_unix_getsockopt",
    "caml_unix_getsockopt_error",
    "caml_unix_getsockopt_float",
    "caml_unix_getsockopt_int",
    "caml_unix_getsockopt_optint",
    "caml_unix_gettimeofday",
    "caml_unix_getuid",
    "caml_unix_gmtime",
    "caml_unix_has_symlink",
    "caml_unix_inet_addr_of_string",
    "caml_unix_initgroups",
    "caml_unix_isatty",
    "caml_unix_kill",
    "caml_unix_link",
    "caml_unix_listen",
    "caml_unix_localtime",
    "caml_unix_lockf",
    "caml_unix_lseek",
    "caml_unix_lseek_64",
    "caml_unix_lstat",
    "caml_unix_lstat_64",
    "caml_unix_map_file",
    "caml_unix_map_file_bytecode",
    "caml_unix_mkdir",
    "caml_unix_mkfifo",
    "caml_unix_mktime",
    "caml_unix_nice",
    "caml_unix_open",
    "caml_unix_opendir",
    "caml_unix_pause",
    "caml_unix_pipe",
    "caml_unix_putenv",
    "caml_unix_read",
    "caml_unix_readdir",
    "caml_unix_readlink",
    "caml_unix_realpath",
    "caml_unix_recv",
    "caml_unix_recvfrom",
    "caml_unix_rename",
    "caml_unix_rewinddir",
    "caml_unix_rmdir",
    "caml_unix_select",
    "caml_unix_send",
    "caml_unix_sendto",
    "caml_unix_sendto_native",
    "caml_unix_set_close_on_exec",
    "caml_unix_set_nonblock",
    "caml_unix_setgid",
    "caml_unix_setitimer",
    "caml_unix_setsid",
    "caml_unix_setsockopt",
    "caml_unix_setsockopt_float",
    "caml_unix_setsockopt_int",
    "caml_unix_setsockopt_optint",
    "caml_unix_setuid",
    "caml_unix_shutdown",
    "caml_unix_sigpending",
    "caml_unix_sigprocmask",
    "caml_unix_sigwait",
    "caml_unix_single_write",
    "caml_unix_sleep",
    "caml_unix_socket",
    "caml_unix_socketpair",
    "caml_unix_stat",
    "caml_unix_stat_64",
    "caml_unix_string_of_inet_addr",
    "caml_unix_symlink",
    "caml_unix_tcdrain",
    "caml_unix_tcflow",
    "caml_unix_tcflush",
    "caml_unix_tcgetattr",
    "caml_unix_tcsendbreak",
    "caml_unix_tcsetattr",
    "caml_unix_time",
    "caml_unix_times",
    "caml_unix_truncate",
    "caml_unix_truncate_64",
    "caml_unix_umask",
    "caml_unix_unlink",
    "caml_unix_unsetenv",
    "caml_unix_utimes",
    "caml_unix_wait",
    "caml_unix_waitpid",
    "caml_unix_write",
    "caml_weak_blit",
    "caml_weak_check",
    "caml_weak_create",
    "caml_weak_get",
    "caml_weak_get_copy",
    "caml_weak_set",
];

/// Checks whether `prim` should be dispatched through `@olang_rt_stdlib_prim`.
///
/// # Arguments
/// * `prim` - `external` primitive symbol string.
///
/// # Returns
/// `true` for `%...` intrinsics and built-in `Stdlib` `caml_*` primitives in [`ROUTED_STDLIB_CAML_PRIMS`].
pub(super) fn is_routed_stdlib_prim(prim: &str) -> bool {
    #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
    {
        prim.starts_with('%') || ROUTED_STDLIB_CAML_PRIMS.binary_search(&prim).is_ok()
    }
    #[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
    {
        prim.starts_with('%') || prim.starts_with("caml_")
    }
}

/// Emits zero-checked and `Int.min_int / -1`-safe 63-bit integer `/` or `mod`, raising
/// `Division_by_zero` via `oml.raise_value` when the divisor is `0`.
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state` [`SsaVal`].
/// * `lhs` - Left `!oml.value` tagged integer.
/// * `rhs` - Right `!oml.value` tagged integer.
/// * `is_rem` - [`AttrFlag::Enabled`] for `mod`, [`AttrFlag::Disabled`] for `/`.
///
/// # Returns
/// Tagged `!oml.value` quotient or remainder.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid block switching.
pub(super) fn emit_checked_div_or_rem(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    lhs: SsaVal,
    rhs: SsaVal,
    is_rem: AttrFlag,
) -> OlangResult<SsaVal> {
    let x = fb.oml().untag_int(lhs);
    let y = fb.oml().untag_int(rhs);
    let is_zero = emit_i64_eq_zero(fb, y);

    let (raise_blk, _) = fb.create_block(&[]);
    let (check_neg1_blk, _) = fb.create_block(&[]);
    let (neg1_blk, _) = fb.create_block(&[]);
    let (safe_div_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Oml(OmlType::Value)]);

    fb.cf_cond_br(is_zero, raise_blk, &[], check_neg1_blk, &[]);

    fb.switch_to_block(raise_blk)?;
    let div_zero_exn = emit_exn_or_eff_packet(state, fb, "Division_by_zero", &[]);
    let raised = fb.oml().raise_value(domain, div_zero_exn);
    fb.cf_br(join_blk, &[raised]);

    fb.switch_to_block(check_neg1_blk)?;
    let neg_one = fb.arith_const_i64(-1);
    let is_neg1 = emit_i64_eq(fb, y, neg_one);
    fb.cf_cond_br(is_neg1, neg1_blk, &[], safe_div_blk, &[]);

    fb.switch_to_block(neg1_blk)?;
    let zero = fb.arith_const_i64(0);
    let raw_neg1_out = match is_rem {
        AttrFlag::Enabled => zero,
        AttrFlag::Disabled => emit_llvm_i64_binop(fb, LlvmIntBinOp::Sub, zero, x),
    };
    let tagged_neg1 = fb.oml().tag_int(raw_neg1_out);
    fb.cf_br(join_blk, &[tagged_neg1]);

    fb.switch_to_block(safe_div_blk)?;
    let raw_safe = match is_rem {
        AttrFlag::Enabled => emit_llvm_i64_binop(fb, LlvmIntBinOp::Srem, x, y),
        AttrFlag::Disabled => emit_llvm_i64_binop(fb, LlvmIntBinOp::Sdiv, x, y),
    };
    let tagged_safe = fb.oml().tag_int(raw_safe);
    fb.cf_br(join_blk, &[tagged_safe]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(tagged_safe))
}

/// Emits bounds-checked `Array.get` (`arr.(idx)`), omitting `Double_array_tag` (`254`) float-boxing
/// when `res_ty` is statically guaranteed not to be `float` (`!hloml.closure`, `!hloml.int`, etc.).
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `arr` - `!oml.value` array block.
/// * `idx_tagged` - `!oml.value` tagged index.
/// * `res_ty` - Optional HLOML result [`MlirType`].
///
/// # Returns
/// Loaded `!oml.value` element (boxed via `oml.box_float` only when `res_ty` may hold `float`).
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid block switching.
pub(super) fn emit_array_get(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    arr: SsaVal,
    idx_tagged: SsaVal,
    res_ty: Option<MlirType>,
) -> OlangResult<SsaVal> {
    let idx = fb.oml().untag_int(idx_tagged);
    let len = emit_header_wosize(fb, arr);
    let oob = emit_i64_uge_bounds_fail(fb, idx, len);

    let (oob_blk, _) = fb.create_block(&[]);
    let (inb_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Oml(OmlType::Value)]);

    fb.cf_cond_br(oob, oob_blk, &[], inb_blk, &[]);

    fb.switch_to_block(oob_blk)?;
    let oob_msg = emit_string_literal_global(state, fb, "index out of bounds");
    let inv_exn = emit_exn_or_eff_packet(state, fb, "Invalid_argument", &[oob_msg]);
    let raised = fb.oml().raise_value(domain, inv_exn);
    fb.cf_br(join_blk, &[raised]);

    let may_be_float = matches!(
        res_ty,
        None | Some(MlirType::Hloml(HlomlType::Float | HlomlType::Val))
    );
    fb.switch_to_block(inb_blk)?;
    if may_be_float {
        let (flat_blk, _) = fb.create_block(&[]);
        let (gen_blk, _) = fb.create_block(&[]);
        let tag = emit_header_tag(fb, arr);
        let c254 = fb.arith_const_i64(i64::from(BlockTag::DoubleArray.to_byte()));
        let is_flat = emit_i64_eq(fb, tag, c254);
        fb.cf_cond_br(is_flat, flat_blk, &[], gen_blk, &[]);

        fb.switch_to_block(flat_blk)?;
        let raw_slot = fb.oml().load_field(arr, idx);
        let bits = cast_type(fb, raw_slot, MlirType::Builtin(BuiltinScalarType::I64));
        let f_val = fb.emit_op1(
            "llvm.bitcast",
            &[bits],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::F64),
        );
        let boxed_f = emit_box_float(fb, domain, f_val);
        fb.cf_br(join_blk, &[boxed_f]);

        fb.switch_to_block(gen_blk)?;
    }
    let elem = fb.oml().load_field(arr, idx);
    fb.cf_br(join_blk, &[elem]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(elem))
}

/// Emits bounds-checked and `Double_array_tag` (`254`)-dispatched `Array.set` (`arr.(idx) <- val`).
///
/// # Arguments
/// * `state` - Mutable [`FnLowerState`].
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state`.
/// * `arr` - `!oml.value` array block.
/// * `idx_val` - `(idx_tagged, val)` `!oml.value` pair.
/// * `elem_ty` - Optional static `hloml` element [`MlirType`].
///
/// # Returns
/// `Val_unit` `!oml.value`.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid block switching.
pub(super) fn emit_array_set(
    state: &mut FnLowerState,
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    arr: SsaVal,
    idx_val: (SsaVal, SsaVal),
    elem_ty: Option<MlirType>,
) -> OlangResult<SsaVal> {
    let (idx_tagged, val) = idx_val;
    let idx = fb.oml().untag_int(idx_tagged);
    let len = emit_header_wosize(fb, arr);
    let oob = emit_i64_uge_bounds_fail(fb, idx, len);

    let (oob_blk, _) = fb.create_block(&[]);
    let (inb_blk, _) = fb.create_block(&[]);
    let (join_blk, join_args) = fb.create_block(&[MlirType::Oml(OmlType::Value)]);

    fb.cf_cond_br(oob, oob_blk, &[], inb_blk, &[]);

    fb.switch_to_block(oob_blk)?;
    let oob_msg = emit_string_literal_global(state, fb, "index out of bounds");
    let inv_exn = emit_exn_or_eff_packet(state, fb, "Invalid_argument", &[oob_msg]);
    let raised = fb.oml().raise_value(domain, inv_exn);
    fb.cf_br(join_blk, &[raised]);

    let may_be_float = matches!(
        elem_ty,
        None | Some(MlirType::Hloml(HlomlType::Float | HlomlType::Val))
    );
    let is_imm = elem_ty.is_some_and(is_provably_immediate_hloml_ty);

    fb.switch_to_block(inb_blk)?;
    if may_be_float {
        let (flat_blk, _) = fb.create_block(&[]);
        let (gen_blk, _) = fb.create_block(&[]);
        let tag = emit_header_tag(fb, arr);
        let c254 = fb.arith_const_i64(i64::from(BlockTag::DoubleArray.to_byte()));
        let is_flat = emit_i64_eq(fb, tag, c254);
        fb.cf_cond_br(is_flat, flat_blk, &[], gen_blk, &[]);

        fb.switch_to_block(flat_blk)?;
        let raw_f = emit_unbox_float(fb, val);
        let bits = fb.emit_op1(
            "llvm.bitcast",
            &[raw_f],
            Vec::new(),
            MlirType::Builtin(BuiltinScalarType::I64),
        );
        let word_v = cast_type(fb, bits, MlirType::Oml(OmlType::Value));
        fb.oml().store_init(arr, idx, word_v);
        let u1 = emit_val_unit(fb);
        fb.cf_br(join_blk, &[u1]);

        fb.switch_to_block(gen_blk)?;
    }
    if is_imm {
        fb.oml().store_init(arr, idx, val);
    } else {
        fb.oml().caml_modify(domain, arr, idx, val);
    }
    let u_out = emit_val_unit(fb);
    fb.cf_br(join_blk, &[u_out]);

    fb.switch_to_block(join_blk)?;
    Ok(join_args.first().copied().unwrap_or(u_out))
}

/// Allocates a flat `Double_array_tag` (`254`) block via `oml.alloc_double_array` and initializes
/// all `count` unboxed `f64` elements via `oml.float_array_set` (`ProvablyInBounds`) with zero
/// float boxing or write barriers.
///
/// # Arguments
/// * `fb` - Active [`FunctionBuilder`].
/// * `domain` - `!oml.domain_state` [`SsaVal`].
/// * `count_i64` - Untagged element count `i64` [`SsaVal`].
/// * `init_f` - Unboxed `f64` element initializer [`SsaVal`].
///
/// # Returns
/// Allocated and initialized `!oml.value` flat float array.
///
/// # Errors
/// Returns [`olang_error::OlangError`] on invalid CFG block switching.
pub(super) fn emit_float_array_alloc_loop(
    fb: &mut FunctionBuilder,
    domain: SsaVal,
    count_i64: SsaVal,
    init_f: SsaVal,
) -> OlangResult<SsaVal> {
    let i64_ty = MlirType::Builtin(BuiltinScalarType::I64);
    let arr = fb.oml().alloc_double_array(domain, count_i64);
    let (hdr_blk, hdr_args) = fb.create_block(&[i64_ty]);
    let (body_blk, _) = fb.create_block(&[]);
    let (exit_blk, _) = fb.create_block(&[]);

    let zero = fb.arith_const_i64(0);
    fb.cf_br(hdr_blk, &[zero]);

    fb.switch_to_block(hdr_blk)?;
    let idx = hdr_args.first().copied().unwrap_or(zero);
    let in_bounds = emit_llvm_icmp(fb, LlvmIcmpPred::Slt, idx, count_i64);
    fb.cf_cond_br(in_bounds, body_blk, &[], exit_blk, &[]);

    fb.switch_to_block(body_blk)?;
    fb.oml()
        .float_array_set(arr, idx, init_f, BoundsCheckMode::ProvablyInBounds);
    let one = fb.arith_const_i64(1);
    let next = emit_llvm_i64_binop(fb, LlvmIntBinOp::Add, idx, one);
    fb.cf_br(hdr_blk, &[next]);

    fb.switch_to_block(exit_blk)?;
    Ok(arr)
}
