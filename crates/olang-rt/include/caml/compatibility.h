// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- compatibility.h - Clean-Room OCaml 5.5.2 Legacy Unprefixed Names -===//
/**
 * @file compatibility.h
 * @brief Legacy pre-`CAML_NAME_SPACE` short macro aliases forwarding to `caml_*` C ABI symbols.
 */

#ifndef OLANG_CAML_COMPATIBILITY_H
#define OLANG_CAML_COMPATIBILITY_H

#include <caml/alloc.h>
#include <caml/callback.h>
#include <caml/custom.h>
#include <caml/fail.h>
#include <caml/memory.h>
#include <caml/mlvalues.h>
#include <caml/threads.h>

#ifndef CAML_NAME_SPACE

/** Legacy alias for `caml_alloc`. */
#define alloc caml_alloc
/** Legacy alias for `caml_alloc_small`. */
#define alloc_small caml_alloc_small
/** Legacy alias for `caml_alloc_shr`. */
#define alloc_shr caml_alloc_shr
/** Legacy alias for `caml_alloc_tuple`. */
#define alloc_tuple caml_alloc_tuple
/** Legacy alias for `caml_alloc_string`. */
#define alloc_string caml_alloc_string
/** Legacy alias for `caml_alloc_final`. */
#define alloc_final caml_alloc_final
/** Legacy alias for `caml_copy_string`. */
#define copy_string caml_copy_string
/** Legacy alias for `caml_copy_string_array`. */
#define copy_string_array caml_copy_string_array
/** Legacy alias for `caml_alloc_array`. */
#define alloc_array caml_alloc_array
/** Legacy alias for `caml_convert_flag_list`. */
#define convert_flag_list caml_convert_flag_list
/** Legacy alias for `caml_copy_double`. */
#define copy_double caml_copy_double
/** Legacy alias for `caml_copy_int32`. */
#define copy_int32 caml_copy_int32
/** Legacy alias for `caml_copy_int64`. */
#define copy_int64 caml_copy_int64
/** Legacy alias for `caml_copy_nativeint`. */
#define copy_nativeint caml_copy_nativeint
/** Legacy alias for `caml_string_length`. */
#define string_length caml_string_length
/** Legacy alias for `caml_hash_variant`. */
#define hash_variant caml_hash_variant
/** Legacy alias for `caml_get_public_method`. */
#define get_public_method caml_get_public_method

/** Legacy alias for `caml_modify`. */
#define modify caml_modify
/** Legacy alias for `caml_initialize`. */
#define initialize caml_initialize
/** Legacy alias for `caml_register_global_root`. */
#define register_global_root caml_register_global_root
/** Legacy alias for `caml_remove_global_root`. */
#define remove_global_root caml_remove_global_root
/** Legacy alias for `caml_stat_alloc`. */
#define stat_alloc caml_stat_alloc
/** Legacy alias for `caml_stat_free`. */
#define stat_free caml_stat_free
/** Legacy alias for `caml_stat_resize`. */
#define stat_resize caml_stat_resize

/** Legacy alias for `caml_failwith`. */
#define failwith caml_failwith
/** Legacy alias for `caml_invalid_argument`. */
#define invalid_argument caml_invalid_argument
/** Legacy alias for `caml_raise_out_of_memory`. */
#define raise_out_of_memory caml_raise_out_of_memory
/** Legacy alias for `caml_raise_stack_overflow`. */
#define raise_stack_overflow caml_raise_stack_overflow
/** Legacy alias for `caml_raise_sys_error`. */
#define raise_sys_error caml_raise_sys_error
/** Legacy alias for `caml_raise_end_of_file`. */
#define raise_end_of_file caml_raise_end_of_file
/** Legacy alias for `caml_raise_zero_divide`. */
#define raise_zero_divide caml_raise_zero_divide
/** Legacy alias for `caml_raise_not_found`. */
#define raise_not_found caml_raise_not_found
/** Legacy alias for `caml_raise_constant`. */
#define raise_constant caml_raise_constant
/** Legacy alias for `caml_raise_with_arg`. */
#define raise_with_arg caml_raise_with_arg
/** Legacy alias for `caml_raise_with_string`. */
#define raise_with_string caml_raise_with_string
/** Legacy alias for `caml_array_bound_error`. */
#define array_bound_error caml_array_bound_error

/** Legacy alias for `caml_named_value`. */
#define named_value caml_named_value
/** Legacy alias for `caml_callback`. */
#define callback caml_callback
/** Legacy alias for `caml_callback2`. */
#define callback2 caml_callback2
/** Legacy alias for `caml_callback3`. */
#define callback3 caml_callback3
/** Legacy alias for `caml_callbackN`. */
#define callbackN caml_callbackN
/** Legacy alias for `caml_callback_exn`. */
#define callback_exn caml_callback_exn
/** Legacy alias for `caml_callback2_exn`. */
#define callback2_exn caml_callback2_exn
/** Legacy alias for `caml_callback3_exn`. */
#define callback3_exn caml_callback3_exn
/** Legacy alias for `caml_callbackN_exn`. */
#define callbackN_exn caml_callbackN_exn
/** Legacy alias for `caml_enter_blocking_section`. */
#define enter_blocking_section caml_enter_blocking_section
/** Legacy alias for `caml_leave_blocking_section`. */
#define leave_blocking_section caml_leave_blocking_section

#endif /* !CAML_NAME_SPACE */

#endif /* OLANG_CAML_COMPATIBILITY_H */
