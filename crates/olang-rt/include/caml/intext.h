// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- intext.h - Clean-Room OCaml 5.5.2 Marshal & Custom Wire ABI ------===//
/**
 * @file intext.h
 * @brief `Marshal` value serialization/deserialization and `CustomOperations` wire stream helpers.
 */

#ifndef OLANG_CAML_INTEXT_H
#define OLANG_CAML_INTEXT_H

#include <stdint.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Fixed 20-byte `Marshal` prefix header length. */
#define CAML_INTEXT_HEADER_SIZE 20

/** 32-bit `Marshal` magic number (`0x8495A6BEU`). */
#define Intext_magic_number_small 0x8495A6BEU
/** 64-bit `Marshal` magic number (`0x8495A6BFU`). */
#define Intext_magic_number_big 0x8495A6BFU

/** Serializes `val` to output channel `chan` with `flags` (`Marshal.to_channel`). */
CAMLextern value caml_output_value(value chan, value val, value flags);
/** Serializes `val` with `flags` into a newly allocated `Bytes` buffer (`Marshal.to_bytes`). */
CAMLextern value caml_output_value_to_bytes(value val, value flags);
/** Serializes `val` with `flags` into an immutable `string` (`Marshal.to_string`). */
CAMLextern value caml_output_value_to_string(value val, value flags);
/** Serializes `val` with `flags` into `buff[ofs .. ofs + len)` (`Marshal.to_buffer`). */
CAMLextern value caml_output_value_to_buffer(value buff, value ofs, value len, value val, value flags);

/** Deserializes one `Marshal` value from input channel `chan` (`Marshal.from_channel`). */
CAMLextern value caml_input_value(value chan);
/** Deserializes a `Marshal` value from `buff[ofs..]` (`Marshal.from_bytes`). */
CAMLextern value caml_input_value_from_bytes(value buff, value ofs);
/** Deserializes a `Marshal` value from `str[ofs..]` (`Marshal.from_string`). */
CAMLextern value caml_input_value_from_string(value str, value ofs);
/** Computes the payload byte size following the 20-byte `Marshal` header at `buff[ofs]`. */
CAMLextern value caml_marshal_data_size(value buff, value ofs);

/** Appends 1-byte integer `v` to the active custom serialization stream. */
CAMLextern void caml_serialize_int_1(int v);
/** Appends big-endian 2-byte integer `v` to the active custom serialization stream. */
CAMLextern void caml_serialize_int_2(int v);
/** Appends big-endian 4-byte integer `v` to the active custom serialization stream. */
CAMLextern void caml_serialize_int_4(int32_t v);
/** Appends big-endian 8-byte integer `v` to the active custom serialization stream. */
CAMLextern void caml_serialize_int_8(int64_t v);
/** Appends an IEEE-754 32-bit `float` `v` in big-endian order. */
CAMLextern void caml_serialize_float_4(float v);
/** Appends an IEEE-754 64-bit `double` `v` in big-endian order. */
CAMLextern void caml_serialize_float_8(double v);
/** Appends `len` 1-byte elements from `data`. */
CAMLextern void caml_serialize_block_1(const void *data, intnat len);
/** Appends `len` 16-bit elements from `data` in big-endian order. */
CAMLextern void caml_serialize_block_2(const void *data, intnat len);
/** Appends `len` 32-bit elements from `data` in big-endian order. */
CAMLextern void caml_serialize_block_4(const void *data, intnat len);
/** Appends `len` 64-bit elements from `data` in big-endian order. */
CAMLextern void caml_serialize_block_8(const void *data, intnat len);
/** Appends `len` 64-bit IEEE-754 `double` elements from `data` in big-endian order. */
CAMLextern void caml_serialize_block_float_8(const void *data, intnat len);

/** Reads an unsigned 1-byte integer (`0..=255`) from the active custom deserialization stream. */
CAMLextern int caml_deserialize_uint_1(void);
/** Reads a signed 1-byte integer (`-128..=127`) from the active custom deserialization stream. */
CAMLextern int caml_deserialize_sint_1(void);
/** Reads a big-endian unsigned 2-byte integer (`0..=65535`). */
CAMLextern int caml_deserialize_uint_2(void);
/** Reads a big-endian signed 2-byte integer (`-32768..=32767`). */
CAMLextern int caml_deserialize_sint_2(void);
/** Reads a big-endian unsigned 4-byte integer. */
CAMLextern uint32_t caml_deserialize_uint_4(void);
/** Reads a big-endian signed 4-byte integer. */
CAMLextern int32_t caml_deserialize_sint_4(void);
/** Reads a big-endian unsigned 8-byte integer. */
CAMLextern uint64_t caml_deserialize_uint_8(void);
/** Reads a big-endian signed 8-byte integer. */
CAMLextern int64_t caml_deserialize_sint_8(void);
/** Reads a big-endian IEEE-754 32-bit `float`. */
CAMLextern float caml_deserialize_float_4(void);
/** Reads a big-endian IEEE-754 64-bit `double`. */
CAMLextern double caml_deserialize_float_8(void);
/** Reads `len` 1-byte elements into `data`. */
CAMLextern void caml_deserialize_block_1(void *data, intnat len);
/** Reads `len` big-endian 16-bit elements into `data`. */
CAMLextern void caml_deserialize_block_2(void *data, intnat len);
/** Reads `len` big-endian 32-bit elements into `data`. */
CAMLextern void caml_deserialize_block_4(void *data, intnat len);
/** Reads `len` big-endian 64-bit elements into `data`. */
CAMLextern void caml_deserialize_block_8(void *data, intnat len);
/** Reads `len` big-endian 64-bit IEEE-754 `double` elements into `data`. */
CAMLextern void caml_deserialize_block_float_8(void *data, intnat len);
/** Signals a custom deserialization failure with message `msg`. */
CAMLextern void caml_deserialize_error(const char *msg);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_INTEXT_H */
