// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- mlvalues.h - Clean-Room OCaml 5.5.2 Value & Header ABI ----------===//
/**
 * @file mlvalues.h
 * @brief Uniform 64-bit tagged immediate and heap block representation macros for `olang-rt`.
 */

#ifndef OLANG_CAML_MLVALUES_H
#define OLANG_CAML_MLVALUES_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__wasm__)
/** Signed 64-bit integer matching the uniform 64-bit OCaml word width on WebAssembly (`wasm32`/`wasm64`). */
typedef int64_t intnat;
/** Unsigned 64-bit integer matching the uniform 64-bit OCaml header width on WebAssembly (`wasm32`/`wasm64`). */
typedef uint64_t uintnat;
#else
/** Signed pointer-width integer matching the uniform OCaml word width. */
typedef intptr_t intnat;
/** Unsigned pointer-width integer matching the uniform OCaml header width. */
typedef uintptr_t uintnat;
#endif
/** Uniform 64-bit OCaml runtime word: LSB=1 immediate or LSB=0 block pointer. */
typedef intnat value;
/** Packed 64-bit GC block header (`[wosize:54 | color:2 | tag:8]`). */
typedef uintnat header_t;
/** Word or byte length count in the OCaml runtime. */
typedef uintnat mlsize_t;
/** 8-bit heap block header tag (`0..=255`). */
typedef unsigned int tag_t;

#if defined(__wasm__)
/** Exports a C function or global under WebAssembly export name `name`. */
#define OLANG_WASM_EXPORT(name) __attribute__((export_name(name)))
/** Imports a C function declaration from WebAssembly module `mod` and field `name`. */
#define OLANG_WASM_IMPORT(mod, name) __attribute__((import_module(mod), import_name(name)))
#else
/** No-op WebAssembly export attribute for `name` on non-Wasm native targets. */
#define OLANG_WASM_EXPORT(name)
/** No-op WebAssembly import attribute for `mod` and `name` on non-Wasm native targets. */
#define OLANG_WASM_IMPORT(mod, name)
#endif

#if defined(_WIN32) && (defined(_WINDLL) || defined(CAML_DLL))
/** Windows DLL symbol export attribute for C FFI plugin entrypoints. */
#define CAMLexport __declspec(dllexport)
#else
/** Default symbol export attribute for static or POSIX shared C FFI objects. */
#define CAMLexport
#endif

#ifdef __cplusplus
/** External runtime symbol linkage specifier. */
#define CAMLextern extern "C"
/** C FFI primitive entry symbol linkage specifier. */
#define CAMLprim extern "C" CAMLexport
#else
/** External runtime symbol linkage specifier. */
#define CAMLextern extern
/** C FFI primitive entry symbol linkage specifier. */
#define CAMLprim CAMLexport
#endif

/** Tests whether `x` is a tagged immediate integer or constant constructor (`LSB == 1`). */
#define Is_long(x) (((x) & (intnat)1) != 0)
/** Tests whether `x` is a word-aligned heap block pointer (`LSB == 0`). */
#define Is_block(x) (((x) & (intnat)1) == 0)

/** Encodes signed 63-bit integer `x` into a tagged immediate `value` (`(x << 1) | 1`). */
#define Val_long(x) ((intnat)(((uintnat)(x) << 1) | (uintnat)1))
/** Decodes a tagged immediate `value` `x` via arithmetic right shift (`x >> 1`). */
#define Long_val(x) ((intnat)(x) >> 1)

/** Encodes C `int` `x` as a tagged OCaml `int`. */
#define Val_int(x) Val_long(x)
/** Decodes tagged OCaml `int` `x` to C `int`. */
#define Int_val(x) ((int)Long_val(x))

/** OCaml `()` unit constant (`Val_int(0)`). */
#define Val_unit Val_int(0)
/** OCaml `false` constant (`Val_int(0)`). */
#define Val_false Val_int(0)
/** OCaml `true` constant (`Val_int(1)`). */
#define Val_true Val_int(1)
/** Encodes C boolean truthiness `x` into OCaml `bool`. */
#define Val_bool(x) ((x) ? Val_true : Val_false)
/** Decodes OCaml `bool` `x` into C `0` or `1`. */
#define Bool_val(x) Int_val(x)
/** OCaml `None` constant constructor (`Val_int(0)`). */
#define Val_none Val_int(0)
/** Accesses payload of `Some v` (`Field(v, 0)`). */
#define Some_val(v) Field((v), 0)

/** Accesses the 64-bit header word immediately preceding field 0 of `v`. */
#define Hd_val(v) (((header_t *)(uintptr_t)(v))[-1])
/** Extracts the 54-bit word count (`wosize`) from header `hd`. */
#define Wosize_hd(hd) ((mlsize_t)((hd) >> 10))
/** Extracts the 8-bit block tag from header `hd`. */
#define Tag_hd(hd) ((tag_t)((hd) & (header_t)0xFFU))
/** Returns the payload word count of heap block `v`. */
#define Wosize_val(v) Wosize_hd(Hd_val(v))
/** Returns the 8-bit tag of heap block `v`. */
#define Tag_val(v) Tag_hd(Hd_val(v))
/** Converts payload word count `w` into total block word size including the 1-word header (`w + 1`). */
#define Whsize_wosize(w) ((mlsize_t)(w) + (mlsize_t)1)
/** Converts total block word size `w` (including header) back to payload `wosize` (`w - 1`). */
#define Wosize_whsize(w) ((mlsize_t)(w) - (mlsize_t)1)
/** Returns total word size (header + payload) of header `hd`. */
#define Whsize_hd(hd) Whsize_wosize(Wosize_hd(hd))
/** Returns total word size (header + payload) of heap block `v`. */
#define Whsize_val(v) Whsize_hd(Hd_val(v))
/** Converts payload word count `w` into payload byte size (`w * sizeof(value)`). */
#define Bosize_wosize(w) ((mlsize_t)(w) * (mlsize_t)sizeof(value))
/** Returns payload byte size of header `hd`. */
#define Bosize_hd(hd) Bosize_wosize(Wosize_hd(hd))
/** Returns payload byte size of heap block `v`. */
#define Bosize_val(v) Bosize_hd(Hd_val(v))

/** Accesses lvalue word slot `i` (`0`-based) inside structured heap block `x`. */
#define Field(x, i) (((value *)(uintptr_t)(x))[i])
/** Accesses signed byte `i` inside a string/bytes block `x`. */
#define Byte(x, i) (((char *)(uintptr_t)(x))[i])
/** Accesses unsigned byte `i` inside a string/bytes block `x`. */
#define Byte_u(x, i) (((unsigned char *)(uintptr_t)(x))[i])

/** In-flight `Lazy.t` suspension block tag (`244`). */
#define Forcing_tag 244U
/** Continuation fiber handle block tag (`245`). */
#define Cont_tag 245U
/** Maximum structured GC-scanned constructor tag (`245`). */
#define Last_scan_tag 245U
/** Unevaluated lazy thunk tag (`246`). */
#define Lazy_tag 246U
/** Function closure block tag (`247`). */
#define Closure_tag 247U
/** Object instance block tag (`248`). */
#define Object_tag 248U
/** Interior recursive closure pointer header tag (`249`). */
#define Infix_tag 249U
/** Evaluated lazy forwarding pointer tag (`250`). */
#define Forward_tag 250U
/** Minimum non-GC-scanned raw payload tag (`251`). */
#define No_scan_tag 251U
/** Opaque abstract payload block tag (`251`). */
#define Abstract_tag 251U
/** Immutable `string` / mutable `bytes` payload tag (`252`). */
#define String_tag 252U
/** Boxed 64-bit IEEE-754 `float` block tag (`253`). */
#define Double_tag 253U
/** Flat unboxed `floatarray` block tag (`254`). */
#define Double_array_tag 254U
/** Custom operations block tag (`Int32`, `Int64`, `Nativeint`, `Bigarray`, `255`). */
#define Custom_tag 255U

/** Reads the unboxed `double` from a `Double_tag` block `v`. */
#define Double_val(v) (*((const double *)(uintptr_t)(v)))
/** Writes `d` into a freshly allocated `Double_tag` block `v`. */
#define Store_double_val(v, d) (*((double *)(uintptr_t)(v)) = (d))
/** Reads element `i` from a flat `Double_array_tag` block `v`. */
#define Double_flat_field(v, i) (((const double *)(uintptr_t)(v))[i])
/** Writes `d` to element `i` of a flat `Double_array_tag` block `v`. */
#define Store_double_flat_field(v, i, d) (((double *)(uintptr_t)(v))[i] = (d))
/** Legacy `<caml/mlvalues.h>` macro reading `double` element `i` of `Double_array_tag` block `v`. */
#define Double_field(v, i) Double_flat_field((v), (i))
/** Legacy `<caml/mlvalues.h>` macro storing `d` into `double` element `i` of `Double_array_tag` block `v`. */
#define Store_double_field(v, i, d) Store_double_flat_field((v), (i), (d))

/** Returns a `const char *` view of OCaml `string` block `v`. */
#define String_val(v) ((const char *)(uintptr_t)(v))
/** Returns a mutable `unsigned char *` view of OCaml `bytes` block `v`. */
#define Bytes_val(v) ((unsigned char *)(uintptr_t)(v))

/** Returns a `void *` pointer to the inline payload after the custom-ops pointer of `v`. */
#define Data_custom_val(v) ((void *)((value *)(uintptr_t)(v) + 1))
#if defined(__BYTE_ORDER__) && defined(__ORDER_BIG_ENDIAN__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
/** Reads or writes unboxed `int32_t` payload in the low-order 32-bit half of `Field(v, 1)` on big-endian hosts. */
#define Int32_val(v) (((int32_t *)Data_custom_val(v))[1])
#else
/** Reads or writes unboxed `int32_t` payload in the low-order 32-bit half of `Field(v, 1)` on little-endian hosts. */
#define Int32_val(v) (*((int32_t *)Data_custom_val(v)))
#endif
/** Reads unboxed `int64_t` payload from boxed OCaml `int64` block `v`. */
#define Int64_val(v) (*((const int64_t *)Data_custom_val(v)))
/** Reads unboxed `intnat` payload from boxed OCaml `nativeint` block `v`. */
#define Nativeint_val(v) (*((const intnat *)Data_custom_val(v)))

/**
 * @brief Returns the canonical preallocated zero-word atom block for 8-bit `tag`.
 * @param tag Zero-length block header tag (`0..=255`).
 * @return Static zero-word `Atom(tag)` `value`.
 */
CAMLextern value caml_atom(tag_t tag);

/** Evaluates to the canonical zero-word `Atom` block for `tag` (`wosize == 0`). */
#define Atom(tag) (caml_atom((tag_t)(tag)))

/**
 * @brief Computes the exact byte length of an OCaml `String_tag` block.
 * @param s Heap block with `Tag_val(s) == String_tag`.
 * @return Exact byte length excluding trailing padding and NUL terminator.
 */
CAMLextern mlsize_t caml_string_length(value s);

/**
 * @brief Tests whether OCaml `String_tag` `s` contains no interior NUL byte before `caml_string_length(s)`.
 * @param s Heap block with `Tag_val(s) == String_tag`.
 * @return `1` if NUL-free across its logical byte length, `0` otherwise.
 */
CAMLextern int caml_string_is_c_safe(value s);

/**
 * @brief Returns the element count of an OCaml array `array` (uniform or flat `Double_array_tag`).
 * @param array OCaml array `value`.
 * @return Number of elements (`mlsize_t`).
 */
CAMLextern mlsize_t caml_array_length(value array);

/**
 * @brief Reports whether `array` uses flat unboxed `Double_array_tag` storage (`1` yes, `0` no).
 * @param array OCaml array `value`.
 * @return `1` when `Is_block(array) && Tag_val(array) == Double_array_tag`, else `0`.
 */
CAMLextern int caml_is_double_array(value array);

/**
 * @brief Hashes NUL-terminated polymorphic-variant constructor name `tag` (`\`Tag`) into its tagged `value`.
 * @param tag NUL-terminated variant constructor name without leading backtick.
 * @return Tagged 31-bit polymorphic-variant hash `value`.
 */
CAMLextern value caml_hash_variant(const char *tag);

/**
 * @brief Resolves public method `tag` (`caml_hash_variant`) on object `obj` (`(value)0` if absent).
 * @param obj OCaml `Object_tag` instance `value`.
 * @param tag Tagged method hash returned by `caml_hash_variant`.
 * @return Method closure `value`, or `(value)0` when `obj` has no matching method.
 */
CAMLextern value caml_get_public_method(value obj, value tag);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_MLVALUES_H */
