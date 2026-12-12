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
/** No-op WebAssembly export attribute on non-Wasm native targets. */
#define OLANG_WASM_EXPORT(name)
/** No-op WebAssembly import attribute on non-Wasm native targets. */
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
/** Encodes C boolean truthiness into OCaml `bool`. */
#define Val_bool(x) ((x) ? Val_true : Val_false)
/** Decodes OCaml `bool` into C `0` or `1`. */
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

/** Accesses lvalue word slot `i` (`0`-based) inside structured heap block `x`. */
#define Field(x, i) (((value *)(uintptr_t)(x))[i])
/** Accesses signed byte `i` inside a string/bytes block `x`. */
#define Byte(x, i) (((char *)(uintptr_t)(x))[i])
/** Accesses unsigned byte `i` inside a string/bytes block `x`. */
#define Byte_u(x, i) (((unsigned char *)(uintptr_t)(x))[i])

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

/** Returns a `const char *` view of OCaml `string` block `v`. */
#define String_val(v) ((const char *)(uintptr_t)(v))
/** Returns a mutable `unsigned char *` view of OCaml `bytes` block `v`. */
#define Bytes_val(v) ((unsigned char *)(uintptr_t)(v))

/** Returns a `void *` pointer to the inline payload after the custom-ops pointer of `v`. */
#define Data_custom_val(v) ((void *)((value *)(uintptr_t)(v) + 1))
/** Reads unboxed `int32_t` payload from boxed OCaml `int32` block `v`. */
#define Int32_val(v) (*((const int32_t *)Data_custom_val(v)))
/** Reads unboxed `int64_t` payload from boxed OCaml `int64` block `v`. */
#define Int64_val(v) (*((const int64_t *)Data_custom_val(v)))
/** Reads unboxed `intnat` payload from boxed OCaml `nativeint` block `v`. */
#define Nativeint_val(v) (*((const intnat *)Data_custom_val(v)))

/**
 * @brief Computes the exact byte length of an OCaml `String_tag` block.
 * @param s Heap block with `Tag_val(s) == String_tag`.
 * @return Exact byte length excluding trailing padding and NUL terminator.
 */
CAMLextern mlsize_t caml_string_length(value s);

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_MLVALUES_H */
