// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- gc.h - Clean-Room OCaml 5.5.2 Heap Header Color & Layout Macros --===//
/**
 * @file gc.h
 * @brief 64-bit block header construction and 2-bit GC mark-color inspection macros.
 */

#ifndef OLANG_CAML_GC_H
#define OLANG_CAML_GC_H

#include <caml/mlvalues.h>

/** 2-bit header color value `0` (unmarked / white in `olang-rt` `GcColor::Zero`). */
#define Caml_white ((header_t)(0U << 8))
/** 2-bit header color value `1` (gray / mark-stack worklist `GcColor::One`). */
#define Caml_gray ((header_t)(1U << 8))
/** 2-bit header color value `2` (free / blue `GcColor::Two`). */
#define Caml_blue ((header_t)(2U << 8))
/** 2-bit header color value `3` (marked / black or static off-heap atom `GcColor::Three`). */
#define Caml_black ((header_t)(3U << 8))

/** Bitmask isolating the 2-bit GC color field (`bits 8..=9`) of 64-bit header word `hd`. */
#define Color_hd(hd) ((header_t)((hd) & (header_t)(3U << 8)))

/** Tests whether header `hd` carries `Caml_white`. */
#define Is_white_hd(hd) (Color_hd(hd) == Caml_white)
/** Tests whether header `hd` carries `Caml_gray`. */
#define Is_gray_hd(hd) (Color_hd(hd) == Caml_gray)
/** Tests whether header `hd` carries `Caml_blue`. */
#define Is_blue_hd(hd) (Color_hd(hd) == Caml_blue)
/** Tests whether header `hd` carries `Caml_black`. */
#define Is_black_hd(hd) (Color_hd(hd) == Caml_black)

/** Packs `(wosize, tag, color)` into a 64-bit OCaml block header word. */
#define Make_header(wosize, tag, color) \
    (((header_t)(wosize) << 10) | (header_t)(color) | (header_t)((tag) & 0xFFU))

/** Returns a pointer to the 64-bit header word immediately preceding heap block `val`. */
#define Hp_val(val) (((header_t *)(uintptr_t)(val)) - 1)
/** Converts a `header_t *` pointer `hp` into the OCaml `value` pointing to field `0`. */
#define Val_hp(hp) ((value)(((header_t *)(uintptr_t)(hp)) + 1))
/** Total byte size (including 8-byte header) for a block of `wosize` payload words. */
#define Bhsize_wosize(wosize) (Whsize_wosize(wosize) * (mlsize_t)sizeof(value))
/** Total byte size (including 8-byte header) encoded by header word `hd`. */
#define Bhsize_hd(hd) Bhsize_wosize(Wosize_hd(hd))

#endif /* OLANG_CAML_GC_H */
