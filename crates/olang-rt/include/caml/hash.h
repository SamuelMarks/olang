// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- hash.h - Clean-Room OCaml 5.5.2 Murmur3-32 Structural Hashing ----===//
/**
 * @file hash.h
 * @brief Seeded Murmur3-32 structural hash primitive (`caml_hash`) and C custom-hash mixing helpers.
 */

#ifndef OLANG_CAML_HASH_H
#define OLANG_CAML_HASH_H

#include <stdint.h>
#include <string.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Computes a 30-bit seeded structural Murmur3-32 hash (`Hashtbl.seeded_hash_param`).
 * @param count Tagged meaningful-node budget.
 * @param limit Tagged total-node traversal budget.
 * @param seed Tagged 32-bit hash seed.
 * @param obj Target OCaml `value`.
 * @return Tagged 30-bit non-negative OCaml `int`.
 */
CAMLextern value caml_hash(value count, value limit, value seed, value obj);

/** Rotates 32-bit word `x` left by `r` bits (`1 <= r <= 31`). */
#define CAML_ROTL32(x, r) (((x) << (r)) | ((x) >> (32U - (r))))

/**
 * @brief Mixes a single 32-bit word `d` into Murmur3-32 accumulator `h`.
 * @param h Current 32-bit hash state.
 * @param d 32-bit payload word.
 * @return Updated 32-bit hash state.
 */
static inline uint32_t caml_hash_mix_uint32(uint32_t h, uint32_t d) {
    d *= 0xcc9e2d51U;
    d = CAML_ROTL32(d, 15U);
    d *= 0x1b873593U;
    h ^= d;
    h = CAML_ROTL32(h, 13U);
    return h * 5U + 0xe6546b64U;
}

/**
 * @brief Mixes a 64-bit integer `d` into Murmur3-32 accumulator `h`.
 * @param h Current 32-bit hash state.
 * @param d 64-bit integer.
 * @return Updated 32-bit hash state.
 */
static inline uint32_t caml_hash_mix_int64(uint32_t h, int64_t d) {
    uint64_t u = (uint64_t)d;
    h = caml_hash_mix_uint32(h, (uint32_t)(u & 0xFFFFFFFFULL));
    return caml_hash_mix_uint32(h, (uint32_t)(u >> 32U));
}

/**
 * @brief Mixes word-sized `intnat` `d` into Murmur3-32 accumulator `h`.
 * @param h Current 32-bit hash state.
 * @param d Word-sized signed integer.
 * @return Updated 32-bit hash state.
 */
static inline uint32_t caml_hash_mix_intnat(uint32_t h, intnat d) {
    return caml_hash_mix_int64(h, (int64_t)d);
}

/**
 * @brief Canonicalizes IEEE-754 `double` (`-0.0 -> +0.0`, all `NaN`s -> canonical `NaN`) and mixes into `h`.
 * @param h Current 32-bit hash state.
 * @param d IEEE-754 `double`.
 * @return Updated 32-bit hash state.
 */
static inline uint32_t caml_hash_mix_double(uint32_t h, double d) {
    uint64_t u = 0;
    memcpy(&u, &d, sizeof(uint64_t));
    if ((u & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL && (u & 0x000FFFFFFFFFFFFFULL) != 0ULL) {
        u = 0x7FF8000000000001ULL;
    } else if (u == 0x8000000000000000ULL) {
        u = 0ULL;
    }
    return caml_hash_mix_int64(h, (int64_t)u);
}

/**
 * @brief Finalizes Murmur3-32 avalanche mixing on `h`.
 * @param h Raw 32-bit hash accumulator.
 * @return Avalanched 32-bit hash word.
 */
static inline uint32_t caml_hash_final_mix(uint32_t h) {
    h ^= h >> 16U;
    h *= 0x85ebca6bU;
    h ^= h >> 13U;
    h *= 0xc2b2ae35U;
    h ^= h >> 16U;
    return h;
}

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_HASH_H */
