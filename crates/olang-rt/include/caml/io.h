// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- io.h - Clean-Room OCaml 5.5.2 Buffered Channel I/O ABI -----------===//
/**
 * @file io.h
 * @brief Buffered `in_channel` / `out_channel` handles and descriptor I/O constants.
 */

#ifndef OLANG_CAML_IO_H
#define OLANG_CAML_IO_H

#include <stdint.h>
#include <caml/mlvalues.h>

#ifdef __cplusplus
extern "C" {
#endif

/** Default buffered channel capacity (`65536` bytes matching OCaml 5 `IO_BUFFER_SIZE`). */
#define IO_BUFFER_SIZE 65536

/** Opaque runtime channel descriptor managed inside `olang-rt`'s synchronized channel registry. */
struct channel {
    /** Underlying OS file descriptor (`stdin = 0`, `stdout = 1`, `stderr = 2`, or opened descriptor). */
    int fd;
    /** Active byte offset within the stream. */
    int64_t offset;
    /** Non-zero when CRLF text translation is disabled (`Open_binary`). */
    int is_binary;
    /** Non-zero when user-space write buffering is enabled. */
    int is_buffered;
};

/** Extracts the integer channel handle from OCaml `in_channel` / `out_channel` `value` `v`. */
#define Channel_fd_val(v) ((int)Long_val(v))

#ifdef __cplusplus
}
#endif

#endif /* OLANG_CAML_IO_H */
