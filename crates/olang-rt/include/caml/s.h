// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- s.h - Clean-Room OCaml 5.5.2 Operating System Capability Macros --===//
/**
 * @file s.h
 * @brief Host operating-system identification and POSIX/Win32 capability feature flags.
 */

#ifndef OLANG_CAML_S_H
#define OLANG_CAML_S_H

#if defined(_WIN32)
/** Canonical OCaml `Sys.os_type` string on Windows targets. */
#define OCAML_OS_TYPE "Win32"
#elif defined(__CYGWIN__)
/** Canonical OCaml `Sys.os_type` string on Cygwin targets. */
#define OCAML_OS_TYPE "Cygwin"
#else
/** Canonical OCaml `Sys.os_type` string on POSIX / Unix targets. */
#define OCAML_OS_TYPE "Unix"
#endif

/** Host provides BSD/Winsock2 network socket primitives. */
#define HAS_SOCKETS 1
/** Host provides sub-second wall-clock time queries (`gettimeofday` / `GetSystemTimeAsFileTime`). */
#define HAS_GETTIMEOFDAY 1
/** Host provides filesystem directory iteration (`opendir`/`readdir` or `FindFirstFileW`). */
#define HAS_DIRENT 1
/** Host provides virtual-memory file mapping (`mmap` or `CreateFileMappingW`). */
#define HAS_MMAP 1

#if !defined(_WIN32)
/** Host provides `<unistd.h>` POSIX process and descriptor calls. */
#define HAS_UNISTD 1
/** Host provides `<pthread.h>` threads and synchronization primitives. */
#define HAS_PTHREAD 1
/** Host provides `nanosleep` high-resolution sleep. */
#define HAS_NANOSLEEP 1
/** Host provides `mkfifo` named-pipe creation. */
#define HAS_MKFIFO 1
/** Host provides `symlink` and `readlink`. */
#define HAS_SYMLINK 1
/** Host provides `sigaction` / `sigprocmask` reliable POSIX signals. */
#define POSIX_SIGNALS 1
#endif

#endif /* OLANG_CAML_S_H */
