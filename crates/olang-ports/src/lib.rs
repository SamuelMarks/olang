// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Hexagonal port traits and deterministic test doubles for filesystem, process, mmap, Unix, TTY, and `Dynlink`.
//!
//! Routing all side-effecting system calls through [`fs::FsPort`], [`process::ProcessPort`],
//! [`http::HttpArchivePort`], [`mmap::SharedMmapPort`], [`unix_sys::OsUnixSyscallPort`],
//! [`tty::TtyReadlinePort`], and [`dynlib::DynamicLibraryPort`] allows unit tests across the
//! workspace to exercise 100% of success and error branches deterministically.

/// Cross-platform shared-plugin loader (`dlopen`/`LoadLibraryW`), section discovery, and in-memory double.
pub mod dynlib;
/// Filesystem abstraction, real `std::fs` adapter, and fault-injecting in-memory fake.
pub mod fs;
/// HTTPS archive download port, `curl` process adapter, and stub archive map.
pub mod http;
/// Shared-memory `mmap` port for `<pid>.events` rings and `Unix.map_file` regions.
pub mod mmap;
/// Subprocess execution port, timeout-enforcing OS process runner, and recorded fake.
pub mod process;
/// Interactive TTY readline, multi-line `;;` continuation, and scripted history port.
pub mod tty;
/// Cross-platform POSIX + Win32 `Unix` system-call port and deterministic simulator.
pub mod unix_sys;
