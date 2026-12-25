// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Submodule registry for `olang-ports` integration and branch-coverage tests.

/// Filesystem, baseline host environment, HTTPS archive, and shared mmap coverage tests.
mod fs_and_http;
/// Subprocess runner, job tree, TTY readline, dynamic library, and Unix syscall port coverage tests.
mod process_and_dynlib;
