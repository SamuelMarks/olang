// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Hexagonal port traits and deterministic test doubles for filesystem, process, and archive I/O.
//!
//! Routing all side-effecting system calls through [`fs::FsPort`], [`process::ProcessPort`],
//! and [`http::HttpArchivePort`] allows unit tests across the workspace to exercise 100% of
//! success and error branches deterministically.

/// Filesystem abstraction, real `std::fs` adapter, and fault-injecting in-memory fake.
pub mod fs;
/// HTTPS archive download port, `curl` process adapter, and stub archive map.
pub mod http;
/// Subprocess execution port, timeout-enforcing OS process runner, and recorded fake.
pub mod process;
