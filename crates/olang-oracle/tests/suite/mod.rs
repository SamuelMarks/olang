// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// SPEC: specs/CLEAN_ROOM_PROTOCOL.md#black-box-oracle-probing
//! Submodule registry for `olang-oracle` integration and branch-coverage tests.

/// Toolchain discovery, stream normalization, 2-way calibration, and WASM argument builder tests.
mod toolchain_and_normalize;
/// WASM WASI execution, backtrace parity, multi-unit, and 4-way differential runner tests.
mod two_and_four_way_runners;
