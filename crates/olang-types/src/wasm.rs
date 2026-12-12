// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Strongly typed WebAssembly target profiles, memory bounds, feature sets, and execution modes.

use std::collections::BTreeSet;

use olang_error::{OlangError, OlangResult};

use crate::compiler::{
    OptimizationLevel, TargetAbiEnv, TargetArchFamily, TargetCpuPolicy, TargetTriple,
};

/// Canonical WebAssembly linear-memory page size in bytes (`64 KiB` = `65,536` bytes).
pub const WASM_PAGE_SIZE_BYTES: u64 = 65_536;

/// Maximum addressable page count on 32-bit `wasm32` linear memory (`65,536` pages = `4 GiB`).
pub const WASM32_MAX_PAGES: u32 = 65_536;

/// Maximum page count permitted by [`WasmPageCount`] on 64-bit `wasm64` (`64 GiB`).
pub const WASM64_MAX_PAGES: u32 = 1_048_576;

/// Target pointer bit width (`32`-bit `wasm32` vs `64`-bit `wasm64` / native 64-bit hosts).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PointerBitWidth {
    /// 32-bit linear-memory or virtual-address pointers (`4` bytes).
    Bits32,
    /// 64-bit linear-memory or virtual-address pointers (`8` bytes).
    Bits64,
}

impl PointerBitWidth {
    /// Returns the pointer width in bits (`32` or `64`).
    ///
    /// # Returns
    /// Bit count (`32` or `64`).
    #[must_use]
    pub const fn bit_width(self) -> u32 {
        match self {
            Self::Bits32 => 32,
            Self::Bits64 => 64,
        }
    }

    /// Returns the pointer width in bytes (`4` or `8`).
    ///
    /// # Returns
    /// Byte size (`4` or `8`).
    #[must_use]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::Bits32 => 4,
            Self::Bits64 => 8,
        }
    }
}

/// WebAssembly module execution model (`_start` command executable vs `_initialize` reactor library).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WasmExecModel {
    /// Standalone WASI command module exporting `_start` (`WASI` CLI / batch execution).
    Command,
    /// Persistent reactor module linked with `--no-entry` and exporting idempotent `_initialize`.
    Reactor,
}

impl WasmExecModel {
    /// Selects the default [`WasmExecModel`] for `abi`.
    ///
    /// # Arguments
    /// * `abi` - Classified [`TargetAbiEnv`] of the target triple.
    ///
    /// # Returns
    /// [`Self::Reactor`] on [`TargetAbiEnv::WasmFreestanding`], or [`Self::Command`] otherwise.
    #[must_use]
    pub const fn default_for_abi(abi: TargetAbiEnv) -> Self {
        match abi {
            TargetAbiEnv::WasmFreestanding => Self::Reactor,
            TargetAbiEnv::WasiPreview1
            | TargetAbiEnv::WasiPreview1Threads
            | TargetAbiEnv::WasiPreview2
            | TargetAbiEnv::PosixSysV
            | TargetAbiEnv::AppleDarwin
            | TargetAbiEnv::WindowsMsvc
            | TargetAbiEnv::WindowsGnu => Self::Command,
        }
    }

    /// Returns the canonical lowercase CLI/attribute token (`"command"` or `"reactor"`).
    ///
    /// # Returns
    /// Static execution-model token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::Command => "command",
            Self::Reactor => "reactor",
        }
    }

    /// Parses a canonical token (`"command"` or `"reactor"`) into a [`WasmExecModel`].
    ///
    /// # Arguments
    /// * `raw` - Token string to decode.
    ///
    /// # Returns
    /// `Some(model)` if recognized, else `None`.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "command" => Some(Self::Command),
            "reactor" => Some(Self::Reactor),
            _ => None,
        }
    }

    /// Parses an `olang` CLI `--wasm-exec-model=<val>` / `-mexec-model=<val>` value.
    ///
    /// # Arguments
    /// * `raw` - CLI value following `=`.
    ///
    /// # Returns
    /// Validated [`WasmExecModel`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` is neither `"command"` nor `"reactor"`.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        Self::from_attr_str(raw).ok_or_else(|| OlangError::CliUsage {
            tool: "olang",
            message: format!("expected --wasm-exec-model=command or reactor, got '{raw}'"),
        })
    }
}

/// Validated non-zero WebAssembly `64 KiB` linear-memory page count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WasmPageCount(u32);

impl WasmPageCount {
    /// Validates `pages` (`>= 1`) against architecture linear-memory page limits.
    ///
    /// # Arguments
    /// * `pages` - Candidate `64 KiB` page count.
    /// * `arch` - Target [`TargetArchFamily`].
    ///
    /// # Returns
    /// Validated [`WasmPageCount`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `pages == 0` or exceeds the architecture limit.
    pub fn new_for_arch(pages: u32, arch: TargetArchFamily) -> OlangResult<Self> {
        let max_pages = match arch {
            TargetArchFamily::Wasm64 => WASM64_MAX_PAGES,
            TargetArchFamily::Wasm32
            | TargetArchFamily::X86_64
            | TargetArchFamily::Aarch64
            | TargetArchFamily::Riscv64
            | TargetArchFamily::Other => WASM32_MAX_PAGES,
        };
        if pages == 0 || pages > max_pages {
            return Err(OlangError::InvalidDomainValue {
                type_name: "WasmPageCount",
                rejected_value: pages.to_string(),
                constraint: "WASM page count must be >= 1 and within target linear-memory limits",
            });
        }
        Ok(Self(pages))
    }

    /// Validates an exact byte count that is a positive multiple of [`WASM_PAGE_SIZE_BYTES`] (`65,536`).
    ///
    /// # Arguments
    /// * `bytes` - Exact linear-memory byte size (`65,536`-byte multiple).
    /// * `arch` - Target [`TargetArchFamily`].
    ///
    /// # Returns
    /// Validated [`WasmPageCount`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `bytes == 0`, is not `65,536`-byte aligned, or exceeds `arch` limits.
    pub fn from_exact_bytes(bytes: u64, arch: TargetArchFamily) -> OlangResult<Self> {
        if bytes == 0 || !bytes.is_multiple_of(WASM_PAGE_SIZE_BYTES) {
            return Err(OlangError::InvalidDomainValue {
                type_name: "WasmPageCount",
                rejected_value: bytes.to_string(),
                constraint: "WASM memory size in bytes must be a non-zero multiple of 65536",
            });
        }
        let pages_u64 = bytes / WASM_PAGE_SIZE_BYTES;
        let pages = u32::try_from(pages_u64).map_err(|_| OlangError::InvalidDomainValue {
            type_name: "WasmPageCount",
            rejected_value: bytes.to_string(),
            constraint: "WASM memory byte count overflows u32 page index",
        })?;
        Self::new_for_arch(pages, arch)
    }

    /// Returns the raw `64 KiB` page count.
    ///
    /// # Returns
    /// Validated `u32` page count.
    #[must_use]
    pub const fn pages(self) -> u32 {
        self.0
    }

    /// Returns the exact linear-memory capacity in bytes (`pages * 65,536`).
    ///
    /// # Returns
    /// Exact capacity in bytes.
    #[must_use]
    pub fn byte_len(self) -> u64 {
        u64::from(self.0).saturating_mul(WASM_PAGE_SIZE_BYTES)
    }
}

/// Validated WebAssembly linear-memory shadow-stack byte size (`-z stack-size=<bytes>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WasmStackBytes(u64);

impl WasmStackBytes {
    /// Default WebAssembly linear shadow-stack size (`8 MiB` = `8,388,608` bytes).
    pub const DEFAULT_BYTES: u64 = 8 * 1024 * 1024;

    /// Minimum permitted WebAssembly shadow-stack size (`1` Wasm page = `65,536` bytes).
    pub const MIN_BYTES: u64 = WASM_PAGE_SIZE_BYTES;

    /// Maximum permitted WebAssembly shadow-stack size (`1 GiB` = `1,073,741,824` bytes).
    pub const MAX_BYTES: u64 = 1024 * 1024 * 1024;

    /// Validates that `bytes` lies in `[65,536 ..= 1 GiB]` and is aligned to [`WASM_PAGE_SIZE_BYTES`].
    ///
    /// # Arguments
    /// * `bytes` - Candidate shadow-stack byte count.
    ///
    /// # Returns
    /// Validated [`WasmStackBytes`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `bytes` is out of range or not `65,536`-byte aligned.
    pub fn new(bytes: u64) -> OlangResult<Self> {
        if !(Self::MIN_BYTES..=Self::MAX_BYTES).contains(&bytes)
            || !bytes.is_multiple_of(WASM_PAGE_SIZE_BYTES)
        {
            return Err(OlangError::InvalidDomainValue {
                type_name: "WasmStackBytes",
                rejected_value: bytes.to_string(),
                constraint: "WASM stack size must be a multiple of 65536 in [65536, 1073741824]",
            });
        }
        Ok(Self(bytes))
    }

    /// Returns the validated shadow-stack size in bytes.
    ///
    /// # Returns
    /// Shadow-stack size in bytes.
    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.0
    }
}

impl Default for WasmStackBytes {
    fn default() -> Self {
        Self(Self::DEFAULT_BYTES)
    }
}

/// Linear-memory thread-sharing discipline (`unshared` vs `shared` for `wasm32-wasip1-threads`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WasmMemorySharing {
    /// Standard single-agent unshared WebAssembly linear memory.
    #[default]
    Unshared,
    /// Shared linear memory (`--shared-memory`) required by `+atomics` and `wasm32-wasip1-threads`.
    SharedThreads,
}

/// Validated WebAssembly linear-memory initial/maximum page bounds and sharing discipline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct WasmMemoryBounds {
    /// Optional explicit `--initial-memory` capacity.
    initial: Option<WasmPageCount>,
    /// Optional explicit `--max-memory` cap (mandatory when `sharing == SharedThreads`).
    maximum: Option<WasmPageCount>,
    /// Linear-memory sharing mode (`Unshared` vs `SharedThreads`).
    sharing: WasmMemorySharing,
}

impl WasmMemoryBounds {
    /// Validates `(initial, maximum, sharing)` WebAssembly linear-memory bounds.
    ///
    /// # Arguments
    /// * `initial` - Optional initial [`WasmPageCount`].
    /// * `maximum` - Optional maximum [`WasmPageCount`].
    /// * `sharing` - [`WasmMemorySharing`] discipline.
    ///
    /// # Returns
    /// Validated [`WasmMemoryBounds`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `initial > maximum` or `SharedThreads` lacks a `maximum` bound.
    pub fn new(
        initial: Option<WasmPageCount>,
        maximum: Option<WasmPageCount>,
        sharing: WasmMemorySharing,
    ) -> OlangResult<Self> {
        if let (Some(init), Some(max)) = (initial, maximum)
            && init > max
        {
            return Err(OlangError::InvalidDomainValue {
                type_name: "WasmMemoryBounds",
                rejected_value: format!("initial={} > maximum={}", init.byte_len(), max.byte_len()),
                constraint: "initial WASM memory cannot exceed maximum WASM memory",
            });
        }
        if sharing == WasmMemorySharing::SharedThreads && maximum.is_none() {
            return Err(OlangError::InvalidDomainValue {
                type_name: "WasmMemoryBounds",
                rejected_value: String::from("shared memory without maximum"),
                constraint: "shared multithreaded WASM memory requires an explicit maximum page bound",
            });
        }
        Ok(Self {
            initial,
            maximum,
            sharing,
        })
    }

    /// Returns the optional initial [`WasmPageCount`].
    ///
    /// # Returns
    /// `Option<WasmPageCount>`.
    #[must_use]
    pub const fn initial(self) -> Option<WasmPageCount> {
        self.initial
    }

    /// Returns the optional maximum [`WasmPageCount`].
    ///
    /// # Returns
    /// `Option<WasmPageCount>`.
    #[must_use]
    pub const fn maximum(self) -> Option<WasmPageCount> {
        self.maximum
    }

    /// Returns the [`WasmMemorySharing`] mode.
    ///
    /// # Returns
    /// [`WasmMemorySharing`] value.
    #[must_use]
    pub const fn sharing(self) -> WasmMemorySharing {
        self.sharing
    }
}

/// Standardized WebAssembly target proposal flags supported by LLVM 23 and Binaryen `wasm-opt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum WasmFeatureFlag {
    /// 128-bit fixed-width SIMD (`+simd128` / `--enable-simd`).
    Simd128,
    /// Relaxed SIMD unlocking hardware FMA `f64x2.relaxed_madd` (`+relaxed-simd` / `--enable-relaxed-simd`).
    RelaxedSimd,
    /// Constant-stack sibling & mutual tail calls (`+tail-call` / `--enable-tail-call`).
    TailCall,
    /// `memory.copy` and `memory.fill` bulk memory ops (`+bulk-memory` / `--enable-bulk-memory`).
    BulkMemory,
    /// Mutable imported/exported globals (`+mutable-globals` / `--enable-mutable-globals`).
    MutableGlobals,
    /// Sign-extension operators (`+sign-ext` / `--enable-sign-ext`).
    SignExt,
    /// Saturating non-trapping float-to-int casts (`+nontrapping-fptoint`).
    NonTrappingFpToInt,
    /// `externref` and `funcref` table operations (`+reference-types` / `--enable-reference-types`).
    ReferenceTypes,
    /// Multi-value block and function returns (`+multivalue` / `--enable-multivalue`).
    MultiValue,
    /// Extended constant expressions in data/global initializers (`+extended-const` / `--enable-extended-const`).
    ExtendedConst,
    /// Native zero-overhead `try_table` / `throw` EH (`+exception-handling`).
    ExceptionHandling,
    /// Shared-memory atomic RMW and `memory.atomic.wait`/`notify` (`+atomics` / `--enable-threads`).
    Atomics,
    /// 64-bit linear-memory addressing (`+memory64` / `--enable-memory64`).
    Memory64,
    /// Wide 128-bit integer arithmetic proposal (`+wide-arithmetic` / `--enable-wide-arithmetic`).
    WideArithmetic,
}

impl WasmFeatureFlag {
    /// Returns the LLVM target feature identifier without a leading `+`/`-` sign.
    ///
    /// # Returns
    /// Canonical LLVM WebAssembly feature token.
    #[must_use]
    pub const fn llvm_feature_name(self) -> &'static str {
        match self {
            Self::Simd128 => "simd128",
            Self::RelaxedSimd => "relaxed-simd",
            Self::TailCall => "tail-call",
            Self::BulkMemory => "bulk-memory",
            Self::MutableGlobals => "mutable-globals",
            Self::SignExt => "sign-ext",
            Self::NonTrappingFpToInt => "nontrapping-fptoint",
            Self::ReferenceTypes => "reference-types",
            Self::MultiValue => "multivalue",
            Self::ExtendedConst => "extended-const",
            Self::ExceptionHandling => "exception-handling",
            Self::Atomics => "atomics",
            Self::Memory64 => "memory64",
            Self::WideArithmetic => "wide-arithmetic",
        }
    }

    /// Returns the corresponding Binaryen `wasm-opt` `--enable-*` CLI flag.
    ///
    /// # Returns
    /// Static `wasm-opt` enable flag string.
    #[must_use]
    pub const fn binaryen_enable_flag(self) -> &'static str {
        match self {
            Self::Simd128 => "--enable-simd",
            Self::RelaxedSimd => "--enable-relaxed-simd",
            Self::TailCall => "--enable-tail-call",
            Self::BulkMemory => "--enable-bulk-memory",
            Self::MutableGlobals => "--enable-mutable-globals",
            Self::SignExt => "--enable-sign-ext",
            Self::NonTrappingFpToInt => "--enable-nontrapping-float-to-int",
            Self::ReferenceTypes => "--enable-reference-types",
            Self::MultiValue => "--enable-multivalue",
            Self::ExtendedConst => "--enable-extended-const",
            Self::ExceptionHandling => "--enable-exception-handling",
            Self::Atomics => "--enable-threads",
            Self::Memory64 => "--enable-memory64",
            Self::WideArithmetic => "--enable-wide-arithmetic",
        }
    }

    /// Parses an LLVM/CLI feature name into a [`WasmFeatureFlag`].
    ///
    /// # Arguments
    /// * `raw` - Feature identifier without `+`/`-`.
    ///
    /// # Returns
    /// `Some(flag)` if recognized, else `None`.
    #[must_use]
    pub fn from_name(raw: &str) -> Option<Self> {
        match raw {
            "simd128" | "simd" => Some(Self::Simd128),
            "relaxed-simd" => Some(Self::RelaxedSimd),
            "tail-call" => Some(Self::TailCall),
            "bulk-memory" => Some(Self::BulkMemory),
            "mutable-globals" => Some(Self::MutableGlobals),
            "sign-ext" => Some(Self::SignExt),
            "nontrapping-fptoint" => Some(Self::NonTrappingFpToInt),
            "reference-types" => Some(Self::ReferenceTypes),
            "multivalue" => Some(Self::MultiValue),
            "extended-const" => Some(Self::ExtendedConst),
            "exception-handling" => Some(Self::ExceptionHandling),
            "atomics" | "threads" => Some(Self::Atomics),
            "memory64" => Some(Self::Memory64),
            "wide-arithmetic" => Some(Self::WideArithmetic),
            _ => None,
        }
    }
}

/// Ordered set of enabled [`WasmFeatureFlag`] proposals for LLVM, `Stdlib` cache, and `wasm-opt`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct WasmFeatureSet {
    /// Deterministically sorted active [`WasmFeatureFlag`] proposals.
    flags: BTreeSet<WasmFeatureFlag>,
}

impl Default for WasmFeatureSet {
    fn default() -> Self {
        Self::baseline_modern_2026()
    }
}

impl WasmFeatureSet {
    /// Creates an empty [`WasmFeatureSet`] (strict Wasm 1.0 MVP only).
    ///
    /// # Returns
    /// Empty [`WasmFeatureSet`].
    #[must_use]
    pub const fn empty_mvp() -> Self {
        Self {
            flags: BTreeSet::new(),
        }
    }

    /// Universal Wasm 3.0 baseline supported across Wasmtime, V8, Node 22+, Firefox, and Safari.
    ///
    /// Enables `Simd128`, `TailCall`, `BulkMemory`, `MutableGlobals`, `SignExt`, `NonTrappingFpToInt`,
    /// `ReferenceTypes`, `MultiValue`, `ExtendedConst`, and `ExceptionHandling`.
    ///
    /// # Returns
    /// Baseline modern [`WasmFeatureSet`].
    #[must_use]
    pub fn baseline_modern_2026() -> Self {
        let mut flags = BTreeSet::new();
        for flag in [
            WasmFeatureFlag::Simd128,
            WasmFeatureFlag::TailCall,
            WasmFeatureFlag::BulkMemory,
            WasmFeatureFlag::MutableGlobals,
            WasmFeatureFlag::SignExt,
            WasmFeatureFlag::NonTrappingFpToInt,
            WasmFeatureFlag::ReferenceTypes,
            WasmFeatureFlag::MultiValue,
            WasmFeatureFlag::ExtendedConst,
            WasmFeatureFlag::ExceptionHandling,
        ] {
            let _ = flags.insert(flag);
        }
        Self { flags }
    }

    /// Maximum-throughput profile adding `RelaxedSimd` atop [`Self::baseline_modern_2026`].
    ///
    /// # Returns
    /// Relaxed-SIMD [`WasmFeatureSet`].
    #[must_use]
    pub fn max_performance_relaxed_simd() -> Self {
        Self::baseline_modern_2026().with_enabled(WasmFeatureFlag::RelaxedSimd)
    }

    /// Multithreaded `wasm32-wasip1-threads` profile adding `Atomics` atop [`Self::baseline_modern_2026`].
    ///
    /// # Returns
    /// Multithreaded [`WasmFeatureSet`].
    #[must_use]
    pub fn multicore_shared_threads() -> Self {
        Self::baseline_modern_2026().with_enabled(WasmFeatureFlag::Atomics)
    }

    /// 64-bit Memory64 (`wasm64-*`) profile adding `Memory64` atop [`Self::baseline_modern_2026`].
    ///
    /// # Returns
    /// Memory64 [`WasmFeatureSet`].
    #[must_use]
    pub fn memory64_modern() -> Self {
        Self::baseline_modern_2026().with_enabled(WasmFeatureFlag::Memory64)
    }

    /// Derives the canonical [`WasmFeatureSet`] for `(triple, cpu_policy)`.
    ///
    /// # Arguments
    /// * `triple` - Target [`TargetTriple`].
    /// * `cpu_policy` - Active [`TargetCpuPolicy`].
    ///
    /// # Returns
    /// Target-adapted [`WasmFeatureSet`].
    #[must_use]
    pub fn for_target_and_cpu(triple: &TargetTriple, cpu_policy: &TargetCpuPolicy) -> Self {
        let mut set = match cpu_policy {
            TargetCpuPolicy::WasmRelaxedSimd | TargetCpuPolicy::HostNative => {
                Self::max_performance_relaxed_simd()
            }
            TargetCpuPolicy::GenericBaseline
            | TargetCpuPolicy::WasmSimd128TailCall
            | TargetCpuPolicy::X86_64V3Avx2Fma
            | TargetCpuPolicy::Arm64NeonLse
            | TargetCpuPolicy::ExplicitCpu(_) => Self::baseline_modern_2026(),
        };
        if triple.abi_env() == TargetAbiEnv::WasiPreview1Threads {
            set = set
                .with_enabled(WasmFeatureFlag::Atomics)
                .with_enabled(WasmFeatureFlag::BulkMemory)
                .with_enabled(WasmFeatureFlag::MutableGlobals);
        }
        if triple.arch_family() == TargetArchFamily::Wasm64 {
            set = set.with_enabled(WasmFeatureFlag::Memory64);
        }
        set
    }

    /// Returns a new [`WasmFeatureSet`] with `flag` enabled.
    ///
    /// # Arguments
    /// * `flag` - [`WasmFeatureFlag`] to insert.
    ///
    /// # Returns
    /// Updated [`WasmFeatureSet`].
    #[must_use]
    pub fn with_enabled(mut self, flag: WasmFeatureFlag) -> Self {
        let _ = self.flags.insert(flag);
        self
    }

    /// Returns a new [`WasmFeatureSet`] with `flag` removed.
    ///
    /// # Arguments
    /// * `flag` - [`WasmFeatureFlag`] to remove.
    ///
    /// # Returns
    /// Updated [`WasmFeatureSet`].
    #[must_use]
    pub fn with_disabled(mut self, flag: WasmFeatureFlag) -> Self {
        let _ = self.flags.remove(&flag);
        self
    }

    /// Tests whether `flag` is enabled in `self`.
    ///
    /// # Arguments
    /// * `flag` - [`WasmFeatureFlag`] to query.
    ///
    /// # Returns
    /// `true` if `flag` is present.
    #[must_use]
    pub fn contains(&self, flag: WasmFeatureFlag) -> bool {
        self.flags.contains(&flag)
    }

    /// Formats the comma-separated LLVM target feature string (`"+simd128,+tail-call,..."`).
    ///
    /// # Returns
    /// Comma-separated `+feature` string (empty when [`Self::empty_mvp`]).
    #[must_use]
    pub fn to_llvm_features_string(&self) -> String {
        self.flags
            .iter()
            .map(|f| format!("+{}", f.llvm_feature_name()))
            .collect::<Vec<String>>()
            .join(",")
    }

    /// Collects the ordered list of Binaryen `wasm-opt` `--enable-*` CLI arguments.
    ///
    /// # Returns
    /// Vector of static `--enable-*` flags.
    #[must_use]
    pub fn to_binaryen_flags(&self) -> Vec<&'static str> {
        self.flags
            .iter()
            .map(|f| f.binaryen_enable_flag())
            .collect()
    }

    /// Formats a compact deterministic slug suitable for keying `Stdlib` cache directories.
    ///
    /// # Returns
    /// Deterministic hyphen-joined feature slug (`"mvp"` if empty).
    #[must_use]
    pub fn cache_key_token(&self) -> String {
        if self.flags.is_empty() {
            return String::from("mvp");
        }
        self.flags
            .iter()
            .map(|f| f.llvm_feature_name())
            .collect::<Vec<&str>>()
            .join("_")
    }
}

/// Non-local OCaml exception unwinding strategy on WebAssembly (`--wasm-eh=<mode>`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WasmEhMode {
    /// Zero-cost native WebAssembly Exception Handling (`try_table` / `throw $__olang_caml_exn`).
    #[default]
    NativeWasmTag,
    /// Portable Binaryen Asyncify unwind-to-trap fallback for legacy MVP engines.
    AsyncifyUnwind,
}

impl WasmEhMode {
    /// Returns the canonical CLI/attribute token (`"native"` or `"asyncify"`).
    ///
    /// # Returns
    /// Static mode token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::NativeWasmTag => "native",
            Self::AsyncifyUnwind => "asyncify",
        }
    }

    /// Parses `--wasm-eh=<val>` (`"native"` or `"asyncify"`).
    ///
    /// # Arguments
    /// * `raw` - CLI value following `--wasm-eh=`.
    ///
    /// # Returns
    /// Parsed [`WasmEhMode`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` is unrecognized.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        match raw {
            "native" => Ok(Self::NativeWasmTag),
            "asyncify" => Ok(Self::AsyncifyUnwind),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!("expected --wasm-eh=native or asyncify, got '{other}'"),
            }),
        }
    }
}

/// OCaml 5 algebraic effect continuation fiber lowering strategy on WebAssembly (`--wasm-effects=<mode>`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WasmFiberMode {
    /// Run `wasm-opt --asyncify` automatically iff post-fusion `oml` retains non-local fibers.
    #[default]
    AutoDemandAsyncify,
    /// Force `wasm-opt --asyncify` instrumentation unconditionally.
    AlwaysAsyncify,
    /// Target the WebAssembly Stack-Switching Proposal (`WasmFX` `cont.new`/`resume`/`suspend`).
    WasmFxCont,
    /// Omit stack-switching instrumentation and raise an error if an unfused non-local fiber is entered.
    DisabledTrap,
}

impl WasmFiberMode {
    /// Returns the canonical CLI/attribute token (`"auto"`, `"asyncify"`, `"wasmfx"`, or `"trap"`).
    ///
    /// # Returns
    /// Static fiber-mode token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::AutoDemandAsyncify => "auto",
            Self::AlwaysAsyncify => "asyncify",
            Self::WasmFxCont => "wasmfx",
            Self::DisabledTrap => "trap",
        }
    }

    /// Parses `--wasm-effects=<val>` (`"auto"`, `"asyncify"`, `"wasmfx"`, or `"trap"`).
    ///
    /// # Arguments
    /// * `raw` - CLI value following `--wasm-effects=`.
    ///
    /// # Returns
    /// Parsed [`WasmFiberMode`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` is unrecognized.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        match raw {
            "auto" => Ok(Self::AutoDemandAsyncify),
            "asyncify" => Ok(Self::AlwaysAsyncify),
            "wasmfx" => Ok(Self::WasmFxCont),
            "trap" => Ok(Self::DisabledTrap),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!(
                    "expected --wasm-effects=auto, asyncify, wasmfx, or trap, got '{other}'"
                ),
            }),
        }
    }
}

/// Post-link Binaryen `wasm-opt` optimization policy (`--wasm-opt[=<level>]` / `--no-wasm-opt`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WasmOptMode {
    /// Automatically invoke `wasm-opt` when available at `-O2` (`-O2`) or `-O3` (`-O3`).
    #[default]
    AutoByOptLevel,
    /// Explicitly skip post-link `wasm-opt` (`--no-wasm-opt`, unless required by `--asyncify`).
    Disabled,
    /// Explicit `wasm-opt -O2`.
    O2,
    /// Explicit `wasm-opt -O3 --converge`.
    O3,
    /// Explicit `wasm-opt -O4 --converge` (aggressive Binaryen flattening/inlining).
    O4,
    /// Explicit `wasm-opt -Os` balanced size optimization.
    Os,
    /// Explicit `wasm-opt -Oz --converge` aggressive web-bundle size minimization.
    Oz,
}

impl WasmOptMode {
    /// Resolves the Binaryen optimization CLI flag (`"-O2"`..`"-Oz"`) when active.
    ///
    /// # Arguments
    /// * `driver_opt` - Top-level compiler [`OptimizationLevel`].
    ///
    /// # Returns
    /// `Some(flag)` when `wasm-opt` should optimize at that level, or `None` when disabled / `-O0`/`-O1` auto.
    #[must_use]
    pub const fn resolve_binaryen_level_flag(
        self,
        driver_opt: OptimizationLevel,
    ) -> Option<&'static str> {
        match self {
            Self::Disabled => None,
            Self::AutoByOptLevel => match driver_opt {
                OptimizationLevel::O0 | OptimizationLevel::O1 => None,
                OptimizationLevel::O2 => Some("-O2"),
                OptimizationLevel::O3 => Some("-O3"),
            },
            Self::O2 => Some("-O2"),
            Self::O3 => Some("-O3"),
            Self::O4 => Some("-O4"),
            Self::Os => Some("-Os"),
            Self::Oz => Some("-Oz"),
        }
    }

    /// Parses `--wasm-opt=<level>` (`"O2"`, `"O3"`, `"O4"`, `"Os"`, `"Oz"`, `"off"`).
    ///
    /// # Arguments
    /// * `raw` - CLI value following `--wasm-opt=`.
    ///
    /// # Returns
    /// Parsed [`WasmOptMode`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` is not a recognized Binaryen level.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        match raw {
            "O2" | "-O2" => Ok(Self::O2),
            "O3" | "-O3" => Ok(Self::O3),
            "O4" | "-O4" => Ok(Self::O4),
            "Os" | "-Os" => Ok(Self::Os),
            "Oz" | "-Oz" => Ok(Self::Oz),
            "off" | "none" | "disabled" => Ok(Self::Disabled),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!("expected --wasm-opt=O2, O3, O4, Os, Oz, or off, got '{other}'"),
            }),
        }
    }
}

/// Host bindings emission policy accompanying a linked `.wasm` artifact (`--emit-js`, `--emit-wit`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum WasmBindingsMode {
    /// Emit only the `.wasm` binary without companion host files.
    #[default]
    Disabled,
    /// Emit zero-dependency ES Module `<stem>.mjs` and TypeScript `<stem>.d.ts` bindings.
    EsmAndTypeScript,
    /// Emit WASI Preview 2 Component Model `<stem>.wit` interface definitions.
    WitOnly,
    /// Emit `<stem>.mjs`, `<stem>.d.ts`, and `<stem>.wit`.
    EsmTypeScriptAndWit,
}

impl WasmBindingsMode {
    /// Reports whether `.mjs` and `.d.ts` files should be emitted.
    ///
    /// # Returns
    /// `true` for [`Self::EsmAndTypeScript`] and [`Self::EsmTypeScriptAndWit`].
    #[must_use]
    pub const fn emits_esm_ts(self) -> bool {
        matches!(self, Self::EsmAndTypeScript | Self::EsmTypeScriptAndWit)
    }

    /// Reports whether a `.wit` file should be emitted.
    ///
    /// # Returns
    /// `true` for [`Self::WitOnly`] and [`Self::EsmTypeScriptAndWit`].
    #[must_use]
    pub const fn emits_wit(self) -> bool {
        matches!(self, Self::WitOnly | Self::EsmTypeScriptAndWit)
    }

    /// Combines `self` with an additional `--emit-js` request.
    ///
    /// # Returns
    /// Updated [`WasmBindingsMode`] including ESM/TypeScript output.
    #[must_use]
    pub const fn with_esm_ts(self) -> Self {
        match self {
            Self::Disabled | Self::EsmAndTypeScript => Self::EsmAndTypeScript,
            Self::WitOnly | Self::EsmTypeScriptAndWit => Self::EsmTypeScriptAndWit,
        }
    }

    /// Combines `self` with an additional `--emit-wit` request.
    ///
    /// # Returns
    /// Updated [`WasmBindingsMode`] including WIT output.
    #[must_use]
    pub const fn with_wit(self) -> Self {
        match self {
            Self::Disabled | Self::WitOnly => Self::WitOnly,
            Self::EsmAndTypeScript | Self::EsmTypeScriptAndWit => Self::EsmTypeScriptAndWit,
        }
    }
}
