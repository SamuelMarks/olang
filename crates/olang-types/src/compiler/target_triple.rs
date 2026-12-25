// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Target triples, architectures, container formats, calling conventions, and toolchain flavors.

use std::path::PathBuf;

use olang_error::{OlangError, OlangResult};

use crate::paths::NonEmptyText;
use crate::wasm::PointerBitWidth;

use super::arena_ids::UpperIdent;

/// Validated LLVM target triple string (e.g. `"aarch64-apple-darwin"`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TargetTriple(String);

impl TargetTriple {
    /// Validates that `raw` contains at least two `-`-separated non-empty target components and no whitespace.
    ///
    /// # Arguments
    /// * `raw` - Candidate LLVM target triple string.
    ///
    /// # Returns
    /// Validated [`TargetTriple`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` contains whitespace or lacks `-`-separated segments.
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let owned = raw.into();
        let has_ws = owned.chars().any(char::is_whitespace);
        let mut parts = owned.split('-');
        let valid_segments = match (parts.next(), parts.next()) {
            (Some(arch), Some(vendor_or_os)) => {
                !arch.is_empty() && !vendor_or_os.is_empty() && parts.all(|seg| !seg.is_empty())
            }
            _ => false,
        };
        if has_ws || !valid_segments {
            return Err(OlangError::InvalidDomainValue {
                type_name: "TargetTriple",
                rejected_value: owned,
                constraint: "target triple must have >= 2 non-empty '-' segments and no whitespace",
            });
        }
        Ok(Self(owned))
    }

    /// Borrows the validated target triple string slice.
    ///
    /// # Returns
    /// Target triple `&str`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Classifies the instruction-set architecture prefix of this target triple.
    ///
    /// # Returns
    /// [`TargetArchFamily`] matching the leading architecture component.
    #[must_use]
    pub fn arch_family(&self) -> TargetArchFamily {
        let lower = self.0.to_ascii_lowercase();
        if lower.starts_with("x86_64-") || lower.starts_with("amd64-") {
            TargetArchFamily::X86_64
        } else if lower.starts_with("aarch64-")
            || lower.starts_with("arm64-")
            || lower.starts_with("arm64e-")
        {
            TargetArchFamily::Aarch64
        } else if lower.starts_with("riscv64") {
            TargetArchFamily::Riscv64
        } else if lower.starts_with("wasm32-") {
            TargetArchFamily::Wasm32
        } else if lower.starts_with("wasm64-") {
            TargetArchFamily::Wasm64
        } else {
            TargetArchFamily::Other
        }
    }

    /// Reports whether this target triple targets 32-bit or 64-bit WebAssembly (`wasm32-*` / `wasm64-*`).
    ///
    /// # Returns
    /// `true` for [`TargetArchFamily::Wasm32`] and [`TargetArchFamily::Wasm64`].
    #[must_use]
    pub fn is_wasm(&self) -> bool {
        matches!(
            self.arch_family(),
            TargetArchFamily::Wasm32 | TargetArchFamily::Wasm64
        )
    }

    /// Classifies the operating-system and C/toolchain ABI environment of this target triple.
    ///
    /// # Returns
    /// [`TargetAbiEnv`] distinguishing WebAssembly (WASI p1/threads/p2/freestanding), Darwin Mach-O, Windows MSVC/GNU, and POSIX `SysV`.
    #[must_use]
    pub fn abi_env(&self) -> TargetAbiEnv {
        let lower = self.0.to_ascii_lowercase();
        if self.is_wasm() {
            if lower.contains("wasip2") {
                TargetAbiEnv::WasiPreview2
            } else if lower.contains("threads") && lower.contains("wasi") {
                TargetAbiEnv::WasiPreview1Threads
            } else if lower.contains("wasi") {
                TargetAbiEnv::WasiPreview1
            } else {
                TargetAbiEnv::WasmFreestanding
            }
        } else if lower.contains("apple") || lower.contains("darwin") {
            TargetAbiEnv::AppleDarwin
        } else if lower.contains("windows") {
            if lower.contains("gnu") {
                TargetAbiEnv::WindowsGnu
            } else {
                TargetAbiEnv::WindowsMsvc
            }
        } else {
            TargetAbiEnv::PosixSysV
        }
    }

    /// Determines the binary object and executable container format for this target triple.
    ///
    /// # Returns
    /// [`ObjectContainerFormat`] (`Wasm`, `MachO`, `CoffPe`, or `Elf`).
    #[must_use]
    pub fn object_format(&self) -> ObjectContainerFormat {
        match self.abi_env() {
            TargetAbiEnv::WasiPreview1
            | TargetAbiEnv::WasiPreview1Threads
            | TargetAbiEnv::WasiPreview2
            | TargetAbiEnv::WasmFreestanding => ObjectContainerFormat::Wasm,
            TargetAbiEnv::AppleDarwin => ObjectContainerFormat::MachO,
            TargetAbiEnv::WindowsMsvc | TargetAbiEnv::WindowsGnu => ObjectContainerFormat::CoffPe,
            TargetAbiEnv::PosixSysV => ObjectContainerFormat::Elf,
        }
    }

    /// Returns the canonical file-extension and library-naming convention for this target triple.
    ///
    /// # Returns
    /// [`ArtifactNamingConvention`] (`Posix`, `WindowsMsvc`, or `Wasm`).
    #[must_use]
    pub fn artifact_naming(&self) -> ArtifactNamingConvention {
        ArtifactNamingConvention::for_object_format(self.object_format())
    }
}

/// Instruction-set architecture family derived from a [`TargetTriple`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetArchFamily {
    /// 64-bit x86 (`x86_64` / `amd64`).
    X86_64,
    /// 64-bit ARM (`aarch64` / `arm64` / `arm64e`).
    Aarch64,
    /// 64-bit RISC-V (`riscv64` / `riscv64gc`).
    Riscv64,
    /// 32-bit WebAssembly (`wasm32-*`).
    Wasm32,
    /// 64-bit Memory64 WebAssembly (`wasm64-*`).
    Wasm64,
    /// Any other LLVM target architecture prefix.
    Other,
}

impl TargetArchFamily {
    /// Returns the native pointer bit width for `self` (`32` bits on `Wasm32`, `64` bits on 64-bit architectures).
    ///
    /// # Returns
    /// [`PointerBitWidth::Bits32`] for [`Self::Wasm32`], or [`PointerBitWidth::Bits64`] otherwise.
    #[must_use]
    pub const fn pointer_bit_width(self) -> PointerBitWidth {
        match self {
            Self::Wasm32 => PointerBitWidth::Bits32,
            Self::X86_64 | Self::Aarch64 | Self::Riscv64 | Self::Wasm64 | Self::Other => {
                PointerBitWidth::Bits64
            }
        }
    }

    /// Returns the canonical lowercase token for `self`.
    ///
    /// # Returns
    /// Static architecture family token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::X86_64 => "x86_64",
            Self::Aarch64 => "aarch64",
            Self::Riscv64 => "riscv64",
            Self::Wasm32 => "wasm32",
            Self::Wasm64 => "wasm64",
            Self::Other => "other",
        }
    }

    /// Parses a canonical token into a [`TargetArchFamily`].
    ///
    /// # Arguments
    /// * `raw` - Architecture family token to decode.
    ///
    /// # Returns
    /// `Some(family)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "x86_64" => Some(Self::X86_64),
            "aarch64" => Some(Self::Aarch64),
            "riscv64" => Some(Self::Riscv64),
            "wasm32" => Some(Self::Wasm32),
            "wasm64" => Some(Self::Wasm64),
            "other" => Some(Self::Other),
            _ => None,
        }
    }
}

/// Binary object and executable container format derived from a [`TargetTriple`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ObjectContainerFormat {
    /// Apple Mach-O object/executable container (`*-apple-*`).
    MachO,
    /// Executable and Linkable Format (`*-linux-*`, `*-freebsd-*`, etc.).
    Elf,
    /// Portable Executable / Common Object File Format (`*-windows-*`).
    CoffPe,
    /// WebAssembly binary format (`\0asm\x01\0\0\0`, `wasm32-*` / `wasm64-*`).
    Wasm,
}

impl ObjectContainerFormat {
    /// Returns the canonical lowercase token for `self`.
    ///
    /// # Returns
    /// Static container format token (`"macho"`, `"elf"`, `"coff_pe"`, or `"wasm"`).
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::MachO => "macho",
            Self::Elf => "elf",
            Self::CoffPe => "coff_pe",
            Self::Wasm => "wasm",
        }
    }

    /// Parses a canonical token into an [`ObjectContainerFormat`].
    ///
    /// # Arguments
    /// * `raw` - Container format token to decode.
    ///
    /// # Returns
    /// `Some(fmt)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "macho" => Some(Self::MachO),
            "elf" => Some(Self::Elf),
            "coff_pe" => Some(Self::CoffPe),
            "wasm" => Some(Self::Wasm),
            _ => None,
        }
    }
}

/// Operating-system and C/toolchain ABI environment classified from a [`TargetTriple`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TargetAbiEnv {
    /// POSIX System V ELF ABI (Linux, BSD, etc.).
    PosixSysV,
    /// Apple Darwin Mach-O ABI (macOS, iOS).
    AppleDarwin,
    /// Native Windows Microsoft Visual C++ (`*-windows-msvc`) PE/COFF ABI.
    WindowsMsvc,
    /// Windows MinGW/GNU (`*-windows-gnu` / `*-windows-gnullvm`) PE/COFF ABI.
    WindowsGnu,
    /// WASI Preview 1 (`wasm32-wasip1`, `wasm32-wasi`, `wasm64-wasip1`).
    WasiPreview1,
    /// Multithreaded WASI Preview 1 with shared linear memory and atomics (`wasm32-wasip1-threads`).
    WasiPreview1Threads,
    /// WASI Preview 2 Component Model (`wasm32-wasip2`).
    WasiPreview2,
    /// Freestanding WebAssembly (`wasm32-unknown-unknown`, `wasm64-unknown-unknown`).
    WasmFreestanding,
}

impl TargetAbiEnv {
    /// Returns the canonical lowercase token for `self`.
    ///
    /// # Returns
    /// Static ABI environment token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::PosixSysV => "posix_sysv",
            Self::AppleDarwin => "apple_darwin",
            Self::WindowsMsvc => "windows_msvc",
            Self::WindowsGnu => "windows_gnu",
            Self::WasiPreview1 => "wasi_p1",
            Self::WasiPreview1Threads => "wasi_p1_threads",
            Self::WasiPreview2 => "wasi_p2",
            Self::WasmFreestanding => "wasm_freestanding",
        }
    }

    /// Parses a canonical token into a [`TargetAbiEnv`].
    ///
    /// # Arguments
    /// * `raw` - ABI environment token to decode.
    ///
    /// # Returns
    /// `Some(env)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "posix_sysv" => Some(Self::PosixSysV),
            "apple_darwin" => Some(Self::AppleDarwin),
            "windows_msvc" => Some(Self::WindowsMsvc),
            "windows_gnu" => Some(Self::WindowsGnu),
            "wasi_p1" => Some(Self::WasiPreview1),
            "wasi_p1_threads" => Some(Self::WasiPreview1Threads),
            "wasi_p2" => Some(Self::WasiPreview2),
            "wasm_freestanding" => Some(Self::WasmFreestanding),
            _ => None,
        }
    }
}

/// LLVM calling convention attached to lowered `llvm.func` definitions and `llvm.call` sites.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum LlvmCallingConv {
    /// Target platform C ABI (`#llvm.cconv<ccc>`).
    #[default]
    Ccc,
    /// Guaranteed tail-call / register-rich calling convention (`#llvm.cconv<tailcc>`).
    TailCc,
    /// Fast internal LLVM register calling convention (`#llvm.cconv<fastcc>`).
    FastCc,
    /// Explicit Microsoft x64 calling convention (`#llvm.cconv<win64cc>`).
    Win64Cc,
}

impl LlvmCallingConv {
    /// Returns the MLIR `llvm` dialect `#llvm.cconv<...>` attribute syntax for `self`.
    ///
    /// # Returns
    /// Static MLIR `#llvm.cconv<...>` syntax slice.
    #[must_use]
    pub const fn mlir_attr_syntax(self) -> &'static str {
        match self {
            Self::Ccc => "#llvm.cconv<ccc>",
            Self::TailCc => "#llvm.cconv<tailcc>",
            Self::FastCc => "#llvm.cconv<fastcc>",
            Self::Win64Cc => "#llvm.cconv<win64cc>",
        }
    }

    /// Returns the short LLVM calling-convention keyword (`"ccc"`, `"tailcc"`, `"fastcc"`, `"win64cc"`).
    ///
    /// # Returns
    /// Static calling-convention keyword.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::Ccc => "ccc",
            Self::TailCc => "tailcc",
            Self::FastCc => "fastcc",
            Self::Win64Cc => "win64cc",
        }
    }

    /// Parses a short LLVM calling-convention keyword into an [`LlvmCallingConv`].
    ///
    /// # Arguments
    /// * `raw` - Calling-convention keyword to decode.
    ///
    /// # Returns
    /// `Some(cc)` if `raw` matches a supported keyword, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "ccc" => Some(Self::Ccc),
            "tailcc" => Some(Self::TailCc),
            "fastcc" => Some(Self::FastCc),
            "win64cc" => Some(Self::Win64Cc),
            _ => None,
        }
    }
}

/// Microsoft Visual C++ Universal CRT linkage mode (`/MD` vs `/MT`) keeping C stubs and `olang_rt.lib` aligned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MsvcCrtLinkage {
    /// Dynamic multithreaded DLL CRT (`/MD` -> `msvcrt.lib` + `vcruntime.lib` + `ucrt.lib`).
    #[default]
    DynamicMd,
    /// Static multithreaded CRT (`/MT` -> `libcmt.lib` + `libvcruntime.lib` + `libucrt.lib`).
    StaticMt,
}

impl MsvcCrtLinkage {
    /// Returns the `cl.exe` / `clang-cl.exe` compiler flag (`"/MD"` or `"/MT"`).
    ///
    /// # Returns
    /// Static `cl.exe` CRT flag.
    #[must_use]
    pub const fn cl_flag(self) -> &'static str {
        match self {
            Self::DynamicMd => "/MD",
            Self::StaticMt => "/MT",
        }
    }

    /// Returns the lowercase canonical CLI/attribute value (`"md"` or `"mt"`).
    ///
    /// # Returns
    /// Static lowercase CRT linkage token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::DynamicMd => "md",
            Self::StaticMt => "mt",
        }
    }

    /// Parses a lowercase canonical token (`"md"` or `"mt"`) into an [`MsvcCrtLinkage`].
    ///
    /// # Arguments
    /// * `raw` - Token string to decode.
    ///
    /// # Returns
    /// `Some(linkage)` if `raw` is `"md"` or `"mt"`, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "md" => Some(Self::DynamicMd),
            "mt" => Some(Self::StaticMt),
            _ => None,
        }
    }

    /// Parses an `olang` CLI `-mscrt=<mode>` argument (`"md"`, `"/MD"`, `"mt"`, or `"/MT"`).
    ///
    /// # Arguments
    /// * `raw` - Raw `-mscrt=` value supplied on the CLI.
    ///
    /// # Returns
    /// Validated [`MsvcCrtLinkage`].
    ///
    /// # Errors
    /// Returns [`OlangError::CliUsage`] if `raw` is neither `md`/`/MD` nor `mt`/`/MT`.
    pub fn from_cli_value(raw: &str) -> OlangResult<Self> {
        match raw {
            "md" | "/MD" => Ok(Self::DynamicMd),
            "mt" | "/MT" => Ok(Self::StaticMt),
            other => Err(OlangError::CliUsage {
                tool: "olang",
                message: format!("expected -mscrt=md or -mscrt=mt, got '{other}'"),
            }),
        }
    }
}

/// Host C compiler CLI flavor used to compile `.c` FFI stub units.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CCompilerFlavor {
    /// POSIX `cc` / `clang` / `gcc` driver accepting `-c -O3 -I<dir> -o <out.o>`.
    PosixCc,
    /// Microsoft Visual C++ `cl.exe` accepting `/nologo /c /TC /MD /O2 /Z7 /I<dir> /Fo<out.obj>`.
    MsvcCl,
    /// LLVM `clang-cl.exe` accepting MSVC `/Fo` flags plus `/clang:-flto=thin` for cross-FFI `ThinLTO`.
    ClangCl,
    /// LLVM `clang` cross-compiling to WASI (`--target=wasm32-wasip1 --sysroot=<wasi-sysroot>`).
    WasiClang,
    /// LLVM `clang` cross-compiling freestanding `<caml/*.h>` C stubs (`-ffreestanding`).
    FreestandingWasmClang,
}

impl CCompilerFlavor {
    /// Returns the canonical token for `self`.
    ///
    /// # Returns
    /// Static compiler flavor token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::PosixCc => "posix_cc",
            Self::MsvcCl => "msvc_cl",
            Self::ClangCl => "clang_cl",
            Self::WasiClang => "wasi_clang",
            Self::FreestandingWasmClang => "freestanding_wasm_clang",
        }
    }

    /// Parses a canonical token into a [`CCompilerFlavor`].
    ///
    /// # Arguments
    /// * `raw` - Compiler flavor token to decode.
    ///
    /// # Returns
    /// `Some(flavor)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "posix_cc" => Some(Self::PosixCc),
            "msvc_cl" => Some(Self::MsvcCl),
            "clang_cl" => Some(Self::ClangCl),
            "wasi_clang" => Some(Self::WasiClang),
            "freestanding_wasm_clang" => Some(Self::FreestandingWasmClang),
            _ => None,
        }
    }
}

/// Static library archiver CLI flavor used to package precompiled `Stdlib` object archives.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StaticArchiverFlavor {
    /// POSIX `ar` accepting `rcs <libfoo.a> <objs...>`.
    PosixAr,
    /// LLVM `llvm-ar` indexing WebAssembly `.o` and LLVM `ThinLTO` bitcode archives.
    LlvmAr,
    /// LLVM `llvm-lib.exe` accepting `/NOLOGO /OUT:<foo.lib> <objs...>` and indexing LLVM `ThinLTO` bitcode.
    LlvmLib,
    /// Microsoft Visual C++ `lib.exe` accepting `/NOLOGO /OUT:<foo.lib> <objs...>` for native COFF objects.
    MsvcLibExe,
}

impl StaticArchiverFlavor {
    /// Returns the canonical token for `self`.
    ///
    /// # Returns
    /// Static archiver flavor token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::PosixAr => "posix_ar",
            Self::LlvmAr => "llvm_ar",
            Self::LlvmLib => "llvm_lib",
            Self::MsvcLibExe => "msvc_lib_exe",
        }
    }

    /// Parses a canonical token into a [`StaticArchiverFlavor`].
    ///
    /// # Arguments
    /// * `raw` - Archiver flavor token to decode.
    ///
    /// # Returns
    /// `Some(flavor)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "posix_ar" => Some(Self::PosixAr),
            "llvm_ar" => Some(Self::LlvmAr),
            "llvm_lib" => Some(Self::LlvmLib),
            "msvc_lib_exe" => Some(Self::MsvcLibExe),
            _ => None,
        }
    }
}

/// Executable or WebAssembly module linker flavor selected by `olang-driver`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NativeLinkerFlavor {
    /// Direct Apple `ld` invocation on Darwin Mach-O targets.
    MachODirectLd,
    /// POSIX `cc` / `clang` compiler-driver link invocation on ELF targets.
    PosixCcDriver,
    /// Direct LLVM `lld-link.exe` COFF/PE invocation supporting `ThinLTO`, `/OPT:REF`, `/OPT:ICF`, and `/DEBUG:GHASH`.
    LldLinkCoff,
    /// Direct Microsoft `link.exe` COFF/PE fallback invocation for non-LTO native COFF objects.
    MsvcLinkExe,
    /// Direct LLVM `wasm-ld` WebAssembly linker (`--lto-O3`, `--gc-sections`, `--stack-first`).
    WasmLd,
    /// LLVM/Rust `wasm-component-ld` WASI Preview 2 (`wasm32-wasip2`) Component Model linker.
    WasmComponentLd,
}

impl NativeLinkerFlavor {
    /// Returns the canonical token for `self`.
    ///
    /// # Returns
    /// Static linker flavor token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::MachODirectLd => "macho_direct_ld",
            Self::PosixCcDriver => "posix_cc_driver",
            Self::LldLinkCoff => "lld_link_coff",
            Self::MsvcLinkExe => "msvc_link_exe",
            Self::WasmLd => "wasm_ld",
            Self::WasmComponentLd => "wasm_component_ld",
        }
    }

    /// Parses a canonical token into a [`NativeLinkerFlavor`].
    ///
    /// # Arguments
    /// * `raw` - Linker flavor token to decode.
    ///
    /// # Returns
    /// `Some(flavor)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "macho_direct_ld" => Some(Self::MachODirectLd),
            "posix_cc_driver" => Some(Self::PosixCcDriver),
            "lld_link_coff" => Some(Self::LldLinkCoff),
            "msvc_link_exe" => Some(Self::MsvcLinkExe),
            "wasm_ld" => Some(Self::WasmLd),
            "wasm_component_ld" => Some(Self::WasmComponentLd),
            _ => None,
        }
    }
}

/// Target CPU microarchitecture and SIMD/atomic instruction-set tuning policy for LLVM 23 `TargetMachine`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum TargetCpuPolicy {
    /// Portable baseline architecture (`x86-64` SSE2 / generic `aarch64` / modern Wasm 3.0 baseline).
    #[default]
    GenericBaseline,
    /// `x86-64-v3` microarchitecture unlocking 256-bit `AVX2`, hardware `FMA3`, `BMI1`/`BMI2`, `LZCNT`, and `POPCNT`.
    X86_64V3Avx2Fma,
    /// Modern ARM64 baseline unlocking `NEON`, ARMv8.1 `LSE` single-instruction atomics, `RCPC`, and `DotProd`.
    Arm64NeonLse,
    /// WebAssembly `SIMD128` + `Tail-Call` + `Bulk-Memory` + `Native-EH` standard baseline.
    WasmSimd128TailCall,
    /// WebAssembly `Relaxed-SIMD` profile unlocking single-instruction `f64x2.relaxed_madd` FMA vectorization.
    WasmRelaxedSimd,
    /// Detect and target the running host CPU and feature flags (`LLVMGetHostCPUName` / `LLVMGetHostCPUFeatures`).
    HostNative,
    /// Explicit validated LLVM `-mcpu=<name>` target CPU identifier.
    ExplicitCpu(NonEmptyText),
}

impl TargetCpuPolicy {
    /// Returns a deterministic slug suitable for keying `Stdlib` object/bitcode cache directories.
    ///
    /// # Returns
    /// Cache-directory token identifying this CPU policy.
    #[must_use]
    pub fn cache_key_token(&self) -> &str {
        match self {
            Self::GenericBaseline => "generic",
            Self::X86_64V3Avx2Fma => "x86-64-v3",
            Self::Arm64NeonLse => "arm64-neon-lse",
            Self::WasmSimd128TailCall => "wasm-simd128-tailcall",
            Self::WasmRelaxedSimd => "wasm-relaxed-simd",
            Self::HostNative => "host-native",
            Self::ExplicitCpu(cpu) => cpu.as_str(),
        }
    }
}

/// Profile-Guided Optimization (`-fprofile-generate` / `-fprofile-use`) pipeline configuration.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub enum PgoMode {
    /// Standard compilation without PGO instrumentation or profile consumption.
    #[default]
    Disabled,
    /// Emit LLVM IR PGO counter instrumentation (`-fprofile-generate` or `-fprofile-generate=<dir>`).
    InstrumentGenerate(Option<PathBuf>),
    /// Consume a merged `.profdata` profile (`-fprofile-use=<path>`) for branch weights and hot inlining.
    ProfileUse(PathBuf),
}

/// Platform artifact file-extension and library-naming convention derived from [`ObjectContainerFormat`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ArtifactNamingConvention {
    /// POSIX Mach-O / ELF naming (`.o`, `.s`, `lib<name>.a`, `libolang_rt.a`, `a.out`).
    Posix,
    /// Windows MSVC PE/COFF naming (`.obj`, `.asm`, `<name>.lib`, `olang_rt.lib`, `a.exe`, `.pdb`).
    WindowsMsvc,
    /// WebAssembly naming (`.o`, `.s`, `lib<name>.a`, `libolang_rt.a`, `a.wasm`).
    Wasm,
}

impl ArtifactNamingConvention {
    /// Selects the canonical artifact naming convention for `fmt`.
    ///
    /// # Arguments
    /// * `fmt` - Target [`ObjectContainerFormat`].
    ///
    /// # Returns
    /// Matching [`ArtifactNamingConvention`] (`Wasm`, `WindowsMsvc`, or `Posix`).
    #[must_use]
    pub const fn for_object_format(fmt: ObjectContainerFormat) -> Self {
        match fmt {
            ObjectContainerFormat::MachO | ObjectContainerFormat::Elf => Self::Posix,
            ObjectContainerFormat::CoffPe => Self::WindowsMsvc,
            ObjectContainerFormat::Wasm => Self::Wasm,
        }
    }

    /// Returns the relocatable object file extension without a leading dot (`"o"` or `"obj"`).
    ///
    /// # Returns
    /// Object extension slice.
    #[must_use]
    pub const fn object_extension(self) -> &'static str {
        match self {
            Self::Posix | Self::Wasm => "o",
            Self::WindowsMsvc => "obj",
        }
    }

    /// Returns the textual assembly file extension without a leading dot (`"s"` or `"asm"`).
    ///
    /// # Returns
    /// Assembly extension slice.
    #[must_use]
    pub const fn assembly_extension(self) -> &'static str {
        match self {
            Self::Posix | Self::Wasm => "s",
            Self::WindowsMsvc => "asm",
        }
    }

    /// Returns the static library filename prefix (`"lib"` on POSIX/Wasm, `""` on Windows MSVC).
    ///
    /// # Returns
    /// Static library prefix slice.
    #[must_use]
    pub const fn static_lib_prefix(self) -> &'static str {
        match self {
            Self::Posix | Self::Wasm => "lib",
            Self::WindowsMsvc => "",
        }
    }

    /// Returns the static library extension without a leading dot (`"a"` or `"lib"`).
    ///
    /// # Returns
    /// Static library extension slice.
    #[must_use]
    pub const fn static_lib_extension(self) -> &'static str {
        match self {
            Self::Posix | Self::Wasm => "a",
            Self::WindowsMsvc => "lib",
        }
    }

    /// Returns the executable file extension without a leading dot (`""` on POSIX, `"exe"` on MSVC, `"wasm"` on Wasm).
    ///
    /// # Returns
    /// Executable extension slice.
    #[must_use]
    pub const fn executable_extension(self) -> &'static str {
        match self {
            Self::Posix => "",
            Self::WindowsMsvc => "exe",
            Self::Wasm => "wasm",
        }
    }

    /// Returns the default output executable filename when `-o` is omitted (`"a.out"`, `"a.exe"`, or `"a.wasm"`).
    ///
    /// # Returns
    /// Default output executable filename.
    #[must_use]
    pub const fn default_executable_name(self) -> &'static str {
        match self {
            Self::Posix => "a.out",
            Self::WindowsMsvc => "a.exe",
            Self::Wasm => "a.wasm",
        }
    }

    /// Returns the canonical `olang-rt` static runtime archive filename (`"libolang_rt.a"` or `"olang_rt.lib"`).
    ///
    /// # Returns
    /// Runtime static archive filename.
    #[must_use]
    pub const fn runtime_static_lib_filename(self) -> &'static str {
        match self {
            Self::Posix | Self::Wasm => "libolang_rt.a",
            Self::WindowsMsvc => "olang_rt.lib",
        }
    }

    /// Formats a static archive filename for `stem` (`"lib<stem>.a"` on POSIX/Wasm, `"<stem>.lib"` on Windows MSVC).
    ///
    /// # Arguments
    /// * `stem` - Base library stem without `lib` prefix or extension.
    ///
    /// # Returns
    /// Formatted static archive filename.
    #[must_use]
    pub fn format_static_lib_filename(self, stem: &str) -> String {
        format!(
            "{}{stem}.{}",
            self.static_lib_prefix(),
            self.static_lib_extension()
        )
    }

    /// Returns the canonical token for `self`.
    ///
    /// # Returns
    /// Static naming-convention token.
    #[must_use]
    pub const fn as_attr_str(self) -> &'static str {
        match self {
            Self::Posix => "posix",
            Self::WindowsMsvc => "windows_msvc",
            Self::Wasm => "wasm",
        }
    }

    /// Parses a canonical token into an [`ArtifactNamingConvention`].
    ///
    /// # Arguments
    /// * `raw` - Naming-convention token to decode.
    ///
    /// # Returns
    /// `Some(conv)` if `raw` matches a canonical token, or `None` otherwise.
    #[must_use]
    pub fn from_attr_str(raw: &str) -> Option<Self> {
        match raw {
            "posix" => Some(Self::Posix),
            "windows_msvc" => Some(Self::WindowsMsvc),
            "wasm" => Some(Self::Wasm),
            _ => None,
        }
    }
}

/// Separate-compilation artifact extension policy selecting standard OCaml extensions vs explicit `olang` extensions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ArtifactExtensionPolicy {
    /// Emit and prioritize standard OCaml extensions (`.cmi`, `.cmx`, `.cmxa`, `.cmxs`, `.cmt`, `.cmti`, `.cmo`, `.cma`).
    ///
    /// Required for drop-in `dune`, `opam`, `ocamlfind`, and `ocamlmklib` compatibility.
    #[default]
    StandardOcamlExtensions,
    /// Emit and prioritize explicit `olang`-prefixed extensions (`.ocmi`, `.ocmx`, `.ocmxa`, `.ocmt`, `.ocmo`).
    ExplicitOlangExtensions,
}

impl ArtifactExtensionPolicy {
    /// Returns the primary compiled module interface extension without leading dot (`"cmi"` or `"ocmi"`).
    ///
    /// # Returns
    /// Interface extension slice.
    #[must_use]
    pub const fn cmi_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cmi",
            Self::ExplicitOlangExtensions => "ocmi",
        }
    }

    /// Returns the primary cross-module native summary extension without leading dot (`"cmx"` or `"ocmx"`).
    ///
    /// # Returns
    /// Native unit summary extension slice.
    #[must_use]
    pub const fn cmx_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cmx",
            Self::ExplicitOlangExtensions => "ocmx",
        }
    }

    /// Returns the primary native library archive descriptor extension without leading dot (`"cmxa"` or `"ocmxa"`).
    ///
    /// # Returns
    /// Native archive manifest extension slice.
    #[must_use]
    pub const fn cmxa_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cmxa",
            Self::ExplicitOlangExtensions => "ocmxa",
        }
    }

    /// Returns the native shared plugin extension without leading dot (`"cmxs"`).
    ///
    /// # Returns
    /// Shared plugin extension slice (`"cmxs"`).
    #[must_use]
    pub const fn cmxs_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions | Self::ExplicitOlangExtensions => "cmxs",
        }
    }

    /// Returns the binary typed-tree implementation artifact extension without leading dot (`"cmt"` or `"ocmt"`).
    ///
    /// # Returns
    /// Typed implementation artifact extension slice.
    #[must_use]
    pub const fn cmt_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cmt",
            Self::ExplicitOlangExtensions => "ocmt",
        }
    }

    /// Returns the binary typed-tree interface artifact extension without leading dot (`"cmti"` or `"ocmti"`).
    ///
    /// # Returns
    /// Typed interface artifact extension slice.
    #[must_use]
    pub const fn cmti_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cmti",
            Self::ExplicitOlangExtensions => "ocmti",
        }
    }

    /// Returns the bytecode object extension without leading dot (`"cmo"` or `"ocmo"`).
    ///
    /// # Returns
    /// Bytecode unit extension slice.
    #[must_use]
    pub const fn cmo_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cmo",
            Self::ExplicitOlangExtensions => "ocmo",
        }
    }

    /// Returns the bytecode library archive extension without leading dot (`"cma"` or `"ocma"`).
    ///
    /// # Returns
    /// Bytecode archive extension slice.
    #[must_use]
    pub const fn cma_extension(self) -> &'static str {
        match self {
            Self::StandardOcamlExtensions => "cma",
            Self::ExplicitOlangExtensions => "ocma",
        }
    }

    /// Returns the ordered pair of interface extensions probed when resolving `-I` / `-H` imports.
    ///
    /// # Returns
    /// Two-element array of candidate extensions (`["cmi", "ocmi"]` or `["ocmi", "cmi"]`).
    #[must_use]
    pub const fn cmi_lookup_order(self) -> [&'static str; 2] {
        match self {
            Self::StandardOcamlExtensions => ["cmi", "ocmi"],
            Self::ExplicitOlangExtensions => ["ocmi", "cmi"],
        }
    }

    /// Returns the ordered pair of native cross-module summary extensions probed during optimization/linking.
    ///
    /// # Returns
    /// Two-element array of candidate extensions (`["cmx", "ocmx"]` or `["ocmx", "cmx"]`).
    #[must_use]
    pub const fn cmx_lookup_order(self) -> [&'static str; 2] {
        match self {
            Self::StandardOcamlExtensions => ["cmx", "ocmx"],
            Self::ExplicitOlangExtensions => ["ocmx", "cmx"],
        }
    }
}

/// Validated hierarchical module prefix supplied to `-for-pack <Prefix>` (e.g. `"Mylib"` or `"Outer.Inner"`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PackModulePrefix {
    /// Original `.`-separated capitalized module hierarchy (`"Outer.Inner"`).
    dotted: String,
    /// Double-underscore-mangled native symbol prefix (`"Outer__Inner"`).
    mangled: String,
}

impl PackModulePrefix {
    /// Validates a `.`-separated capitalized OCaml module prefix for `-for-pack`.
    ///
    /// # Arguments
    /// * `raw` - Candidate module pack prefix (e.g. `"Pack"` or `"Top.Sub"`).
    ///
    /// # Returns
    /// Validated [`PackModulePrefix`].
    ///
    /// # Errors
    /// Returns [`OlangError::InvalidDomainValue`] if `raw` is empty or any `.`-segment is not a valid [`UpperIdent`].
    pub fn new(raw: impl Into<String>) -> OlangResult<Self> {
        let s = raw.into();
        let mut mangled = String::new();
        for (idx, seg) in s.split('.').enumerate() {
            if UpperIdent::new(seg).is_err() {
                return Err(OlangError::InvalidDomainValue {
                    type_name: "PackModulePrefix",
                    rejected_value: s,
                    constraint: "pack prefix must consist of '.'-separated capitalized OCaml module names",
                });
            }
            if idx > 0 {
                mangled.push_str("__");
            }
            mangled.push_str(seg);
        }
        Ok(Self { dotted: s, mangled })
    }

    /// Borrows the `.`-separated module path prefix (e.g. `"Outer.Inner"`).
    ///
    /// # Returns
    /// Dotted prefix `&str`.
    #[must_use]
    pub fn as_dotted_str(&self) -> &str {
        &self.dotted
    }

    /// Borrows the `__`-joined symbol mangling prefix (e.g. `"Outer__Inner"`).
    ///
    /// # Returns
    /// Mangled symbol prefix `&str`.
    #[must_use]
    pub fn as_mangled_prefix(&self) -> &str {
        &self.mangled
    }

    /// Formats the packed compilation-unit symbol prefix for a child module `unit` (`"<Prefix>__<Unit>"`).
    ///
    /// # Arguments
    /// * `unit` - Capitalized child compilation unit name.
    ///
    /// # Returns
    /// Mangled packed unit identifier (e.g. `"Outer__Inner__Helper"`).
    #[must_use]
    pub fn qualify_unit(&self, unit: &UpperIdent) -> String {
        format!("{}__{}", self.mangled, unit.as_str())
    }
}
