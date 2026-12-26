// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! `FiberArchPort` contract and ELF, Mach-O 64, and PE/COFF `.debug_line` section readers.

use olang_error::{OlangError, OlangResult};
use std::collections::BTreeMap;
use std::sync::Mutex;

/// Identifier of an initialized fiber machine context managed by a [`FiberArchPort`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StackContextId(pub u64);

/// Entry callback signature executed when a newly initialized fiber stack context is first entered.
pub type FiberEntryFn = extern "C" fn(usize) -> !;

/// Hexagonal port abstracting architecture-specific fiber stack context setup and switching.
pub trait FiberArchPort: std::fmt::Debug + Send + Sync {
    /// Allocates an empty machine-context save slot representing an already-running caller stack.
    ///
    /// # Returns
    /// Fresh [`StackContextId`] suitable as the `from` argument of [`Self::switch_stacks`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if context slot creation fails.
    fn create_root_context(&self) -> OlangResult<StackContextId>;

    /// Initializes a fresh child stack context over `[stack_base, stack_base + stack_byte_len)`.
    ///
    /// # Arguments
    /// * `stack_base` - Low address of the allocated fiber stack buffer (`16`-byte aligned).
    /// * `stack_byte_len` - Capacity of the stack buffer in bytes (`>= 4096`).
    /// * `entry` - Non-returning `extern "C"` trampoline invoked with `arg` upon first switch.
    /// * `arg` - Opaque word delivered to `entry`.
    ///
    /// # Returns
    /// Initialized [`StackContextId`].
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `stack_base` is null/misaligned or `stack_byte_len < 4096`.
    fn init_stack_context(
        &self,
        stack_base: *mut u8,
        stack_byte_len: usize,
        entry: FiberEntryFn,
        arg: usize,
    ) -> OlangResult<StackContextId>;

    /// Saves callee-saved registers + `sp` into `from` and restores callee-saved registers + `sp` from `to`.
    ///
    /// # Arguments
    /// * `from` - Context slot receiving the suspended caller's machine state.
    /// * `to` - Context slot whose machine state is resumed.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `from`/`to` is unknown or `from == to`.
    ///
    /// # Safety
    /// Caller must ensure `from` and `to` refer to valid disjoint live stacks whose memory remains
    /// pinned while active.
    unsafe fn switch_stacks(&self, from: StackContextId, to: StackContextId) -> OlangResult<()>;

    /// Releases a [`StackContextId`] slot when its owning fiber finishes or is dropped.
    ///
    /// # Arguments
    /// * `ctx` - Context identifier to release.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ctx` is unknown.
    fn destroy_context(&self, ctx: StackContextId) -> OlangResult<()>;
}

/// Simulated context record inside [`SimulatedFiberArchPort`].
#[derive(Clone, Copy, Debug)]
struct SimulatedArchContext {
    /// Stack base address (`0` for root context).
    stack_base_addr: usize,
    /// Stack byte length (`0` for root context).
    stack_len: usize,
    /// Number of times execution switched into this context.
    enter_count: u64,
}

/// Interior state of [`SimulatedFiberArchPort`].
#[derive(Debug, Default)]
struct SimulatedFiberArchState {
    /// Monotonic context ID counter.
    next_id: u64,
    /// Registered context descriptors.
    contexts: BTreeMap<StackContextId, SimulatedArchContext>,
    /// Recorded `(from, to)` switch trace for deterministic unit assertions.
    switch_log: Vec<(StackContextId, StackContextId)>,
    /// One-shot fault flag failing the next context allocation.
    fail_next_alloc: bool,
    /// One-shot fault flag failing the next stack switch.
    fail_next_switch: bool,
}

/// Deterministic architecture-independent [`FiberArchPort`] fake for unit testing.
#[derive(Debug, Default)]
pub struct SimulatedFiberArchPort {
    /// Synchronized simulated context table.
    state: Mutex<SimulatedFiberArchState>,
}

impl SimulatedFiberArchPort {
    /// Creates an empty [`SimulatedFiberArchPort`].
    ///
    /// # Returns
    /// Fresh [`SimulatedFiberArchPort`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Injects a one-shot failure on the next [`FiberArchPort::create_root_context`] or
    /// [`FiberArchPort::init_stack_context`] call.
    pub fn inject_alloc_failure(&self) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .fail_next_alloc = true;
    }

    /// Injects a one-shot failure on the next [`FiberArchPort::switch_stacks`] call.
    pub fn inject_switch_failure(&self) {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .fail_next_switch = true;
    }

    /// Returns a snapshot of all recorded `(from, to)` context switches.
    ///
    /// # Returns
    /// Cloned switch history vector.
    #[must_use]
    pub fn switch_history(&self) -> Vec<(StackContextId, StackContextId)> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .switch_log
            .clone()
    }

    /// Queries the `(stack_base_addr, stack_len, enter_count)` metadata recorded for `ctx`.
    ///
    /// # Arguments
    /// * `ctx` - Context identifier to inspect.
    ///
    /// # Returns
    /// Tuple `(stack_base_addr, stack_len, enter_count)`.
    ///
    /// # Errors
    /// Returns [`OlangError::RuntimeFault`] if `ctx` is unknown.
    pub fn inspect_context(&self, ctx: StackContextId) -> OlangResult<(usize, usize, u64)> {
        let rec = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contexts
            .get(&ctx)
            .copied()
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!("unknown simulated fiber context {}", ctx.0),
            })?;
        Ok((rec.stack_base_addr, rec.stack_len, rec.enter_count))
    }
}

impl FiberArchPort for SimulatedFiberArchPort {
    fn create_root_context(&self) -> OlangResult<StackContextId> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.fail_next_alloc {
            guard.fail_next_alloc = false;
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: String::from("injected SimulatedFiberArchPort root context fault"),
            });
        }
        guard.next_id = guard.next_id.saturating_add(1);
        let id = StackContextId(guard.next_id);
        guard.contexts.insert(
            id,
            SimulatedArchContext {
                stack_base_addr: 0,
                stack_len: 0,
                enter_count: 1,
            },
        );
        drop(guard);
        Ok(id)
    }

    fn init_stack_context(
        &self,
        stack_base: *mut u8,
        stack_byte_len: usize,
        _entry: FiberEntryFn,
        _arg: usize,
    ) -> OlangResult<StackContextId> {
        if stack_base.is_null() || (stack_base.addr() & 15) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: String::from("fiber stack_base must be non-null and 16-byte aligned"),
            });
        }
        if stack_byte_len < crate::arch::MIN_FIBER_STACK_BYTES || (stack_byte_len & 15) != 0 {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!(
                    "fiber stack_byte_len {stack_byte_len} must be >= {} and 16-byte aligned",
                    crate::arch::MIN_FIBER_STACK_BYTES
                ),
            });
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.fail_next_alloc {
            guard.fail_next_alloc = false;
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: String::from("injected SimulatedFiberArchPort stack context fault"),
            });
        }
        guard.next_id = guard.next_id.saturating_add(1);
        let id = StackContextId(guard.next_id);
        guard.contexts.insert(
            id,
            SimulatedArchContext {
                stack_base_addr: stack_base.addr(),
                stack_len: stack_byte_len,
                enter_count: 0,
            },
        );
        drop(guard);
        Ok(id)
    }

    unsafe fn switch_stacks(&self, from: StackContextId, to: StackContextId) -> OlangResult<()> {
        if from == to {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!("cannot switch fiber stack context {} onto itself", from.0),
            });
        }
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.fail_next_switch {
            guard.fail_next_switch = false;
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: String::from("injected SimulatedFiberArchPort switch fault"),
            });
        }
        if !guard.contexts.contains_key(&from) {
            return Err(OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!("unknown source fiber context {}", from.0),
            });
        }
        let dst = guard
            .contexts
            .get_mut(&to)
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!("unknown target fiber context {}", to.0),
            })?;
        dst.enter_count = dst.enter_count.saturating_add(1);
        guard.switch_log.push((from, to));
        drop(guard);
        Ok(())
    }

    fn destroy_context(&self, ctx: StackContextId) -> OlangResult<()> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .contexts
            .remove(&ctx)
            .map(|_| ())
            .ok_or_else(|| OlangError::RuntimeFault {
                subsystem: "fiber-arch",
                reason: format!("unknown simulated fiber context {}", ctx.0),
            })
    }
}

/// Raw DWARF `.debug_line` (and optional v5 `.debug_line_str`) byte payload paired with its ASLR `vm_slide`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DwarfLineSectionPayload {
    /// Raw `.debug_line` / `__debug_line` section bytes.
    pub debug_line: Vec<u8>,
    /// Optional DWARF v5 `.debug_line_str` / `__debug_line_str` string-table bytes.
    pub debug_line_str: Vec<u8>,
    /// Signed ASLR virtual-memory slide added to unslid section PCs (`0` when unslid).
    pub vm_slide: i64,
}

/// Hexagonal port reading DWARF `.debug_line` tables for `Printexc` backtrace symbolization fallback.
pub trait DwarfReadPort: Send + Sync {
    /// Reads available DWARF `.debug_line` section payloads for the active executable and loaded plugins.
    ///
    /// # Returns
    /// Vector of [`DwarfLineSectionPayload`] records.
    fn read_debug_line_sections(&self) -> Vec<DwarfLineSectionPayload>;
}

/// 32-byte Microsoft MSF v7.00 `.pdb` superblock signature (`"Microsoft C/C++ MSF 7.00\r\n\x1aDS\0\0\0"`).
pub const MSF7_PDB_MAGIC: &[u8; 32] = b"Microsoft C/C++ MSF 7.00\r\n\x1aDS\0\0\0";

/// Default preferred `OptionalHeader.ImageBase` (`0x1_4000_0000`) of 64-bit Windows PE32+ executables.
const PE64_DEFAULT_BASE: u64 = 0x0001_4000_0000;

/// Extracts `.debug_line` (or MSF v7.00 `.pdb` `CodeView` payload) and optional `.debug_line_str`
/// sections from an ELF64, Mach-O 64, PE32+, or MSF v7.00 `.pdb` file buffer.
///
/// # Arguments
/// * `image_bytes` - Raw executable, object, dSYM, `.pdb`, or shared-library file bytes.
/// * `vm_slide` - Signed ASLR virtual-memory slide associated with the loaded image.
///
/// # Returns
/// `Some(DwarfLineSectionPayload)` when a non-empty `.debug_line` / `__debug_line` / `.pdb` payload is found, else `None`.
#[must_use]
pub fn extract_debug_line_sections_from_image_bytes(
    image_bytes: &[u8],
    vm_slide: i64,
) -> Option<DwarfLineSectionPayload> {
    if image_bytes.starts_with(MSF7_PDB_MAGIC) {
        return (image_bytes.len() >= 56).then(|| DwarfLineSectionPayload {
            debug_line: image_bytes.to_vec(),
            debug_line_str: Vec::new(),
            vm_slide,
        });
    }
    if image_bytes.starts_with(b"\x7FELF\x02") {
        return extract_elf64_debug_line_sections(image_bytes, vm_slide);
    }
    if image_bytes
        .first_chunk::<4>()
        .is_some_and(|m| u32::from_le_bytes(*m) == 0xFEED_FACF)
    {
        return extract_macho64_debug_line_sections(image_bytes, vm_slide);
    }
    if image_bytes.starts_with(b"MZ") {
        return extract_pe_debug_line_sections(image_bytes, vm_slide);
    }
    None
}

/// Reads a little-endian `u16` from `buf` at `off` (defaulting to `0` when out of bounds).
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `off` - Byte offset.
///
/// # Returns
/// Decoded little-endian `u16`.
fn dwarf_le_u16(buf: &[u8], off: usize) -> u16 {
    buf.get(off..off.saturating_add(2))
        .and_then(<[u8]>::first_chunk::<2>)
        .copied()
        .map_or(0, u16::from_le_bytes)
}

/// Reads a little-endian `u32` from `buf` at `off` (defaulting to `0` when out of bounds).
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `off` - Byte offset.
///
/// # Returns
/// Decoded little-endian `u32`.
fn dwarf_le_u32(buf: &[u8], off: usize) -> u32 {
    buf.get(off..off.saturating_add(4))
        .and_then(<[u8]>::first_chunk::<4>)
        .copied()
        .map_or(0, u32::from_le_bytes)
}

/// Reads a little-endian `u64` from `buf` at `off` (defaulting to `0` when out of bounds).
///
/// # Arguments
/// * `buf` - Source byte slice.
/// * `off` - Byte offset.
///
/// # Returns
/// Decoded little-endian `u64`.
fn dwarf_le_u64(buf: &[u8], off: usize) -> u64 {
    buf.get(off..off.saturating_add(8))
        .and_then(<[u8]>::first_chunk::<8>)
        .copied()
        .map_or(0, u64::from_le_bytes)
}

/// Extracts `.debug_line` and `.debug_line_str` from a 64-bit little-endian or big-endian ELF image buffer.
///
/// # Arguments
/// * `bytes` - Raw ELF64 file bytes (`EI_DATA == 1` little-endian or `EI_DATA == 2` big-endian `s390x`).
/// * `vm_slide` - Signed ASLR VM slide.
///
/// # Returns
/// `Some(DwarfLineSectionPayload)` if `.debug_line` is present and non-empty, else `None`.
fn extract_elf64_debug_line_sections(
    bytes: &[u8],
    vm_slide: i64,
) -> Option<DwarfLineSectionPayload> {
    let hdr = bytes.first_chunk::<64>()?;
    let is_be = match hdr.get(5).copied() {
        Some(1) => false,
        Some(2) => true,
        _ => return None,
    };
    let rd_u16 = |b: &[u8], o: usize| -> u16 {
        let v = dwarf_le_u16(b, o);
        if is_be { v.swap_bytes() } else { v }
    };
    let rd_u32 = |b: &[u8], o: usize| -> u32 {
        let v = dwarf_le_u32(b, o);
        if is_be { v.swap_bytes() } else { v }
    };
    let rd_u64 = |b: &[u8], o: usize| -> u64 {
        let v = dwarf_le_u64(b, o);
        if is_be { v.swap_bytes() } else { v }
    };
    let shoff = usize::try_from(rd_u64(hdr, 40)).unwrap_or(usize::MAX);
    let shentsize = usize::from(rd_u16(hdr, 58));
    let shnum = usize::from(rd_u16(hdr, 60));
    let shstrndx = usize::from(rd_u16(hdr, 62));
    if shentsize < 64 || shnum == 0 || shstrndx >= shnum {
        return None;
    }
    let str_hdr_off = shoff.saturating_add(shstrndx.saturating_mul(shentsize));
    let str_hdr = bytes.get(str_hdr_off..str_hdr_off.saturating_add(64))?;
    let str_off = usize::try_from(rd_u64(str_hdr, 24)).unwrap_or(usize::MAX);
    let str_sz = usize::try_from(rd_u64(str_hdr, 32)).unwrap_or(usize::MAX);
    let shstrtab = bytes.get(str_off..str_off.saturating_add(str_sz))?;
    let mut debug_line = Vec::new();
    let mut debug_line_str = Vec::new();
    for idx in 0..shnum {
        let off = shoff.saturating_add(idx.saturating_mul(shentsize));
        let sh = bytes.get(off..off.saturating_add(64))?;
        let name_off = usize::try_from(rd_u32(sh, 0)).unwrap_or(usize::MAX);
        let tail = shstrtab.get(name_off..).unwrap_or(&[]);
        let nul = tail.iter().position(|&b| b == 0).unwrap_or(0);
        let name = tail.get(..nul).unwrap_or(&[]);
        let sec_off = usize::try_from(rd_u64(sh, 24)).unwrap_or(usize::MAX);
        let sec_sz = usize::try_from(rd_u64(sh, 32)).unwrap_or(0);
        if sec_sz > 0
            && let Some(data) = bytes.get(sec_off..sec_off.saturating_add(sec_sz))
        {
            if name == b".debug_line" {
                debug_line = data.to_vec();
            } else if name == b".debug_line_str" {
                debug_line_str = data.to_vec();
            }
        }
    }
    (!debug_line.is_empty()).then_some(DwarfLineSectionPayload {
        debug_line,
        debug_line_str,
        vm_slide,
    })
}

/// Extracts `__debug_line` and `__debug_line_str` from a 64-bit Mach-O binary or `.dSYM` DWARF file buffer.
///
/// # Arguments
/// * `bytes` - Raw Mach-O 64 file bytes.
/// * `vm_slide` - Signed ASLR VM slide.
///
/// # Returns
/// `Some(DwarfLineSectionPayload)` if `__debug_line` is present and non-empty, else `None`.
fn extract_macho64_debug_line_sections(
    bytes: &[u8],
    vm_slide: i64,
) -> Option<DwarfLineSectionPayload> {
    let hdr = bytes.first_chunk::<32>()?;
    let ncmds = usize::try_from(dwarf_le_u32(hdr, 16)).unwrap_or(0);
    let sizeofcmds = usize::try_from(dwarf_le_u32(hdr, 20)).unwrap_or(0);
    let cmds_end = 32_usize.saturating_add(sizeofcmds).min(bytes.len());
    let mut off = 32_usize;
    let mut debug_line = Vec::new();
    let mut debug_line_str = Vec::new();
    for _ in 0..ncmds {
        let ch = bytes.get(off..cmds_end)?.first_chunk::<8>()?;
        let cmd = dwarf_le_u32(ch, 0);
        let cmdsize = usize::try_from(dwarf_le_u32(ch, 4)).unwrap_or(0);
        if cmdsize < 8 {
            return None;
        }
        let next_off = off.saturating_add(cmdsize);
        if cmd == 0x19
            && let Some(seg) = bytes.get(off..next_off)
        {
            let nsects = usize::try_from(dwarf_le_u32(seg, 64)).unwrap_or(0);
            if let Some(sbytes) = seg.get(72..72_usize.saturating_add(nsects.saturating_mul(80))) {
                for sh in sbytes.as_chunks::<80>().0 {
                    let sname = sh.get(..16).unwrap_or(&[]);
                    let sz = usize::try_from(dwarf_le_u64(sh, 40)).unwrap_or(0);
                    let foff = usize::try_from(dwarf_le_u32(sh, 48)).unwrap_or(0);
                    if sz > 0
                        && let Some(data) = bytes.get(foff..foff.saturating_add(sz))
                    {
                        if sname == b"__debug_line\0\0\0\0" {
                            debug_line = data.to_vec();
                        } else if sname == b"__debug_line_str" {
                            debug_line_str = data.to_vec();
                        }
                    }
                }
            }
        }
        off = next_off;
    }
    (!debug_line.is_empty()).then_some(DwarfLineSectionPayload {
        debug_line,
        debug_line_str,
        vm_slide,
    })
}

/// Resolves an 8-byte COFF section header name (`short_nm`) against the COFF string table when prefixed with `'/'`.
///
/// # Arguments
/// * `bytes` - Full PE/COFF file byte slice.
/// * `short_nm` - Trimmed 0..=8 byte section name field.
/// * `sym_off` - COFF `PointerToSymbolTable` (`0` disables string-table resolution).
/// * `strtab_base` - Byte offset of the COFF string table inside `bytes`.
///
/// # Returns
/// Resolved section name byte slice.
fn resolve_coff_section_name<'a>(
    bytes: &'a [u8],
    short_nm: &'a [u8],
    sym_off: usize,
    strtab_base: usize,
) -> &'a [u8] {
    if sym_off == 0 {
        return short_nm;
    }
    let Some((&b'/', digits)) = short_nm.split_first() else {
        return short_nm;
    };
    let Some(soff) = core::str::from_utf8(digits)
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
    else {
        return short_nm;
    };
    let Some(tail) = bytes.get(strtab_base.saturating_add(soff)..) else {
        return short_nm;
    };
    let nul = tail.iter().position(|&b| b == 0).unwrap_or(tail.len());
    tail.get(..nul).unwrap_or(short_nm)
}

/// Extracts `.debug_line` (or `/<off>` COFF long name) and `.debug_line_str` from a PE32+/COFF file buffer.
///
/// # Arguments
/// * `bytes` - Raw PE32+ file bytes.
/// * `vm_slide` - Signed ASLR VM slide.
///
/// # Returns
/// `Some(DwarfLineSectionPayload)` if `.debug_line` is present and non-empty, else `None`.
fn extract_pe_debug_line_sections(bytes: &[u8], vm_slide: i64) -> Option<DwarfLineSectionPayload> {
    if bytes.len() < 64 {
        return None;
    }
    let lfanew = usize::try_from(dwarf_le_u32(bytes, 60)).unwrap_or(usize::MAX);
    if bytes.get(lfanew..lfanew.saturating_add(4)) != Some(b"PE\0\0") {
        return None;
    }
    let coff = bytes.get(lfanew.saturating_add(4)..lfanew.saturating_add(24))?;
    let nsects = usize::from(dwarf_le_u16(coff, 2));
    let sym_off = usize::try_from(dwarf_le_u32(coff, 8)).unwrap_or(0);
    let nsyms = usize::try_from(dwarf_le_u32(coff, 12)).unwrap_or(0);
    let opt_sz = usize::from(dwarf_le_u16(coff, 16));
    let sec_base = lfanew.saturating_add(24).saturating_add(opt_sz);
    let sec_bytes = bytes.get(sec_base..sec_base.saturating_add(nsects.saturating_mul(40)))?;
    let strtab_base = sym_off.saturating_add(nsyms.saturating_mul(18));
    let mut debug_line = Vec::new();
    let mut debug_line_str = Vec::new();
    for sh in sec_bytes.as_chunks::<40>().0 {
        let raw_nm = sh.get(..8).unwrap_or(&[]);
        let nm_end = raw_nm.iter().position(|&b| b == 0).unwrap_or(8);
        let short_nm = raw_nm.get(..nm_end).unwrap_or(&[]);
        let resolved = resolve_coff_section_name(bytes, short_nm, sym_off, strtab_base);
        let vsz = usize::try_from(dwarf_le_u32(sh, 8)).unwrap_or(0);
        let rsz = usize::try_from(dwarf_le_u32(sh, 16)).unwrap_or(0);
        let roff = usize::try_from(dwarf_le_u32(sh, 20)).unwrap_or(0);
        let take_len = if vsz > 0 && vsz < rsz { vsz } else { rsz };
        if take_len > 0
            && let Some(data) = bytes.get(roff..roff.saturating_add(take_len))
        {
            if resolved == b".debug_line" || resolved == b".debug_l" {
                debug_line = data.to_vec();
            } else if resolved == b".debug_line_str" {
                debug_line_str = data.to_vec();
            }
        }
    }
    (!debug_line.is_empty()).then_some(DwarfLineSectionPayload {
        debug_line,
        debug_line_str,
        vm_slide,
    })
}

/// Production [`DwarfReadPort`] reading `.debug_line` from the active executable and registered `Dynlink` plugins.
#[derive(Debug, Default)]
pub struct HostDwarfReadPort {
    /// Additional `(file_path, vm_slide)` shared-plugin images registered on `Dynlink` load.
    extra_images: Mutex<Vec<(std::path::PathBuf, i64)>>,
}

impl HostDwarfReadPort {
    /// Creates a new [`HostDwarfReadPort`].
    ///
    /// # Returns
    /// Fresh [`HostDwarfReadPort`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            extra_images: Mutex::new(Vec::new()),
        }
    }

    /// Registers an additional shared-plugin or companion DWARF file path and ASLR `vm_slide`.
    ///
    /// # Arguments
    /// * `path` - Filesystem path of the plugin or DWARF object.
    /// * `vm_slide` - Signed ASLR virtual-memory slide of the loaded image.
    pub fn register_image_path(&self, path: std::path::PathBuf, vm_slide: i64) {
        self.extra_images
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((path, vm_slide));
    }
}

/// Derives the macOS `.dSYM/Contents/Resources/DWARF/<name>` companion DWARF path for `exe_path`.
///
/// # Arguments
/// * `exe_path` - Linked executable path.
///
/// # Returns
/// `Some(dsym_dwarf_path)` when `exe_path` has a non-empty filename component, else `None`.
#[must_use]
pub fn macos_dsym_dwarf_path(exe_path: &std::path::Path) -> Option<std::path::PathBuf> {
    let fname = exe_path.file_name()?;
    let mut bundle = exe_path.as_os_str().to_os_string();
    bundle.push(".dSYM");
    Some(
        std::path::PathBuf::from(bundle)
            .join("Contents")
            .join("Resources")
            .join("DWARF")
            .join(fname),
    )
}

/// Derives the Windows `<stem>.pdb` companion PDB path for `exe_path`.
///
/// # Arguments
/// * `exe_path` - Linked PE executable or DLL path.
///
/// # Returns
/// `Some(pdb_path)` when `exe_path` has a non-empty filename component, else `None`.
#[must_use]
pub fn windows_pdb_companion_path(exe_path: &std::path::Path) -> Option<std::path::PathBuf> {
    let _fname = exe_path.file_name()?;
    Some(exe_path.with_extension("pdb"))
}

/// Extracts `(preferred_image_base, pdb_file_path)` from a PE32/PE32+ binary's `IMAGE_DEBUG_TYPE_CODEVIEW`
/// (`"RSDS"`) debug directory entry.
///
/// # Arguments
/// * `bytes` - Raw PE32 or PE32+ executable/DLL file bytes.
///
/// # Returns
/// `Some((preferred_image_base, rsds_pdb_path))` when a valid `"RSDS"` `CodeView` record is present, else `None`.
#[must_use]
pub fn extract_pe_codeview_pdb_target(bytes: &[u8]) -> Option<(u64, std::path::PathBuf)> {
    if !bytes.starts_with(b"MZ") || bytes.len() < 64 {
        return None;
    }
    let lfanew = usize::try_from(dwarf_le_u32(bytes, 60)).unwrap_or(usize::MAX);
    if bytes.get(lfanew..lfanew.saturating_add(4)) != Some(b"PE\0\0") {
        return None;
    }
    let coff = bytes.get(lfanew.saturating_add(4)..lfanew.saturating_add(24))?;
    let nsects = usize::from(dwarf_le_u16(coff, 2));
    let opt_sz = usize::from(dwarf_le_u16(coff, 16));
    let opt_base = lfanew.saturating_add(24);
    let opt = bytes.get(opt_base..opt_base.saturating_add(opt_sz))?;
    let (pref_base, rva_cnt_off, dbg_dir_off) = match dwarf_le_u16(opt, 0) {
        0x020B => (dwarf_le_u64(opt, 24), 108_usize, 160_usize),
        0x010B => (u64::from(dwarf_le_u32(opt, 28)), 92_usize, 144_usize),
        _ => return None,
    };
    if opt.len() < dbg_dir_off.saturating_add(8) || dwarf_le_u32(opt, rva_cnt_off) < 7 {
        return None;
    }
    let dbg_rva = dwarf_le_u32(opt, dbg_dir_off);
    let dbg_sz = usize::try_from(dwarf_le_u32(opt, dbg_dir_off.saturating_add(4))).unwrap_or(0);
    if dbg_rva == 0 || dbg_sz < 28 {
        return None;
    }
    let sec_base = opt_base.saturating_add(opt_sz);
    let sec_bytes = bytes.get(sec_base..sec_base.saturating_add(nsects.saturating_mul(40)))?;
    let dbg_file_off = sec_bytes.as_chunks::<40>().0.iter().find_map(|sh| {
        let vsz = dwarf_le_u32(sh, 8);
        let va = dwarf_le_u32(sh, 12);
        let rsz = dwarf_le_u32(sh, 16);
        let roff = dwarf_le_u32(sh, 20);
        let span = vsz.max(rsz);
        (dbg_rva >= va && dbg_rva < va.saturating_add(span))
            .then(|| usize::try_from(roff.saturating_add(dbg_rva.saturating_sub(va))).unwrap_or(0))
    })?;
    let dir_slice = bytes.get(dbg_file_off..dbg_file_off.saturating_add(dbg_sz))?;
    for entry in dir_slice.as_chunks::<28>().0 {
        let dtype = dwarf_le_u32(entry, 12);
        let dsz = usize::try_from(dwarf_le_u32(entry, 16)).unwrap_or(0);
        let ptr_raw = usize::try_from(dwarf_le_u32(entry, 24)).unwrap_or(usize::MAX);
        if dtype == 2
            && dsz >= 25
            && let Some(cv) = bytes.get(ptr_raw..ptr_raw.saturating_add(dsz))
            && cv.starts_with(b"RSDS")
        {
            let path_tail = cv.get(24..).unwrap_or(&[]);
            let nul = path_tail
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(path_tail.len());
            let path_str = core::str::from_utf8(path_tail.get(..nul).unwrap_or(&[])).ok()?;
            if !path_str.is_empty() {
                return Some((pref_base, std::path::PathBuf::from(path_str)));
            }
        }
    }
    None
}

/// Resolves and loads the companion MSF v7.00 `.pdb` payload for a PE32/PE32+ image (`exe_path`, `pe_bytes`),
/// adjusting `slide` whenever `OptionalHeader.ImageBase` differs from `0x1_4000_0000` (e.g. `Dynlink` DLLs).
///
/// # Arguments
/// * `exe_path` - Filesystem path of the PE executable or DLL.
/// * `pe_bytes` - Raw file bytes of `exe_path`.
/// * `slide` - Runtime ASLR slide (`runtime_base - preferred_image_base`).
///
/// # Returns
/// `Some(DwarfLineSectionPayload)` wrapping the MSF v7.00 `.pdb` bytes when found, else `None`.
#[must_use]
pub fn resolve_pe_companion_pdb_payload(
    exe_path: &std::path::Path,
    pe_bytes: &[u8],
    slide: i64,
) -> Option<DwarfLineSectionPayload> {
    let rsds_opt = extract_pe_codeview_pdb_target(pe_bytes);
    let pref_base = rsds_opt.as_ref().map_or(PE64_DEFAULT_BASE, |p| p.0);
    let base_delta = pref_base.wrapping_sub(PE64_DEFAULT_BASE).cast_signed();
    let adjusted_slide = base_delta.wrapping_add(slide);

    let mut pdb_candidates = Vec::with_capacity(3);
    if let Some((_, rsds_path)) = rsds_opt {
        if rsds_path.is_relative()
            && let Some(exe_dir) = exe_path.parent().filter(|p| !p.as_os_str().is_empty())
        {
            pdb_candidates.push(exe_dir.join(&rsds_path));
        }
        pdb_candidates.push(rsds_path);
    }
    if let Some(fallback_pdb) = windows_pdb_companion_path(exe_path) {
        pdb_candidates.push(fallback_pdb);
    }
    pdb_candidates.into_iter().find_map(|cand| {
        let pdb_bytes = std::fs::read(cand).ok()?;
        extract_debug_line_sections_from_image_bytes(&pdb_bytes, adjusted_slide)
    })
}

/// Appends the current host executable and its companion macOS `.dSYM` DWARF path onto `candidates`.
///
/// # Arguments
/// * `candidates` - Destination `(image_path, vm_slide)` candidate buffer.
/// * `current_exe_opt` - Optional resolved current executable path (`std::env::current_exe().ok()`).
/// * `exe_slide` - Signed ASLR virtual-memory slide of the current executable image.
pub fn push_host_executable_dwarf_candidates(
    candidates: &mut Vec<(std::path::PathBuf, i64)>,
    current_exe_opt: Option<std::path::PathBuf>,
    exe_slide: i64,
) {
    if let Some(exe_path) = current_exe_opt {
        if let Some(dsym_path) = macos_dsym_dwarf_path(&exe_path) {
            candidates.push((dsym_path, exe_slide));
        }
        candidates.push((exe_path, exe_slide));
    }
}

impl DwarfReadPort for HostDwarfReadPort {
    fn read_debug_line_sections(&self) -> Vec<DwarfLineSectionPayload> {
        let mut candidates = Vec::new();
        #[cfg(not(target_family = "wasm"))]
        {
            /// Read-only anchor inside the current executable/shared object for `dladdr` ASLR slide lookup.
            static SELF_IMAGE_ANCHOR: u8 = 0;
            let probe_addr = std::ptr::from_ref(&SELF_IMAGE_ANCHOR).addr();
            let (exe_slide, _) = crate::frametable::query_host_image_slide_for_addr(probe_addr);
            push_host_executable_dwarf_candidates(
                &mut candidates,
                std::env::current_exe().ok(),
                exe_slide,
            );
        }
        candidates.extend(
            self.extra_images
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .iter()
                .cloned(),
        );
        let mut out = Vec::new();
        for (path, slide) in candidates {
            if let Ok(bytes) = std::fs::read(&path) {
                if let Some(payload) = extract_debug_line_sections_from_image_bytes(&bytes, slide) {
                    out.push(payload);
                }
                if bytes.starts_with(b"MZ")
                    && let Some(pdb_payload) =
                        resolve_pe_companion_pdb_payload(&path, &bytes, slide)
                {
                    out.push(pdb_payload);
                }
            }
        }
        out
    }
}

/// Deterministic in-memory [`DwarfReadPort`] double for unit testing DWARF v4/v5 `.debug_line` symbolization.
#[derive(Debug, Default)]
pub struct SimulatedDwarfReadPort {
    /// Configured `.debug_line` payloads returned verbatim by [`DwarfReadPort::read_debug_line_sections`].
    payloads: Mutex<Vec<DwarfLineSectionPayload>>,
}

impl SimulatedDwarfReadPort {
    /// Creates an empty [`SimulatedDwarfReadPort`].
    ///
    /// # Returns
    /// Fresh [`SimulatedDwarfReadPort`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            payloads: Mutex::new(Vec::new()),
        }
    }

    /// Appends a [`DwarfLineSectionPayload`] to this test double.
    ///
    /// # Arguments
    /// * `payload` - Synthetic `.debug_line` payload and `vm_slide`.
    pub fn push_payload(&self, payload: DwarfLineSectionPayload) {
        self.payloads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(payload);
    }
}

impl DwarfReadPort for SimulatedDwarfReadPort {
    fn read_debug_line_sections(&self) -> Vec<DwarfLineSectionPayload> {
        self.payloads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}
