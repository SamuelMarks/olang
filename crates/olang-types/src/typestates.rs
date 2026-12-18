// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Zero-sized compile-time phantom typestate markers enforcing multi-stage lifecycle invariants.
//!
//! Covers `.cmi`/`.ocmi` v2 loading, concurrent Major GC cycles, cross-domain fiber migration,
//! and `Dynlink` shared-plugin verification.

/// `.cmi`/`.ocmi` v2 lifecycle state 1: unverified raw byte envelope read from disk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct RawCmiState;

/// `.cmi`/`.ocmi` v2 lifecycle state 2: magic header, schema version, and SHA-256 self-digest verified.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ChecksumVerifiedCmiState;

/// `.cmi`/`.ocmi` v2 lifecycle state 3: transitive `(ModuleName, Sha256Digest)` assumptions verified.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct AssumptionsVerifiedCmiState;

/// `.cmi`/`.ocmi` v2 lifecycle state 4: `SemSig` and `TypeArena` subgraph hydrated into active environment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HydratedCmiState;

/// Concurrent Major GC lifecycle state 1: no major cycle active (`MajorGcPhase::Idle`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MajorGcIdleState;

/// Concurrent Major GC lifecycle state 2: brief Mark-Init STW root snapshot active.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MajorGcRootSnapshotStwState;

/// Concurrent Major GC lifecycle state 3: mutator-interleaved concurrent mark with live Yuasa SATB barrier.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MajorGcConcurrentMarkSatbState;

/// Concurrent Major GC lifecycle state 4: brief Mark-Termination & `O(E)` ephemeron fixpoint STW.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MajorGcEphemeronRemarkStwState;

/// Concurrent Major GC lifecycle state 5: per-domain concurrent `BiBOP` bitmap sweep.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MajorGcConcurrentSweepState;

/// Concurrent Major GC lifecycle state 6: evacuating `BiBOP` slab compaction (`Gc.compact`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MajorGcEvacuatingCompactionState;

/// Continuation fiber lifecycle state 1: suspended one-shot continuation not yet claimed by a resumer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FiberUnclaimedState;

/// Continuation fiber lifecycle state 2: atomically claimed (`1`-shot CAS) and transferred to target domain.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FiberClaimedByTargetDomainState;

/// Continuation fiber lifecycle state 3: resumed with active `*mut CamlDomainState` refreshed from target TLS.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FiberDomainPtrRefreshedState;

/// `Dynlink` plugin lifecycle state 1: unverified filesystem path requested by `loadfile` / `loadfile_private`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PluginRawPathState;

/// `Dynlink` plugin lifecycle state 2: `@__olang_plugin_descriptor` policy flags and import SHA-256 digests verified.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PluginDigestsVerifiedState;

/// `Dynlink` plugin lifecycle state 3: stackmaps, `.eh_frame`/`.pdata`, backtrace tables, and roots registered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PluginSectionsRegisteredState;

/// `Dynlink` plugin lifecycle state 4: top-level OCaml module initializers executed to completion.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PluginInitializedState;
