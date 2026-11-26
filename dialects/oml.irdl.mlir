// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- oml.irdl.mlir - Low-Level OCaml 5 Runtime/GC MLIR Dialect -----===//
//
// Defines the Low-Level OCaml 5 MLIR dialect (`oml`), inspired by LLVM
// Flang's `FIR`. Models uniform 64-bit tagged immediate/block-pointer values,
// 64-bit GC headers, minor-heap bump allocation, `caml_modify` write barriers,
// STW safepoints, continuation fiber stack switching, and C FFI transitions.
//
//===----------------------------------------------------------------------===//

/// Low-Level OCaml 5 runtime, GC, and fiber ABI dialect lowered from `hloml`.
irdl.dialect @oml {
  /// Uniform 64-bit OCaml runtime word (LSB=1 tagged immediate or LSB=0 heap block pointer).
  irdl.type @value
  /// Packed 64-bit OCaml heap block header (`[wosize:54 | color:2 | tag:8]`).
  irdl.type @header
  /// Pointer to the executing domain's thread-local `caml_domain_state` structure.
  irdl.type @domain_state
  /// Continuation fiber stack descriptor managed by the OCaml 5 effect runtime.
  irdl.type @fiber
  /// Untraced raw C pointer used at `external` FFI boundaries.
  irdl.type @c_ptr

  /// Tags a 63-bit integer SSA value into `!oml.value` via `(x << 1) | 1`.
  irdl.operation @tag_int {
    %raw = irdl.any
    %v = irdl.base @oml::@value
    irdl.operands(untagged: %raw)
    irdl.results(tagged: %v)
  }

  /// Untags an immediate `!oml.value` into a signed integer via arithmetic `x >> 1`.
  irdl.operation @untag_int {
    %v = irdl.base @oml::@value
    %raw = irdl.any
    irdl.operands(tagged: %v)
    irdl.results(untagged: %raw)
  }

  /// Tests whether `!oml.value` has LSB equal to `1` (immediate integer/constant constructor).
  irdl.operation @is_immediate {
    %v = irdl.base @oml::@value
    %flag = irdl.any
    irdl.operands(val: %v)
    irdl.results(is_imm: %flag)
  }

  /// Tests whether `!oml.value` has LSB equal to `0` (heap-allocated block pointer).
  irdl.operation @is_block {
    %v = irdl.base @oml::@value
    %flag = irdl.any
    irdl.operands(val: %v)
    irdl.results(is_blk: %flag)
  }

  /// Packs word size, GC color bits, and 8-bit block tag into `!oml.header`.
  irdl.operation @make_header {
    %wo = irdl.any
    %tag = irdl.any
    %hdr = irdl.base @oml::@header
    irdl.operands(wosize: %wo, tag: %tag)
    irdl.results(header: %hdr)
  }

  /// Extracts the 8-bit block tag byte (`0..=255`) from a heap block's `!oml.header`.
  irdl.operation @header_tag {
    %v = irdl.base @oml::@value
    %tag = irdl.any
    irdl.operands(block: %v)
    irdl.results(tag_byte: %tag)
  }

  /// Extracts the 54-bit payload word count (`wosize`) from a heap block's `!oml.header`.
  irdl.operation @header_wosize {
    %v = irdl.base @oml::@value
    %wo = irdl.any
    irdl.operands(block: %v)
    irdl.results(wosize: %wo)
  }

  /// Bump-allocates a small heap block in the minor heap against `domain_state->young_ptr`.
  irdl.operation @alloc_small {
    %ds = irdl.base @oml::@domain_state
    %hdr = irdl.base @oml::@header
    %v = irdl.base @oml::@value
    irdl.operands(domain: %ds, header: %hdr)
    irdl.results(block: %v)
  }

  /// Allocates a large or shared block directly in the major heap (`caml_alloc_shr`).
  irdl.operation @alloc_shr {
    %ds = irdl.base @oml::@domain_state
    %hdr = irdl.base @oml::@header
    %v = irdl.base @oml::@value
    irdl.operands(domain: %ds, header: %hdr)
    irdl.results(block: %v)
  }

  /// Allocates an unboxed flat float array (`Double_array_tag = 254`).
  irdl.operation @alloc_double_array {
    %ds = irdl.base @oml::@domain_state
    %len = irdl.any
    %v = irdl.base @oml::@value
    irdl.operands(domain: %ds, count: %len)
    irdl.results(array_block: %v)
  }

  /// Boxes an `f64` scalar into a 1-word `Double_tag = 253` heap block.
  irdl.operation @box_float {
    %ds = irdl.base @oml::@domain_state
    %f = irdl.any
    %v = irdl.base @oml::@value
    irdl.operands(domain: %ds, raw_float: %f)
    irdl.results(boxed: %v)
  }

  /// Unboxes an `f64` scalar from a `Double_tag = 253` heap block.
  irdl.operation @unbox_float {
    %v = irdl.base @oml::@value
    %f = irdl.any
    irdl.operands(boxed: %v)
    irdl.results(raw_float: %f)
  }

  /// Loads word field `index` from a GC-managed `!oml.value` block.
  irdl.operation @load_field {
    %v = irdl.base @oml::@value
    %idx = irdl.any
    irdl.operands(block: %v, index: %idx)
    irdl.results(field_val: %v)
  }

  /// Performs an initializing store into a freshly allocated young block without a write barrier.
  irdl.operation @store_init {
    %blk = irdl.base @oml::@value
    %idx = irdl.any
    %val = irdl.base @oml::@value
    irdl.operands(block: %blk, index: %idx, value: %val)
    irdl.results()
  }

  /// Performs a generational GC write barrier store (`caml_modify`) on a mutable block field.
  irdl.operation @caml_modify {
    %ds = irdl.base @oml::@domain_state
    %blk = irdl.base @oml::@value
    %idx = irdl.any
    %val = irdl.base @oml::@value
    irdl.operands(domain: %ds, block: %blk, index: %idx, value: %val)
    irdl.results()
  }

  /// Checks `young_limit` to service minor GC or inter-domain stop-the-world interrupts.
  irdl.operation @poll_safepoint {
    %ds = irdl.base @oml::@domain_state
    irdl.operands(domain: %ds)
    irdl.results()
  }

  /// Allocates a new OCaml 5 continuation fiber stack descriptor (`caml_alloc_stack`).
  irdl.operation @alloc_fiber {
    %v = irdl.base @oml::@value
    %fib = irdl.base @oml::@fiber
    irdl.operands(ret_closure: %v, exn_closure: %v, eff_closure: %v)
    irdl.results(fiber: %fib)
  }

  /// Enters and executes `body_closure` on `fiber`'s stack (`caml_runstack`).
  irdl.operation @runstack {
    %fib = irdl.base @oml::@fiber
    %v = irdl.base @oml::@value
    irdl.operands(fiber: %fib, body_closure: %v, arg: %v)
    irdl.results(result: %v)
  }

  /// Suspends the active fiber stack and switches control to the parent handler (`caml_perform`).
  irdl.operation @perform_switch {
    %ds = irdl.base @oml::@domain_state
    %v = irdl.base @oml::@value
    irdl.operands(domain: %ds, effect_op: %v)
    irdl.results(resumed: %v)
  }

  /// Re-attaches and resumes a captured one-shot `!oml.fiber` stack (`caml_continuation_use` + switch).
  irdl.operation @resume_fiber {
    %fib = irdl.base @oml::@fiber
    %v = irdl.base @oml::@value
    irdl.operands(fiber: %fib, resume_fn: %v, resume_arg: %v)
    irdl.results(result: %v)
  }

  /// Unwinds a captured `!oml.fiber` stack by injecting an exception (`Effect.Deep.discontinue`).
  irdl.operation @discontinue_fiber {
    %fib = irdl.base @oml::@fiber
    %v = irdl.base @oml::@value
    irdl.operands(fiber: %fib, exn_val: %v)
    irdl.results(result: %v)
  }

  /// Forwards an unhandled effect from the current fiber to its enclosing parent fiber (`caml_reperform`).
  irdl.operation @reperform_unhandled {
    %fib = irdl.base @oml::@fiber
    %v = irdl.base @oml::@value
    irdl.operands(cont_fiber: %fib, effect_op: %v)
    irdl.results(resumed: %v)
  }

  /// Performs an acquire-ordered atomic word load on an `Atomic.t` heap block.
  irdl.operation @atomic_load_acq {
    %v = irdl.base @oml::@value
    irdl.operands(atomic_block: %v)
    irdl.results(loaded: %v)
  }

  /// Performs a release-ordered atomic word store with GC write-barrier coordination.
  irdl.operation @atomic_store_rel {
    %ds = irdl.base @oml::@domain_state
    %v = irdl.base @oml::@value
    irdl.operands(domain: %ds, atomic_block: %v, desired: %v)
    irdl.results()
  }

  /// Performs a sequentially consistent compare-and-swap on an `Atomic.t` field (`caml_atomic_cas`).
  irdl.operation @atomic_cas_seqcst {
    %ds = irdl.base @oml::@domain_state
    %v = irdl.base @oml::@value
    %ok = irdl.any
    irdl.operands(domain: %ds, atomic_block: %v, expected: %v, desired: %v)
    irdl.results(swapped: %ok)
  }

  /// Performs a sequentially consistent fetch-and-add on a tagged integer `Atomic.t`.
  irdl.operation @atomic_faa_seqcst {
    %v = irdl.base @oml::@value
    irdl.operands(atomic_block: %v, tagged_delta: %v)
    irdl.results(previous: %v)
  }

  /// Invokes a `[@@noalloc]` C `external` symbol directly without switching stacks or saving GC roots.
  irdl.operation @c_call_noalloc {
    %ptr = irdl.base @oml::@c_ptr
    %any = irdl.any
    %res = irdl.any
    irdl.operands(callee: %ptr, args: variadic %any)
    irdl.results(ret: %res)
  }

  /// Invokes an allocating C `external` symbol via `caml_c_call`, recording live GC root frame descriptors.
  irdl.operation @c_call_gc {
    %ds = irdl.base @oml::@domain_state
    %ptr = irdl.base @oml::@c_ptr
    %v = irdl.base @oml::@value
    irdl.operands(domain: %ds, callee: %ptr, args: variadic %v)
    irdl.results(ret: %v)
  }
}
