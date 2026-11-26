// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===--- hloml.irdl.mlir - High-Level OCaml 5 MLIR Dialect ------------===//
//
// Defines the High-Level OCaml 5 MLIR dialect (`hloml`), inspired by LLVM
// Flang's `HLFIR`. Preserves OCaml 5 algebraic data types, closures, functors,
// objects, deep/shallow effect handlers, and multicore domain operations.
//
//===----------------------------------------------------------------------===//

/// High-Level OCaml 5 MLIR dialect preserving source-level operational semantics.
irdl.dialect @hloml {
  /// OCaml `unit` singleton type.
  irdl.type @unit
  /// OCaml `bool` immediate boolean type.
  irdl.type @bool
  /// OCaml `char` 8-bit character type.
  irdl.type @char
  /// OCaml 63-bit signed tagged `int` type.
  irdl.type @int
  /// OCaml boxed 32-bit `int32` type.
  irdl.type @int32
  /// OCaml boxed 64-bit `int64` type.
  irdl.type @int64
  /// OCaml word-sized boxed `nativeint` type.
  irdl.type @nativeint
  /// OCaml IEEE-754 64-bit `float` type.
  irdl.type @float
  /// OCaml immutable `string` type.
  irdl.type @string
  /// OCaml mutable `bytes` buffer type.
  irdl.type @bytes

  /// Fixed-arity OCaml product tuple type.
  irdl.type @tuple
  /// Named-field OCaml record type (immutable or mutable fields).
  irdl.type @record
  /// Algebraic data type (sum/variant or GADT) value type.
  irdl.type @adt
  /// Structural polymorphic variant row value type.
  irdl.type @poly_var
  /// Polymorphic mutable OCaml `'a array` type.
  irdl.type @array
  /// Specialized unboxed flat `floatarray` type.
  irdl.type @float_array

  /// First-class curried or tupled OCaml closure value type.
  irdl.type @closure
  /// Packed OCaml module structure or functor value type.
  irdl.type @module
  /// Caml structural/class object value type with method table.
  irdl.type @object
  /// Deferred `'a Lazy.t` thunk value type.
  irdl.type @lazy

  /// Extensible OCaml 5 `'a Effect.t` operation descriptor type.
  irdl.type @effect
  /// One-shot deep delimited continuation `('a, 'b) Effect.Deep.continuation`.
  irdl.type @cont_deep
  /// One-shot shallow delimited continuation `('a, 'b) Effect.Shallow.continuation`.
  irdl.type @cont_shallow
  /// Multicore `'a Domain.t` handle type.
  irdl.type @domain
  /// Sequentially consistent `'a Atomic.t` mutable cell type.
  irdl.type @atomic
  /// Domain-local storage `'a Domain.DLS.key` handle type.
  irdl.type @dls_key

  /// Materializes the OCaml `()` unit constant.
  irdl.operation @const_unit {
    %u = irdl.base @hloml::@unit
    irdl.results(res: %u)
  }

  /// Materializes an OCaml `bool` constant from an `i1` value.
  irdl.operation @const_bool {
    %raw = irdl.any
    %b = irdl.base @hloml::@bool
    irdl.operands(flag: %raw)
    irdl.results(res: %b)
  }

  /// Materializes a 63-bit OCaml `int` from an integer SSA operand.
  irdl.operation @const_int {
    %raw = irdl.any
    %i = irdl.base @hloml::@int
    irdl.operands(val: %raw)
    irdl.results(res: %i)
  }

  /// Materializes an OCaml `float` from an `f64` SSA operand.
  irdl.operation @const_float {
    %raw = irdl.any
    %f = irdl.base @hloml::@float
    irdl.operands(val: %raw)
    irdl.results(res: %f)
  }

  /// Materializes an immutable OCaml `string` literal value.
  irdl.operation @const_string {
    %s = irdl.base @hloml::@string
    irdl.results(res: %s)
  }

  /// Wrapping 63-bit OCaml integer addition (`+`).
  irdl.operation @int_add {
    %i = irdl.base @hloml::@int
    irdl.operands(lhs: %i, rhs: %i)
    irdl.results(res: %i)
  }

  /// Wrapping 63-bit OCaml integer subtraction (`-`).
  irdl.operation @int_sub {
    %i = irdl.base @hloml::@int
    irdl.operands(lhs: %i, rhs: %i)
    irdl.results(res: %i)
  }

  /// Wrapping 63-bit OCaml integer multiplication (`*`).
  irdl.operation @int_mul {
    %i = irdl.base @hloml::@int
    irdl.operands(lhs: %i, rhs: %i)
    irdl.results(res: %i)
  }

  /// Checked 63-bit OCaml integer division (`/`, raises `Division_by_zero` on zero).
  irdl.operation @int_div {
    %i = irdl.base @hloml::@int
    irdl.operands(lhs: %i, rhs: %i)
    irdl.results(res: %i)
  }

  /// Checked 63-bit OCaml integer remainder (`mod`, raises `Division_by_zero` on zero).
  irdl.operation @int_rem {
    %i = irdl.base @hloml::@int
    irdl.operands(lhs: %i, rhs: %i)
    irdl.results(res: %i)
  }

  /// IEEE-754 OCaml floating-point addition (`+.`).
  irdl.operation @float_add {
    %f = irdl.base @hloml::@float
    irdl.operands(lhs: %f, rhs: %f)
    irdl.results(res: %f)
  }

  /// IEEE-754 OCaml floating-point multiplication (`*.`).
  irdl.operation @float_mul {
    %f = irdl.base @hloml::@float
    irdl.operands(lhs: %f, rhs: %f)
    irdl.results(res: %f)
  }

  /// Polymorphic or monomorphic OCaml comparison producing `!hloml.bool`.
  irdl.operation @cmp {
    %v = irdl.any
    %b = irdl.base @hloml::@bool
    irdl.operands(lhs: %v, rhs: %v)
    irdl.results(res: %b)
  }

  /// Constructs an algebraic data type variant value from constructor tag and payload fields.
  irdl.operation @construct_adt {
    %tag = irdl.base @hloml::@int
    %any = irdl.any
    %adt = irdl.base @hloml::@adt
    irdl.operands(tag: %tag, fields: variadic %any)
    irdl.results(res: %adt)
  }

  /// Constructs a typed OCaml record value from field operands.
  irdl.operation @construct_record {
    %any = irdl.any
    %rec = irdl.base @hloml::@record
    irdl.operands(fields: variadic %any)
    irdl.results(res: %rec)
  }

  /// Projects a 0-based field from a tuple, record, or ADT constructor payload.
  irdl.operation @project_field {
    %agg = irdl.any
    %idx = irdl.base @hloml::@int
    %res = irdl.any
    irdl.operands(aggregate: %agg, index: %idx)
    irdl.results(val: %res)
  }

  /// Mutates a mutable record or array slot in-place (`r.f <- v`).
  irdl.operation @mutate_field {
    %agg = irdl.any
    %idx = irdl.base @hloml::@int
    %val = irdl.any
    %u = irdl.base @hloml::@unit
    irdl.operands(aggregate: %agg, index: %idx, value: %val)
    irdl.results(res: %u)
  }

  /// Extracts the runtime constructor discriminant tag from an ADT value.
  irdl.operation @read_tag {
    %adt = irdl.base @hloml::@adt
    %i = irdl.base @hloml::@int
    irdl.operands(value: %adt)
    irdl.results(tag: %i)
  }

  /// Constructs a polymorphic variant value from its 31-bit hash tag and optional payload.
  irdl.operation @poly_var_make {
    %hash = irdl.base @hloml::@int
    %any = irdl.any
    %pv = irdl.base @hloml::@poly_var
    irdl.operands(hash: %hash, payload: variadic %any)
    irdl.results(res: %pv)
  }

  /// Extracts the 31-bit constructor hash from a polymorphic variant value.
  irdl.operation @poly_var_hash {
    %pv = irdl.base @hloml::@poly_var
    %i = irdl.base @hloml::@int
    irdl.operands(value: %pv)
    irdl.results(hash: %i)
  }

  /// Allocates a closure capturing environment values around a function symbol.
  irdl.operation @make_closure {
    %any = irdl.any
    %cl = irdl.base @hloml::@closure
    irdl.operands(captures: variadic %any)
    irdl.results(closure: %cl)
  }

  /// Allocates a mutually recursive closure group sharing an infix block.
  irdl.operation @make_rec_closures {
    %any = irdl.any
    %cl = irdl.base @hloml::@closure
    irdl.operands(captures: variadic %any)
    irdl.results(closures: variadic %cl)
  }

  /// Applies an OCaml closure to one or more arguments (handling partial/exact/over-application).
  irdl.operation @apply {
    %cl = irdl.base @hloml::@closure
    %any = irdl.any
    %res = irdl.any
    irdl.operands(callee: %cl, args: variadic %any)
    irdl.results(result: %res)
  }

  /// Packs runtime value/module components into a first-class or structure `!hloml.module`.
  irdl.operation @pack_module {
    %any = irdl.any
    %m = irdl.base @hloml::@module
    irdl.operands(components: variadic %any)
    irdl.results(mod_val: %m)
  }

  /// Projects a value or submodule slot out of a `!hloml.module`.
  irdl.operation @unpack_module {
    %m = irdl.base @hloml::@module
    %idx = irdl.base @hloml::@int
    %res = irdl.any
    irdl.operands(mod_val: %m, slot: %idx)
    irdl.results(component: %res)
  }

  /// Applies an OCaml functor module to an argument module.
  irdl.operation @apply_functor {
    %m = irdl.base @hloml::@module
    irdl.operands(functor_val: %m, arg_mod: %m)
    irdl.results(res_mod: %m)
  }

  /// Instantiates a Caml object from a method table and instance variable slots.
  irdl.operation @make_object {
    %any = irdl.any
    %obj = irdl.base @hloml::@object
    irdl.operands(fields: variadic %any)
    irdl.results(instance: %obj)
  }

  /// Resolves a public method closure from an object's method dispatch table by tag hash.
  irdl.operation @method_lookup {
    %obj = irdl.base @hloml::@object
    %tag = irdl.base @hloml::@int
    %cl = irdl.base @hloml::@closure
    irdl.operands(receiver: %obj, method_tag: %tag)
    irdl.results(method_fn: %cl)
  }

  /// Dispatches a public method call on an OCaml object (`obj#m args...`).
  irdl.operation @send_method {
    %obj = irdl.base @hloml::@object
    %tag = irdl.base @hloml::@int
    %any = irdl.any
    %res = irdl.any
    irdl.operands(receiver: %obj, method_tag: %tag, args: variadic %any)
    irdl.results(result: %res)
  }

  /// Shallow-clones an OCaml object for functional `{< x = v >}` updates.
  irdl.operation @clone_object {
    %obj = irdl.base @hloml::@object
    irdl.operands(source: %obj)
    irdl.results(cloned: %obj)
  }

  /// Constructs an extensible `exn` packet from generative constructor identity and args.
  irdl.operation @make_exn {
    %any = irdl.any
    %adt = irdl.base @hloml::@adt
    irdl.operands(parts: variadic %any)
    irdl.results(exn_val: %adt)
  }

  /// Raises an OCaml exception packet (`raise` / `reraise` / `raise_notrace`).
  irdl.operation @raise {
    %exn = irdl.any
    %res = irdl.any
    irdl.operands(exn_val: %exn)
    irdl.results(unreachable_res: %res)
  }

  /// Wraps a thunk closure into an unevaluated `'a Lazy.t` block.
  irdl.operation @make_lazy {
    %cl = irdl.base @hloml::@closure
    %lz = irdl.base @hloml::@lazy
    irdl.operands(thunk: %cl)
    irdl.results(lazy_val: %lz)
  }

  /// Forces an `'a Lazy.t` value, short-circuiting already evaluated values.
  irdl.operation @force_lazy {
    %lz = irdl.base @hloml::@lazy
    %res = irdl.any
    irdl.operands(lazy_val: %lz)
    irdl.results(forced: %res)
  }

  /// Instantiates an OCaml 5 extensible `'a Effect.t` operation value.
  irdl.operation @effect_new {
    %any = irdl.any
    %eff = irdl.base @hloml::@effect
    irdl.operands(payload: variadic %any)
    irdl.results(effect_op: %eff)
  }

  /// Performs an OCaml 5 algebraic effect (`Effect.perform`), suspending up to the nearest handler.
  irdl.operation @perform {
    %eff = irdl.base @hloml::@effect
    %res = irdl.any
    irdl.operands(effect_op: %eff)
    irdl.results(resumed_val: %res)
  }

  /// Evaluates a body closure under an OCaml 5 deep effect handler (`Effect.Deep.match_with`).
  irdl.operation @match_with_deep {
    %cl = irdl.base @hloml::@closure
    %arg = irdl.any
    %res = irdl.any
    irdl.operands(body: %cl, body_arg: %arg, ret_handler: %cl, exn_handler: %cl, eff_handler: %cl)
    irdl.results(result: %res)
  }

  /// Allocates a suspended shallow fiber continuation from a closure (`Effect.Shallow.fiber`).
  irdl.operation @fiber_shallow {
    %cl = irdl.base @hloml::@closure
    %k = irdl.base @hloml::@cont_shallow
    irdl.operands(body: %cl)
    irdl.results(cont: %k)
  }

  /// Resumes a one-shot deep continuation (`Effect.Deep.continue k v`).
  irdl.operation @continue_deep {
    %k = irdl.base @hloml::@cont_deep
    %val = irdl.any
    %res = irdl.any
    irdl.operands(cont: %k, resume_val: %val)
    irdl.results(result: %res)
  }

  /// Aborts a one-shot deep continuation by raising an exception inside its fiber (`Effect.Deep.discontinue`).
  irdl.operation @discontinue_deep {
    %k = irdl.base @hloml::@cont_deep
    %exn = irdl.any
    %res = irdl.any
    irdl.operands(cont: %k, exn_val: %exn)
    irdl.results(result: %res)
  }

  /// Resumes a one-shot shallow continuation with a fresh handler triple (`Effect.Shallow.continue_with`).
  irdl.operation @continue_with_shallow {
    %k = irdl.base @hloml::@cont_shallow
    %val = irdl.any
    %cl = irdl.base @hloml::@closure
    %res = irdl.any
    irdl.operands(cont: %k, resume_val: %val, ret_handler: %cl, exn_handler: %cl, eff_handler: %cl)
    irdl.results(result: %res)
  }

  /// Spawns a parallel OCaml 5 multicore domain (`Domain.spawn`).
  irdl.operation @domain_spawn {
    %cl = irdl.base @hloml::@closure
    %dom = irdl.base @hloml::@domain
    irdl.operands(entry: %cl)
    irdl.results(handle: %dom)
  }

  /// Joins a spawned OCaml 5 domain and returns its result or re-raises its uncaught exception (`Domain.join`).
  irdl.operation @domain_join {
    %dom = irdl.base @hloml::@domain
    %res = irdl.any
    irdl.operands(handle: %dom)
    irdl.results(result: %res)
  }

  /// Allocates a sequentially consistent `'a Atomic.t` mutable cell (`Atomic.make`).
  irdl.operation @atomic_make {
    %init = irdl.any
    %at = irdl.base @hloml::@atomic
    irdl.operands(initial: %init)
    irdl.results(cell: %at)
  }

  /// Performs a sequentially consistent load from `'a Atomic.t` (`Atomic.get`).
  irdl.operation @atomic_get {
    %at = irdl.base @hloml::@atomic
    %res = irdl.any
    irdl.operands(cell: %at)
    irdl.results(value: %res)
  }

  /// Performs a sequentially consistent store to `'a Atomic.t` (`Atomic.set`).
  irdl.operation @atomic_set {
    %at = irdl.base @hloml::@atomic
    %val = irdl.any
    %u = irdl.base @hloml::@unit
    irdl.operands(cell: %at, value: %val)
    irdl.results(res: %u)
  }

  /// Atomically swaps the contents of `'a Atomic.t` (`Atomic.exchange`).
  irdl.operation @atomic_exchange {
    %at = irdl.base @hloml::@atomic
    %val = irdl.any
    %prev = irdl.any
    irdl.operands(cell: %at, new_val: %val)
    irdl.results(old_val: %prev)
  }

  /// Atomically compares and swaps `'a Atomic.t` (`Atomic.compare_and_set`).
  irdl.operation @atomic_cas {
    %at = irdl.base @hloml::@atomic
    %seen = irdl.any
    %next = irdl.any
    %b = irdl.base @hloml::@bool
    irdl.operands(cell: %at, expected: %seen, desired: %next)
    irdl.results(succeeded: %b)
  }

  /// Atomically increments an `int Atomic.t` and returns its previous value (`Atomic.fetch_and_add`).
  irdl.operation @atomic_fetch_add {
    %at = irdl.base @hloml::@atomic
    %delta = irdl.base @hloml::@int
    irdl.operands(cell: %at, delta: %delta)
    irdl.results(previous: %delta)
  }

  /// Reads the current domain's value for a `Domain.DLS.key`.
  irdl.operation @dls_get {
    %key = irdl.base @hloml::@dls_key
    %res = irdl.any
    irdl.operands(key: %key)
    irdl.results(value: %res)
  }

  /// Updates the current domain's value for a `Domain.DLS.key`.
  irdl.operation @dls_set {
    %key = irdl.base @hloml::@dls_key
    %val = irdl.any
    %u = irdl.base @hloml::@unit
    irdl.operands(key: %key, value: %val)
    irdl.results(res: %u)
  }
}
