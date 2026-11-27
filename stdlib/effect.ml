(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Effect] — runtime fiber primitives,
    one-shot continuation linearity guards, and deep/shallow handler dispatchers. *)

(** Extensible GADT classifying effect operations whose resumption delivers ['a]. *)
type 'a t = 'a Effect.t = ..

(** Raw callstack snapshot matching {!Printexc.raw_backtrace}. *)
type raw_backtrace = int array

(** Raises [exn_val] while attaching [bt] as the active raw backtrace in [olang-rt]. *)
external raw_raise_with_backtrace : exn -> raw_backtrace -> 'a = "%raise_with_backtrace"

(** Raised when [perform] reaches the domain root stack without matching any handler. *)
exception Unhandled : 'a t -> exn

(** Raised when a consumed one-shot continuation is resumed or discontinued again. *)
exception Continuation_already_resumed

(** Registers [Unhandled] and [Continuation_already_resumed] with the fiber runtime.
    @param unhandled Sample exception constructor token or registration unit.
    @return Unit after registering exception slots in [olang-rt]. *)
external register_effect_exns : exn -> unit = "caml_effect_register_exns"

(** Raw linear fiber handle managed by [olang-rt] (`Cont_tag = 245`). *)
type (-'a, +'b) raw_cont

(** Linear consumed fiber stack token passed directly into [%resume]. *)
type (-'a, +'b) raw_fiber

(** Suspends the current fiber and dispatches [eff] to the enclosing handler stack.
    @param eff Effect operation witness to perform.
    @return Value supplied when the handler resumes the captured continuation. *)
external perform : 'a t -> 'a = "%perform"

(** Reperforms an unhandled effect [eff] to the parent fiber while chaining [cont] onto the stack.
    @param eff Effect operation witness being forwarded.
    @param cont Raw fiber continuation handle chained to the parent handler.
    @return Resumption value delivered from an outer handler. *)
external reperform : 'a t -> ('a, 'b) raw_cont -> 'a = "%reperform"

(** Atomically extracts the linear fiber pointer from [k], raising [Continuation_already_resumed]
    if [k] was already consumed.
    @param k One-shot continuation wrapper.
    @return Linear fiber stack pointer ready for single-use resumption. *)
external continuation_use : ('a, 'b) raw_cont -> ('a, 'b) raw_fiber = "caml_continuation_use"

(** Switches execution to [fib], invoking [fn arg] on the target fiber stack.
    @param fib Consumed linear fiber stack token.
    @param fn Entry or resumption closure to execute on [fib].
    @param arg Argument passed to [fn].
    @return Handler answer returned when [fib] completes or suspends. *)
external resume_fiber : ('a, 'b) raw_fiber -> ('c -> 'a) -> 'c -> 'b = "%resume"

(** Captures up to [max_frames] callstack entries from a suspended continuation without consuming it.
    @param k Suspended continuation handle.
    @param max_frames Maximum number of frames to inspect.
    @return Raw backtrace snapshot. *)
external cont_get_callstack_deep :
  ('a, 'b) Effect.Deep.continuation -> int -> raw_backtrace = "caml_get_continuation_callstack"

(** Captures up to [max_frames] callstack entries from a suspended shallow continuation. *)
external cont_get_callstack_shallow :
  ('a, 'b) Effect.Shallow.continuation -> int -> raw_backtrace = "caml_get_continuation_callstack"

(** Atomically extracts the linear fiber pointer from a deep continuation [k]. *)
external deep_continuation_use :
  ('a, 'b) Effect.Deep.continuation -> ('a, 'b) raw_fiber = "caml_continuation_use"

(** Atomically extracts the linear fiber pointer from a shallow continuation [k]. *)
external shallow_continuation_use :
  ('a, 'b) Effect.Shallow.continuation -> ('a, 'b) raw_fiber = "caml_continuation_use"

(** Reperforms an unhandled effect [eff] to the parent fiber while chaining deep [cont]. *)
external reperform_deep :
  'a t -> ('a, 'b) Effect.Deep.continuation -> 'a = "%reperform"

(** Reperforms an unhandled effect [eff] to the parent fiber while chaining shallow [cont]. *)
external reperform_shallow :
  'a t -> ('a, 'b) Effect.Shallow.continuation -> 'a = "%reperform"

let () = register_effect_exns Continuation_already_resumed

(** Deep algebraic effect handlers keeping the same handler installed across resumptions. *)
module Deep = struct
  (** Delimited one-shot deep continuation expecting ['a] and producing ['b]. *)
  type (-'a, +'b) continuation = ('a, 'b) Effect.Deep.continuation

  (** Allocates a fresh child fiber stack configured with deep return, exception, and effect hooks.
      @param retc Normal-return continuation clause.
      @param exnc Exception continuation clause.
      @param effc Raw effect interceptor closure receiving the effect and chained continuation.
      @return Unstarted one-shot continuation ready for initial [%resume]. *)
  external alloc_stack :
    ('a -> 'b) ->
    (exn -> 'b) ->
    ('c t -> ('c, 'b) continuation -> 'b) ->
    ('a, 'b) continuation = "caml_alloc_stack"

  (** [continue k v] consumes [k] once and resumes the suspended fiber with [v].
      @param k Captured deep continuation.
      @param v Value returned at the suspended [perform] site.
      @return Handler result of type ['b]. *)
  let continue (k : ('a, 'b) continuation) (v : 'a) : 'b =
    resume_fiber (deep_continuation_use k) (fun x -> x) v

  (** [discontinue k exn] consumes [k] once and raises [exn] at the suspended [perform] site.
      @param k Captured deep continuation.
      @param exn Exception to raise inside the resumed fiber.
      @return Handler result of type ['b]. *)
  let discontinue (k : ('a, 'b) continuation) (exn_val : exn) : 'b =
    resume_fiber (deep_continuation_use k) (fun e -> raise e) exn_val

  (** [discontinue_with_backtrace k exn bt] consumes [k] once and raises [exn] with [bt].
      @param k Captured deep continuation.
      @param exn_val Exception to raise inside the resumed fiber.
      @param bt Raw backtrace attached to [exn_val].
      @return Handler result of type ['b]. *)
  let discontinue_with_backtrace
      (k : ('a, 'b) continuation)
      (exn_val : exn)
      (bt : raw_backtrace) : 'b =
    resume_fiber
      (deep_continuation_use k)
      (fun (e, raw_bt) -> raw_raise_with_backtrace e raw_bt)
      (exn_val, bt)

  (** Full deep handler record specifying return, exception, and higher-rank effect clauses. *)
  type (-'a, 'b) effect_handler = [ `Deep_effect_handler of ('a -> 'b) ] = {
    retc : 'a -> 'b;
    exnc : exn -> 'b;
    effc : 'c. 'c t -> (('c, 'b) continuation -> 'b) option;
  }

  (** [match_with f x h] evaluates [f x] on a child fiber under deep handler [h].
      @param f Computation executed on the child fiber.
      @param x Input passed to [f].
      @param h Deep handler record.
      @return Final handler result of type ['b]. *)
  let match_with (f : 'c -> 'a) (x : 'c) (h : ('a, 'b) effect_handler) : 'b =
    let effc_dispatch eff k =
      match h.effc eff with
      | Some clause -> clause k
      | None -> reperform_deep eff k
    in
    let init_cont = alloc_stack h.retc h.exnc effc_dispatch in
    resume_fiber (deep_continuation_use init_cont) f x

  (** Deep effect-only handler record preserving identity return and exception propagation. *)
  type 'a handler = [ `Deep_handler of 'a option ] = {
    effc : 'b. 'b t -> (('b, 'a) continuation -> 'a) option;
  }

  (** [try_with f x h] evaluates [f x] on a child fiber with identity return and re-raising [exnc].
      @param f Computation executed on the child fiber.
      @param x Input passed to [f].
      @param h Effect-only deep handler record.
      @return Result of [f x] or its effect clauses. *)
  let try_with (f : 'b -> 'a) (x : 'b) (h : 'a handler) : 'a =
    let effc_dispatch eff k =
      match h.effc eff with
      | Some clause -> clause k
      | None -> reperform_deep eff k
    in
    let init_cont = alloc_stack (fun v -> v) (fun e -> raise e) effc_dispatch in
    resume_fiber (deep_continuation_use init_cont) f x

  (** [get_callstack k max_frames] snapshots up to [max_frames] stack entries from [k].
      @param k Suspended deep continuation.
      @param max_frames Maximum frame count.
      @return Raw backtrace of [k]. *)
  let get_callstack (k : ('a, 'b) continuation) (max_frames : int) : raw_backtrace =
    cont_get_callstack_deep k max_frames
end

(** Shallow algebraic effect handlers requiring an explicit handler on every single-step resume. *)
module Shallow = struct
  (** Delimited one-shot shallow continuation expecting ['a] and ultimately returning ['b]. *)
  type (-'a, +'b) continuation = ('a, 'b) Effect.Shallow.continuation

  (** Allocates an unstarted shallow fiber stack whose initial resume invokes [f].
      @param f Entry function for the shallow fiber.
      @return Unstarted one-shot shallow continuation. *)
  external alloc_shallow_fiber : ('a -> 'b) -> ('a, 'b) continuation = "caml_alloc_shallow_fiber"

  (** Resumes a consumed shallow fiber [fib] for one step under explicit return/exception/effect hooks.
      @param fib Consumed linear fiber stack token.
      @param fn Step thunk (`Fun.id` or `raise`) executed at the suspension point.
      @param arg Argument passed to [fn].
      @param retc Return handler for this step.
      @param exnc Exception handler for this step.
      @param effc Effect dispatcher for this step.
      @return Step outcome of type ['b]. *)
  external resume_shallow :
    ('c, 'a) raw_fiber ->
    ('d -> 'c) ->
    'd ->
    ('a -> 'b) ->
    (exn -> 'b) ->
    ('e t -> ('e, 'a) continuation -> 'b) ->
    'b = "caml_shallow_continue_bc" "caml_shallow_continue"

  (** [fiber f] allocates a suspended shallow continuation wrapping [f] without running it.
      @param f Computation body wrapped by the fiber.
      @return Unstarted one-shot shallow continuation. *)
  let fiber (f : 'a -> 'b) : ('a, 'b) continuation = alloc_shallow_fiber f

  (** Shallow handler record installed for a single execution step. *)
  type ('a, 'b) handler = [ `Shallow_handler of ('a -> 'b) ] = {
    retc : 'a -> 'b;
    exnc : exn -> 'b;
    effc : 'c. 'c t -> (('c, 'a) continuation -> 'b) option;
  }

  (** Helper executing one shallow step on [k] using [step_fn step_arg] under [h].
      @param k One-shot shallow continuation.
      @param step_fn Function applied on the resumed stack before continuing.
      @param step_arg Argument passed to [step_fn].
      @param h Shallow handler for this step.
      @return Step outcome of type ['b]. *)
  let run_step
      (k : ('c, 'a) continuation)
      (step_fn : 'd -> 'c)
      (step_arg : 'd)
      (h : ('a, 'b) handler) : 'b =
    let effc_dispatch eff k_next =
      match h.effc eff with
      | Some clause -> clause k_next
      | None -> reperform_shallow eff k_next
    in
    resume_shallow (shallow_continuation_use k) step_fn step_arg h.retc h.exnc effc_dispatch

  (** [continue_with k v h] consumes [k] once and runs one step delivering [v] under [h].
      @param k Suspended shallow continuation.
      @param v Value delivered to [k].
      @param h Shallow handler for this step.
      @return Step outcome of type ['b]. *)
  let continue_with
      (k : ('c, 'a) continuation)
      (v : 'c)
      (h : ('a, 'b) handler) : 'b =
    run_step k (fun x -> x) v h

  (** [discontinue_with k exn_val h] consumes [k] once and raises [exn_val] under [h].
      @param k Suspended shallow continuation.
      @param exn_val Exception raised at the suspension point.
      @param h Shallow handler for this step.
      @return Step outcome of type ['b]. *)
  let discontinue_with
      (k : ('c, 'a) continuation)
      (exn_val : exn)
      (h : ('a, 'b) handler) : 'b =
    run_step k (fun e -> raise e) exn_val h

  (** [discontinue_with_backtrace k exn_val bt h] consumes [k] once and raises [exn_val] with [bt].
      @param k Suspended shallow continuation.
      @param exn_val Exception raised at the suspension point.
      @param bt Raw backtrace attached to [exn_val].
      @param h Shallow handler for this step.
      @return Step outcome of type ['b]. *)
  let discontinue_with_backtrace
      (k : ('c, 'a) continuation)
      (exn_val : exn)
      (bt : raw_backtrace)
      (h : ('a, 'b) handler) : 'b =
    run_step
      k
      (fun (e, raw_bt) -> raw_raise_with_backtrace e raw_bt)
      (exn_val, bt)
      h

  (** [get_callstack k max_frames] snapshots up to [max_frames] stack entries from [k].
      @param k Suspended shallow continuation.
      @param max_frames Maximum frame count.
      @return Raw backtrace of [k]. *)
  let get_callstack (k : ('a, 'b) continuation) (max_frames : int) : raw_backtrace =
    cont_get_callstack_shallow k max_frames
end
