(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Effect] — algebraic effect declarations,
    one-shot fiber continuations, and deep/shallow effect handlers. *)

(** Extensible GADT classifying effect operations whose resumption delivers a value of type ['a]. *)
type 'a t = 'a Effect.t = ..

(** Raw callstack snapshot matching {!Printexc.raw_backtrace}. *)
type raw_backtrace = int array

(** Raised when [perform] executes an effect with no matching handler on any enclosing fiber stack. *)
exception Unhandled : 'a t -> exn

(** Raised when a one-shot continuation is resumed or discontinued more than once. *)
exception Continuation_already_resumed

(** [perform eff] suspends the active fiber up to the nearest enclosing effect handler and
    transfers [(eff, k)] to that handler's [effc] dispatcher.
    @param eff Effect operation witness to perform.
    @return Value supplied when the handler resumes the captured continuation.
    @raise Unhandled if no enclosing handler handles [eff]. *)
val perform : 'a t -> 'a

(** Deep algebraic effect handlers that remain automatically installed around resumed fibers. *)
module rec Deep : sig
  (** Delimited one-shot deep continuation expecting an ['a] resumption input and producing ['b]. *)
  type (-'a, +'b) continuation = ('a, 'b) Effect.Deep.continuation

  (** [continue k v] resumes the one-shot deep continuation [k] by returning [v] from [perform].
      @param k Captured deep continuation.
      @param v Value delivered to the suspended [perform] site.
      @return Final answer produced by the resumed fiber and its deep handler.
      @raise Continuation_already_resumed if [k] has already been consumed. *)
  val continue : ('a, 'b) continuation -> 'a -> 'b

  (** [discontinue k exn] resumes the one-shot deep continuation [k] by raising [exn] at the
      suspended [perform] site so resource-cleanup handlers unwind normally.
      @param k Captured deep continuation.
      @param exn Exception raised inside the resumed fiber.
      @return Final answer produced after unwinding through the handler.
      @raise Continuation_already_resumed if [k] has already been consumed. *)
  val discontinue : ('a, 'b) continuation -> exn -> 'b

  (** [discontinue_with_backtrace k exn bt] resumes [k] by raising [exn] with explicit raw
      backtrace [bt] attached at the suspended [perform] site.
      @param k Captured deep continuation.
      @param exn Exception raised inside the resumed fiber.
      @param bt Raw callstack backtrace attached to [exn].
      @return Final answer produced after unwinding through the handler.
      @raise Continuation_already_resumed if [k] has already been consumed. *)
  val discontinue_with_backtrace :
    ('a, 'b) continuation -> exn -> raw_backtrace -> 'b

  (** Full deep handler record specifying return, exception, and higher-rank effect clauses. *)
  type (-'a, 'b) effect_handler = [ `Deep_effect_handler of ('a -> 'b) ] = {
    retc : 'a -> 'b;
    exnc : exn -> 'b;
    effc : 'c. 'c t -> (('c, 'b) continuation -> 'b) option;
  }

  (** [match_with f x h] allocates a child fiber stack, evaluates [f x] under deep handler [h],
      applies [h.retc] on normal return, [h.exnc] on uncaught exception, and [h.effc] on effects.
      @param f Computation body executed on the child fiber.
      @param x Input argument passed to [f].
      @param h Deep effect handler record.
      @return Handler result of type ['b]. *)
  val match_with : ('c -> 'a) -> 'c -> ('a, 'b) effect_handler -> 'b

  (** Deep effect-only handler record preserving identity return and re-raising exceptions. *)
  type 'a handler = [ `Deep_handler of 'a option ] = {
    effc : 'b. 'b t -> (('b, 'a) continuation -> 'a) option;
  }

  (** [try_with f x h] evaluates [f x] on a child fiber under effect-only deep handler [h],
      forwarding normal returns directly and re-raising uncaught exceptions.
      @param f Computation body executed on the child fiber.
      @param x Input argument passed to [f].
      @param h Effect-only deep handler record.
      @return Result of [f x] or its effect clauses. *)
  val try_with : ('b -> 'a) -> 'b -> 'a handler -> 'a

  (** [get_callstack k max_frames] captures up to [max_frames] callstack entries from a
      suspended deep continuation [k] without consuming [k].
      @param k Suspended deep continuation to inspect.
      @param max_frames Maximum number of stack frames to capture.
      @return Captured raw backtrace of the suspended fiber chain. *)
  val get_callstack : ('a, 'b) continuation -> int -> raw_backtrace
end

(** Shallow algebraic effect handlers executing one fiber step per explicit handler installation. *)
module rec Shallow : sig
  (** Delimited one-shot shallow continuation expecting ['a] and ultimately returning ['b]. *)
  type (-'a, +'b) continuation = ('a, 'b) Effect.Shallow.continuation

  (** [fiber f] allocates a fresh suspended fiber ready to invoke [f] upon first resumption.
      @param f Computation body wrapped into a suspended shallow continuation.
      @return Unstarted one-shot shallow continuation. *)
  val fiber : ('a -> 'b) -> ('a, 'b) continuation

  (** Shallow handler record installed for a single step up to the next effect, return, or raise. *)
  type ('a, 'b) handler = [ `Shallow_handler of ('a -> 'b) ] = {
    retc : 'a -> 'b;
    exnc : exn -> 'b;
    effc : 'c. 'c t -> (('c, 'a) continuation -> 'b) option;
  }

  (** [continue_with k v h] resumes shallow continuation [k] with [v] for a single step under [h].
      @param k Suspended one-shot shallow continuation.
      @param v Input value supplied to [k].
      @param h Shallow handler governing the next step of [k].
      @return Step outcome of type ['b].
      @raise Continuation_already_resumed if [k] has already been consumed. *)
  val continue_with : ('c, 'a) continuation -> 'c -> ('a, 'b) handler -> 'b

  (** [discontinue_with k exn h] resumes shallow continuation [k] by raising [exn] under [h].
      @param k Suspended one-shot shallow continuation.
      @param exn Exception raised inside [k].
      @param h Shallow handler governing the unwinding step of [k].
      @return Step outcome of type ['b].
      @raise Continuation_already_resumed if [k] has already been consumed. *)
  val discontinue_with : ('c, 'a) continuation -> exn -> ('a, 'b) handler -> 'b

  (** [discontinue_with_backtrace k exn bt h] resumes shallow continuation [k] by raising [exn]
      with explicit raw backtrace [bt] under [h].
      @param k Suspended one-shot shallow continuation.
      @param exn Exception raised inside [k].
      @param bt Raw callstack backtrace attached to [exn].
      @param h Shallow handler governing the unwinding step of [k].
      @return Step outcome of type ['b].
      @raise Continuation_already_resumed if [k] has already been consumed. *)
  val discontinue_with_backtrace :
    ('c, 'a) continuation -> exn -> raw_backtrace -> ('a, 'b) handler -> 'b

  (** [get_callstack k max_frames] captures up to [max_frames] callstack entries from a
      suspended shallow continuation [k] without consuming [k].
      @param k Suspended shallow continuation to inspect.
      @param max_frames Maximum number of stack frames to capture.
      @return Captured raw backtrace of the suspended fiber chain. *)
  val get_callstack : ('a, 'b) continuation -> int -> raw_backtrace
end
