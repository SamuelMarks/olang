(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Lazy] — [Lazy_tag]/[Forward_tag] evaluation
    delegating to [CamlinternalLazy] plus OCaml 5.5 [Mutexed] domain-safe lazy cells. *)

(** Deferred computation handle synonymous with ['a lazy_t]. *)
type +'a t = 'a lazy_t

(** Re-exported [CamlinternalLazy.Undefined] raised on cyclic or unsynchronized racy forcing. *)
exception Undefined = CamlinternalLazy.Undefined

(** Allocates a 1-word block with [Obj.lazy_tag] (`246`) storing closure [f].
    @param f Thunk closure.
    @return Fresh [Lazy_tag] suspension block. *)
external make_lazy_block : (unit -> 'a) -> 'a t = "caml_lazy_make_block"

(** Wraps an evaluated value [v] as ['a t] (creating a [Forward_tag] wrapper only when needed
    for float/lazy/forward disambiguation).
    @param v Evaluated value.
    @return Already-evaluated ['a t]. *)
external make_forward_val : 'a -> 'a t = "caml_lazy_from_val"

(** Tests whether [x] is already evaluated (neither [Lazy_tag] nor [Forcing_tag]).
    @param x Lazy value to inspect.
    @return [true] if already forced to a value, [false] otherwise. *)
external is_val : 'a t -> bool = "caml_lazy_is_val" [@@noalloc]

(** Zero-cost projection of an already-evaluated ['a t] runtime word as ['a]. *)
external val_identity : 'a t -> 'a = "%identity"

(** [force x] returns the value of [x], invoking [CamlinternalLazy.force_lazy_block] if deferred.
    @param x Lazy suspension.
    @return Forced value of type ['a]. *)
let force (x : 'a t) : 'a =
  if is_val x then
    val_identity x
  else
    CamlinternalLazy.force_lazy_block x

(** [force_val x] forces [x] without memoizing exceptions via [CamlinternalLazy.force_val_lazy_block].
    @param x Lazy suspension.
    @return Forced value of type ['a]. *)
let force_val (x : 'a t) : 'a =
  if is_val x then
    val_identity x
  else
    CamlinternalLazy.force_val_lazy_block x

(** [from_fun f] allocates an unevaluated [Lazy_tag] block around [f].
    @param f Deferred thunk.
    @return Unevaluated ['a t] suspension. *)
let from_fun (f : unit -> 'a) : 'a t = make_lazy_block f

(** [from_val v] wraps [v] as an already-evaluated ['a t].
    @param v Immediate or heap value.
    @return Evaluated ['a t]. *)
let from_val (v : 'a) : 'a t = make_forward_val v

(** [map f x] constructs a lazy suspension computing [f (force x)].
    @param f Mapper function.
    @param x Input lazy suspension.
    @return Deferred ['b t]. *)
let map (f : 'a -> 'b) (x : 'a t) : 'b t = from_fun (fun () -> f (force x))

(** [map_val f x] applies [f] eagerly when [is_val x] holds, otherwise defers [f (force x)].
    @param f Mapper function.
    @param x Input lazy suspension.
    @return Eager or deferred ['b t]. *)
let map_val (f : 'a -> 'b) (x : 'a t) : 'b t =
  if is_val x then
    from_val (f (force x))
  else
    lazy (f (force x))

(** OCaml 5.5+ domain-safe mutex-synchronized lazy cells. *)
module Mutexed = struct
  (** Raised when the owning context attempts to force a [Mutexed.t] re-entrantly. *)
  exception Undefined

  (** Internal state machine of a mutex-protected lazy cell. *)
  type 'a state =
    | Deferred of (unit -> 'a)
    | Forcing
    | Value of 'a
    | Failed of exn

  (** Synchronized cell combining a fast-path atomic state snapshot with an error-checking [Mutex.t]. *)
  type !'a t = [ `Lazy_mutexed_t of 'a option ] = {
    mtx : Mutex.t;
    state : 'a state Atomic.t;
  }

  (** [from_fun f] allocates a [Deferred f] cell guarded by a fresh [Mutex.t].
      @param f Deferred thunk.
      @return Synchronized ['a t] cell. *)
  let from_fun (f : unit -> 'a) : 'a t =
    { mtx = Mutex.create (); state = Atomic.make (Deferred f) }

  (** [from_val v] allocates an already-evaluated [Value v] cell.
      @param v Pre-computed value.
      @return Synchronized ['a t] cell. *)
  let from_val (v : 'a) : 'a t =
    { mtx = Mutex.create (); state = Atomic.make (Value v) }

  (** [is_val x] performs an atomic load checking whether [x] is in state [Value _].
      @param x Synchronized lazy cell.
      @return [true] iff [x] holds a computed value. *)
  let is_val (x : 'a t) : bool =
    match Atomic.get x.state with
    | Value _ -> true
    | Deferred _ | Forcing | Failed _ -> false

  (** [force x] checks the lock-free fast path first, acquiring [x.mtx] only when unevaluated.
      @param x Synchronized lazy cell to evaluate.
      @return Memoized value of type ['a]. *)
  let force (x : 'a t) : 'a =
    match Atomic.get x.state with
    | Value v -> v
    | Failed exn_val -> raise exn_val
    | Forcing ->
        if not (Mutex.try_lock x.mtx) then (
          (* Another domain or context holds x.mtx: try blocking lock (raises Sys_error if self!). *)
          (try Mutex.lock x.mtx with Sys_error _ -> raise Undefined);
          let post = Atomic.get x.state in
          Mutex.unlock x.mtx;
          match post with
          | Value v -> v
          | Failed exn_val -> raise exn_val
          | Deferred _ | Forcing -> raise Undefined)
        else (
          Mutex.unlock x.mtx;
          raise Undefined)
    | Deferred _ -> (
        (try Mutex.lock x.mtx with Sys_error _ -> raise Undefined);
        match Atomic.get x.state with
        | Value v ->
            Mutex.unlock x.mtx;
            v
        | Failed exn_val ->
            Mutex.unlock x.mtx;
            raise exn_val
        | Forcing ->
            Mutex.unlock x.mtx;
            raise Undefined
        | Deferred fn -> (
            Atomic.set x.state Forcing;
            match fn () with
            | v ->
                Atomic.set x.state (Value v);
                Mutex.unlock x.mtx;
                v
            | exception exn_val ->
                Atomic.set x.state (Failed exn_val);
                Mutex.unlock x.mtx;
                raise exn_val))
end
