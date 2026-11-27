(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Mutex] — [olang-rt] error-checking mutex
    bindings and exception-safe [protect] critical sections. *)

(** Abstract handle to an [olang-rt] custom-block OS mutex. *)
type t = [ `Mutex_handle of nativeint ]

(** Allocates an unlocked error-checking OS mutex in [olang-rt].
    @param () Unit argument.
    @return Allocated [Mutex.t]. *)
external create : unit -> t = "caml_ml_mutex_new"

(** Acquires [m], releasing the domain runtime lock around any blocking OS wait.
    @param m Target mutex. *)
external lock : t -> unit = "caml_ml_mutex_lock"

(** Attempts to acquire [m] without blocking.
    @param m Target mutex.
    @return [true] if acquired, [false] if contended. *)
external try_lock : t -> bool = "caml_ml_mutex_try_lock"

(** Releases [m] and wakes a waiting thread or domain if one is queued.
    @param m Held mutex. *)
external unlock : t -> unit = "caml_ml_mutex_unlock"

(** [protect m f] acquires [m], runs [f ()], and always unlocks [m] before returning or re-raising.
    @param m Mutex guarding the critical section.
    @param f Thunk evaluated inside the critical section.
    @return Result of [f ()]. *)
let protect (m : t) (f : unit -> 'a) : 'a =
  lock m;
  match f () with
  | res ->
      unlock m;
      res
  | exception exn_val ->
      unlock m;
      raise exn_val
