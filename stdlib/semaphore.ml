(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Semaphore] — monitor-backed [Counting] and
    [Binary] semaphores built over [Mutex], [Condition], and [Atomic]. *)

(** Maximum signed 63-bit OCaml integer (`(1 lsl 62) - 1`) bounding [Counting.release]. *)
let max_permits : int = -1 lsr 1

(** General non-negative integer counting semaphores. *)
module Counting = struct
  (** Counting semaphore state protected by [mtx] with lock-free [get_value] reads via [permits]. *)
  type t = {
    mtx : Mutex.t;
    cond : Condition.t;
    permits : int Atomic.t;
    mutable waiters : int;
  }

  (** [make n] creates a counting semaphore with [n] initial permits.
      @param n Initial non-negative permit count.
      @return Initialized counting semaphore. *)
  let make (n : int) : t =
    if n < 0 then invalid_arg "Semaphore.Counting.make: negative initial count";
    {
      mtx = Mutex.create ();
      cond = Condition.create ();
      permits = Atomic.make n;
      waiters = 0;
    }

  (** [release s] increments [s]'s permit count with overflow protection and signals one waiter.
      @param s Counting semaphore to release. *)
  let release (s : t) : unit =
    Mutex.lock s.mtx;
    let cur = Atomic.get s.permits in
    if cur = max_permits then (
      Mutex.unlock s.mtx;
      raise (Sys_error "Semaphore.Counting.release: permit count overflow"));
    Atomic.set s.permits (cur + 1);
    if s.waiters > 0 then Condition.signal s.cond;
    Mutex.unlock s.mtx

  (** [acquire s] waits until a permit is available in [s] and consumes one permit.
      @param s Counting semaphore to acquire. *)
  let acquire (s : t) : unit =
    Mutex.lock s.mtx;
    let rec wait_loop () =
      let cur = Atomic.get s.permits in
      if cur > 0 then (
        Atomic.set s.permits (cur - 1);
        Mutex.unlock s.mtx)
      else (
        s.waiters <- s.waiters + 1;
        (match Condition.wait s.cond s.mtx with
        | () -> s.waiters <- s.waiters - 1
        | exception exn_val ->
            s.waiters <- s.waiters - 1;
            Mutex.unlock s.mtx;
            raise exn_val);
        wait_loop ())
    in
    wait_loop ()

  (** [try_acquire s] consumes a permit without blocking if [s] currently holds at least one.
      @param s Counting semaphore to probe.
      @return [true] on acquisition, [false] when empty. *)
  let try_acquire (s : t) : bool =
    Mutex.lock s.mtx;
    let cur = Atomic.get s.permits in
    if cur > 0 then (
      Atomic.set s.permits (cur - 1);
      Mutex.unlock s.mtx;
      true)
    else (
      Mutex.unlock s.mtx;
      false)

  (** [get_value s] atomically reads the current permit count of [s].
      @param s Counting semaphore to inspect.
      @return Snapshot of available permits. *)
  let get_value (s : t) : int = Atomic.get s.permits
end

(** Two-state (`false` / `true`) binary semaphores. *)
module Binary = struct
  (** Binary semaphore state guarded by [mtx] and signaled through [cond]. *)
  type t = {
    mtx : Mutex.t;
    cond : Condition.t;
    mutable available : bool;
    mutable waiters : int;
  }

  (** [make b] creates a binary semaphore initialized to [b].
      @param b Initial availability flag.
      @return Initialized binary semaphore. *)
  let make (b : bool) : t =
    {
      mtx = Mutex.create ();
      cond = Condition.create ();
      available = b;
      waiters = 0;
    }

  (** [release s] marks [s] available and wakes a waiting acquirer if present.
      @param s Binary semaphore to release. *)
  let release (s : t) : unit =
    Mutex.lock s.mtx;
    s.available <- true;
    if s.waiters > 0 then Condition.signal s.cond;
    Mutex.unlock s.mtx

  (** [acquire s] blocks until [s] is available and atomically clears availability.
      @param s Binary semaphore to acquire. *)
  let acquire (s : t) : unit =
    Mutex.lock s.mtx;
    let rec wait_loop () =
      if s.available then (
        s.available <- false;
        Mutex.unlock s.mtx)
      else (
        s.waiters <- s.waiters + 1;
        (match Condition.wait s.cond s.mtx with
        | () -> s.waiters <- s.waiters - 1
        | exception exn_val ->
            s.waiters <- s.waiters - 1;
            Mutex.unlock s.mtx;
            raise exn_val);
        wait_loop ())
    in
    wait_loop ()

  (** [try_acquire s] atomically consumes availability if [s] is [true] without blocking.
      @param s Binary semaphore to probe.
      @return [true] if acquired, [false] otherwise. *)
  let try_acquire (s : t) : bool =
    Mutex.lock s.mtx;
    if s.available then (
      s.available <- false;
      Mutex.unlock s.mtx;
      true)
    else (
      Mutex.unlock s.mtx;
      false)
end
