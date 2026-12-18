(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Printf] — typed GADT format-string output
    to shared [Stdlib] channels, [Buffer.t] accumulators, strings, continuations, and OCaml 5.5
    heterogeneous [Args] lists. *)

(** Four-parameter format-string alias matching {!CamlinternalFormatBasics.format6}. *)
type ('a, 'b, 'c, 'd) format4 =
  ('a, 'b, 'c, 'c, 'c, 'd) CamlinternalFormatBasics.format6

(** Three-parameter format-string alias over {!format4}. *)
type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4

(** [fprintf oc fmt ...] formats arguments according to [fmt] and writes them to [oc].
    @param oc Destination output channel.
    @param fmt Typed format specification.
    @return Curried argument consumer returning [unit]. *)
val fprintf : Stdlib.out_channel -> ('a, Stdlib.out_channel, unit) format -> 'a

(** [printf fmt ...] formats arguments according to [fmt] and writes them to {!Stdlib.stdout}.
    @param fmt Typed format specification.
    @return Curried argument consumer returning [unit]. *)
val printf : ('a, Stdlib.out_channel, unit) format -> 'a

(** [eprintf fmt ...] formats arguments according to [fmt] and writes them to {!Stdlib.stderr}.
    @param fmt Typed format specification.
    @return Curried argument consumer returning [unit]. *)
val eprintf : ('a, Stdlib.out_channel, unit) format -> 'a

(** [sprintf fmt ...] formats arguments according to [fmt] and returns the resulting [string].
    @param fmt Typed format specification.
    @return Curried argument consumer returning the formatted [string]. *)
val sprintf : ('a, unit, string) format -> 'a

(** [bprintf buf fmt ...] formats arguments according to [fmt] and appends them into [buf].
    @param buf Destination [Buffer.t].
    @param fmt Typed format specification.
    @return Curried argument consumer returning [unit]. *)
val bprintf : Buffer.t -> ('a, Buffer.t, unit) format -> 'a

(** [ifprintf oc fmt ...] consumes all arguments required by [fmt] without producing output.
    @param oc Ignored output channel witness.
    @param fmt Typed format specification.
    @return No-op curried consumer returning [unit]. *)
val ifprintf : 'b -> ('a, 'b, 'c, unit) format4 -> 'a

(** [ibprintf buf fmt ...] consumes all arguments required by [fmt] without modifying [buf].
    @param buf Ignored [Buffer.t].
    @param fmt Typed format specification.
    @return No-op curried consumer returning [unit]. *)
val ibprintf : Buffer.t -> ('a, Buffer.t, unit) format -> 'a

(** [kfprintf k oc fmt ...] formats into [oc] and passes [oc] to continuation [k] when complete.
    @param k Final continuation receiving [oc].
    @param oc Destination output channel.
    @param fmt Typed format specification.
    @return Curried argument consumer returning ['d]. *)
val kfprintf :
  (Stdlib.out_channel -> 'd) ->
  Stdlib.out_channel ->
  ('a, Stdlib.out_channel, unit, 'd) format4 ->
  'a

(** [ikfprintf k oc fmt ...] discards output while consuming arguments and invoking [k oc].
    @param k Final continuation receiving [oc].
    @param oc Ignored receiver passed to [k].
    @param fmt Typed format specification.
    @return Curried argument consumer returning ['d]. *)
val ikfprintf : ('b -> 'd) -> 'b -> ('a, 'b, 'c, 'd) format4 -> 'a

(** [ksprintf k fmt ...] formats into a fresh string and passes that string to continuation [k].
    @param k Final continuation receiving the formatted [string].
    @param fmt Typed format specification.
    @return Curried argument consumer returning ['d]. *)
val ksprintf : (string -> 'd) -> ('a, unit, string, 'd) format4 -> 'a

(** [kprintf k fmt ...] is a synonym for {!ksprintf}.
    @param k Final continuation receiving the formatted [string].
    @param fmt Typed format specification.
    @return Curried argument consumer returning ['d]. *)
val kprintf : (string -> 'd) -> ('a, unit, string, 'd) format4 -> 'a

(** [kbprintf k buf fmt ...] formats into [buf] and invokes [k buf] when complete.
    @param k Final continuation receiving [buf].
    @param buf Destination [Buffer.t].
    @param fmt Typed format specification.
    @return Curried argument consumer returning ['d]. *)
val kbprintf : (Buffer.t -> 'd) -> Buffer.t -> ('a, Buffer.t, unit, 'd) format4 -> 'a

(** [ikbprintf k buf fmt ...] discards output while consuming arguments and invoking [k buf].
    @param k Final continuation receiving [buf].
    @param buf Ignored [Buffer.t] passed to [k].
    @param fmt Typed format specification.
    @return Curried argument consumer returning ['d]. *)
val ikbprintf : (Buffer.t -> 'd) -> Buffer.t -> ('a, Buffer.t, unit, 'd) format4 -> 'a

(** OCaml 5.5 heterogeneous argument list GADT enabling list-style `l*printf` formatting (`[x; y]`). *)
module Args : sig
  (** Heterogeneous argument list consuming curried function type ['a] to yield ['b]. *)
  type ('a, 'b) t =
    | [] : ('a, 'a) t
    | ( :: ) : 'a * ('b, 'c) t -> ('a -> 'b, 'c) t
end

(** [lkfprintf k oc fmt args] formats heterogeneous argument list [args] into [oc] and calls [k oc].
    @param k Final continuation receiving [oc].
    @param oc Destination output channel.
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt].
    @return Result of [k oc]. *)
val lkfprintf :
  (Stdlib.out_channel -> 'd) ->
  Stdlib.out_channel ->
  ('a, Stdlib.out_channel, unit, 'd) format4 ->
  ('a, 'd) Args.t ->
  'd

(** [lfprintf oc fmt args] formats heterogeneous argument list [args] into [oc].
    @param oc Destination output channel.
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt]. *)
val lfprintf :
  Stdlib.out_channel ->
  ('a, Stdlib.out_channel, unit) format ->
  ('a, unit) Args.t ->
  unit

(** [lprintf fmt args] formats heterogeneous argument list [args] into {!Stdlib.stdout}.
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt]. *)
val lprintf : ('a, Stdlib.out_channel, unit) format -> ('a, unit) Args.t -> unit

(** [leprintf fmt args] formats heterogeneous argument list [args] into {!Stdlib.stderr}.
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt]. *)
val leprintf : ('a, Stdlib.out_channel, unit) format -> ('a, unit) Args.t -> unit

(** [lksprintf k fmt args] formats heterogeneous argument list [args] into a [string] passed to [k].
    @param k Final continuation receiving the formatted [string].
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt].
    @return Result of [k str]. *)
val lksprintf :
  (string -> 'd) ->
  ('a, unit, string, 'd) format4 ->
  ('a, 'd) Args.t ->
  'd

(** [lsprintf fmt args] formats heterogeneous argument list [args] into a fresh [string].
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt].
    @return Formatted [string]. *)
val lsprintf : ('a, unit, string) format -> ('a, string) Args.t -> string

(** [lbprintf buf fmt args] formats heterogeneous argument list [args] and appends them into [buf].
    @param buf Destination [Buffer.t].
    @param fmt Typed format specification.
    @param args Heterogeneous argument list matching [fmt]. *)
val lbprintf : Buffer.t -> ('a, Buffer.t, unit) format -> ('a, unit) Args.t -> unit
