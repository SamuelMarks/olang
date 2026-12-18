(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Printf] — typed GADT formatting engine
    routing directly through {!CamlinternalFormat.make_printf} and shared {!Stdlib.stdout} /
    {!Stdlib.stderr} channels, with OCaml 5.5 heterogeneous {!Args} list support. *)

open CamlinternalFormatBasics
open CamlinternalFormat

(** Four-parameter format-string alias over {!CamlinternalFormatBasics.format6}. *)
type ('a, 'b, 'c, 'd) format4 = ('a, 'b, 'c, 'c, 'c, 'd) format6

(** Three-parameter format-string alias over {!format4}. *)
type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4

(** [kfprintf k oc fmt] formats into [oc] via {!CamlinternalFormat.make_printf} and concludes with [k oc].
    @param k Continuation receiving [oc].
    @param oc Output channel.
    @param fmt Format specification.
    @return Curried argument consumer. *)
let kfprintf
    (k : Stdlib.out_channel -> 'd)
    (oc : Stdlib.out_channel)
    (Format (fmt, _) : ('a, Stdlib.out_channel, unit, 'd) format4) : 'a =
  make_printf
    (fun acc ->
      output_acc oc acc;
      k oc)
    End_of_acc
    fmt

(** [ikfprintf k oc fmt] consumes arguments without output via {!CamlinternalFormat.make_iprintf}.
    @param k Continuation receiving [oc].
    @param oc Ignored receiver.
    @param fmt Format specification.
    @return Curried no-op consumer. *)
let ikfprintf (k : 'b -> 'd) (oc : 'b) (Format (fmt, _) : ('a, 'b, 'c, 'd) format4) : 'a =
  make_iprintf k oc fmt

(** [fprintf oc fmt] formats into [oc] and returns [()].
    @param oc Output channel.
    @param fmt Format specification.
    @return Curried consumer. *)
let fprintf (oc : Stdlib.out_channel) (fmt : ('a, Stdlib.out_channel, unit) format) : 'a =
  kfprintf (fun _ -> ()) oc fmt

(** [printf fmt] formats directly into shared {!Stdlib.stdout}.
    @param fmt Format specification.
    @return Curried consumer. *)
let printf (fmt : ('a, Stdlib.out_channel, unit) format) : 'a = fprintf Stdlib.stdout fmt

(** [eprintf fmt] formats directly into shared {!Stdlib.stderr}.
    @param fmt Format specification.
    @return Curried consumer. *)
let eprintf (fmt : ('a, Stdlib.out_channel, unit) format) : 'a = fprintf Stdlib.stderr fmt

(** [ifprintf oc fmt] consumes arguments without output and returns [()].
    @param oc Ignored receiver.
    @param fmt Format specification.
    @return Curried no-op consumer. *)
let ifprintf (oc : 'b) (fmt : ('a, 'b, 'c, unit) format4) : 'a =
  ikfprintf (fun _ -> ()) oc fmt

(** [kbprintf k buf fmt] appends formatted output into [buf] and invokes [k buf].
    @param k Continuation receiving [buf].
    @param buf Destination [Buffer.t].
    @param fmt Format specification.
    @return Curried consumer. *)
let kbprintf
    (k : Buffer.t -> 'd)
    (buf : Buffer.t)
    (Format (fmt, _) : ('a, Buffer.t, unit, 'd) format4) : 'a =
  make_printf
    (fun acc ->
      output_acc_gen buf Buffer.add_string Buffer.add_char (fun _ -> ()) acc;
      k buf)
    End_of_acc
    fmt

(** [ikbprintf k buf fmt] consumes arguments without modifying [buf] and invokes [k buf].
    @param k Continuation receiving [buf].
    @param buf Ignored [Buffer.t].
    @param fmt Format specification.
    @return Curried no-op consumer. *)
let ikbprintf
    (k : Buffer.t -> 'd)
    (buf : Buffer.t)
    (Format (fmt, _) : ('a, Buffer.t, unit, 'd) format4) : 'a =
  make_iprintf k buf fmt

(** [bprintf buf fmt] appends formatted output into [buf] and returns [()].
    @param buf Destination [Buffer.t].
    @param fmt Format specification.
    @return Curried consumer. *)
let bprintf (buf : Buffer.t) (fmt : ('a, Buffer.t, unit) format) : 'a =
  kbprintf (fun _ -> ()) buf fmt

(** [ibprintf buf fmt] consumes arguments without modifying [buf] and returns [()].
    @param buf Ignored [Buffer.t].
    @param fmt Format specification.
    @return Curried no-op consumer. *)
let ibprintf (buf : Buffer.t) (fmt : ('a, Buffer.t, unit) format) : 'a =
  ikbprintf (fun _ -> ()) buf fmt

(** [ksprintf k fmt] formats into a fresh [string] and invokes [k].
    @param k Continuation receiving the formatted string.
    @param fmt Format specification.
    @return Curried consumer. *)
let ksprintf (k : string -> 'd) (Format (fmt, _) : ('a, unit, string, 'd) format4) : 'a =
  make_printf
    (fun acc ->
      let buf = create_char_buffer 64 in
      strput_acc buf acc;
      k (buffer_contents buf))
    End_of_acc
    fmt

(** [kprintf k fmt] is a synonym for {!ksprintf}.
    @param k Continuation receiving the formatted string.
    @param fmt Format specification.
    @return Curried consumer. *)
let kprintf (k : string -> 'd) (fmt : ('a, unit, string, 'd) format4) : 'a = ksprintf k fmt

(** [sprintf fmt] formats into a fresh [string].
    @param fmt Format specification.
    @return Curried consumer returning [string]. *)
let sprintf (fmt : ('a, unit, string) format) : 'a = ksprintf (fun s -> s) fmt

(** OCaml 5.5 heterogeneous argument list GADT enabling list-style `l*printf` formatting (`[x; y]`). *)
module Args = struct
  (** Heterogeneous argument list consuming curried function type ['a] to yield ['b]. *)
  type ('a, 'b) t =
    | [] : ('a, 'a) t
    | ( :: ) : 'a * ('b, 'c) t -> ('a -> 'b, 'c) t
end

(** Applies curried formatting function [fn] sequentially to heterogeneous argument list [args]. *)
let rec apply_args : type a r. a -> (a, r) Args.t -> r =
 fun fn args ->
  match args with
  | [] -> fn
  | x :: rest -> apply_args (fn x) rest

(** [lkfprintf k oc fmt args] formats heterogeneous [args] into [oc] and calls [k oc].
    @param k Final continuation receiving [oc].
    @param oc Destination output channel.
    @param fmt Typed format specification.
    @param args Heterogeneous argument list.
    @return Result of [k oc]. *)
let lkfprintf
    (k : Stdlib.out_channel -> 'd)
    (oc : Stdlib.out_channel)
    (fmt : ('a, Stdlib.out_channel, unit, 'd) format4)
    (args : ('a, 'd) Args.t) : 'd =
  apply_args (kfprintf k oc fmt) args

(** [lfprintf oc fmt args] formats heterogeneous [args] into [oc].
    @param oc Destination output channel.
    @param fmt Typed format specification.
    @param args Heterogeneous argument list. *)
let lfprintf
    (oc : Stdlib.out_channel)
    (fmt : ('a, Stdlib.out_channel, unit) format)
    (args : ('a, unit) Args.t) : unit =
  apply_args (fprintf oc fmt) args

(** [lprintf fmt args] formats heterogeneous [args] into {!Stdlib.stdout}.
    @param fmt Typed format specification.
    @param args Heterogeneous argument list. *)
let lprintf (fmt : ('a, Stdlib.out_channel, unit) format) (args : ('a, unit) Args.t) : unit =
  apply_args (printf fmt) args

(** [leprintf fmt args] formats heterogeneous [args] into {!Stdlib.stderr}.
    @param fmt Typed format specification.
    @param args Heterogeneous argument list. *)
let leprintf (fmt : ('a, Stdlib.out_channel, unit) format) (args : ('a, unit) Args.t) : unit =
  apply_args (eprintf fmt) args

(** [lksprintf k fmt args] formats heterogeneous [args] into a [string] passed to [k].
    @param k Final continuation receiving the formatted [string].
    @param fmt Typed format specification.
    @param args Heterogeneous argument list.
    @return Result of [k str]. *)
let lksprintf
    (k : string -> 'd)
    (fmt : ('a, unit, string, 'd) format4)
    (args : ('a, 'd) Args.t) : 'd =
  apply_args (ksprintf k fmt) args

(** [lsprintf fmt args] formats heterogeneous [args] into a fresh [string].
    @param fmt Typed format specification.
    @param args Heterogeneous argument list.
    @return Formatted [string]. *)
let lsprintf (fmt : ('a, unit, string) format) (args : ('a, string) Args.t) : string =
  apply_args (sprintf fmt) args

(** [lbprintf buf fmt args] formats heterogeneous [args] into [buf].
    @param buf Destination [Buffer.t].
    @param fmt Typed format specification.
    @param args Heterogeneous argument list. *)
let lbprintf
    (buf : Buffer.t)
    (fmt : ('a, Buffer.t, unit) format)
    (args : ('a, unit) Args.t) : unit =
  apply_args (bprintf buf fmt) args
