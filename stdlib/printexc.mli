(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Printexc] — exception formatting,
    custom exception printers, raw callstack capture, and symbolic backtrace inspection. *)

(** Alias for the built-in extensible exception type [exn]. *)
type t = exn

(** [to_string exn_val] formats [exn_val] into a human-readable string, consulting registered
    custom printers first before falling back to [to_string_default].
    @param exn_val Exception value to format.
    @return Human-readable representation of [exn_val]. *)
val to_string : exn -> string

(** [to_string_default exn_val] formats [exn_val] using the built-in structural formatter
    without invoking user-registered printers.
    @param exn_val Exception value to format.
    @return Structural representation of [exn_val]. *)
val to_string_default : exn -> string

(** [print fn x] applies [fn x]; if [fn x] raises an uncaught exception, prints its message on
    [stderr] and re-raises it.
    @param fn Function to invoke.
    @param x Argument passed to [fn].
    @return Result of [fn x]. *)
val print : ('a -> 'b) -> 'a -> 'b

(** [catch fn x] applies [fn x], printing any uncaught exception to [stderr] and terminating
    with exit code [2] if an exception escapes.
    @param fn Function to invoke.
    @param x Argument passed to [fn].
    @return Result of [fn x]. *)
val catch : ('a -> 'b) -> 'a -> 'b

(** [print_backtrace oc] writes the symbolic backtrace of the most recently raised exception on
    the calling domain to output channel [oc].
    @param oc Destination output channel. *)
val print_backtrace : Stdlib.out_channel -> unit

(** [get_backtrace ()] returns the symbolic backtrace string of the most recently raised
    exception on the calling domain.
    @return Multi-line backtrace text (empty if recording is disabled or unavailable). *)
val get_backtrace : unit -> string

(** [record_backtrace enable] enables ([true]) or disables ([false]) exception backtrace
    recording on the calling domain.
    @param enable Desired backtrace recording flag. *)
val record_backtrace : bool -> unit

(** [backtrace_status ()] reports whether exception backtrace recording is currently enabled.
    @return [true] if recording is active, [false] otherwise. *)
val backtrace_status : unit -> bool

(** [register_printer printer] prepends [printer] to the global custom exception-printer chain.
    @param printer Function returning [Some text] when it handles an exception or [None] otherwise. *)
val register_printer : (exn -> string option) -> unit

(** [use_printers exn_val] queries registered custom printers in reverse registration order.
    @param exn_val Exception value to format.
    @return [Some text] from the first matching printer, or [None] if none matched. *)
val use_printers : exn -> string option

(** Snapshot of a captured callstack or exception unwind trace (`int array` of return PCs). *)
type raw_backtrace = int array

(** Single raw program-counter word inside a [raw_backtrace]. *)
type raw_backtrace_entry = private int

(** Opaque single frame descriptor extracted from a [raw_backtrace]. *)
type raw_backtrace_slot

(** [get_raw_backtrace ()] captures the raw trace of the most recently raised exception.
    @return Raw backtrace snapshot. *)
val get_raw_backtrace : unit -> raw_backtrace

(** [print_raw_backtrace oc bt] symbolizes and writes [bt] to output channel [oc].
    @param oc Destination output channel.
    @param bt Raw backtrace snapshot. *)
val print_raw_backtrace : Stdlib.out_channel -> raw_backtrace -> unit

(** [raw_backtrace_to_string bt] symbolizes [bt] into a multi-line human-readable trace string.
    @param bt Raw backtrace snapshot.
    @return Formatted symbolic backtrace text. *)
val raw_backtrace_to_string : raw_backtrace -> string

(** [raise_with_backtrace exn_val bt] raises [exn_val] while preserving raw backtrace [bt]
    instead of overwriting it with the current raise site.
    @param exn_val Exception value to raise.
    @param bt Previously captured raw backtrace to attach.
    @return Never returns; always raises [exn_val]. *)
val raise_with_backtrace : exn -> raw_backtrace -> 'a

(** [get_callstack max_frames] captures up to [max_frames] entries from the current callstack.
    @param max_frames Maximum number of frames to record (`>= 0`).
    @return Captured [raw_backtrace]. *)
val get_callstack : int -> raw_backtrace

(** [default_uncaught_exception_handler exn_val bt] prints [exn_val] and [bt] to [stderr].
    @param exn_val Uncaught exception.
    @param bt Associated raw backtrace. *)
val default_uncaught_exception_handler : exn -> raw_backtrace -> unit

(** [set_uncaught_exception_handler handler] installs [handler] for uncaught top-level exceptions.
    @param handler Replacement uncaught-exception callback. *)
val set_uncaught_exception_handler : (exn -> raw_backtrace -> unit) -> unit

(** Resolved symbolic backtrace frame slot with source location and inlining metadata. *)
type backtrace_slot = [ `Backtrace_slot of int ]

(** Source span metadata associated with a symbolized [backtrace_slot]. *)
type location = [ `Printexc_location of int ] = {
  filename : string;
  line_number : int;
  start_char : int;
  end_char : int;
  end_line : int;
  end_col : int;
}

(** [backtrace_slots bt] resolves [bt] against DWARF/frame debug tables if available.
    @param bt Raw backtrace snapshot.
    @return [Some slots] when debug symbols are present, or [None] otherwise. *)
val backtrace_slots : raw_backtrace -> backtrace_slot array option

(** Accessors and formatters for resolved [backtrace_slot] entries. *)
module rec Slot : sig
  (** Alias for [Printexc.backtrace_slot]. *)
  type t = backtrace_slot

  (** [is_raise slot] reports whether [slot] corresponds to an explicit [raise]/[reraise] site.
      @param slot Resolved backtrace slot.
      @return [true] for raise sites, [false] for call frames. *)
  val is_raise : t -> bool

  (** [is_inline slot] reports whether [slot] originated from an inlined function body.
      @param slot Resolved backtrace slot.
      @return [true] if inlined, [false] otherwise. *)
  val is_inline : t -> bool

  (** [location slot] returns the source span of [slot] when debug line tables cover it.
      @param slot Resolved backtrace slot.
      @return [Some loc] or [None] when unknown. *)
  val location : t -> location option

  (** [name slot] returns the qualified OCaml function/module name of [slot] if known.
      @param slot Resolved backtrace slot.
      @return [Some defname] or [None]. *)
  val name : t -> string option

  (** [format pos slot] formats [slot] at 0-based index [pos] (`"Raised at ..."` / `"Called from ..."`).
      @param pos Zero-based frame position (`0` is innermost).
      @param slot Resolved backtrace slot.
      @return Formatted line or [None] for uninformative unknown slots. *)
  val format : int -> t -> string option
end

(** [raw_backtrace_length bt] returns the number of raw entries stored in [bt].
    @param bt Raw backtrace snapshot.
    @return Entry count (`>= 0`). *)
val raw_backtrace_length : raw_backtrace -> int

(** [get_raw_backtrace_slot bt idx] extracts the [idx]-th raw slot from [bt].
    @param bt Raw backtrace snapshot.
    @param idx Zero-based entry index.
    @return Raw slot at [idx]. *)
val get_raw_backtrace_slot : raw_backtrace -> int -> raw_backtrace_slot

(** [convert_raw_backtrace_slot rslot] symbolizes a single [raw_backtrace_slot].
    @param rslot Raw backtrace slot.
    @return Symbolized [backtrace_slot]. *)
val convert_raw_backtrace_slot : raw_backtrace_slot -> backtrace_slot

(** [get_raw_backtrace_next_slot rslot] returns the next outer inlined frame sharing [rslot], if any.
    @param rslot Raw backtrace slot.
    @return [Some next_slot] if inlined frames follow, or [None]. *)
val get_raw_backtrace_next_slot : raw_backtrace_slot -> raw_backtrace_slot option

(** [exn_slot_id exn_val] returns the unique generative integer ID of [exn_val]'s constructor.
    @param exn_val Exception value.
    @return Generative integer stamp (`oid`). *)
val exn_slot_id : exn -> int

(** [exn_slot_name exn_val] returns the qualified constructor name of [exn_val].
    @param exn_val Exception value.
    @return Exception constructor name string. *)
val exn_slot_name : exn -> string
