(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Stdlib] — core language prelude providing
    predefined exceptions, polymorphic and scalar operators, mutable references, buffered I/O
    channels, [at_exit] lifecycle hooks, and standard module aliases. *)

(** Raised when a non-exhaustive pattern match encounters an unmatched value at [(file, line, char)]. *)
exception Match_failure of (string * int * int)

(** Raised when an [assert] expression evaluates to [false] at [(file, line, char)]. *)
exception Assert_failure of (string * int * int)

(** Raised by library functions when given an out-of-domain or malformed argument. *)
exception Invalid_argument of string

(** Raised by library functions when encountering a general runtime failure condition. *)
exception Failure of string

(** Raised by search and lookup operations when no matching element exists. *)
exception Not_found

(** Raised by the garbage collector when heap memory is exhausted. *)
exception Out_of_memory

(** Raised by the runtime fiber/call stack guard on unbounded recursion. *)
exception Stack_overflow

(** Raised by operating-system I/O primitives on host errors, carrying the OS diagnostic message. *)
exception Sys_error of string

(** Raised by channel input functions upon reaching end-of-stream before reading the requested data. *)
exception End_of_file

(** Raised by integer division and remainder operations when the divisor is zero. *)
exception Division_by_zero

(** Raised on non-blocking channels when I/O cannot proceed immediately without blocking. *)
exception Sys_blocked_io

(** Raised when a [module rec] binding is accessed before its recursive initialization finishes. *)
exception Undefined_recursive_module of (string * int * int)

(** Convenience short-circuit exception for local control-flow termination (never raised by [Stdlib] itself). *)
exception Exit

(** [raise exn] aborts normal control flow and propagates [exn] with backtrace recording.
    @param exn exception value to raise.
    @return never returns. *)
val raise : exn -> 'a

(** [raise_notrace exn] raises [exn] without capturing a stack backtrace for fast local exits.
    @param exn exception value to raise.
    @return never returns. *)
val raise_notrace : exn -> 'a

(** [invalid_arg msg] raises [Invalid_argument msg].
    @param msg human-readable description of the invalid argument.
    @return never returns. *)
val invalid_arg : string -> 'a

(** [failwith msg] raises [Failure msg].
    @param msg human-readable failure message.
    @return never returns. *)
val failwith : string -> 'a

(** Structural equality test (`x = y`). *)
val ( = ) : 'a -> 'a -> bool

(** Structural inequality test (`x <> y`). *)
val ( <> ) : 'a -> 'a -> bool

(** Structural strict less-than comparison (`x < y`). *)
val ( < ) : 'a -> 'a -> bool

(** Structural less-than-or-equal comparison (`x <= y`). *)
val ( <= ) : 'a -> 'a -> bool

(** Structural strict greater-than comparison (`x > y`). *)
val ( > ) : 'a -> 'a -> bool

(** Structural greater-than-or-equal comparison (`x >= y`). *)
val ( >= ) : 'a -> 'a -> bool

(** [compare x y] returns [0] if [x] equals [y], a negative integer if [x < y], and a positive
    integer if [x > y] under OCaml total structural ordering.
    @param x left comparand.
    @param y right comparand.
    @return signed ordering indicator. *)
val compare : 'a -> 'a -> int

(** [min x y] returns the smaller of [x] and [y] according to structural comparison.
    @param x first candidate.
    @param y second candidate.
    @return minimum of [x] and [y]. *)
val min : 'a -> 'a -> 'a

(** [max x y] returns the larger of [x] and [y] according to structural comparison.
    @param x first candidate.
    @param y second candidate.
    @return maximum of [x] and [y]. *)
val max : 'a -> 'a -> 'a

(** Physical pointer/immediate identity equality (`x == y`). *)
val ( == ) : 'a -> 'a -> bool

(** Physical pointer/immediate identity inequality (`x != y`). *)
val ( != ) : 'a -> 'a -> bool

(** Boolean negation. *)
val not : bool -> bool

(** Short-circuiting boolean conjunction (`a && b`). *)
val ( && ) : bool -> bool -> bool

(** Short-circuiting boolean disjunction (`a || b`). *)
val ( || ) : bool -> bool -> bool

(** Reverse application pipeline operator (`x |> f` evaluates `f x` left-to-right). *)
val ( |> ) : 'a -> ('a -> 'b) -> 'b

(** Right-associative low-precedence function application operator (`f @@ x` evaluates `f x`). *)
val ( @@ ) : ('a -> 'b) -> 'a -> 'b

(** [ignore v] discards [v] and returns [()].
    @param v value whose result is intentionally ignored. *)
val ignore : 'a -> unit

(** Unary integer negation (wrapping modulo $2^{63}$). *)
val ( ~- ) : int -> int

(** Unary integer identity. *)
val ( ~+ ) : int -> int

(** [succ n] returns `n + 1` (wrapping modulo $2^{63}$).
    @param n input integer.
    @return successor integer. *)
val succ : int -> int

(** [pred n] returns `n - 1` (wrapping modulo $2^{63}$).
    @param n input integer.
    @return predecessor integer. *)
val pred : int -> int

(** Wrapping 63-bit signed integer addition. *)
val ( + ) : int -> int -> int

(** Wrapping 63-bit signed integer subtraction. *)
val ( - ) : int -> int -> int

(** Wrapping 63-bit signed integer multiplication. *)
val ( * ) : int -> int -> int

(** Truncating-toward-zero signed integer division; raises {!Division_by_zero} when divisor is [0]. *)
val ( / ) : int -> int -> int

(** Truncating signed integer remainder satisfying `x = (x / y) * y + (x mod y)`; raises {!Division_by_zero} when [y = 0]. *)
val ( mod ) : int -> int -> int

(** [abs n] returns the absolute value of [n] (note: `abs min_int = min_int`).
    @param n signed integer.
    @return non-negative magnitude (modulo two's-complement `min_int`). *)
val abs : int -> int

(** Greatest representable 63-bit signed integer ($2^{62} - 1$). *)
val max_int : int

(** Smallest representable 63-bit signed integer ($-2^{62}$). *)
val min_int : int

(** Bitwise AND on 63-bit integers. *)
val ( land ) : int -> int -> int

(** Bitwise inclusive OR on 63-bit integers. *)
val ( lor ) : int -> int -> int

(** Bitwise exclusive OR on 63-bit integers. *)
val ( lxor ) : int -> int -> int

(** [lnot n] returns the bitwise complement of [n] (`n lxor (-1)`).
    @param n input integer.
    @return bitwise inverted integer. *)
val lnot : int -> int

(** Logical shift left (`x lsl k`). *)
val ( lsl ) : int -> int -> int

(** Logical (unsigned zero-extending) shift right (`x lsr k`). *)
val ( lsr ) : int -> int -> int

(** Arithmetic (sign-extending) shift right (`x asr k`). *)
val ( asr ) : int -> int -> int

(** Unary IEEE-754 floating-point negation. *)
val ( ~-. ) : float -> float

(** Unary IEEE-754 floating-point identity. *)
val ( ~+. ) : float -> float

(** IEEE-754 floating-point addition. *)
val ( +. ) : float -> float -> float

(** IEEE-754 floating-point subtraction. *)
val ( -. ) : float -> float -> float

(** IEEE-754 floating-point multiplication. *)
val ( *. ) : float -> float -> float

(** IEEE-754 floating-point division. *)
val ( /. ) : float -> float -> float

(** IEEE-754 floating-point exponentiation (`x ** y`). *)
val ( ** ) : float -> float -> float

(** Square root $\sqrt{x}$. *)
val sqrt : float -> float

(** Base-$e$ exponential $e^x$. *)
val exp : float -> float

(** Natural logarithm $\ln(x)$. *)
val log : float -> float

(** Base-10 logarithm $\log_{10}(x)$. *)
val log10 : float -> float

(** Accurate $e^x - 1$ for small $|x|$. *)
val expm1 : float -> float

(** Accurate $\ln(1 + x)$ for small $|x|$. *)
val log1p : float -> float

(** Cosine of [x] in radians. *)
val cos : float -> float

(** Sine of [x] in radians. *)
val sin : float -> float

(** Tangent of [x] in radians. *)
val tan : float -> float

(** Arc-cosine in $[0, \pi]$. *)
val acos : float -> float

(** Arc-sine in $[-\pi/2, \pi/2]$. *)
val asin : float -> float

(** Arc-tangent in $[-\pi/2, \pi/2]$. *)
val atan : float -> float

(** Two-argument quadrant-preserving arc-tangent $\operatorname{atan2}(y, x)$ in $[-\pi, \pi]$. *)
val atan2 : float -> float -> float

(** Overflow-safe Euclidean norm $\sqrt{x^2 + y^2}$. *)
val hypot : float -> float -> float

(** Hyperbolic cosine. *)
val cosh : float -> float

(** Hyperbolic sine. *)
val sinh : float -> float

(** Hyperbolic tangent. *)
val tanh : float -> float

(** Inverse hyperbolic cosine. *)
val acosh : float -> float

(** Inverse hyperbolic sine. *)
val asinh : float -> float

(** Inverse hyperbolic tangent. *)
val atanh : float -> float

(** Smallest integral float $\ge x$. *)
val ceil : float -> float

(** Largest integral float $\le x$. *)
val floor : float -> float

(** Absolute value $|x|$ clearing the IEEE-754 sign bit. *)
val abs_float : float -> float

(** [copysign x y] returns a float with the magnitude of [x] and the IEEE-754 sign bit of [y].
    @param x magnitude source.
    @param y sign source.
    @return signed float. *)
val copysign : float -> float -> float

(** Floating-point remainder `x -. truncate_quo *. y`. *)
val mod_float : float -> float -> float

(** [frexp x] decomposes [x] into `(mantissa, exponent)` where $x = m \cdot 2^e$ and $m \in [0.5, 1.0)$ (or $0.0$).
    @param x input float.
    @return pair `(mantissa, exponent)`. *)
val frexp : float -> float * int

(** [ldexp x n] computes $x \cdot 2^n$.
    @param x significand float.
    @param n power-of-two exponent.
    @return scaled float. *)
val ldexp : float -> int -> float

(** [modf x] splits [x] into `(fractional_part, integral_part)`, both carrying the sign of [x].
    @param x input float.
    @return pair `(frac, integ)`. *)
val modf : float -> float * float

(** Converts a 63-bit signed integer to the nearest IEEE-754 double. *)
val float : int -> float

(** Synonym for {!float}. *)
val float_of_int : int -> float

(** Truncates a float toward zero into a 63-bit signed integer. *)
val truncate : float -> int

(** Synonym for {!truncate}. *)
val int_of_float : float -> int

(** Positive IEEE-754 infinity $+\infty$. *)
val infinity : float

(** Negative IEEE-754 infinity $-\infty$. *)
val neg_infinity : float

(** Quiet IEEE-754 not-a-number (`NaN`). *)
val nan : float

(** Largest finite positive IEEE-754 double. *)
val max_float : float

(** Smallest positive normalized IEEE-754 double. *)
val min_float : float

(** Difference between [1.0] and the next larger representable IEEE-754 double ($2^{-52}$). *)
val epsilon_float : float

(** Five-way IEEE-754 floating-point value classification. *)
type fpclass =
  | FP_normal
  | FP_subnormal
  | FP_zero
  | FP_infinite
  | FP_nan

(** [classify_float x] returns the IEEE-754 {!fpclass} category of [x].
    @param x float to classify.
    @return classification variant. *)
val classify_float : float -> fpclass

(** Immutable string concatenation (`s1 ^ s2`). *)
val ( ^ ) : string -> string -> string

(** Returns the unsigned byte code `[0..255]` of a character. *)
val int_of_char : char -> int

(** Converts an integer in `[0..255]` to its corresponding [char], raising {!Invalid_argument} out of range.
    @param n integer byte code.
    @return corresponding [char]. *)
val char_of_int : int -> char

(** Formats a boolean as `"true"` or `"false"`. *)
val string_of_bool : bool -> string

(** Parses `"true"` or `"false"` into `Some b`, returning `None` on any other input. *)
val bool_of_string_opt : string -> bool option

(** Parses `"true"` or `"false"`, raising {!Invalid_argument} on any other input. *)
val bool_of_string : string -> bool

(** Formats a 63-bit signed integer in base 10. *)
val string_of_int : int -> string

(** Parses a signed decimal/hex/octal/binary OCaml integer literal, returning `None` on syntax or overflow error. *)
val int_of_string_opt : string -> int option

(** Parses an integer literal, raising [Failure "int_of_string"] on syntax or overflow error. *)
val int_of_string : string -> int

(** Formats a float into a valid OCaml decimal/special literal string. *)
val string_of_float : float -> string

(** Parses a float literal, returning `None` on malformed input. *)
val float_of_string_opt : string -> float option

(** Parses a float literal, raising [Failure "float_of_string"] on malformed input. *)
val float_of_string : string -> float

(** Projects the first component of a 2-tuple. *)
val fst : 'a * 'b -> 'a

(** Projects the second component of a 2-tuple. *)
val snd : 'a * 'b -> 'b

(** Tail-recursive list concatenation (`xs @ ys`). *)
val ( @ ) : 'a list -> 'a list -> 'a list

(** [ref x] allocates a fresh mutable cell initialized to [x].
    @param x initial value.
    @return mutable reference cell. *)
val ref : 'a -> 'a ref

(** [(!r)] reads the current contents of reference [r]. *)
val ( ! ) : 'a ref -> 'a

(** [r := v] overwrites the contents of reference [r] with [v]. *)
val ( := ) : 'a ref -> 'a -> unit

(** [incr r] increments integer reference [r] by [1]. *)
val incr : int ref -> unit

(** [decr r] decrements integer reference [r] by [1]. *)
val decr : int ref -> unit

(** Flat unboxed IEEE-754 floating-point array representation ([Double_array_tag = 254]). *)
type floatarray = float array

(** Buffered input channel handle backed by an OS file descriptor. *)
type in_channel = [ `In_channel of int ]

(** Buffered output channel handle backed by an OS file descriptor. *)
type out_channel = [ `Out_channel of int ]

(** Standard buffered input channel (file descriptor 0). *)
val stdin : in_channel

(** Standard buffered output channel (file descriptor 1). *)
val stdout : out_channel

(** Standard buffered error channel (file descriptor 2). *)
val stderr : out_channel

(** Writes a single character to {!stdout}. *)
val print_char : char -> unit

(** Writes a string to {!stdout}. *)
val print_string : string -> unit

(** Writes a mutable byte sequence to {!stdout}. *)
val print_bytes : bytes -> unit

(** Writes a decimal integer to {!stdout}. *)
val print_int : int -> unit

(** Writes a formatted float to {!stdout}. *)
val print_float : float -> unit

(** Writes a string followed by a newline to {!stdout} and flushes {!stdout}. *)
val print_endline : string -> unit

(** Writes a newline to {!stdout} and flushes {!stdout}. *)
val print_newline : unit -> unit

(** Writes a single character to {!stderr}. *)
val prerr_char : char -> unit

(** Writes a string to {!stderr}. *)
val prerr_string : string -> unit

(** Writes a mutable byte sequence to {!stderr}. *)
val prerr_bytes : bytes -> unit

(** Writes a decimal integer to {!stderr}. *)
val prerr_int : int -> unit

(** Writes a formatted float to {!stderr}. *)
val prerr_float : float -> unit

(** Writes a string followed by a newline to {!stderr} and flushes {!stderr}. *)
val prerr_endline : string -> unit

(** Writes a newline to {!stderr} and flushes {!stderr}. *)
val prerr_newline : unit -> unit

(** Flushes {!stdout} and reads one line from {!stdin} (stripping trailing `
` or `
`). *)
val read_line : unit -> string

(** Reads one line from {!stdin} and parses an integer, returning [None] on invalid syntax. *)
val read_int_opt : unit -> int option

(** Reads one line from {!stdin} and parses an integer, raising [Failure] on invalid syntax. *)
val read_int : unit -> int

(** Reads one line from {!stdin} and parses a float, returning [None] on invalid syntax. *)
val read_float_opt : unit -> float option

(** Reads one line from {!stdin} and parses a float, raising [Failure] on invalid syntax. *)
val read_float : unit -> float

(** File-opening mode flags passed to {!open_out_gen} and {!open_in_gen}. *)
type open_flag =
  | Open_rdonly
  | Open_wronly
  | Open_append
  | Open_creat
  | Open_trunc
  | Open_excl
  | Open_binary
  | Open_text
  | Open_nonblock

(** Opens [path] for text writing (creating or truncating with permissions [0o666]). *)
val open_out : string -> out_channel

(** Opens [path] for binary writing (creating or truncating with permissions [0o666]). *)
val open_out_bin : string -> out_channel

(** Opens [path] for writing with explicit {!open_flag} list and UNIX permission mask. *)
val open_out_gen : open_flag list -> int -> string -> out_channel

(** Flushes buffered bytes on [oc] to the underlying OS file descriptor. *)
val flush : out_channel -> unit

(** Flushes all currently open output channels, ignoring [Sys_error] on closed descriptors. *)
val flush_all : unit -> unit

(** Writes one character to [oc]. *)
val output_char : out_channel -> char -> unit

(** Writes all bytes of [s] to [oc]. *)
val output_string : out_channel -> string -> unit

(** Writes all bytes of [b] to [oc]. *)
val output_bytes : out_channel -> bytes -> unit

(** Writes [len] bytes from [b] starting at [pos] to [oc]. *)
val output : out_channel -> bytes -> int -> int -> unit

(** Writes [len] bytes from [s] starting at [pos] to [oc]. *)
val output_substring : out_channel -> string -> int -> int -> unit

(** Writes the low 8 bits of [n] as a single byte to [oc]. *)
val output_byte : out_channel -> int -> unit

(** Writes a 32-bit big-endian signed integer to [oc]. *)
val output_binary_int : out_channel -> int -> unit

(** Seeks [oc] to absolute byte offset [pos]. *)
val seek_out : out_channel -> int -> unit

(** Returns the current logical write offset of [oc]. *)
val pos_out : out_channel -> int

(** Returns the total byte length of the file underlying [oc]. *)
val out_channel_length : out_channel -> int

(** Flushes and closes [oc]. *)
val close_out : out_channel -> unit

(** Flushes (best-effort) and closes [oc] without raising exceptions on I/O errors. *)
val close_out_noerr : out_channel -> unit

(** Switches binary vs text newline translation mode on [oc]. *)
val set_binary_mode_out : out_channel -> bool -> unit

(** Opens [path] for text reading. *)
val open_in : string -> in_channel

(** Opens [path] for binary reading. *)
val open_in_bin : string -> in_channel

(** Opens [path] for reading with explicit {!open_flag} list and UNIX permission mask. *)
val open_in_gen : open_flag list -> int -> string -> in_channel

(** Reads a single byte as a [char] from [ic], raising {!End_of_file} at EOF. *)
val input_char : in_channel -> char

(** Reads a newline-delimited line from [ic] without the trailing newline, raising {!End_of_file} at EOF. *)
val input_line : in_channel -> string

(** Reads up to [len] bytes from [ic] into [b] at [pos], returning `0` only at EOF (when `len > 0`). *)
val input : in_channel -> bytes -> int -> int -> int

(** Reads exactly [len] bytes from [ic] into [b] at [pos], raising {!End_of_file} on short EOF. *)
val really_input : in_channel -> bytes -> int -> int -> unit

(** Reads exactly [len] bytes from [ic] and returns them as a [string], raising {!End_of_file} on short EOF. *)
val really_input_string : in_channel -> int -> string

(** Reads a single unsigned byte `[0..255]` from [ic], raising {!End_of_file} at EOF. *)
val input_byte : in_channel -> int

(** Reads a 32-bit big-endian signed integer from [ic], raising {!End_of_file} on short EOF. *)
val input_binary_int : in_channel -> int

(** Seeks [ic] to absolute byte offset [pos]. *)
val seek_in : in_channel -> int -> unit

(** Returns the current logical read offset of [ic]. *)
val pos_in : in_channel -> int

(** Returns the total byte length of the file underlying [ic]. *)
val in_channel_length : in_channel -> int

(** Closes [ic]. *)
val close_in : in_channel -> unit

(** Closes [ic] without raising exceptions on I/O errors. *)
val close_in_noerr : in_channel -> unit

(** Switches binary vs text newline translation mode on [ic]. *)
val set_binary_mode_in : in_channel -> bool -> unit

(** 64-bit file offset operations for files exceeding 31/63-bit integer limits. *)
module LargeFile : sig
  (** Seeks [oc] to 64-bit byte offset [pos]. *)
  val seek_out : out_channel -> int64 -> unit

  (** Returns the current 64-bit write offset of [oc]. *)
  val pos_out : out_channel -> int64

  (** Returns the 64-bit byte length of [oc]. *)
  val out_channel_length : out_channel -> int64

  (** Seeks [ic] to 64-bit byte offset [pos]. *)
  val seek_in : in_channel -> int64 -> unit

  (** Returns the current 64-bit read offset of [ic]. *)
  val pos_in : in_channel -> int64

  (** Returns the 64-bit byte length of [ic]. *)
  val in_channel_length : in_channel -> int64
end

(** [at_exit fn] registers [fn] to be executed in LIFO order when the program terminates via {!exit}
    or normal completion of the main domain. Multicore-safe via lock-free atomic push.
    @param fn cleanup callback taking [unit]. *)
val at_exit : (unit -> unit) -> unit

(** [do_at_exit ()] atomically drains and runs all registered {!at_exit} callbacks in LIFO order
    and flushes all open output channels. *)
val do_at_exit : unit -> unit

(** [exit code] runs {!do_at_exit} and terminates the process with status [code].
    @param code OS exit status (`0` for success).
    @return never returns. *)
val exit : int -> 'a

(** Re-exported algebraic effect module from the standard prelude. *)
module Effect = Effect

(** Re-exported sequentially consistent atomic cell module from the standard prelude. *)
module Atomic = Atomic

(** Re-exported multicore domain module from the standard prelude. *)
module Domain = Domain

(** Re-exported deferred evaluation module from the standard prelude. *)
module Lazy = Lazy

(** Re-exported function combinator module from the standard prelude. *)
module Fun = Fun

(** Re-exported mutable array module from the standard prelude. *)
module Array = Array

(** Re-exported OCaml 5.4 covariant immutable array module from the standard prelude. *)
module Iarray = Iarray

(** Re-exported immutable singly-linked list module from the standard prelude. *)
module List = List
