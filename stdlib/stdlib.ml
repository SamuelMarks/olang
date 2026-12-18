(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Stdlib] — core runtime operators,
    predefined exceptions, IEEE-754 floating-point classification, buffered channels, and
    multicore-safe [at_exit] lifecycle management. *)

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

(** Convenience short-circuit exception for local control-flow termination. *)
exception Exit

(** Aborts normal control flow and propagates [exn] with backtrace recording. *)
external raise : exn -> 'a = "%raise"

(** Raises [exn] without capturing a stack backtrace. *)
external raise_notrace : exn -> 'a = "%raise_notrace"

(** [invalid_arg msg] raises [Invalid_argument msg]. *)
let invalid_arg (msg : string) : 'a = raise (Invalid_argument msg)

(** [failwith msg] raises [Failure msg]. *)
let failwith (msg : string) : 'a = raise (Failure msg)

(** Structural equality primitive. *)
external ( = ) : 'a -> 'a -> bool = "%equal"

(** Structural inequality primitive. *)
external ( <> ) : 'a -> 'a -> bool = "%notequal"

(** Structural strict less-than primitive. *)
external ( < ) : 'a -> 'a -> bool = "%lessthan"

(** Structural less-than-or-equal primitive. *)
external ( <= ) : 'a -> 'a -> bool = "%lessequal"

(** Structural strict greater-than primitive. *)
external ( > ) : 'a -> 'a -> bool = "%greaterthan"

(** Structural greater-than-or-equal primitive. *)
external ( >= ) : 'a -> 'a -> bool = "%greaterequal"

(** Total structural comparison primitive. *)
external compare : 'a -> 'a -> int = "%compare"

(** [min x y] returns the smaller of [x] and [y]. *)
let min (x : 'a) (y : 'a) : 'a = if compare x y <= 0 then x else y

(** [max x y] returns the larger of [x] and [y]. *)
let max (x : 'a) (y : 'a) : 'a = if compare x y >= 0 then x else y

(** Physical equality primitive. *)
external ( == ) : 'a -> 'a -> bool = "%eq"

(** Physical inequality primitive. *)
external ( != ) : 'a -> 'a -> bool = "%noteq"

(** Boolean negation primitive. *)
external not : bool -> bool = "%boolnot"

(** Short-circuiting boolean conjunction. *)
let ( && ) (a : bool) (b : bool) : bool = if a then b else false

(** Short-circuiting boolean disjunction. *)
let ( || ) (a : bool) (b : bool) : bool = if a then true else b

(** Reverse application pipeline operator. *)
let ( |> ) (x : 'a) (f : 'a -> 'b) : 'b = f x

(** Right-associative function application operator. *)
let ( @@ ) (f : 'a -> 'b) (x : 'a) : 'b = f x

(** Discards its argument and returns [()]. *)
external ignore : 'a -> unit = "%ignore"

(** Unary 63-bit integer negation. *)
external ( ~- ) : int -> int = "%negint"

(** Unary 63-bit integer identity. *)
external ( ~+ ) : int -> int = "%identity"

(** Returns `n + 1`. *)
let succ (n : int) : int = n + 1

(** Returns `n - 1`. *)
let pred (n : int) : int = n - 1

(** Wrapping 63-bit signed integer addition. *)
external ( + ) : int -> int -> int = "%addint"

(** Wrapping 63-bit signed integer subtraction. *)
external ( - ) : int -> int -> int = "%subint"

(** Wrapping 63-bit signed integer multiplication. *)
external ( * ) : int -> int -> int = "%mulint"

(** Signed truncating integer division. *)
external ( / ) : int -> int -> int = "%divint"

(** Signed truncating integer remainder. *)
external ( mod ) : int -> int -> int = "%modint"

(** Absolute value of a signed integer. *)
let abs (n : int) : int = if n >= 0 then n else -n

(** Bitwise AND on 63-bit integers. *)
external ( land ) : int -> int -> int = "%andint"

(** Bitwise OR on 63-bit integers. *)
external ( lor ) : int -> int -> int = "%orint"

(** Bitwise XOR on 63-bit integers. *)
external ( lxor ) : int -> int -> int = "%xorint"

(** Logical shift left. *)
external ( lsl ) : int -> int -> int = "%lslint"

(** Logical shift right. *)
external ( lsr ) : int -> int -> int = "%lsrint"

(** Arithmetic shift right. *)
external ( asr ) : int -> int -> int = "%asrint"

(** Bitwise complement (`n lxor (-1)`). *)
let lnot (n : int) : int = n lxor -1

(** Smallest 63-bit signed integer (`1 lsl 62`). *)
let min_int : int = 1 lsl 62

(** Largest 63-bit signed integer (`min_int - 1`). *)
let max_int : int = min_int - 1

(** Unary float negation. *)
external ( ~-. ) : float -> float = "%negfloat"

(** Unary float identity. *)
external ( ~+. ) : float -> float = "%identity"

(** IEEE-754 float addition. *)
external ( +. ) : float -> float -> float = "%addfloat"

(** IEEE-754 float subtraction. *)
external ( -. ) : float -> float -> float = "%subfloat"

(** IEEE-754 float multiplication. *)
external ( *. ) : float -> float -> float = "%mulfloat"

(** IEEE-754 float division. *)
external ( /. ) : float -> float -> float = "%divfloat"

(** IEEE-754 float exponentiation. *)
external ( ** ) : float -> float -> float = "caml_power_float"

(** Square root primitive. *)
external sqrt : float -> float = "caml_sqrt_float"

(** Exponential $e^x$ primitive. *)
external exp : float -> float = "caml_exp_float"

(** Natural logarithm primitive. *)
external log : float -> float = "caml_log_float"

(** Base-10 logarithm primitive. *)
external log10 : float -> float = "caml_log10_float"

(** Accurate $e^x - 1$ primitive. *)
external expm1 : float -> float = "caml_expm1_float"

(** Accurate $\ln(1 + x)$ primitive. *)
external log1p : float -> float = "caml_log1p_float"

(** Cosine primitive. *)
external cos : float -> float = "caml_cos_float"

(** Sine primitive. *)
external sin : float -> float = "caml_sin_float"

(** Tangent primitive. *)
external tan : float -> float = "caml_tan_float"

(** Arc-cosine primitive. *)
external acos : float -> float = "caml_acos_float"

(** Arc-sine primitive. *)
external asin : float -> float = "caml_asin_float"

(** Arc-tangent primitive. *)
external atan : float -> float = "caml_atan_float"

(** Two-argument arc-tangent primitive. *)
external atan2 : float -> float -> float = "caml_atan2_float"

(** Euclidean hypotenuse primitive. *)
external hypot : float -> float -> float = "caml_hypot_float"

(** Hyperbolic cosine primitive. *)
external cosh : float -> float = "caml_cosh_float"

(** Hyperbolic sine primitive. *)
external sinh : float -> float = "caml_sinh_float"

(** Hyperbolic tangent primitive. *)
external tanh : float -> float = "caml_tanh_float"

(** Inverse hyperbolic cosine primitive. *)
external acosh : float -> float = "caml_acosh_float"

(** Inverse hyperbolic sine primitive. *)
external asinh : float -> float = "caml_asinh_float"

(** Inverse hyperbolic tangent primitive. *)
external atanh : float -> float = "caml_atanh_float"

(** Ceiling primitive. *)
external ceil : float -> float = "caml_ceil_float"

(** Floor primitive. *)
external floor : float -> float = "caml_floor_float"

(** Floating-point absolute value primitive. *)
external abs_float : float -> float = "%absfloat"

(** IEEE-754 copysign primitive. *)
external copysign : float -> float -> float = "caml_copysign_float"

(** Floating-point remainder `fmod` primitive. *)
external mod_float : float -> float -> float = "caml_fmod_float"

(** Mantissa/exponent decomposition primitive. *)
external frexp : float -> float * int = "caml_frexp_float"

(** Power-of-two scaling primitive. *)
external ldexp : float -> int -> float = "caml_ldexp_float"

(** Fractional/integral split primitive. *)
external modf : float -> float * float = "caml_modf_float"

(** Integer-to-float conversion primitive. *)
external float : int -> float = "%floatofint"

(** Integer-to-float conversion primitive. *)
external float_of_int : int -> float = "%floatofint"

(** Float-to-integer truncation primitive. *)
external truncate : float -> int = "%intoffloat"

(** Float-to-integer truncation primitive. *)
external int_of_float : float -> int = "%intoffloat"

(** Reinterprets raw 64-bit IEEE-754 bits as a [float]. *)
external float_of_bits : int64 -> float = "caml_int64_float_of_bits"

(** Reinterprets a [float] as its raw 64-bit IEEE-754 bit pattern. *)
external bits_of_float : float -> int64 = "caml_int64_bits_of_float"

(** 64-bit bitwise AND for IEEE-754 classification. *)
external i64_and : int64 -> int64 -> int64 = "%int64_and"

(** 64-bit logical shift right for IEEE-754 classification. *)
external i64_lsr : int64 -> int -> int64 = "%int64_lsr"

(** Positive IEEE-754 infinity (`0x7ff0_0000_0000_0000L`). *)
let infinity : float = float_of_bits 0x7ff0000000000000L

(** Negative IEEE-754 infinity (`0xfff0_0000_0000_0000L`). *)
let neg_infinity : float = float_of_bits 0xfff0000000000000L

(** Quiet IEEE-754 NaN (`0x7ff8_0000_0000_0001L`). *)
let nan : float = float_of_bits 0x7ff8000000000001L

(** Largest finite positive IEEE-754 double (`0x7fef_ffff_ffff_ffffL`). *)
let max_float : float = float_of_bits 0x7fefffffffffffffL

(** Smallest positive normalized IEEE-754 double (`0x0010_0000_0000_0000L`). *)
let min_float : float = float_of_bits 0x0010000000000000L

(** Machine epsilon $2^{-52}$ (`0x3cb0_0000_0000_0000L`). *)
let epsilon_float : float = float_of_bits 0x3cb0000000000000L

(** Five-way IEEE-754 floating-point value classification. *)
type fpclass =
  | FP_normal
  | FP_subnormal
  | FP_zero
  | FP_infinite
  | FP_nan

(** [classify_float x] inspects the 11-bit exponent and 52-bit mantissa of [x]. *)
let classify_float (x : float) : fpclass =
  let bits = bits_of_float x in
  let exp_bits = i64_and (i64_lsr bits 52) 0x7ffL in
  let mant_bits = i64_and bits 0x000fffffffffffffL in
  if exp_bits = 0x7ffL then if mant_bits = 0L then FP_infinite else FP_nan
  else if exp_bits = 0L then if mant_bits = 0L then FP_zero else FP_subnormal
  else FP_normal

(** String concatenation primitive. *)
external str_len : string -> int = "caml_ml_string_length"

(** Mutable byte allocation primitive. *)
external create_bytes : int -> bytes = "caml_create_bytes"

(** String-to-bytes copy primitive. *)
external blit_string : string -> int -> bytes -> int -> int -> unit = "caml_blit_string"

(** Bytes-to-string ownership transfer primitive. *)
external unsafe_bytes_to_string : bytes -> string = "caml_string_of_bytes"

(** Concatenates [s1] and [s2] into a freshly allocated string. *)
let ( ^ ) (s1 : string) (s2 : string) : string =
  let l1 = str_len s1 in
  let l2 = str_len s2 in
  if l1 = 0 then s2
  else if l2 = 0 then s1
  else (
    let out = create_bytes (l1 + l2) in
    blit_string s1 0 out 0 l1;
    blit_string s2 0 out l1 l2;
    unsafe_bytes_to_string out)

(** Converts a [char] to its unsigned integer code `[0..255]`. *)
external int_of_char : char -> int = "%identity"

(** Unchecked integer-to-char cast. *)
external unsafe_char_of_int : int -> char = "%identity"

(** Validated integer-to-char conversion. *)
let char_of_int (n : int) : char =
  if n < 0 || n > 255 then invalid_arg "Char.chr" else unsafe_char_of_int n

(** Formats a boolean value as `"true"` or `"false"`. *)
let string_of_bool (b : bool) : string = if b then "true" else "false"

(** Parses `"true"` or `"false"` into `Some b`, or `None` otherwise. *)
let bool_of_string_opt (s : string) : bool option =
  if s = "true" then Some true else if s = "false" then Some false else None

(** Parses `"true"` or `"false"`, raising [Invalid_argument] otherwise. *)
let bool_of_string (s : string) : bool =
  match bool_of_string_opt s with
  | Some b -> b
  | None -> invalid_arg "bool_of_string"

(** Runtime integer formatting primitive. *)
external caml_format_int : string -> int -> string = "caml_format_int"

(** Runtime integer parsing primitive. *)
external int_of_string : string -> int = "caml_int_of_string"

(** Formats [n] in base 10. *)
let string_of_int (n : int) : string = caml_format_int "%d" n

(** Parses an integer literal into `Some n`, returning `None` on [Failure]. *)
let int_of_string_opt (s : string) : int option =
  try Some (int_of_string s) with Failure _ -> None

(** Runtime float formatting primitive. *)
external caml_format_float : string -> float -> string = "caml_format_float"

(** Runtime float parsing primitive. *)
external float_of_string : string -> float = "caml_float_of_string"

(** Unsafe byte fetch on strings. *)
external str_unsafe_get : string -> int -> char = "caml_string_unsafe_get"

(** Formats [x] as a valid OCaml float literal (ensuring a trailing `.` when integer-valued). *)
let string_of_float (x : float) : string =
  match classify_float x with
  | FP_nan -> "nan"
  | FP_infinite -> if x < 0.0 then "-infinity" else "infinity"
  | FP_zero | FP_normal | FP_subnormal ->
      let raw = caml_format_float "%.12g" x in
      let n = str_len raw in
      let rec ok_float_syntax (i : int) : bool =
        if i >= n then true
        else
          let c = str_unsafe_get raw i in
          if (c >= '0' && c <= '9') || c = '-' then ok_float_syntax (i + 1) else false
      in
      if ok_float_syntax 0 then raw ^ "." else raw

(** Parses a float literal into `Some x`, returning `None` on [Failure]. *)
let float_of_string_opt (s : string) : float option =
  try Some (float_of_string s) with Failure _ -> None

(** Projects the first component of a pair. *)
external fst : 'a * 'b -> 'a = "%field0"

(** Projects the second component of a pair. *)
external snd : 'a * 'b -> 'b = "%field1"

(** Reverses a list tail-recursively. *)
let rev_list (xs : 'a list) : 'a list =
  let rec loop (acc : 'a list) (rem : 'a list) : 'a list =
    match rem with
    | [] -> acc
    | h :: t -> loop (h :: acc) t
  in
  loop [] xs

(** Tail-recursive list concatenation (`xs @ ys`). *)
let ( @ ) (xs : 'a list) (ys : 'a list) : 'a list =
  match ys with
  | [] -> xs
  | _ ->
      let rec prepend_rev (rev_xs : 'a list) (acc : 'a list) : 'a list =
        match rev_xs with
        | [] -> acc
        | h :: t -> prepend_rev t (h :: acc)
      in
      prepend_rev (rev_list xs) ys

(** Allocates a mutable reference cell. *)
let ref (x : 'a) : 'a ref = { contents = x }

(** Reads the contents of a reference cell. *)
let ( ! ) (r : 'a ref) : 'a = r.contents

(** Writes the contents of a reference cell. *)
let ( := ) (r : 'a ref) (v : 'a) : unit = r.contents <- v

(** Increments an integer reference by 1. *)
let incr (r : int ref) : unit = r.contents <- r.contents + 1

(** Decrements an integer reference by 1. *)
let decr (r : int ref) : unit = r.contents <- r.contents - 1

(** Flat unboxed IEEE-754 floating-point array representation ([Double_array_tag = 254]). *)
type floatarray = float array

(** Buffered input channel handle backed by an OS file descriptor. *)
type in_channel

(** Buffered output channel handle backed by an OS file descriptor. *)
type out_channel

(** Opens an OS file descriptor into a runtime input channel. *)
external caml_ml_open_descriptor_in : int -> in_channel = "caml_ml_open_descriptor_in"

(** Opens an OS file descriptor into a runtime output channel. *)
external caml_ml_open_descriptor_out : int -> out_channel = "caml_ml_open_descriptor_out"

(** Returns the list of all currently open runtime output channels. *)
external caml_ml_out_channels_list : unit -> out_channel list = "caml_ml_out_channels_list"

(** Flushes an output channel. *)
external flush : out_channel -> unit = "caml_ml_flush"

(** Writes a single character to an output channel. *)
external output_char : out_channel -> char -> unit = "caml_ml_output_char"

(** Writes a single byte to an output channel. *)
external output_byte : out_channel -> int -> unit = "caml_ml_output_char"

(** Writes a 32-bit big-endian integer to an output channel. *)
external output_binary_int : out_channel -> int -> unit = "caml_ml_output_int"

(** Unsafe output of [len] bytes from [string] starting at [pos]. *)
external unsafe_output_string : out_channel -> string -> int -> int -> unit = "caml_ml_output"

(** Unsafe output of [len] bytes from [bytes] starting at [pos]. *)
external unsafe_output_bytes : out_channel -> bytes -> int -> int -> unit = "caml_ml_output_bytes"

(** Returns the length of a [bytes] buffer. *)
external bytes_len : bytes -> int = "caml_ml_bytes_length"

(** Seeks an output channel to 31/63-bit byte offset [pos]. *)
external seek_out : out_channel -> int -> unit = "caml_ml_seek_out"

(** Returns the current 31/63-bit write offset of an output channel. *)
external pos_out : out_channel -> int = "caml_ml_pos_out"

(** Returns the 31/63-bit byte length of an output channel. *)
external out_channel_length : out_channel -> int = "caml_ml_channel_size"

(** Closes an output channel descriptor. *)
external caml_ml_close_channel_out : out_channel -> unit = "caml_ml_close_channel"

(** Sets binary mode on an output channel. *)
external set_binary_mode_out : out_channel -> bool -> unit = "caml_ml_set_binary_mode"

(** Reads a single character from an input channel. *)
external input_char : in_channel -> char = "caml_ml_input_char"

(** Reads a single unsigned byte from an input channel. *)
external input_byte : in_channel -> int = "caml_ml_input_char"

(** Reads a 32-bit big-endian integer from an input channel. *)
external input_binary_int : in_channel -> int = "caml_ml_input_int"

(** Unsafe input of up to [len] bytes into [bytes] at [pos]. *)
external unsafe_input : in_channel -> bytes -> int -> int -> int = "caml_ml_input"

(** Reads a newline-terminated line from an input channel in the runtime. *)
external input_line : in_channel -> string = "caml_ml_input_scan_line_full"

(** Seeks an input channel to 31/63-bit byte offset [pos]. *)
external seek_in : in_channel -> int -> unit = "caml_ml_seek_in"

(** Returns the current 31/63-bit read offset of an input channel. *)
external pos_in : in_channel -> int = "caml_ml_pos_in"

(** Returns the 31/63-bit byte length of an input channel. *)
external in_channel_length : in_channel -> int = "caml_ml_channel_size"

(** Closes an input channel descriptor. *)
external close_in : in_channel -> unit = "caml_ml_close_channel"

(** Sets binary mode on an input channel. *)
external set_binary_mode_in : in_channel -> bool -> unit = "caml_ml_set_binary_mode"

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

(** Opens an OS file descriptor for [path] with {!open_flag} list and mode mask. *)
external caml_sys_open : string -> open_flag list -> int -> int = "caml_sys_open"

(** Terminates the OS process immediately with exit status [code]. *)
external caml_sys_exit : int -> 'a = "caml_sys_exit"

(** Standard buffered input channel (FD 0). *)
let stdin : in_channel = caml_ml_open_descriptor_in 0

(** Standard buffered output channel (FD 1). *)
let stdout : out_channel = caml_ml_open_descriptor_out 1

(** Standard buffered error channel (FD 2). *)
let stderr : out_channel = caml_ml_open_descriptor_out 2

(** Checks whether [flags] includes {!Open_binary}. *)
let rec has_binary_flag (flags : open_flag list) : bool =
  match flags with
  | [] -> false
  | Open_binary :: _ -> true
  | _ :: rest -> has_binary_flag rest

(** Opens [path] for output using [flags] and [perm]. *)
let open_out_gen (flags : open_flag list) (perm : int) (path : string) : out_channel =
  let oc = caml_ml_open_descriptor_out (caml_sys_open path flags perm) in
  set_binary_mode_out oc (has_binary_flag flags);
  oc

(** Opens [path] for text writing. *)
let open_out (path : string) : out_channel =
  open_out_gen [ Open_wronly; Open_creat; Open_trunc; Open_text ] 0o666 path

(** Opens [path] for binary writing. *)
let open_out_bin (path : string) : out_channel =
  open_out_gen [ Open_wronly; Open_creat; Open_trunc; Open_binary ] 0o666 path

(** Flushes all open output channels, ignoring [Sys_error] on closed descriptors. *)
let flush_all () : unit =
  let rec loop (chs : out_channel list) : unit =
    match chs with
    | [] -> ()
    | oc :: rest ->
        (try flush oc with Sys_error _ -> ());
        loop rest
  in
  loop (caml_ml_out_channels_list ())

(** Writes [len] bytes from [b] at [pos] to [oc] with bounds validation. *)
let output (oc : out_channel) (b : bytes) (pos : int) (len : int) : unit =
  if pos < 0 || len < 0 || pos > bytes_len b - len then invalid_arg "output"
  else unsafe_output_bytes oc b pos len

(** Writes [len] bytes from [s] at [pos] to [oc] with bounds validation. *)
let output_substring (oc : out_channel) (s : string) (pos : int) (len : int) : unit =
  if pos < 0 || len < 0 || pos > str_len s - len then invalid_arg "output_substring"
  else unsafe_output_string oc s pos len

(** Writes all bytes of [s] to [oc]. *)
let output_string (oc : out_channel) (s : string) : unit = unsafe_output_string oc s 0 (str_len s)

(** Writes all bytes of [b] to [oc]. *)
let output_bytes (oc : out_channel) (b : bytes) : unit = unsafe_output_bytes oc b 0 (bytes_len b)

(** Flushes and closes [oc]. *)
let close_out (oc : out_channel) : unit =
  flush oc;
  caml_ml_close_channel_out oc

(** Best-effort flush and close of [oc] without raising I/O exceptions. *)
let close_out_noerr (oc : out_channel) : unit =
  (try flush oc with _ -> ());
  try caml_ml_close_channel_out oc with _ -> ()

(** Opens [path] for input using [flags] and [perm]. *)
let open_in_gen (flags : open_flag list) (perm : int) (path : string) : in_channel =
  let ic = caml_ml_open_descriptor_in (caml_sys_open path flags perm) in
  set_binary_mode_in ic (has_binary_flag flags);
  ic

(** Opens [path] for text reading. *)
let open_in (path : string) : in_channel = open_in_gen [ Open_rdonly; Open_text ] 0 path

(** Opens [path] for binary reading. *)
let open_in_bin (path : string) : in_channel = open_in_gen [ Open_rdonly; Open_binary ] 0 path

(** Reads up to [len] bytes from [ic] into [b] at [pos] with bounds validation. *)
let input (ic : in_channel) (b : bytes) (pos : int) (len : int) : int =
  if pos < 0 || len < 0 || pos > bytes_len b - len then invalid_arg "input"
  else if len = 0 then 0
  else unsafe_input ic b pos len

(** Reads exactly [len] bytes from [ic] into [b] at [pos], raising [End_of_file] on short read. *)
let really_input (ic : in_channel) (b : bytes) (pos : int) (len : int) : unit =
  if pos < 0 || len < 0 || pos > bytes_len b - len then invalid_arg "really_input"
  else (
    let rec loop (ofs : int) (rem : int) : unit =
      if rem > 0 then (
        let got = unsafe_input ic b ofs rem in
        if got <= 0 then raise End_of_file else loop (ofs + got) (rem - got))
    in
    loop pos len)

(** Reads exactly [len] bytes from [ic] as a fresh [string]. *)
let really_input_string (ic : in_channel) (len : int) : string =
  if len < 0 then invalid_arg "really_input_string"
  else if len = 0 then ""
  else (
    let buf = create_bytes len in
    really_input ic buf 0 len;
    unsafe_bytes_to_string buf)

(** Closes [ic] without raising exceptions on I/O errors. *)
let close_in_noerr (ic : in_channel) : unit = try close_in ic with _ -> ()

(** Writes a single character to {!stdout}. *)
let print_char (c : char) : unit = output_char stdout c

(** Writes a string to {!stdout}. *)
let print_string (s : string) : unit = output_string stdout s

(** Writes a mutable byte sequence to {!stdout}. *)
let print_bytes (b : bytes) : unit = output_bytes stdout b

(** Writes a decimal integer to {!stdout}. *)
let print_int (n : int) : unit = output_string stdout (string_of_int n)

(** Writes a formatted float to {!stdout}. *)
let print_float (x : float) : unit = output_string stdout (string_of_float x)

(** Writes a string and newline to {!stdout} and flushes {!stdout}. *)
let print_endline (s : string) : unit =
  output_string stdout s;
  output_byte stdout 10;
  flush stdout

(** Writes a newline to {!stdout} and flushes {!stdout}. *)
let print_newline () : unit =
  output_byte stdout 10;
  flush stdout

(** Writes a single character to {!stderr}. *)
let prerr_char (c : char) : unit = output_char stderr c

(** Writes a string to {!stderr}. *)
let prerr_string (s : string) : unit = output_string stderr s

(** Writes a mutable byte sequence to {!stderr}. *)
let prerr_bytes (b : bytes) : unit = output_bytes stderr b

(** Writes a decimal integer to {!stderr}. *)
let prerr_int (n : int) : unit = output_string stderr (string_of_int n)

(** Writes a formatted float to {!stderr}. *)
let prerr_float (x : float) : unit = output_string stderr (string_of_float x)

(** Writes a string and newline to {!stderr} and flushes {!stderr}. *)
let prerr_endline (s : string) : unit =
  output_string stderr s;
  output_char stderr (unsafe_char_of_int 10);
  flush stderr

(** Writes a newline to {!stderr} and flushes {!stderr}. *)
let prerr_newline () : unit =
  output_char stderr (unsafe_char_of_int 10);
  flush stderr

(** Flushes {!stdout} and reads one line from {!stdin}. *)
let read_line () : string =
  flush stdout;
  input_line stdin

(** Reads one line from {!stdin} and parses an integer option. *)
let read_int_opt () : int option = int_of_string_opt (read_line ())

(** Reads one line from {!stdin} and parses an integer. *)
let read_int () : int = int_of_string (read_line ())

(** Reads one line from {!stdin} and parses a float option. *)
let read_float_opt () : float option = float_of_string_opt (read_line ())

(** Reads one line from {!stdin} and parses a float. *)
let read_float () : float = float_of_string (read_line ())

(** 64-bit file offset operations for files exceeding 31/63-bit integer limits. *)
module LargeFile = struct
  (** Seeks [oc] to 64-bit byte offset [pos]. *)
  external seek_out : out_channel -> int64 -> unit = "caml_ml_seek_out_64"

  (** Returns the current 64-bit write offset of [oc]. *)
  external pos_out : out_channel -> int64 = "caml_ml_pos_out_64"

  (** Returns the 64-bit byte length of [oc]. *)
  external out_channel_length : out_channel -> int64 = "caml_ml_channel_size_64"

  (** Seeks [ic] to 64-bit byte offset [pos]. *)
  external seek_in : in_channel -> int64 -> unit = "caml_ml_seek_in_64"

  (** Returns the current 64-bit read offset of [ic]. *)
  external pos_in : in_channel -> int64 = "caml_ml_pos_in_64"

  (** Returns the 64-bit byte length of [ic]. *)
  external in_channel_length : in_channel -> int64 = "caml_ml_channel_size_64"
end

(** Minimal core delayed-sequence types shared with top-level [Seq]. *)
module Seq_base = struct
  (** One-step evaluated sequence view (`Nil` or `Cons (head, tail)`). *)
  type +'a node =
    | Nil
    | Cons of 'a * (unit -> 'a node)

  (** Covariant delayed sequence thunk yielding a {!node}. *)
  type +'a t = unit -> 'a node
end

(** Multicore-safe stack of registered [at_exit] callbacks. *)
let exit_hooks : (unit -> unit) list Atomic.t = Atomic.make []

(** [at_exit fn] atomically pushes [fn] onto the LIFO exit hook stack. *)
let rec at_exit (fn : unit -> unit) : unit =
  let old_hooks = Atomic.get exit_hooks in
  if not (Atomic.compare_and_set exit_hooks old_hooks (fn :: old_hooks)) then at_exit fn

(** [do_at_exit ()] atomically drains and runs all registered hooks (including hooks registered
    by other hooks) and flushes all open output channels. *)
let rec do_at_exit () : unit =
  let batch = Atomic.exchange exit_hooks [] in
  (match batch with
  | [] -> ()
  | _ ->
      let rec run (fns : (unit -> unit) list) : unit =
        match fns with
        | [] -> ()
        | f :: rest ->
            f ();
            run rest
      in
      run batch;
      do_at_exit ());
  flush_all ()

(** [exit code] runs {!do_at_exit} and terminates the process with status [code]. *)
let exit (code : int) : 'a =
  do_at_exit ();
  caml_sys_exit code

(** Registers {!do_at_exit} with the runtime shutdown hook table when [Stdlib] initializes. *)
external register_at_exit_runner : string -> (unit -> unit) -> unit = "caml_register_named_value"

let () = register_at_exit_runner "__olang_do_at_exit" do_at_exit

(** Six-parameter typed format-string GADT re-exported from {!CamlinternalFormatBasics.format6}. *)
type ('a, 'b, 'c, 'd, 'e, 'f) format6 =
  ('a, 'b, 'c, 'd, 'e, 'f) CamlinternalFormatBasics.format6

(** Four-parameter typed format-string abbreviation over {!format6}. *)
type ('a, 'b, 'c, 'd) format4 = ('a, 'b, 'c, 'c, 'c, 'd) format6

(** Three-parameter typed format-string abbreviation over {!format4}. *)
type ('a, 'b, 'c) format = ('a, 'b, 'c, 'c) format4

(** [string_of_format fmt] extracts the canonical source format string stored in [fmt].
    @param fmt Typed format value.
    @return Source format string. *)
let string_of_format (fmt : ('a, 'b, 'c, 'd, 'e, 'f) format6) : string =
  match fmt with CamlinternalFormatBasics.Format (_tree, str) -> str

(** [format_of_string fmt] coerces a compile-time format-string literal to {!format6}.
    @param fmt Compile-time format-string literal.
    @return Typed {!format6} value. *)
external format_of_string :
  ('a, 'b, 'c, 'd, 'e, 'f) format6 -> ('a, 'b, 'c, 'd, 'e, 'f) format6 = "%identity"

(** [fmt1 ^^ fmt2] concatenates two typed format values sequentially.
    @param fmt1 Prefix format value.
    @param fmt2 Suffix format value.
    @return Concatenated format value. *)
let ( ^^ )
    (fmt1 : ('a, 'b, 'c, 'd, 'e, 'f) format6)
    (fmt2 : ('f, 'b, 'c, 'e, 'g, 'h) format6) : ('a, 'b, 'c, 'd, 'g, 'h) format6 =
  match (fmt1, fmt2) with
  | CamlinternalFormatBasics.Format (f1, s1), CamlinternalFormatBasics.Format (f2, s2) ->
      CamlinternalFormatBasics.Format
        (CamlinternalFormatBasics.concat_fmt f1 f2, s1 ^ "%," ^ s2)

(** Standard library companion module alias for [Arg]. *)
module Arg = Arg

(** Standard library companion module alias for [Array]. *)
module Array = Array

(** Standard library companion module alias for [ArrayLabels]. *)
module ArrayLabels = ArrayLabels

(** Standard library companion module alias for [Atomic]. *)
module Atomic = Atomic

(** Standard library companion module alias for [Bigarray]. *)
module Bigarray = Bigarray

(** Standard library companion module alias for [Bool]. *)
module Bool = Bool

(** Standard library companion module alias for [Buffer]. *)
module Buffer = Buffer

(** Standard library companion module alias for [Bytes]. *)
module Bytes = Bytes

(** Standard library companion module alias for [BytesLabels]. *)
module BytesLabels = BytesLabels

(** Standard library companion module alias for [Callback]. *)
module Callback = Callback

(** Standard library companion module alias for [Char]. *)
module Char = Char

(** Standard library companion module alias for [Complex]. *)
module Complex = Complex

(** Standard library companion module alias for [Condition]. *)
module Condition = Condition

(** Standard library companion module alias for [Digest]. *)
module Digest = Digest

(** Standard library companion module alias for [Domain]. *)
module Domain = Domain

(** Standard library companion module alias for [Dynarray]. *)
module Dynarray = Dynarray

(** Standard library companion module alias for [Effect]. *)
module Effect = Effect

(** Standard library companion module alias for [Either]. *)
module Either = Either

(** Standard library companion module alias for [Ephemeron]. *)
module Ephemeron = Ephemeron

(** Standard library companion module alias for [Filename]. *)
module Filename = Filename

(** Standard library companion module alias for [Float]. *)
module Float = Float

(** Standard library companion module alias for [Format]. *)
module Format = Format

(** Standard library companion module alias for [Fun]. *)
module Fun = Fun

(** Standard library companion module alias for [Gc]. *)
module Gc = Gc

(** Standard library companion module alias for [Hashtbl]. *)
module Hashtbl = Hashtbl

(** Standard library companion module alias for [Iarray]. *)
module Iarray = Iarray

(** Standard library companion module alias for [In_channel]. *)
module In_channel = In_channel

(** Standard library companion module alias for [Int]. *)
module Int = Int

(** Standard library companion module alias for [Int32]. *)
module Int32 = Int32

(** Standard library companion module alias for [Int64]. *)
module Int64 = Int64

(** Standard library companion module alias for [Lazy]. *)
module Lazy = Lazy

(** Standard library companion module alias for [Lexing]. *)
module Lexing = Lexing

(** Standard library companion module alias for [List]. *)
module List = List

(** Standard library companion module alias for [ListLabels]. *)
module ListLabels = ListLabels

(** Standard library companion module alias for [Map]. *)
module Map = Map

(** Standard library companion module alias for [Marshal]. *)
module Marshal = Marshal

(** Standard library companion module alias for [MoreLabels]. *)
module MoreLabels = MoreLabels

(** Standard library companion module alias for [Mutex]. *)
module Mutex = Mutex

(** Standard library companion module alias for [Nativeint]. *)
module Nativeint = Nativeint

(** Standard library companion module alias for [Obj]. *)
module Obj = Obj

(** Standard library companion module alias for [Oo]. *)
module Oo = Oo

(** Standard library companion module alias for [Option]. *)
module Option = Option

(** Standard library companion module alias for [Out_channel]. *)
module Out_channel = Out_channel

(** Standard library companion module alias for [Pair]. *)
module Pair = Pair

(** Standard library companion module alias for [Parsing]. *)
module Parsing = Parsing

(** Standard library companion module alias for [Pqueue]. *)
module Pqueue = Pqueue

(** Standard library companion module alias for [Printexc]. *)
module Printexc = Printexc

(** Standard library companion module alias for [Printf]. *)
module Printf = Printf

(** Standard library companion module alias for [Queue]. *)
module Queue = Queue

(** Standard library companion module alias for [Random]. *)
module Random = Random

(** Standard library companion module alias for [Repr]. *)
module Repr = Repr

(** Standard library companion module alias for [Result]. *)
module Result = Result

(** Standard library companion module alias for [Scanf]. *)
module Scanf = Scanf

(** Standard library companion module alias for [Semaphore]. *)
module Semaphore = Semaphore

(** Standard library companion module alias for [Seq]. *)
module Seq = Seq

(** Standard library companion module alias for [Set]. *)
module Set = Set

(** Standard library companion module alias for [Stack]. *)
module Stack = Stack

(** Standard library companion module alias for [StdLabels]. *)
module StdLabels = StdLabels

(** Standard library companion module alias for [String]. *)
module String = String

(** Standard library companion module alias for [StringLabels]. *)
module StringLabels = StringLabels

(** Standard library companion module alias for [Sys]. *)
module Sys = Sys

(** Standard library companion module alias for [Type]. *)
module Type = Type

(** Standard library companion module alias for [Uchar]. *)
module Uchar = Uchar

(** Standard library companion module alias for [Unit]. *)
module Unit = Unit

(** Standard library companion module alias for [Weak]. *)
module Weak = Weak

