(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Digest] — pure-OCaml
    RFC 1321 [MD5] and RFC 7693 [BLAKE128] / [BLAKE256] / [BLAKE512] engines. *)

type in_channel = Stdlib.in_channel
type out_channel = Stdlib.out_channel
let open_in_bin = Stdlib.open_in_bin
let close_in_noerr = Stdlib.close_in_noerr

(** Allocates a fresh mutable [bytes] buffer of length [n]. *)
external create_bytes : int -> bytes = "caml_create_bytes"

(** Returns byte length of [b]. *)
external bytes_length : bytes -> int = "caml_ml_bytes_length" [@@noalloc]

(** Unchecked byte read at [i] in [b]. *)
external bytes_unsafe_get : bytes -> int -> char = "%bytes_unsafe_get"

(** Unchecked byte write at [i] in [b]. *)
external bytes_unsafe_set : bytes -> int -> char -> unit = "%bytes_unsafe_set"

(** Copies [len] bytes from [src] at [srcoff] into [dst] at [dstoff]. *)
external blit_bytes : bytes -> int -> bytes -> int -> int -> unit = "caml_blit_bytes" [@@noalloc]

(** Copies [len] bytes from [string] [src] at [srcoff] into [dst] at [dstoff]. *)
external blit_string : string -> int -> bytes -> int -> int -> unit = "caml_blit_string" [@@noalloc]

(** Freezes a freshly allocated private [bytes] buffer into an immutable [string]. *)
external unsafe_to_string : bytes -> string = "caml_string_of_bytes"

(** Converts byte integer [0 .. 255] to [char]. *)
external unsafe_chr : int -> char = "%identity"

(** Extracts unsigned byte integer [0 .. 255] from [char]. *)
external char_code : char -> int = "%identity"

(** Reads up to [len] bytes from [ic] into [dst] at [ofs]. *)
external ml_input : in_channel -> bytes -> int -> int -> int = "caml_ml_input"

(** Writes [len] bytes from [string] [src] at [ofs] to [oc]. *)
external ml_output : out_channel -> string -> int -> int -> unit = "caml_ml_output"

(** 32-bit wrapping addition. *)
external i32_add : int32 -> int32 -> int32 = "%int32_add"

(** 32-bit bitwise AND. *)
external i32_and : int32 -> int32 -> int32 = "%int32_and"

(** 32-bit bitwise OR. *)
external i32_or : int32 -> int32 -> int32 = "%int32_or"

(** 32-bit bitwise XOR. *)
external i32_xor : int32 -> int32 -> int32 = "%int32_xor"

(** 32-bit left shift. *)
external i32_lsl : int32 -> int -> int32 = "%int32_lsl"

(** 32-bit logical right shift. *)
external i32_lsr : int32 -> int -> int32 = "%int32_lsr"

(** Widens [int] to [int32]. *)
external i32_of_int : int -> int32 = "%int32_of_int"

(** Truncates [int32] to [int]. *)
external i32_to_int : int32 -> int = "%int32_to_int"

(** 64-bit wrapping addition. *)
external i64_add : int64 -> int64 -> int64 = "%int64_add"

(** 64-bit bitwise OR. *)
external i64_or : int64 -> int64 -> int64 = "%int64_or"

(** 64-bit bitwise XOR. *)
external i64_xor : int64 -> int64 -> int64 = "%int64_xor"

(** 64-bit left shift. *)
external i64_lsl : int64 -> int -> int64 = "%int64_lsl"

(** 64-bit logical right shift. *)
external i64_lsr : int64 -> int -> int64 = "%int64_lsr"

(** Widens [int] to [int64]. *)
external i64_of_int : int -> int64 = "%int64_of_int"

(** Truncates [int64] to [int]. *)
external i64_to_int : int64 -> int = "%int64_to_int"

(** Shared digest module signature. *)
module type S = sig
  (** Binary digest string type. *)
  type t = string
  (** Digest byte length. *)
  val hash_length : int
  (** Lexicographic digest comparison. *)
  val compare : t -> t -> int
  (** Digest byte equality. *)
  val equal : t -> t -> bool
  (** Hashes a string. *)
  val string : string -> t
  (** Hashes a byte sequence. *)
  val bytes : bytes -> t
  (** Hashes a string slice. *)
  val substring : string -> int -> int -> t
  (** Hashes a byte slice. *)
  val subbytes : bytes -> int -> int -> t
  (** Hashes bytes from an input channel. *)
  val channel : in_channel -> int -> t
  (** Hashes an entire binary file. *)
  val file : string -> t
  (** Writes binary digest to an output channel. *)
  val output : out_channel -> t -> unit
  (** Reads binary digest from an input channel. *)
  val input : in_channel -> t
  (** Formats binary digest as lowercase hex. *)
  val to_hex : t -> string
  (** Decodes hex string into binary digest. *)
  val of_hex : string -> t
  (** Alias for {!of_hex}. *)
  val from_hex : string -> t
end

(** Lexicographically compares two strings byte-by-byte. *)
let compare_raw (a : string) (b : string) : int =
  let la = String.length a in
  let lb = String.length b in
  let common = if la < lb then la else lb in
  let rec loop (i : int) : int =
    if i >= common then
      if la < lb then -1 else if la > lb then 1 else 0
    else begin
      let ca = char_code a.[i] in
      let cb = char_code b.[i] in
      if ca <> cb then ca - cb else loop (i + 1)
    end
  in
  loop 0

(** Constant-time-friendly byte equality over equal-length strings. *)
let equal_raw (a : string) (b : string) : bool =
  let la = String.length a in
  if la <> String.length b then
    false
  else begin
    let diff = ref 0 in
    for i = 0 to la - 1 do
      diff := !diff lor (char_code a.[i] lxor char_code b.[i])
    done;
    !diff = 0
  end

(** Maps nibble [0 .. 15] to lowercase ASCII hex character. *)
let hex_digit (n : int) : char =
  if n < 10 then unsafe_chr (48 + n) else unsafe_chr (87 + n)

(** Parses a single ASCII hex character into [0 .. 15], raising [Invalid_argument] otherwise. *)
let parse_hex_nibble (fn_name : string) (c : char) : int =
  if c >= '0' && c <= '9' then char_code c - 48
  else if c >= 'a' && c <= 'f' then char_code c - 87
  else if c >= 'A' && c <= 'F' then char_code c - 55
  else invalid_arg fn_name

(** Encodes a [hash_len]-byte binary digest as lowercase hexadecimal. *)
let encode_hex (fn_name : string) (hash_len : int) (d : string) : string =
  if String.length d <> hash_len then
    invalid_arg fn_name
  else begin
    let out = create_bytes (hash_len lsl 1) in
    for i = 0 to hash_len - 1 do
      let x = char_code d.[i] in
      bytes_unsafe_set out (i lsl 1) (hex_digit (x lsr 4));
      bytes_unsafe_set out ((i lsl 1) + 1) (hex_digit (x land 0x0F))
    done;
    unsafe_to_string out
  end

(** Decodes a [2 * hash_len]-character hex string into a binary digest. *)
let decode_hex (fn_name : string) (hash_len : int) (h : string) : string =
  if String.length h <> (hash_len lsl 1) then
    invalid_arg fn_name
  else begin
    let out = create_bytes hash_len in
    for i = 0 to hash_len - 1 do
      let hi = parse_hex_nibble fn_name h.[i lsl 1] in
      let lo = parse_hex_nibble fn_name h.[(i lsl 1) + 1] in
      bytes_unsafe_set out i (unsafe_chr ((hi lsl 4) lor lo))
    done;
    unsafe_to_string out
  end

(** Reads all requested bytes from [ic] into a fresh [bytes] buffer. *)
let read_channel_bytes (ic : in_channel) (len : int) : bytes =
  if len >= 0 then begin
    let buf = create_bytes len in
    let pos = ref 0 in
    while !pos < len do
      let got = ml_input ic buf !pos (len - !pos) in
      if got <= 0 then raise End_of_file;
      pos := !pos + got
    done;
    buf
  end else begin
    let acc = Buffer.create 4096 in
    let scratch = create_bytes 4096 in
    let eof = ref false in
    while not !eof do
      let got = ml_input ic scratch 0 4096 in
      if got <= 0 then
        eof := true
      else
        Buffer.add_subbytes acc scratch 0 got
    done;
    Buffer.to_bytes acc
  end

(** Rotates 32-bit word [x] left by [s] bits. *)
let rotl32 (x : int32) (s : int) : int32 =
  i32_or (i32_lsl x s) (i32_lsr x (32 - s))

(** Bitwise complement of 32-bit word [x]. *)
let i32_not (x : int32) : int32 =
  i32_xor x (-1l)

(** RFC 1321 per-round left-rotation schedule [s[0 .. 63]]. *)
let md5_shifts : int array = [|
  7; 12; 17; 22; 7; 12; 17; 22; 7; 12; 17; 22; 7; 12; 17; 22;
  5;  9; 14; 20; 5;  9; 14; 20; 5;  9; 14; 20; 5;  9; 14; 20;
  4; 11; 16; 23; 4; 11; 16; 23; 4; 11; 16; 23; 4; 11; 16; 23;
  6; 10; 15; 21; 6; 10; 15; 21; 6; 10; 15; 21; 6; 10; 15; 21
|]

(** RFC 1321 sine-derived additive constants [K[0 .. 63]]. *)
let md5_k : int32 array = [|
  0xd76aa478l; 0xe8c7b756l; 0x242070dbl; 0xc1bdceeel;
  0xf57c0fafl; 0x4787c62al; 0xa8304613l; 0xfd469501l;
  0x698098d8l; 0x8b44f7afl; 0xffff5bb1l; 0x895cd7bel;
  0x6b901122l; 0xfd987193l; 0xa679438el; 0x49b40821l;
  0xf61e2562l; 0xc040b340l; 0x265e5a51l; 0xe9b6c7aal;
  0xd62f105dl; 0x02441453l; 0xd8a1e681l; 0xe7d3fbc8l;
  0x21e1cde6l; 0xc33707d6l; 0xf4d50d87l; 0x455a14edl;
  0xa9e3e905l; 0xfcefa3f8l; 0x676f02d9l; 0x8d2a4c8al;
  0xfffa3942l; 0x8771f681l; 0x6d9d6122l; 0xfde5380cl;
  0xa4beea44l; 0x4bdecfa9l; 0xf6bb4b60l; 0xbebfbc70l;
  0x289b7ec6l; 0xeaa127fal; 0xd4ef3085l; 0x04881d05l;
  0xd9d4d039l; 0xe6db99e5l; 0x1fa27cf8l; 0xc4ac5665l;
  0xf4292244l; 0x432aff97l; 0xab9423a7l; 0xfc93a039l;
  0x655b59c3l; 0x8f0ccc92l; 0xffeff47dl; 0x85845dd1l;
  0x6fa87e4fl; 0xfe2ce6e0l; 0xa3014314l; 0x4e0811a1l;
  0xf7537e82l; 0xbd3af235l; 0x2ad7d2bbl; 0xeb86d391l
|]

(** Decodes little-endian 32-bit word from [buf] at [ofs]. *)
let get_u32_le (buf : bytes) (ofs : int) : int32 =
  let b0 = i32_of_int (char_code (bytes_unsafe_get buf ofs)) in
  let b1 = i32_lsl (i32_of_int (char_code (bytes_unsafe_get buf (ofs + 1)))) 8 in
  let b2 = i32_lsl (i32_of_int (char_code (bytes_unsafe_get buf (ofs + 2)))) 16 in
  let b3 = i32_lsl (i32_of_int (char_code (bytes_unsafe_get buf (ofs + 3)))) 24 in
  i32_or (i32_or b0 b1) (i32_or b2 b3)

(** Stores 32-bit word [v] in little-endian at [ofs] in [buf]. *)
let put_u32_le (buf : bytes) (ofs : int) (v : int32) : unit =
  bytes_unsafe_set buf ofs (unsafe_chr (i32_to_int v land 0xFF));
  bytes_unsafe_set buf (ofs + 1) (unsafe_chr (i32_to_int (i32_lsr v 8) land 0xFF));
  bytes_unsafe_set buf (ofs + 2) (unsafe_chr (i32_to_int (i32_lsr v 16) land 0xFF));
  bytes_unsafe_set buf (ofs + 3) (unsafe_chr (i32_to_int (i32_lsr v 24) land 0xFF))

(** Computes the 16-byte RFC 1321 MD5 digest of [src.(ofs .. ofs + len - 1)]. *)
let compute_md5_subbytes (src : bytes) (ofs : int) (len : int) : string =
  let rem = (len + 1) land 63 in
  let zero_pad = if rem <= 56 then 56 - rem else 120 - rem in
  let total_len = len + 1 + zero_pad + 8 in
  let msg = create_bytes total_len in
  for idx = 0 to total_len - 1 do
    bytes_unsafe_set msg idx '\000'
  done;
  if len > 0 then blit_bytes src ofs msg 0 len;
  bytes_unsafe_set msg len (unsafe_chr 0x80);
  let bit_len = i64_lsl (i64_of_int len) 3 in
  for k = 0 to 7 do
    bytes_unsafe_set msg (total_len - 8 + k) (unsafe_chr (i64_to_int (i64_lsr bit_len (k lsl 3)) land 0xFF))
  done;
  let a0 = ref 0x67452301l in
  let b0 = ref 0xefcdab89l in
  let c0 = ref 0x98badcfel in
  let d0 = ref 0x10325476l in
  let m = Array.make 16 0l in
  let nblocks = total_len lsr 6 in
  for blk = 0 to nblocks - 1 do
    let base = blk lsl 6 in
    for j = 0 to 15 do
      Array.unsafe_set m j (get_u32_le msg (base + (j lsl 2)))
    done;
    let a = ref !a0 in
    let b = ref !b0 in
    let c = ref !c0 in
    let d = ref !d0 in
    for i = 0 to 63 do
      let (f, g) =
        if i < 16 then
          (i32_or (i32_and !b !c) (i32_and (i32_not !b) !d), i)
        else if i < 32 then
          (i32_or (i32_and !d !b) (i32_and (i32_not !d) !c), (5 * i + 1) land 15)
        else if i < 48 then
          (i32_xor !b (i32_xor !c !d), (3 * i + 5) land 15)
        else
          (i32_xor !c (i32_or !b (i32_not !d)), (7 * i) land 15)
      in
      let sum =
        i32_add
          (i32_add !a f)
          (i32_add (Array.unsafe_get md5_k i) (Array.unsafe_get m g))
      in
      a := !d;
      d := !c;
      c := !b;
      b := i32_add !b (rotl32 sum (Array.unsafe_get md5_shifts i))
    done;
    a0 := i32_add !a0 !a;
    b0 := i32_add !b0 !b;
    c0 := i32_add !c0 !c;
    d0 := i32_add !d0 !d
  done;
  let out = create_bytes 16 in
  put_u32_le out 0 !a0;
  put_u32_le out 4 !b0;
  put_u32_le out 8 !c0;
  put_u32_le out 12 !d0;
  unsafe_to_string out

(** Rotates 64-bit word [x] right by [r] bits. *)
let rotr64 (x : int64) (r : int) : int64 =
  i64_or (i64_lsr x r) (i64_lsl x (64 - r))

(** RFC 7693 BLAKE2b initialization vector [IV[0 .. 7]]. *)
let blake2b_iv : int64 array = [|
  0x6a09e667f3bcc908L; 0xbb67ae8584caa73bL;
  0x3c6ef372fe94f82bL; 0xa54ff53a5f1d36f1L;
  0x510e527fade682d1L; 0x9b05688c2b3e6c1fL;
  0x1f83d9abfb41bd6bL; 0x5be0cd19137e2179L
|]

(** RFC 7693 BLAKE2b message word permutation schedule [SIGMA[0 .. 9]]. *)
let blake2b_sigma : int array array = [|
  [|  0;  1;  2;  3;  4;  5;  6;  7;  8;  9; 10; 11; 12; 13; 14; 15 |];
  [| 14; 10;  4;  8;  9; 15; 13;  6;  1; 12;  0;  2; 11;  7;  5;  3 |];
  [| 11;  8; 12;  0;  5;  2; 15; 13; 10; 14;  3;  6;  7;  1;  9;  4 |];
  [|  7;  9;  3;  1; 13; 12; 11; 14;  2;  6;  5; 10;  4;  0; 15;  8 |];
  [|  9;  0;  5;  7;  2;  4; 10; 15; 14;  1; 11; 12;  6;  8;  3; 13 |];
  [|  2; 12;  6; 10;  0; 11;  8;  3;  4; 13;  7;  5; 15; 14;  1;  9 |];
  [| 12;  5;  1; 15; 14; 13;  4; 10;  0;  7;  6;  3;  9;  2;  8; 11 |];
  [| 13; 11;  7; 14; 12;  1;  3;  9;  5;  0; 15;  4;  8;  6;  2; 10 |];
  [|  6; 15; 14;  9; 11;  3;  0;  8; 12;  2; 13;  7;  1;  4; 10;  5 |];
  [| 10;  2;  8;  4;  7;  6;  1;  5; 15; 11;  9; 14;  3; 12; 13;  0 |]
|]

(** Decodes little-endian 64-bit word from [buf] at [ofs]. *)
let get_u64_le (buf : bytes) (ofs : int) : int64 =
  let acc = ref 0L in
  for k = 0 to 7 do
    let byte = i64_of_int (char_code (bytes_unsafe_get buf (ofs + k))) in
    acc := i64_or !acc (i64_lsl byte (k lsl 3))
  done;
  !acc

(** Applies one RFC 7693 BLAKE2b quarter-round [G(v, a, b, c, d, x, y)]. *)
let blake2b_g
    (v : int64 array)
    (a : int)
    (b : int)
    (c : int)
    (d : int)
    (x : int64)
    (y : int64) : unit =
  let va = i64_add (i64_add (Array.unsafe_get v a) (Array.unsafe_get v b)) x in
  Array.unsafe_set v a va;
  let vd = rotr64 (i64_xor (Array.unsafe_get v d) va) 32 in
  Array.unsafe_set v d vd;
  let vc = i64_add (Array.unsafe_get v c) vd in
  Array.unsafe_set v c vc;
  let vb = rotr64 (i64_xor (Array.unsafe_get v b) vc) 24 in
  Array.unsafe_set v b vb;
  let va2 = i64_add (i64_add va vb) y in
  Array.unsafe_set v a va2;
  let vd2 = rotr64 (i64_xor vd va2) 16 in
  Array.unsafe_set v d vd2;
  let vc2 = i64_add vc vd2 in
  Array.unsafe_set v c vc2;
  let vb2 = rotr64 (i64_xor vb vc2) 63 in
  Array.unsafe_set v b vb2

(** Compresses one 128-byte BLAKE2b block [m] into chaining state [h]. *)
let blake2b_compress
    (h : int64 array)
    (m : int64 array)
    (t_lo : int64)
    (is_last : bool) : unit =
  let v = Array.make 16 0L in
  for i = 0 to 7 do
    Array.unsafe_set v i (Array.unsafe_get h i);
    Array.unsafe_set v (8 + i) (Array.unsafe_get blake2b_iv i)
  done;
  Array.unsafe_set v 12 (i64_xor (Array.unsafe_get v 12) t_lo);
  if is_last then
    Array.unsafe_set v 14 (i64_xor (Array.unsafe_get v 14) (-1L));
  for r = 0 to 11 do
    let s = Array.unsafe_get blake2b_sigma (r mod 10) in
    let w (idx : int) : int64 = Array.unsafe_get m (Array.unsafe_get s idx) in
    blake2b_g v 0 4  8 12 (w  0) (w  1);
    blake2b_g v 1 5  9 13 (w  2) (w  3);
    blake2b_g v 2 6 10 14 (w  4) (w  5);
    blake2b_g v 3 7 11 15 (w  6) (w  7);
    blake2b_g v 0 5 10 15 (w  8) (w  9);
    blake2b_g v 1 6 11 12 (w 10) (w 11);
    blake2b_g v 2 7  8 13 (w 12) (w 13);
    blake2b_g v 3 4  9 14 (w 14) (w 15)
  done;
  for i = 0 to 7 do
    let hi = Array.unsafe_get h i in
    let vi = Array.unsafe_get v i in
    let vi8 = Array.unsafe_get v (i + 8) in
    Array.unsafe_set h i (i64_xor hi (i64_xor vi vi8))
  done

(** Computes an unkeyed [nn]-byte RFC 7693 BLAKE2b digest of [src.(ofs .. ofs + len - 1)]. *)
let compute_blake2b_subbytes (nn : int) (src : bytes) (ofs : int) (len : int) : string =
  let h = Array.copy blake2b_iv in
  let param0 = i64_or 0x01010000L (i64_of_int nn) in
  Array.unsafe_set h 0 (i64_xor (Array.unsafe_get h 0) param0);
  let m = Array.make 16 0L in
  let block = create_bytes 128 in
  let pos = ref 0 in
  while !pos + 128 < len do
    let base = ofs + !pos in
    for j = 0 to 15 do
      Array.unsafe_set m j (get_u64_le src (base + (j lsl 3)))
    done;
    pos := !pos + 128;
    blake2b_compress h m (i64_of_int !pos) false
  done;
  let rem = len - !pos in
  for k = 0 to 127 do
    bytes_unsafe_set block k '\000'
  done;
  if rem > 0 then blit_bytes src (ofs + !pos) block 0 rem;
  for j = 0 to 15 do
    Array.unsafe_set m j (get_u64_le block (j lsl 3))
  done;
  blake2b_compress h m (i64_of_int len) true;
  let out = create_bytes nn in
  for i = 0 to nn - 1 do
    let word = Array.unsafe_get h (i lsr 3) in
    let shift = (i land 7) lsl 3 in
    bytes_unsafe_set out i (unsafe_chr (i64_to_int (i64_lsr word shift) land 0xFF))
  done;
  unsafe_to_string out

(** Functor instantiating {!S} from a primitive [(bytes -> ofs -> len -> digest)] kernel. *)
module MakeDigest (K : sig
  (** Module prefix used in [Invalid_argument] diagnostics. *)
  val name : string
  (** Fixed binary digest byte width. *)
  val hash_length : int
  (** Core slice digest kernel over validated bounds. *)
  val hash_subbytes : bytes -> int -> int -> string
end) : S = struct
  (** Raw binary digest string. *)
  type t = string

  (** Digest byte width. *)
  let hash_length : int = K.hash_length

  (** Lexicographic byte comparison. *)
  let compare (d1 : t) (d2 : t) : int = compare_raw d1 d2

  (** Constant-time-friendly byte equality. *)
  let equal (d1 : t) (d2 : t) : bool = equal_raw d1 d2

  (** Hashes byte slice [b.(ofs .. ofs + len - 1)]. *)
  let subbytes (b : bytes) (ofs : int) (len : int) : t =
    if ofs < 0 || len < 0 || ofs > bytes_length b - len then
      invalid_arg (K.name ^ ".subbytes")
    else
      K.hash_subbytes b ofs len

  (** Hashes entire [bytes] buffer [b]. *)
  let bytes (b : bytes) : t =
    K.hash_subbytes b 0 (bytes_length b)

  (** Hashes string slice [s.(ofs .. ofs + len - 1)]. *)
  let substring (s : string) (ofs : int) (len : int) : t =
    if ofs < 0 || len < 0 || ofs > String.length s - len then
      invalid_arg (K.name ^ ".substring")
    else begin
      let tmp = create_bytes len in
      if len > 0 then blit_string s ofs tmp 0 len;
      K.hash_subbytes tmp 0 len
    end

  (** Hashes entire [string] [s]. *)
  let string (s : string) : t =
    substring s 0 (String.length s)

  (** Hashes [len] bytes (or until EOF when [len < 0]) from [ic]. *)
  let channel (ic : in_channel) (len : int) : t =
    let buf = read_channel_bytes ic len in
    bytes buf

  (** Hashes complete file at [filename]. *)
  let file (filename : string) : t =
    let ic = open_in_bin filename in
    try
      let d = channel ic (-1) in
      close_in_noerr ic;
      d
    with exn ->
      close_in_noerr ic;
      raise exn

  (** Writes raw digest [d] to [oc]. *)
  let output (oc : out_channel) (d : t) : unit =
    if String.length d <> hash_length then
      invalid_arg (K.name ^ ".output")
    else
      ml_output oc d 0 hash_length

  (** Reads a raw [hash_length]-byte digest from [ic]. *)
  let input (ic : in_channel) : t =
    unsafe_to_string (read_channel_bytes ic hash_length)

  (** Formats [d] as lowercase hex. *)
  let to_hex (d : t) : string =
    encode_hex (K.name ^ ".to_hex") hash_length d

  (** Parses hex string [h] into a binary digest. *)
  let of_hex (h : string) : t =
    decode_hex (K.name ^ ".of_hex") hash_length h

  (** Alias for {!of_hex}. *)
  let from_hex : string -> t = of_hex
end

(** Clean-room RFC 1321 128-bit MD5 module. *)
module MD5 = MakeDigest (struct
  let name = "Digest.MD5"
  let hash_length = 16
  let hash_subbytes = compute_md5_subbytes
end)

(** Clean-room RFC 7693 128-bit BLAKE2b-128 module. *)
module BLAKE128 = MakeDigest (struct
  let name = "Digest.BLAKE128"
  let hash_length = 16
  let hash_subbytes = compute_blake2b_subbytes 16
end)

(** Clean-room RFC 7693 256-bit BLAKE2b-256 module. *)
module BLAKE256 = MakeDigest (struct
  let name = "Digest.BLAKE256"
  let hash_length = 32
  let hash_subbytes = compute_blake2b_subbytes 32
end)

(** Clean-room RFC 7693 512-bit BLAKE2b-512 module. *)
module BLAKE512 = MakeDigest (struct
  let name = "Digest.BLAKE512"
  let hash_length = 64
  let hash_subbytes = compute_blake2b_subbytes 64
end)

(** Default 16-byte MD5 digest type alias. *)
type t = MD5.t

(** Lexicographically compares two MD5 digests. *)
let compare : t -> t -> int = MD5.compare

(** Tests byte equality of two MD5 digests. *)
let equal : t -> t -> bool = MD5.equal

(** Computes MD5 digest of [s]. *)
let string : string -> t = MD5.string

(** Computes MD5 digest of [b]. *)
let bytes : bytes -> t = MD5.bytes

(** Computes MD5 digest of substring [s.(ofs .. ofs + len - 1)]. *)
let substring : string -> int -> int -> t = MD5.substring

(** Computes MD5 digest of byte slice [b.(ofs .. ofs + len - 1)]. *)
let subbytes : bytes -> int -> int -> t = MD5.subbytes

(** Computes MD5 digest from [ic]. *)
let channel : in_channel -> int -> t = MD5.channel

(** Computes MD5 digest of file [filename]. *)
let file : string -> t = MD5.file

(** Writes raw 16-byte MD5 digest to [oc]. *)
let output : out_channel -> t -> unit = MD5.output

(** Reads raw 16-byte MD5 digest from [ic]. *)
let input : in_channel -> t = MD5.input

(** Formats 16-byte MD5 digest as 32 hex chars. *)
let to_hex : t -> string = MD5.to_hex

(** Parses 32 hex chars into a 16-byte MD5 digest. *)
let of_hex : string -> t = MD5.of_hex

(** Alias for {!of_hex}. *)
let from_hex : string -> t = MD5.from_hex
