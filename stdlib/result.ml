(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Result] — monadic, bifunctorial, and
    comparison combinators over [('a, 'e) result]. *)

(** Covariant success/error sum type alias (`Ok of 'a | Error of 'e`). *)
type (+'a, +'e) t = ('a, 'e) result

(** Wraps [v] in `Ok v`. *)
let ok (v : 'a) : ('a, 'e) result = Ok v

(** Wraps [e] in `Error e`. *)
let error (e : 'e) : ('a, 'e) result = Error e

(** Unwraps `Ok v` with fallback [default]. *)
let value (r : ('a, 'e) result) ~(default : 'a) : 'a =
  match r with Ok v -> v | Error _ -> default

(** Extracts `v` from `Ok v` or raises [Invalid_argument]. *)
let get_ok (r : ('a, 'e) result) : 'a =
  match r with Ok v -> v | Error _ -> invalid_arg "result is Error _"

(** Extracts `e` from `Error e` or raises [Invalid_argument]. *)
let get_error (r : ('a, 'e) result) : 'e =
  match r with Error e -> e | Ok _ -> invalid_arg "result is Ok _"

(** Monadic bind over `Ok`. *)
let bind (r : ('a, 'e) result) (f : 'a -> ('b, 'e) result) : ('b, 'e) result =
  match r with Ok v -> f v | Error e -> Error e

(** Flattens nested `result`. *)
let join (rr : (('a, 'e) result, 'e) result) : ('a, 'e) result =
  match rr with Ok r -> r | Error e -> Error e

(** Maps [f] over `Ok`. *)
let map (f : 'a -> 'b) (r : ('a, 'e) result) : ('b, 'e) result =
  match r with Ok v -> Ok (f v) | Error e -> Error e

(** Maps [f] over `Error`. *)
let map_error (f : 'e -> 'f) (r : ('a, 'e) result) : ('a, 'f) result =
  match r with Ok v -> Ok v | Error e -> Error (f e)

(** Catamorphism over `result`. *)
let fold ~(ok : 'a -> 'c) ~(error : 'e -> 'c) (r : ('a, 'e) result) : 'c =
  match r with Ok v -> ok v | Error e -> error e

(** Side-effecting iteration on `Ok`. *)
let iter (f : 'a -> unit) (r : ('a, 'e) result) : unit =
  match r with Ok v -> f v | Error _ -> ()

(** Side-effecting iteration on `Error`. *)
let iter_error (f : 'e -> unit) (r : ('a, 'e) result) : unit =
  match r with Error e -> f e | Ok _ -> ()

(** Tests `r = Ok _`. *)
let is_ok (r : ('a, 'e) result) : bool = match r with Ok _ -> true | Error _ -> false

(** Tests `r = Error _`. *)
let is_error (r : ('a, 'e) result) : bool = match r with Error _ -> true | Ok _ -> false

(** Lifts equality predicates to `result`. *)
let equal
    ~(ok : 'a -> 'a -> bool)
    ~(error : 'e -> 'e -> bool)
    (r1 : ('a, 'e) result)
    (r2 : ('a, 'e) result) : bool =
  match r1 with
  | Ok v1 -> ( match r2 with Ok v2 -> ok v1 v2 | Error _ -> false)
  | Error e1 -> ( match r2 with Error e2 -> error e1 e2 | Ok _ -> false)

(** Lifts comparators to `result` with `Ok _ < Error _`. *)
let compare
    ~(ok : 'a -> 'a -> int)
    ~(error : 'e -> 'e -> int)
    (r1 : ('a, 'e) result)
    (r2 : ('a, 'e) result) : int =
  match r1 with
  | Ok v1 -> ( match r2 with Ok v2 -> ok v1 v2 | Error _ -> -1)
  | Error e1 -> ( match r2 with Error e2 -> error e1 e2 | Ok _ -> 1)

(** Converts `Ok v` to `Some v` and `Error _` to `None`. *)
let to_option (r : ('a, 'e) result) : 'a option =
  match r with Ok v -> Some v | Error _ -> None

(** Converts `Ok v` to `[v]` and `Error _` to `[]`. *)
let to_list (r : ('a, 'e) result) : 'a list =
  match r with Ok v -> [ v ] | Error _ -> []

(** Empty delayed sequence helper. *)
let empty_seq () : 'a Stdlib.Seq_base.node = Stdlib.Seq_base.Nil

(** Converts `Ok v` to a singleton sequence and `Error _` to an empty sequence. *)
let to_seq (r : ('a, 'e) result) : 'a Stdlib.Seq_base.t =
  match r with Ok v -> (fun () -> Stdlib.Seq_base.Cons (v, empty_seq)) | Error _ -> empty_seq

(** Monadic and applicative binding operators for [('a, 'e) result] (OCaml 5.5). *)
module Syntax = struct
  (** Functorial map binding. *)
  let ( let+ ) (r : ('a, 'e) result) (f : 'a -> 'b) : ('b, 'e) result = map f r

  (** Applicative product. *)
  let ( and+ ) (r1 : ('a, 'e) result) (r2 : ('b, 'e) result) : ('a * 'b, 'e) result =
    match r1 with
    | Error e -> Error e
    | Ok x -> ( match r2 with Error e -> Error e | Ok y -> Ok (x, y))

  (** Monadic bind. *)
  let ( let* ) (r : ('a, 'e) result) (f : 'a -> ('b, 'e) result) : ('b, 'e) result = bind r f

  (** Monadic product. *)
  let ( and* ) : ('a, 'e) result -> ('b, 'e) result -> ('a * 'b, 'e) result = ( and+ )
end
