(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 standard library module: [Option] — monadic, functorial, and
    comparison combinators over ['a option]. *)

(** Covariant optional value type alias (`None | Some of 'a`). *)
type +'a t = 'a option

(** Empty option constant (`None`). *)
let none : 'a option = None

(** Wraps [v] in `Some v`. *)
let some (v : 'a) : 'a option = Some v

(** Unwraps [o] with fallback [default]. *)
let value (o : 'a option) ~(default : 'a) : 'a =
  match o with Some v -> v | None -> default

(** Unwraps `Some v` or raises [Invalid_argument]. *)
let get (o : 'a option) : 'a =
  match o with Some v -> v | None -> invalid_arg "option is None"

(** Monadic bind on ['a option]. *)
let bind (o : 'a option) (f : 'a -> 'b option) : 'b option =
  match o with Some v -> f v | None -> None

(** Flattens nested ['a option option]. *)
let join (oo : 'a option option) : 'a option =
  match oo with Some o -> o | None -> None

(** Functorial map on ['a option]. *)
let map (f : 'a -> 'b) (o : 'a option) : 'b option =
  match o with Some v -> Some (f v) | None -> None

(** Catamorphism over ['a option]. *)
let fold ~(none : 'acc) ~(some : 'a -> 'acc) (o : 'a option) : 'acc =
  match o with Some v -> some v | None -> none

(** Side-effecting iteration on ['a option]. *)
let iter (f : 'a -> unit) (o : 'a option) : unit =
  match o with Some v -> f v | None -> ()

(** Tests `o = None`. *)
let is_none (o : 'a option) : bool = match o with None -> true | Some _ -> false

(** Tests `o = Some _`. *)
let is_some (o : 'a option) : bool = match o with Some _ -> true | None -> false

(** Lifts [eq] to ['a option]. *)
let equal (eq : 'a -> 'a -> bool) (o1 : 'a option) (o2 : 'a option) : bool =
  match o1 with
  | None -> is_none o2
  | Some v1 -> ( match o2 with None -> false | Some v2 -> eq v1 v2)

(** Lifts [cmp] to ['a option] with `None < Some _`. *)
let compare (cmp : 'a -> 'a -> int) (o1 : 'a option) (o2 : 'a option) : int =
  match o1 with
  | None -> ( match o2 with None -> 0 | Some _ -> -1)
  | Some v1 -> ( match o2 with None -> 1 | Some v2 -> cmp v1 v2)

(** Converts `None` to `Error none` and `Some v` to `Ok v`. *)
let to_result ~(none : 'e) (o : 'a option) : ('a, 'e) result =
  match o with Some v -> Ok v | None -> Error none

(** Converts `None` to `[]` and `Some v` to `[v]`. *)
let to_list (o : 'a option) : 'a list = match o with None -> [] | Some v -> [ v ]

(** Empty delayed sequence helper. *)
let empty_seq () : 'a Stdlib.Seq_base.node = Stdlib.Seq_base.Nil

(** Converts `None` to an empty sequence and `Some v` to a singleton sequence. *)
let to_seq (o : 'a option) : 'a Stdlib.Seq_base.t =
  match o with None -> empty_seq | Some v -> fun () -> Stdlib.Seq_base.Cons (v, empty_seq)

(** Extracts the first element of [s] as `Some v`, or `None` if empty. *)
let of_seq (s : 'a Stdlib.Seq_base.t) : 'a option =
  match s () with Stdlib.Seq_base.Nil -> None | Stdlib.Seq_base.Cons (v, _) -> Some v

(** Monadic and applicative binding operators for ['a option] (OCaml 5.5). *)
module Syntax = struct
  (** Functorial map binding. *)
  let ( let+ ) (o : 'a option) (f : 'a -> 'b) : 'b option = map f o

  (** Applicative product. *)
  let ( and+ ) (o1 : 'a option) (o2 : 'b option) : ('a * 'b) option =
    match (o1, o2) with Some x, Some y -> Some (x, y) | _ -> None

  (** Monadic bind. *)
  let ( let* ) (o : 'a option) (f : 'a -> 'b option) : 'b option = bind o f

  (** Monadic product. *)
  let ( and* ) : 'a option -> 'b option -> ('a * 'b) option = ( and+ )
end
