(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [Str] — regular expression
    compilation, capture groups, substitution, splitting, and [OSEC-2026-21]-hardened [string_partial_match]. *)

(** Compiled regular expression automaton. *)
type regexp

(** [regexp pat] compiles regular expression syntax [pat] (`^`, `$`, `.`, `*`, `+`, `?`,
    `[...]`, `[^...]`, `\(`, `\)`, `\|`, `\1`..`\9`, `\b`, `\B`, `\<`, `\>`).
    @param pat Regular expression pattern string.
    @return Compiled [regexp].
    @raise Failure if [pat] has unbalanced brackets or groups. *)
val regexp : string -> regexp

(** [regexp_case_fold pat] compiles [pat] for ASCII case-insensitive matching. *)
val regexp_case_fold : string -> regexp

(** [quote s] escapes all [Str] metacharacters in [s] so [regexp (quote s)] matches [s] literally. *)
val quote : string -> string

(** [regexp_string s] compiles a regular expression matching literal string [s] exactly. *)
val regexp_string : string -> regexp

(** [regexp_string_case_fold s] compiles a case-insensitive literal matcher for [s]. *)
val regexp_string_case_fold : string -> regexp

(** [string_match r s start] tests whether a substring of [s] starting at byte [start] matches [r],
    updating the calling domain's match registers on success.
    @param r Compiled regular expression.
    @param s Target string.
    @param start Starting byte index (`0 <= start <= String.length s`).
    @return [true] on match, [false] otherwise. *)
val string_match : regexp -> string -> int -> bool

(** [search_forward r s start] searches forward from [start] for the first substring matching [r].
    @param r Compiled regular expression.
    @param s Target string.
    @param start Starting byte offset (`0 <= start <= String.length s`).
    @return Starting byte offset of the first match.
    @raise Not_found if no substring from [start] onwards matches [r]. *)
val search_forward : regexp -> string -> int -> int

(** [search_backward r s last] searches backward from [last] down to `0` for a match of [r].
    @param r Compiled regular expression.
    @param s Target string.
    @param last Rightmost candidate start offset (`0 <= last <= String.length s`).
    @return Starting byte offset of the match.
    @raise Not_found if no match starts at or before [last]. *)
val search_backward : regexp -> string -> int -> int

(** [string_partial_match r s start] tests whether `s[start .. String.length s - 1]` is either a
    complete match of [r] or a non-empty/valid prefix of some string matching [r], enforcing
    OCaml 5.5.2 [OSEC-2026-21] state-table and suffix-transition bounds checks.
    @param r Compiled regular expression.
    @param s Input string.
    @param start Starting byte index (`0 <= start <= String.length s`).
    @return [true] if `s[start..]` can be extended into (or already is) a match of [r]. *)
val string_partial_match : regexp -> string -> int -> bool

(** [matched_string s] returns the substring of [s] matched by the most recent search on this domain. *)
val matched_string : string -> string

(** [match_beginning ()] returns the inclusive start offset of the most recent match on this domain. *)
val match_beginning : unit -> int

(** [match_end ()] returns the exclusive end offset of the most recent match on this domain. *)
val match_end : unit -> int

(** [matched_group n s] returns the substring of [s] captured by `\( ... \)` group [n] (`0` for whole match). *)
val matched_group : int -> string -> string

(** [group_beginning n] returns the inclusive start offset of group [n] (`1..9`, or `0`). *)
val group_beginning : int -> int

(** [group_end n] returns the exclusive end offset of group [n] (`1..9`, or `0`). *)
val group_end : int -> int

(** [global_replace r templ s] replaces all non-overlapping matches of [r] in [s] using [templ]
    (`\0` / `\&` for whole match, `\1`..`\9` for captured groups, `` for literal backslash). *)
val global_replace : regexp -> string -> string -> string

(** [replace_first r templ s] replaces only the first match of [r] in [s] using [templ]. *)
val replace_first : regexp -> string -> string -> string

(** [global_substitute r subst s] replaces every match of [r] in [s] with `subst s`. *)
val global_substitute : regexp -> (string -> string) -> string -> string

(** [substitute_first r subst s] replaces the first match of [r] in [s] with `subst s`. *)
val substitute_first : regexp -> (string -> string) -> string -> string

(** [replace_matched templ s] expands replacement template [templ] against the latest match on [s]. *)
val replace_matched : string -> string -> string

(** [split r s] splits [s] on matches of [r], ignoring leading and trailing empty segments. *)
val split : regexp -> string -> string list

(** [bounded_split r s max_pieces] splits [s] into at most [max_pieces] non-leading/trailing pieces. *)
val bounded_split : regexp -> string -> int -> string list

(** [split_delim r s] splits [s] on matches of [r], preserving leading and trailing empty strings. *)
val split_delim : regexp -> string -> string list

(** [bounded_split_delim r s max_pieces] splits [s] into at most [max_pieces] pieces preserving empties. *)
val bounded_split_delim : regexp -> string -> int -> string list

(** Tagged segment returned by [full_split] and [bounded_full_split]. *)
type split_result =
  | Text of string
  | Delim of string

(** [full_split r s] splits [s] into alternating [Text] and [Delim] segments. *)
val full_split : regexp -> string -> split_result list

(** [bounded_full_split r s max_pieces] splits [s] into at most [max_pieces] [Text]/[Delim] elements. *)
val bounded_full_split : regexp -> string -> int -> split_result list

(** [string_before s n] returns `String.sub s 0 n`. *)
val string_before : string -> int -> string

(** [string_after s n] returns `String.sub s n (String.length s - n)`. *)
val string_after : string -> int -> string

(** [first_chars s n] returns the first [n] characters of [s]. *)
val first_chars : string -> int -> string

(** [last_chars s n] returns the last [n] characters of [s]. *)
val last_chars : string -> int -> string
