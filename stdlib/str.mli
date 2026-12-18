(* SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception *)
(** Clean-room OCaml 5.5.2 companion system library module: [Str] — regular expression
    compilation, unbounded capture groups, substitution, splitting, and [OSEC-2026-21]-hardened [string_partial_match]. *)

(** Compiled regular expression automaton. *)
type regexp

(** [regexp pat] compiles regular expression syntax [pat] (`^`, `$`, `.`, `*`, `+`, `?`,
    `[...]`, `[^...]`, `\(`, `\)`, `\|`, `\1`..`\9`, `\b`, `\B`, `\<`, `\>`).
    @param pat Regular expression pattern string.
    @return Compiled [regexp].
    @raise Failure if [pat] has unbalanced brackets or groups. *)
val regexp : string -> regexp

(** [regexp_case_fold pat] compiles [pat] for ASCII case-insensitive matching.
    @param pat Regular expression pattern string.
    @return Case-insensitive compiled [regexp].
    @raise Failure if [pat] has unbalanced brackets or groups. *)
val regexp_case_fold : string -> regexp

(** [quote s] escapes all [Str] metacharacters in [s] so [regexp (quote s)] matches [s] literally.
    @param s Literal string to escape.
    @return Escaped pattern string matching [s] verbatim. *)
val quote : string -> string

(** [regexp_string s] compiles a regular expression matching literal string [s] exactly.
    @param s Literal target string.
    @return Compiled literal [regexp]. *)
val regexp_string : string -> regexp

(** [regexp_string_case_fold s] compiles a case-insensitive literal matcher for [s].
    @param s Literal target string.
    @return Case-insensitive compiled literal [regexp]. *)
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

(** [matched_string s] returns the substring of [s] matched by the most recent search on this domain.
    @param s Original string passed to the last successful match or search.
    @return Matched substring of [s].
    @raise Not_found if no prior match succeeded on this domain. *)
val matched_string : string -> string

(** [match_beginning ()] returns the inclusive start offset of the most recent match on this domain.
    @return Inclusive starting byte index of group `0`.
    @raise Not_found if no prior match succeeded on this domain. *)
val match_beginning : unit -> int

(** [match_end ()] returns the exclusive end offset of the most recent match on this domain.
    @return Exclusive ending byte index of group `0`.
    @raise Not_found if no prior match succeeded on this domain. *)
val match_end : unit -> int

(** [matched_group n s] returns the substring of [s] captured by the [n]-th `\( ... \)` group
    (`n >= 0`, with `0` denoting the whole match and arbitrary `n >= 1` supported).
    @param n Non-negative capture group index (`0` for whole match, `1..num_groups` for `\( ... \)` groups).
    @param s Original string passed to the last successful match or search.
    @return Captured substring for group [n].
    @raise Invalid_argument if `n < 0` or [n] exceeds the number of groups in the last matched [regexp].
    @raise Not_found if group [n] did not participate in the most recent match. *)
val matched_group : int -> string -> string

(** [group_beginning n] returns the inclusive start offset of capture group [n] (`n >= 0`, with `0`
    for the whole match and arbitrary `n >= 1` capture groups supported).
    @param n Non-negative capture group index (`0` for whole match, `1..num_groups` for `\( ... \)` groups).
    @return Inclusive starting byte offset of group [n].
    @raise Invalid_argument if `n < 0` or [n] exceeds the number of groups in the last matched [regexp].
    @raise Not_found if group [n] did not participate in the most recent match. *)
val group_beginning : int -> int

(** [group_end n] returns the exclusive end offset of capture group [n] (`n >= 0`, with `0`
    for the whole match and arbitrary `n >= 1` capture groups supported).
    @param n Non-negative capture group index (`0` for whole match, `1..num_groups` for `\( ... \)` groups).
    @return Exclusive ending byte offset of group [n].
    @raise Invalid_argument if `n < 0` or [n] exceeds the number of groups in the last matched [regexp].
    @raise Not_found if group [n] did not participate in the most recent match. *)
val group_end : int -> int

(** [global_replace r templ s] replaces all non-overlapping matches of [r] in [s] using [templ]
    (`\0` / `\&` for whole match, `\1`..`\9` for captured groups, `\\` for literal backslash).
    @param r Compiled regular expression.
    @param templ Replacement template string.
    @param s Input string.
    @return Copy of [s] with all matches replaced. *)
val global_replace : regexp -> string -> string -> string

(** [replace_first r templ s] replaces only the first match of [r] in [s] using [templ].
    @param r Compiled regular expression.
    @param templ Replacement template string.
    @param s Input string.
    @return Copy of [s] with the first match replaced (or [s] if unmatched). *)
val replace_first : regexp -> string -> string -> string

(** [global_substitute r subst s] replaces every match of [r] in [s] with `subst s`.
    @param r Compiled regular expression.
    @param subst Callback computing the replacement string from active domain match registers.
    @param s Input string.
    @return Copy of [s] with all matches substituted. *)
val global_substitute : regexp -> (string -> string) -> string -> string

(** [substitute_first r subst s] replaces the first match of [r] in [s] with `subst s`.
    @param r Compiled regular expression.
    @param subst Callback computing the replacement string from active domain match registers.
    @param s Input string.
    @return Copy of [s] with the first match substituted (or [s] if unmatched). *)
val substitute_first : regexp -> (string -> string) -> string -> string

(** [replace_matched templ s] expands replacement template [templ] against the latest match on [s].
    @param templ Replacement template string.
    @param s Original target string of the most recent match.
    @return Expanded replacement text. *)
val replace_matched : string -> string -> string

(** [split r s] splits [s] on matches of [r], ignoring leading and trailing empty segments.
    @param r Delimiter regular expression.
    @param s Input string to split.
    @return List of non-delimiter substrings. *)
val split : regexp -> string -> string list

(** [bounded_split r s max_pieces] splits [s] into at most [max_pieces] non-leading/trailing pieces.
    @param r Delimiter regular expression.
    @param s Input string to split.
    @param max_pieces Maximum number of returned substrings (`<= 0` for unbounded).
    @return Bounded list of non-delimiter substrings. *)
val bounded_split : regexp -> string -> int -> string list

(** [split_delim r s] splits [s] on matches of [r], preserving leading and trailing empty strings.
    @param r Delimiter regular expression.
    @param s Input string to split.
    @return List of substrings separated by matches of [r]. *)
val split_delim : regexp -> string -> string list

(** [bounded_split_delim r s max_pieces] splits [s] into at most [max_pieces] pieces preserving empties.
    @param r Delimiter regular expression.
    @param s Input string to split.
    @param max_pieces Maximum number of returned substrings (`<= 0` for unbounded).
    @return Bounded list of substrings separated by matches of [r]. *)
val bounded_split_delim : regexp -> string -> int -> string list

(** Tagged segment returned by [full_split] and [bounded_full_split]. *)
type split_result =
  | Text of string
  | Delim of string

(** [full_split r s] splits [s] into alternating [Text] and [Delim] segments.
    @param r Delimiter regular expression.
    @param s Input string to tokenize.
    @return Ordered list of [Text] and [Delim] tokens. *)
val full_split : regexp -> string -> split_result list

(** [bounded_full_split r s max_pieces] splits [s] into at most [max_pieces] [Text]/[Delim] elements.
    @param r Delimiter regular expression.
    @param s Input string to tokenize.
    @param max_pieces Maximum number of returned tokens (`<= 0` for unbounded).
    @return Bounded list of [Text] and [Delim] tokens. *)
val bounded_full_split : regexp -> string -> int -> split_result list

(** [string_before s n] returns `String.sub s 0 n`.
    @param s Source string.
    @param n Prefix byte length (`0 <= n <= String.length s`).
    @return Substring of the first [n] bytes of [s]. *)
val string_before : string -> int -> string

(** [string_after s n] returns `String.sub s n (String.length s - n)`.
    @param s Source string.
    @param n Prefix byte offset (`0 <= n <= String.length s`).
    @return Suffix of [s] starting at byte [n]. *)
val string_after : string -> int -> string

(** [first_chars s n] returns the first [n] characters of [s].
    @param s Source string.
    @param n Number of leading bytes (`0 <= n <= String.length s`).
    @return Leading [n]-byte prefix of [s]. *)
val first_chars : string -> int -> string

(** [last_chars s n] returns the last [n] characters of [s].
    @param s Source string.
    @param n Number of trailing bytes (`0 <= n <= String.length s`).
    @return Trailing [n]-byte suffix of [s]. *)
val last_chars : string -> int -> string
