<!-- SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception -->
# 01 — Lexical Structure, Literals & Surface Syntax

## Comments and Line Directives

1. Block comments start with `(*` and end with `*)` and nest arbitrarily deeply (`(* outer (* inner *) outer *)`).
2. Comment delimiters inside double-quoted string literals or delimited raw string literals `{id|...|id}` are treated as literal characters rather than comment boundaries.
3. Preprocessor line directives of the form `# <digits> "<filename>"` at column 1 reset the logical line counter and source filename reported in diagnostics and locations.

## Identifiers and Operators

1. Value, type, module-type (lowercase-permitted), and label identifiers start with `[a-z_]` (or valid UTF-8 lowercase letters) followed by alphanumeric, `_`, or `'` characters.
2. Constructor, exception, module, and functor identifiers start with `[A-Z]`.
3. Infix and prefix symbolic operators follow fixed character-prefix precedence classes (`= < > @ ^ | & + - * / $ %` vs `! ? ~`), associating left or right per prefix class (`**` right-associative; `* / %` left-associative; `+ -` left-associative; `::` right-associative; `@ ^` right-associative; comparisons left-associative; `&&` and `||` right-associative short-circuiting).

## Numeric Char and String Literals

1. Default integer literals denote 63-bit signed two's-complement `int` values on 64-bit targets (`[-2^62, 2^62 - 1]`), supporting decimal, `0x`/`0X`, `0o`/`0O`, and `0b`/`0B` bases with `_` separators.
2. Suffixed integer literals `l`, `L`, and `n` denote boxed `int32`, `int64`, and word-sized `nativeint` respectively.
3. Floating-point literals denote IEEE-754 binary64 `float` values in decimal or hexadecimal (`0x1.fp-3`) notation.
4. Double-quoted string literals support LF, CR, TAB, backspace, backslash, quote, decimal `ddd`, hex `xhh`, octal `ooo`, and Unicode scalar `u{hex}` escapes prefixed by backslash.
5. Quoted raw strings `{delim|...|delim}` (where `delim` is `[a-z_]*`) preserve all bytes verbatim without escape interpretation until matching `|delim}`.

## Attributes and Extension Nodes

1. Item, floating, and expression attributes (`[@id payload]`, `[@@id payload]`, `[@@@id payload]`) attach structured metadata such as `[@@unboxed]`, `[@@noalloc]`, `[@atomic]`, and `[@tailcall]` to syntax nodes.
2. Extension points (`[%id payload]`, `[%%id payload]`) represent syntactic hooks such as `[%atomic.loc r.field]` or macro hooks rejected by typing if unexpanded.

## UTF-8 Source and Unicode Identifiers

1. Source `.ml` and `.mli` files MUST be valid UTF-8 sequences; malformed UTF-8 byte sequences are rejected during preprocessing/lexing (OCaml 5.3+).
2. Beyond ASCII `[a-z_]`, value, type, label, and method identifiers may begin with valid Unicode lowercase letters and pedagogical mathematical/Greek identifier characters, followed by Unicode alphanumeric characters, subscript digits, `_`, or `'`; uppercase module and variant constructor initials remain ASCII `[A-Z]`.
3. The identifier `effect` is reserved as a keyword introducing deep effect-handler clauses within `match ... with | effect ...` expressions (OCaml 5.3+).

## Labeled Tuples

1. Tuple expressions and patterns allow optional `~label:` prefixes and `~label` punning on individual components (`(~x:10, ~y:20)`, `(~x, 0, ~y)`), while tuple type expressions annotate labeled slots as `label:ty` (`x:int * int * y:string`) (OCaml 5.4+).
2. Labeled tuple patterns support closed matching (`(~x, ~y)`) as well as open partial/reordered matching (`(~y, ..)`) when contextually disambiguated by a known tuple type.

## Generalized Local Definitions

1. Local `let ... in` bindings generalize structure-level declarations into expression position, supporting `let type t = ... in e`, `let nonrec type t = ... in e`, `let module M = ... in e`, `let module type S = ... in e`, `let class c = ... in e`, `let class type ct = ... in e`, `let exception E ... in e`, and `let open M in e` (OCaml 5.5+).


## Full Attribute Payloads Extensions and Custom Indexing Operators

1. Attribute and extension payloads (`AttrPayload`) support empty payloads, multi-item structure payloads (`PStr`), signature item payloads (`PSig`, introduced by `:`), core type payloads (`PTyp`, introduced by `:`), and pattern-with-optional-guard payloads (`PPat`, introduced by `?`).
2. `[%ext payload]` extension nodes are valid across expressions, patterns, core type expressions, module expressions, module types, structure items, signature items, class expressions, class types, class fields, and class signature fields.
3. `[@attr payload]` post-item and inline attributes attach cleanly to patterns (`fun (x [@warning "-27"]) -> e`), expressions, types, and class/object fields, while `[@@...]` and `[@@@...]` item/floating attributes are accepted inside `object ... end` and `class type` bodies.
4. Keyword extension forms (`let%ext`, `and%ext`, `match%ext`, `function%ext`, `fun%ext`, `try%ext`, `if%ext`, `while%ext`, `for%ext`, `assert%ext`, `lazy%ext`, `object%ext`, `new%ext`, `module%ext` including `module%ext rec`, `open%ext`, `include%ext`, `type%ext`, `val%ext`, `external%ext`, `exception%ext`, and `class%ext`) desugar deterministically into extension nodes wrapping their parsed syntactic construct.
5. User-defined custom indexing operators (`let ( .%() )`, `let ( .%()<- )`, `let ( .%[] )`, `let ( .%[]<- )`, `let ( .%{} )`, `let ( .%{}<- )`, and multi-index `let ( .%(;..) )` forms with arbitrary operator suffix characters) and module-qualified indexing accesses (`a.M.%(i1; i2) <- v`) parse as first-class value identifiers and index expressions.
6. Column-1 `#` is treated as a `# <digits> "<file>"` line directive strictly when `#` plus horizontal whitespace is immediately followed by an ASCII decimal digit (`0..=9`), preserving column-1 `#class_path` polymorphic class-row type expressions; unclosed string literals inside `(* ... *)` comments are lexically rejected.
