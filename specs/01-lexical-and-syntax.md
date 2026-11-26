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

1. Item, floating, and expression attributes (`[@id payload]`, `[@@id payload]`, `[@@@id payload]`) attach structured metadata such as `[@@unboxed]`, `[@@noalloc]`, and `[@tailcall]` to syntax nodes.
2. Extension points (`[%id payload]`, `[%%id payload]`) represent syntactic hooks rejected by typing if unexpanded.
