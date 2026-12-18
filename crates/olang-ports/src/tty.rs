// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//! Interactive TTY readline port for `olang-repl` and `olang-debug`.
//!
//! Provides `TtyReadlinePort`, stream-backed `StdioTtyAdapter`, and deterministic
//! `ScriptedTtyDouble` supporting multi-line OCaml `;;` phrase accumulation, `#directive`
//! lines, command history, and clean EOF handling.

use std::collections::VecDeque;
use std::io::{BufRead, Write};

use olang_error::{OlangError, OlangResult};

/// Outcome of reading a single interactive line from a [`TtyReadlinePort`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReadlineOutcome {
    /// Line read from the user (trailing `\r` / `\n` stripped).
    Line(String),
    /// End-of-file (`Ctrl-D` / closed stream).
    EndOfInput,
}

/// Outcome of reading a complete multi-line OCaml toplevel phrase (`;;` or `#directive`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PhraseReadOutcome {
    /// Complete OCaml phrase or `#directive` text ready for parsing/evaluation.
    Phrase(String),
    /// End-of-file reached with no buffered non-whitespace input remaining.
    EndOfInput,
}

/// Hexagonal port abstracting interactive line editing, multi-line `;;` continuation, and history.
pub trait TtyReadlinePort {
    /// Displays `prompt`, flushes output, and reads one line of input.
    ///
    /// # Arguments
    /// * `prompt` - Prompt text written before awaiting user input (e.g. `"# "` or `"(odb) "`).
    ///
    /// # Returns
    /// [`ReadlineOutcome::Line`] or [`ReadlineOutcome::EndOfInput`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if writing `prompt` or reading from input fails.
    fn read_line(&mut self, prompt: &str) -> OlangResult<ReadlineOutcome>;

    /// Reads an interactive OCaml toplevel phrase across one or more lines until `;;` or a single-line `#directive`.
    ///
    /// Ignores `;;` occurring inside `(* ... *)` nested comments or `"..."` string literals.
    ///
    /// # Arguments
    /// * `primary_prompt` - Initial prompt displayed for the first line (e.g. `"# "`).
    /// * `continuation_prompt` - Prompt displayed on continuation lines (e.g. `"  "`).
    ///
    /// # Returns
    /// [`PhraseReadOutcome::Phrase`] or [`PhraseReadOutcome::EndOfInput`].
    ///
    /// # Errors
    /// Returns [`OlangError::Io`] if underlying stream I/O fails.
    fn read_ocaml_phrase(
        &mut self,
        primary_prompt: &str,
        continuation_prompt: &str,
    ) -> OlangResult<PhraseReadOutcome> {
        read_ocaml_phrase_loop(primary_prompt, continuation_prompt, &mut |prompt| {
            self.read_line(prompt)
        })
    }

    /// Appends a non-empty command or phrase `entry` to session history, deduplicating consecutive identical entries.
    ///
    /// # Arguments
    /// * `entry` - Command or OCaml phrase string to record.
    fn add_history(&mut self, entry: &str);

    /// Borrows the recorded session history entries in chronological order.
    ///
    /// # Returns
    /// Slice of recorded history strings.
    fn history(&self) -> &[String];
}

/// Shared non-generic loop accumulating multi-line OCaml phrases until `;;`, `#directive`, or EOF.
///
/// # Arguments
/// * `primary_prompt` - Initial prompt string.
/// * `continuation_prompt` - Continuation line prompt string.
/// * `read_next` - Callback reading one line for a prompt.
///
/// # Returns
/// [`PhraseReadOutcome`].
///
/// # Errors
/// Propagates any [`OlangError`] from `read_next`.
fn read_ocaml_phrase_loop(
    primary_prompt: &str,
    continuation_prompt: &str,
    read_next: &mut dyn FnMut(&str) -> OlangResult<ReadlineOutcome>,
) -> OlangResult<PhraseReadOutcome> {
    let mut accumulated = String::new();
    loop {
        let prompt = if accumulated.trim().is_empty() {
            primary_prompt
        } else {
            continuation_prompt
        };
        match read_next(prompt)? {
            ReadlineOutcome::EndOfInput => {
                if accumulated.trim().is_empty() {
                    return Ok(PhraseReadOutcome::EndOfInput);
                }
                return Ok(PhraseReadOutcome::Phrase(accumulated));
            }
            ReadlineOutcome::Line(line) => {
                if accumulated.trim().is_empty() && line.trim_start().starts_with('#') {
                    return Ok(PhraseReadOutcome::Phrase(line));
                }
                if !accumulated.is_empty() {
                    accumulated.push('\n');
                }
                accumulated.push_str(&line);
                if contains_unquoted_double_semicolon(&accumulated) {
                    return Ok(PhraseReadOutcome::Phrase(accumulated));
                }
            }
        }
    }
}

/// Shared non-generic line reader writing `prompt` to `writer` and reading one line from `reader`.
///
/// # Arguments
/// * `reader` - Dynamic [`BufRead`] input stream.
/// * `writer` - Dynamic [`Write`] prompt stream.
/// * `prompt` - Prompt string to render and flush.
///
/// # Returns
/// [`ReadlineOutcome`].
///
/// # Errors
/// Returns [`OlangError::Io`] on write, flush, or read failure.
fn read_line_from_dyn_streams(
    reader: &mut dyn BufRead,
    writer: &mut dyn Write,
    prompt: &str,
) -> OlangResult<ReadlineOutcome> {
    writer
        .write_all(prompt.as_bytes())
        .map_err(|err| OlangError::io("<tty-stdout>", err))?;
    writer
        .flush()
        .map_err(|err| OlangError::io("<tty-stdout>", err))?;
    let mut buf = String::new();
    let count = reader
        .read_line(&mut buf)
        .map_err(|err| OlangError::io("<tty-stdin>", err))?;
    if count == 0 {
        return Ok(ReadlineOutcome::EndOfInput);
    }
    let cleaned = buf.trim_end_matches(['\r', '\n']).to_owned();
    Ok(ReadlineOutcome::Line(cleaned))
}

/// Checks whether `source` contains a top-level `;;` token outside comments and string literals.
///
/// # Arguments
/// * `source` - Accumulated OCaml toplevel buffer.
///
/// # Returns
/// `true` iff an unquoted, uncommented `;;` terminator is present.
#[must_use]
pub fn contains_unquoted_double_semicolon(source: &str) -> bool {
    let bytes = source.as_bytes();
    let mut idx: usize = 0;
    let mut comment_depth: usize = 0;
    let mut in_string = false;
    while let Some(&b) = bytes.get(idx) {
        let next = bytes.get(idx.saturating_add(1)).copied();
        if in_string {
            if b == b'\\' {
                idx = idx.saturating_add(2);
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
            idx = idx.saturating_add(1);
            continue;
        }
        if b == b'(' && next == Some(b'*') {
            comment_depth = comment_depth.saturating_add(1);
            idx = idx.saturating_add(2);
            continue;
        }
        if comment_depth > 0 && b == b'*' && next == Some(b')') {
            comment_depth = comment_depth.saturating_sub(1);
            idx = idx.saturating_add(2);
            continue;
        }
        if comment_depth == 0 && b == b'"' {
            in_string = true;
            idx = idx.saturating_add(1);
            continue;
        }
        if comment_depth == 0 && b == b';' && next == Some(b';') {
            return true;
        }
        idx = idx.saturating_add(1);
    }
    false
}

/// Appends `entry` (when non-blank) to `history` unless identical to the most recent entry.
///
/// # Arguments
/// * `history` - Mutable history vector.
/// * `entry` - Candidate history line or phrase.
fn push_dedup_history(history: &mut Vec<String>, entry: &str) {
    let trimmed = entry.trim();
    if !trimmed.is_empty() && history.last().map(String::as_str) != Some(trimmed) {
        history.push(trimmed.to_owned());
    }
}

/// Generic buffered-stream [`TtyReadlinePort`] adapter usable over `StdinLock`/`Stdout` or test streams.
#[derive(Debug)]
pub struct StdioTtyAdapter<R, W> {
    /// Input stream implementing [`BufRead`].
    reader: R,
    /// Output prompt stream implementing [`Write`].
    writer: W,
    /// Chronological command/phrase history.
    history_entries: Vec<String>,
}

impl StdioTtyAdapter<std::io::BufReader<std::io::Stdin>, std::io::Stdout> {
    /// Constructs a [`StdioTtyAdapter`] connected to standard input and standard output.
    ///
    /// # Returns
    /// Process-stdio [`StdioTtyAdapter`].
    #[must_use]
    pub fn stdio() -> Self {
        Self::from_streams(std::io::BufReader::new(std::io::stdin()), std::io::stdout())
    }
}

impl<R: BufRead, W: Write> StdioTtyAdapter<R, W> {
    /// Constructs a [`StdioTtyAdapter`] over custom `reader` and `writer` streams.
    ///
    /// # Arguments
    /// * `reader` - Buffered input stream.
    /// * `writer` - Prompt output stream.
    ///
    /// # Returns
    /// Stream-backed [`StdioTtyAdapter`].
    #[must_use]
    pub const fn from_streams(reader: R, writer: W) -> Self {
        Self {
            reader,
            writer,
            history_entries: Vec::new(),
        }
    }

    /// Consumes the adapter and returns the underlying `(reader, writer)` pair.
    ///
    /// # Returns
    /// `(R, W)` streams.
    #[must_use]
    pub fn into_streams(self) -> (R, W) {
        (self.reader, self.writer)
    }
}

impl<R: BufRead, W: Write> TtyReadlinePort for StdioTtyAdapter<R, W> {
    fn read_line(&mut self, prompt: &str) -> OlangResult<ReadlineOutcome> {
        read_line_from_dyn_streams(&mut self.reader, &mut self.writer, prompt)
    }

    fn add_history(&mut self, entry: &str) {
        push_dedup_history(&mut self.history_entries, entry);
    }

    fn history(&self) -> &[String] {
        &self.history_entries
    }
}

/// Scripted input event queued inside [`ScriptedTtyDouble`].
#[derive(Clone, Debug)]
enum ScriptedTtyEvent {
    /// Emit a line of user input.
    InputLine(String),
    /// Emit an artificial TTY I/O failure message.
    IoFailure(String),
}

/// Deterministic scripted [`TtyReadlinePort`] double recording prompts and history for REPL/debugger tests.
#[derive(Clone, Debug, Default)]
pub struct ScriptedTtyDouble {
    /// FIFO queue of scripted input lines or injected I/O errors.
    events: VecDeque<ScriptedTtyEvent>,
    /// Prompts displayed by the REPL or debugger in exact order.
    observed_prompts: Vec<String>,
    /// Recorded session history entries.
    history_entries: Vec<String>,
}

impl ScriptedTtyDouble {
    /// Constructs a [`ScriptedTtyDouble`] preloaded with `lines` (emitting EOF once drained).
    ///
    /// # Arguments
    /// * `lines` - Ordered input lines to feed to [`TtyReadlinePort::read_line`].
    ///
    /// # Returns
    /// Configured [`ScriptedTtyDouble`].
    #[must_use]
    pub fn from_lines<I, S>(lines: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let mut events = VecDeque::new();
        for line in lines {
            events.push_back(ScriptedTtyEvent::InputLine(line.into()));
        }
        Self {
            events,
            observed_prompts: Vec::new(),
            history_entries: Vec::new(),
        }
    }

    /// Enqueues an additional input `line`.
    ///
    /// # Arguments
    /// * `line` - Line string to enqueue.
    pub fn push_line(&mut self, line: impl Into<String>) {
        self.events
            .push_back(ScriptedTtyEvent::InputLine(line.into()));
    }

    /// Enqueues a simulated I/O error returned on the next [`TtyReadlinePort::read_line`] call.
    ///
    /// # Arguments
    /// * `message` - Error description wrapped into [`OlangError::Io`].
    pub fn inject_io_error(&mut self, message: impl Into<String>) {
        self.events
            .push_back(ScriptedTtyEvent::IoFailure(message.into()));
    }

    /// Returns all prompts rendered so far in chronological order.
    ///
    /// # Returns
    /// Slice of prompt strings.
    #[must_use]
    pub fn observed_prompts(&self) -> &[String] {
        &self.observed_prompts
    }
}

impl TtyReadlinePort for ScriptedTtyDouble {
    fn read_line(&mut self, prompt: &str) -> OlangResult<ReadlineOutcome> {
        self.observed_prompts.push(prompt.to_owned());
        match self.events.pop_front() {
            None => Ok(ReadlineOutcome::EndOfInput),
            Some(ScriptedTtyEvent::InputLine(line)) => Ok(ReadlineOutcome::Line(line)),
            Some(ScriptedTtyEvent::IoFailure(msg)) => {
                Err(OlangError::io("<scripted-tty>", std::io::Error::other(msg)))
            }
        }
    }

    fn add_history(&mut self, entry: &str) {
        push_dedup_history(&mut self.history_entries, entry);
    }

    fn history(&self) -> &[String] {
        &self.history_entries
    }
}

impl<T: TtyReadlinePort + ?Sized> TtyReadlinePort for &mut T {
    fn read_line(&mut self, prompt: &str) -> OlangResult<ReadlineOutcome> {
        (**self).read_line(prompt)
    }

    fn add_history(&mut self, entry: &str) {
        (**self).add_history(entry);
    }

    fn history(&self) -> &[String] {
        (**self).history()
    }
}
