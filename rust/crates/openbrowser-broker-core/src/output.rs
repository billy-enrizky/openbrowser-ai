//! Removes secrets from the output of a program while it is still running.
//!
//! Output arrives in pieces of any size, so a secret can be cut in two. Text that may still
//! become a secret is held until the next piece decides it. Everything else is released at once,
//! so a question such as "Password: " is visible while the program waits.

use crate::redaction::{Redactor, PRIVATE_KEY_REMOVED};
use crate::stream_parser::MAX_PARSER_JSON_LINE_CHARS;
use regex::Regex;
use serde_json::Value;
use std::sync::OnceLock;

/// More held text than this is released. No real key is this long.
const MAX_HELD_BYTES: usize = 1024 * 1024;
/// Enough to recognize the last line of a private key that arrives in two pieces.
const KEY_END_BYTES: usize = 256;

#[derive(Clone, Copy, PartialEq)]
pub enum Format {
    /// Plain text, cleaned as one long text.
    Text,
    /// One JSON object per line, as agents print. Each object is cleaned alone, so the start of a
    /// private key that an agent only talks about does not hide the rest of its answer.
    JsonLines,
}

pub struct OutputRedactor {
    format: Format,
    /// The first bytes of a character whose last bytes have not arrived.
    bytes: Vec<u8>,
    /// A line that may become a JSON object.
    line: String,
    text: TextRedactor,
}

impl OutputRedactor {
    pub fn new(redactor: Redactor, format: Format) -> Self {
        Self {
            format,
            bytes: Vec::new(),
            line: String::new(),
            text: TextRedactor {
                redactor,
                before: String::new(),
                held: String::new(),
                shown: 0,
                in_private_key: false,
                in_line: false,
            },
        }
    }

    /// Takes the next piece of output and returns the text that is safe to show.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.bytes.extend_from_slice(bytes);
        let text = take_text(&mut self.bytes);
        self.push_text(&text)
    }

    /// Returns what is left when the program has ended.
    pub fn finish(&mut self) -> String {
        let rest = String::from_utf8_lossy(&std::mem::take(&mut self.bytes)).into_owned();
        let mut out = self.push_text(&rest);
        let line = std::mem::take(&mut self.line);
        out += &self.clean_line(&line);
        out + &self.text.finish()
    }

    fn push_text(&mut self, text: &str) -> String {
        if self.format == Format::Text {
            return self.text.push(text);
        }
        let mut out = String::new();
        for piece in text.split_inclusive('\n') {
            if self.text.in_line {
                out += &self.text.push(piece);
                continue;
            }
            self.line += piece;
            let start = self.line.trim_start();
            let may_be_json = start.is_empty() || start.starts_with('{');
            let waits = may_be_json && self.line.len() <= MAX_PARSER_JSON_LINE_CHARS;
            if self.line.ends_with('\n') || !waits {
                let line = std::mem::take(&mut self.line);
                out += &self.clean_line(&line);
            }
        }
        out
    }

    fn clean_line(&mut self, line: &str) -> String {
        match serde_json::from_str::<Value>(line) {
            Ok(object) if object.is_object() => {
                let end = if line.ends_with('\n') { "\n" } else { "" };
                format!("{}{end}", self.text.redactor.redact_value(&object))
            }
            _ => self.text.push(line),
        }
    }

    #[cfg(test)]
    pub fn held_bytes(&self) -> usize {
        self.bytes.len() + self.line.len() + self.text.held.len()
    }
}

/// Removes the complete characters from `bytes`. Bytes that are no text become a question mark
/// sign, so a program that prints another encoding stays readable.
fn take_text(bytes: &mut Vec<u8>) -> String {
    let unfinished = bytes
        .utf8_chunks()
        .last()
        .map_or(0, |chunk| chunk.invalid().len());
    let is_start = std::str::from_utf8(&bytes[bytes.len() - unfinished..])
        .is_err_and(|error| error.error_len().is_none());
    let rest = bytes.split_off(bytes.len() - if is_start { unfinished } else { 0 });
    let text = String::from_utf8_lossy(bytes).into_owned();
    *bytes = rest;
    text
}

struct TextRedactor {
    redactor: Redactor,
    /// The last two letters before `held`. They tell whether a word starts there.
    before: String,
    /// Text that may still be the start of a secret.
    held: String,
    /// How many bytes of `held` were already shown.
    shown: usize,
    /// True between the first and the last line of a private key.
    in_private_key: bool,
    /// True after a piece that did not end its line.
    in_line: bool,
}

impl TextRedactor {
    fn push(&mut self, text: &str) -> String {
        if !text.is_empty() {
            self.in_line = !text.ends_with('\n');
        }
        self.held += text;
        let mut out = String::new();
        loop {
            if self.in_private_key && !self.skip_to_key_end() {
                return out;
            }
            let Some(header) = self.redactor.unfinished_private_key(&self.held) else {
                break;
            };
            out += &self.release(header.start);
            out += PRIVATE_KEY_REMOVED;
            self.held.drain(..header.len());
            self.before.clear();
            self.shown = 0;
            self.in_private_key = true;
        }
        let is_other_header = ends_with_other_header(&self.held);
        let safe = match self.held.len() {
            0..=MAX_HELD_BYTES => self.redactor.safe_prefix_length(&self.before, &self.held),
            length => length,
        };
        out += &self.release(safe);
        // One or two letters are the start of a key and also the end of many words. They tell
        // nothing, so they are shown and still remembered.
        let is_short = self.held.chars().count() <= 2 && !self.held.starts_with('-');
        if is_other_header || is_short {
            out += &self.held[self.shown..];
            self.shown = self.held.len();
        }
        out
    }

    fn finish(&mut self) -> String {
        if self.in_private_key {
            self.held.clear();
        }
        self.release(self.held.len())
    }

    /// Removes the first `end` bytes from the held text and returns what was not shown yet.
    fn release(&mut self, end: usize) -> String {
        let text: String = self.held.drain(..end).collect();
        let clean = self.redactor.redact_text_after(&self.before, &text);
        self.before += &text;
        let last_two = self.before.char_indices().rev().nth(1);
        self.before.drain(..last_two.map_or(0, |(at, _)| at));
        let seen = self.shown.min(end);
        self.shown -= seen;
        let same = clean
            .char_indices()
            .zip(text[..seen].chars())
            .take_while(|((_, new), old)| new == old)
            .last()
            .map_or(0, |((at, letter), _)| at + letter.len_utf8());
        clean[same..].to_string()
    }

    fn skip_to_key_end(&mut self) -> bool {
        static END: OnceLock<Regex> = OnceLock::new();
        let end = END.get_or_init(|| Regex::new("-----END [A-Z ]*PRIVATE KEY-----").unwrap());
        if let Some(found) = end.find(&self.held) {
            self.held.drain(..found.end());
            self.in_private_key = false;
            return true;
        }
        let mut cut = self.held.len().saturating_sub(KEY_END_BYTES);
        while !self.held.is_char_boundary(cut) {
            cut += 1;
        }
        self.held.drain(..cut);
        false
    }
}

/// True for text that ends with a complete header such as "-----BEGIN CERTIFICATE-----". Its last
/// dashes can also begin the header of a private key, so they stay remembered.
fn ends_with_other_header(text: &str) -> bool {
    static HEADER: OnceLock<Regex> = OnceLock::new();
    HEADER
        .get_or_init(|| Regex::new("-----BEGIN [A-Z0-9 ]*-----(?:B(?:E(?:GI?)?)?)?$").unwrap())
        .is_match(text)
}

#[cfg(test)]
#[path = "output_tests.rs"]
mod tests;
