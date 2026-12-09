//! Minimal, zero-dependency JSON parser and deterministic pretty serializer.
//!
//! Uses [`BTreeMap`] for JSON objects so serialized output has stable key ordering across
//! platforms and WebAssembly targets.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::error::ScorerError;

const MAX_NESTING_DEPTH: usize = 128;

/// Numeric value parsed from or formatted into JSON.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum JsonNumber {
    /// Non-negative integer parsed without a decimal point or exponent.
    Uint(u64),
    /// Negative integer parsed without a decimal point or exponent.
    Int(i64),
    /// Finite IEEE-754 double-precision floating-point value.
    Float(f64),
}

impl JsonNumber {
    /// Converts this JSON number to a finite `f64`.
    #[allow(clippy::cast_precision_loss)]
    pub fn as_f64(self) -> Result<f64, ScorerError> {
        let value = match self {
            Self::Uint(number) => number as f64,
            Self::Int(number) => number as f64,
            Self::Float(number) => number,
        };
        if value.is_finite() {
            Ok(value)
        } else {
            Err(ScorerError::Json("non-finite floating-point number".to_owned()))
        }
    }

    /// Converts this JSON number to a `u64` if it is a non-negative integer.
    pub fn as_u64(self) -> Result<u64, ScorerError> {
        match self {
            Self::Uint(number) => Ok(number),
            Self::Int(number) => u64::try_from(number)
                .map_err(|_| ScorerError::Json(format!("expected non-negative integer, got {number}"))),
            Self::Float(number) => Err(ScorerError::Json(format!("expected integer, got float {number}"))),
        }
    }

    /// Converts this JSON number to a `u32` if it is a non-negative integer within range.
    pub fn as_u32(self) -> Result<u32, ScorerError> {
        let wide = self.as_u64()?;
        u32::try_from(wide).map_err(|_| ScorerError::Json(format!("integer {wide} exceeds u32::MAX")))
    }
}

/// Owned JSON value tree with deterministic object key ordering.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(JsonNumber),
    String(String),
    Array(Vec<Self>),
    Object(BTreeMap<String, Self>),
}

impl JsonValue {
    /// Returns this value as an object map, or an error if it has another JSON type.
    pub fn as_object(&self) -> Result<&BTreeMap<String, Self>, ScorerError> {
        match self {
            Self::Object(map) => Ok(map),
            other => Err(ScorerError::Json(format!("expected JSON object, found {}", other.kind_name()))),
        }
    }

    /// Returns this value as a string slice, or an error if it has another JSON type.
    pub fn as_str(&self) -> Result<&str, ScorerError> {
        match self {
            Self::String(text) => Ok(text.as_str()),
            other => Err(ScorerError::Json(format!("expected JSON string, found {}", other.kind_name()))),
        }
    }

    /// Returns this value as a finite `f64`.
    pub fn as_f64(&self) -> Result<f64, ScorerError> {
        match self {
            Self::Number(number) => number.as_f64(),
            other => Err(ScorerError::Json(format!("expected JSON number, found {}", other.kind_name()))),
        }
    }

    /// Returns this value as a `u64`.
    pub fn as_u64(&self) -> Result<u64, ScorerError> {
        match self {
            Self::Number(number) => number.as_u64(),
            other => Err(ScorerError::Json(format!("expected JSON integer, found {}", other.kind_name()))),
        }
    }

    /// Returns a human-readable type name for diagnostics.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::Null => "null",
            Self::Bool(_) => "boolean",
            Self::Number(_) => "number",
            Self::String(_) => "string",
            Self::Array(_) => "array",
            Self::Object(_) => "object",
        }
    }
}

/// Parses a complete JSON document into a [`JsonValue`].
pub fn parse(input: &str) -> Result<JsonValue, ScorerError> {
    let mut parser = Parser::new(input);
    let value = parser.parse_value(0)?;
    parser.skip_whitespace();
    if !parser.is_eof() {
        return Err(parser.error("unexpected trailing characters after JSON value"));
    }
    Ok(value)
}

/// Formats a [`JsonValue`] as indented, deterministic JSON with a trailing newline.
pub fn to_pretty_string(value: &JsonValue) -> Result<String, ScorerError> {
    let mut output = String::new();
    write_pretty(value, 0, &mut output)?;
    output.push('\n');
    Ok(output)
}

fn write_pretty(value: &JsonValue, indent_spaces: usize, output: &mut String) -> Result<(), ScorerError> {
    match value {
        JsonValue::Null => output.push_str("null"),
        JsonValue::Bool(flag) => output.push_str(if *flag {
            "true"
        } else {
            "false"
        }),
        JsonValue::Number(number) => write_number(*number, output)?,
        JsonValue::String(text) => write_escaped_string(text, output),
        JsonValue::Array(items) => {
            if items.is_empty() {
                output.push_str("[]");
                return Ok(());
            }
            output.push_str("[\n");
            let child_indent = indent_spaces + 2;
            for (index, item) in items.iter().enumerate() {
                push_indent(child_indent, output);
                write_pretty(item, child_indent, output)?;
                if index + 1 < items.len() {
                    output.push(',');
                }
                output.push('\n');
            }
            push_indent(indent_spaces, output);
            output.push(']');
        }
        JsonValue::Object(entries) => {
            if entries.is_empty() {
                output.push_str("{}");
                return Ok(());
            }
            output.push_str("{\n");
            let child_indent = indent_spaces + 2;
            for (index, (key, entry_value)) in entries.iter().enumerate() {
                push_indent(child_indent, output);
                write_escaped_string(key, output);
                output.push_str(": ");
                write_pretty(entry_value, child_indent, output)?;
                if index + 1 < entries.len() {
                    output.push(',');
                }
                output.push('\n');
            }
            push_indent(indent_spaces, output);
            output.push('}');
        }
    }
    Ok(())
}

fn write_number(number: JsonNumber, output: &mut String) -> Result<(), ScorerError> {
    match number {
        JsonNumber::Uint(value) => {
            let _ = write!(output, "{value}");
        }
        JsonNumber::Int(value) => {
            let _ = write!(output, "{value}");
        }
        JsonNumber::Float(raw) => {
            if !raw.is_finite() {
                return Err(ScorerError::Json("cannot serialize non-finite floating-point value".to_owned()));
            }
            let normalized = if raw == 0.0 {
                0.0
            } else {
                raw
            };
            let rendered = format!("{normalized}");
            output.push_str(&rendered);
            if !rendered.contains('.') && !rendered.contains('e') && !rendered.contains('E') {
                output.push_str(".0");
            }
        }
    }
    Ok(())
}

fn write_escaped_string(text: &str, output: &mut String) {
    output.push('"');
    for ch in text.chars() {
        match ch {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{0008}' => output.push_str("\\b"),
            '\u{000C}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            control if (control as u32) < 0x20 => {
                let _ = write!(output, "\\u{:04x}", control as u32);
            }
            regular => output.push(regular),
        }
    }
    output.push('"');
}

fn push_indent(spaces: usize, output: &mut String) {
    for _ in 0..spaces {
        output.push(' ');
    }
}

struct Parser<'input> {
    source: &'input str,
    bytes: &'input [u8],
    offset_bytes: usize,
}

impl<'input> Parser<'input> {
    const fn new(source: &'input str) -> Self {
        Self { source, bytes: source.as_bytes(), offset_bytes: 0 }
    }

    const fn is_eof(&self) -> bool {
        self.offset_bytes >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.offset_bytes).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.offset_bytes += 1;
        Some(byte)
    }

    fn skip_whitespace(&mut self) {
        while let Some(byte) = self.peek() {
            if matches!(byte, b' ' | b'\t' | b'\r' | b'\n') {
                self.offset_bytes += 1;
            } else {
                break;
            }
        }
    }

    fn error(&self, message: &str) -> ScorerError {
        ScorerError::Json(format!("{message} at byte offset {}", self.offset_bytes))
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, ScorerError> {
        if depth > MAX_NESTING_DEPTH {
            return Err(self.error("maximum JSON nesting depth exceeded"));
        }
        self.skip_whitespace();
        let Some(byte) = self.peek() else {
            return Err(self.error("unexpected end of JSON input"));
        };
        match byte {
            b'n' => self.parse_literal(b"null", JsonValue::Null),
            b't' => self.parse_literal(b"true", JsonValue::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonValue::Bool(false)),
            b'"' => self.parse_string().map(JsonValue::String),
            b'[' => self.parse_array(depth + 1),
            b'{' => self.parse_object(depth + 1),
            b'-' | b'0'..=b'9' => self.parse_number().map(JsonValue::Number),
            _ => Err(self.error("unexpected token")),
        }
    }

    fn parse_literal(&mut self, expected: &[u8], value: JsonValue) -> Result<JsonValue, ScorerError> {
        let end_bytes = self.offset_bytes + expected.len();
        if self.bytes.get(self.offset_bytes..end_bytes) == Some(expected) {
            self.offset_bytes = end_bytes;
            Ok(value)
        } else {
            Err(self.error("invalid JSON literal"))
        }
    }

    fn parse_string(&mut self) -> Result<String, ScorerError> {
        if self.next_byte() != Some(b'"') {
            return Err(self.error("expected opening quote"));
        }
        let mut output = String::new();
        while let Some(byte) = self.peek() {
            match byte {
                b'"' => {
                    self.offset_bytes += 1;
                    return Ok(output);
                }
                b'\\' => {
                    self.offset_bytes += 1;
                    self.parse_escape(&mut output)?;
                }
                control if control < 0x20 => {
                    return Err(self.error("unescaped control character in JSON string"));
                }
                _ => {
                    let tail = &self.source[self.offset_bytes..];
                    let Some(ch) = tail.chars().next() else {
                        return Err(self.error("unexpected end of JSON string"));
                    };
                    output.push(ch);
                    self.offset_bytes += ch.len_utf8();
                }
            }
        }
        Err(self.error("unterminated JSON string"))
    }

    fn parse_escape(&mut self, output: &mut String) -> Result<(), ScorerError> {
        let Some(escaped) = self.next_byte() else {
            return Err(self.error("unterminated escape sequence"));
        };
        match escaped {
            b'"' => output.push('"'),
            b'\\' => output.push('\\'),
            b'/' => output.push('/'),
            b'b' => output.push('\u{0008}'),
            b'f' => output.push('\u{000C}'),
            b'n' => output.push('\n'),
            b'r' => output.push('\r'),
            b't' => output.push('\t'),
            b'u' => {
                let first_unit = self.parse_hex_u16()?;
                if (0xD800..=0xDBFF).contains(&first_unit) {
                    if self.bytes.get(self.offset_bytes..self.offset_bytes + 2) != Some(b"\\u") {
                        return Err(self.error("expected low surrogate after high surrogate"));
                    }
                    self.offset_bytes += 2;
                    let second_unit = self.parse_hex_u16()?;
                    if !(0xDC00..=0xDFFF).contains(&second_unit) {
                        return Err(self.error("invalid low surrogate code unit"));
                    }
                    let combined =
                        0x10000 + ((u32::from(first_unit) - 0xD800) << 10) + (u32::from(second_unit) - 0xDC00);
                    let Some(ch) = char::from_u32(combined) else {
                        return Err(self.error("invalid unicode scalar value"));
                    };
                    output.push(ch);
                } else if (0xDC00..=0xDFFF).contains(&first_unit) {
                    return Err(self.error("unexpected lone low surrogate"));
                } else {
                    let Some(ch) = char::from_u32(u32::from(first_unit)) else {
                        return Err(self.error("invalid unicode escape"));
                    };
                    output.push(ch);
                }
            }
            _ => return Err(self.error("unsupported escape sequence")),
        }
        Ok(())
    }

    fn parse_hex_u16(&mut self) -> Result<u16, ScorerError> {
        let end_bytes = self.offset_bytes + 4;
        let Some(slice) = self.source.get(self.offset_bytes..end_bytes) else {
            return Err(self.error("incomplete unicode escape"));
        };
        let value = u16::from_str_radix(slice, 16).map_err(|_| self.error("invalid hex in unicode escape"))?;
        self.offset_bytes = end_bytes;
        Ok(value)
    }

    fn parse_number(&mut self) -> Result<JsonNumber, ScorerError> {
        let start_bytes = self.offset_bytes;
        let is_negative = self.peek() == Some(b'-');
        if is_negative {
            self.offset_bytes += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.offset_bytes += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self.error("leading zeros are not allowed in JSON numbers"));
                }
            }
            Some(b'1'..=b'9') => {
                self.offset_bytes += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.offset_bytes += 1;
                }
            }
            _ => return Err(self.error("invalid number literal")),
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.offset_bytes += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.error("expected digits after decimal point"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.offset_bytes += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.offset_bytes += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.offset_bytes += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.error("expected digits in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.offset_bytes += 1;
            }
        }

        let raw = &self.source[start_bytes..self.offset_bytes];
        if !is_float {
            if is_negative {
                if let Ok(value) = raw.parse::<i64>() {
                    return Ok(JsonNumber::Int(value));
                }
            } else if let Ok(value) = raw.parse::<u64>() {
                return Ok(JsonNumber::Uint(value));
            }
        }
        let parsed = raw.parse::<f64>().map_err(|_| self.error("failed to parse floating-point number"))?;
        if !parsed.is_finite() {
            return Err(self.error("non-finite JSON number"));
        }
        Ok(JsonNumber::Float(parsed))
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, ScorerError> {
        self.offset_bytes += 1;
        let mut items = Vec::new();
        self.skip_whitespace();
        if self.peek() == Some(b']') {
            self.offset_bytes += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => {
                    self.offset_bytes += 1;
                }
                Some(b']') => {
                    self.offset_bytes += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(self.error("expected ',' or ']' in JSON array")),
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, ScorerError> {
        self.offset_bytes += 1;
        let mut entries = BTreeMap::new();
        self.skip_whitespace();
        if self.peek() == Some(b'}') {
            self.offset_bytes += 1;
            return Ok(JsonValue::Object(entries));
        }
        loop {
            self.skip_whitespace();
            let key = self.parse_string()?;
            self.skip_whitespace();
            if self.next_byte() != Some(b':') {
                return Err(self.error("expected ':' after object key"));
            }
            let value = self.parse_value(depth)?;
            entries.insert(key, value);
            self.skip_whitespace();
            match self.peek() {
                Some(b',') => {
                    self.offset_bytes += 1;
                }
                Some(b'}') => {
                    self.offset_bytes += 1;
                    return Ok(JsonValue::Object(entries));
                }
                _ => return Err(self.error("expected ',' or '}' in JSON object")),
            }
        }
    }
}
