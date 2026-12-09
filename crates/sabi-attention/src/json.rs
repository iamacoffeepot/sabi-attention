//! Minimal dependency-free JSON encoder and parser for attention reports, ledgers, and hooks.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::ledger::{DischargeEntry, Ledger};
use crate::model::{
    AttentionFrame, AttentionReport, CompilerFact, ConeSymbol, FactCategory, ImpactCone, Obligation, ObligationKind,
    ObligationMode, Region, SourceSpan,
};

/// Generic parsed JSON value.
#[derive(Clone, Debug, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Integer(i64),
    Float(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value.as_str()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Integer(value) if *value >= 0 => u64::try_from(*value).ok(),
            _ => None,
        }
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(value) => Some(*value),
            Self::Integer(value) => Some(*value as f64),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        self.as_object()?.get(key)
    }
}

/// Formats a string as a JSON string literal with proper escaping.
pub fn write_json_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Parses a JSON document into a [`JsonValue`].
pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut parser = Parser { input, bytes: input.as_bytes(), pos: 0 };
    parser.skip_ws();
    let value = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing bytes at offset {}", parser.pos));
    }
    Ok(value)
}

struct Parser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\n' | b'\r') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b't') => {
                self.expect_literal(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_literal(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'n') => {
                self.expect_literal(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(format!("unexpected byte 0x{other:02x} at offset {}", self.pos)),
            None => Err("unexpected end of JSON input".to_owned()),
        }
    }

    fn expect_literal(&mut self, literal: &[u8]) -> Result<(), String> {
        if self.bytes.get(self.pos..self.pos + literal.len()) == Some(literal) {
            self.pos += literal.len();
            Ok(())
        } else {
            Err(format!("expected literal at offset {}", self.pos))
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("expected `\"` at offset {}", self.pos));
        }
        self.pos += 1;
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                out.push_str(&self.input[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                out.push_str(&self.input[chunk_start..self.pos]);
                self.pos += 1;
                let Some(&esc) = self.bytes.get(self.pos) else {
                    return Err("unterminated escape sequence".to_owned());
                };
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let hex = self
                            .bytes
                            .get(self.pos..self.pos + 4)
                            .ok_or_else(|| "short \\u escape".to_owned())?;
                        let hex_str = std::str::from_utf8(hex).map_err(|_| "invalid utf-8 in \\u".to_owned())?;
                        let code = u32::from_str_radix(hex_str, 16).map_err(|_| "invalid hex in \\u".to_owned())?;
                        self.pos += 4;
                        let ch = char::from_u32(code).ok_or_else(|| "invalid unicode scalar".to_owned())?;
                        out.push(ch);
                    }
                    other => return Err(format!("unknown escape byte 0x{other:02x}")),
                }
                chunk_start = self.pos;
                continue;
            }
            self.pos += 1;
        }
        Err("unterminated JSON string".to_owned())
    }

    fn parse_number(&mut self) -> Result<JsonValue, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "invalid number".to_owned())?;
        if let Ok(int_val) = slice.parse::<i64>() {
            return Ok(JsonValue::Integer(int_val));
        }
        let float_val = slice.parse::<f64>().map_err(|_| format!("invalid number `{slice}`"))?;
        Ok(JsonValue::Float(float_val))
    }

    fn parse_array(&mut self) -> Result<JsonValue, String> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonValue::Array(items));
                }
                _ => return Err(format!("expected `,` or `]` at offset {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonValue, String> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("expected `:` at offset {}", self.pos));
            }
            self.pos += 1;
            let value = self.parse_value()?;
            map.insert(key, value);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonValue::Object(map));
                }
                _ => return Err(format!("expected `,` or `}}` at offset {}", self.pos)),
            }
        }
    }
}

/// Serializes an [`AttentionReport`] to formatted JSON.
#[must_use]
pub fn report_to_json(report: &AttentionReport) -> String {
    let mut out = String::new();
    out.push_str("{\n  \"crate_name\": ");
    write_json_string(&mut out, &report.crate_name);
    let _ = write!(
        out,
        ",\n  \"analyzed_adts\": {},\n  \"analyzed_bodies\": {},\n  \"frames\": [",
        report.analyzed_adts, report.analyzed_bodies
    );
    for (idx, frame) in report.frames.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push('\n');
        write_frame(&mut out, frame);
    }
    if !report.frames.is_empty() {
        out.push_str("\n  ");
    }
    out.push_str("]\n}\n");
    out
}

fn write_frame(out: &mut String, frame: &AttentionFrame) {
    out.push_str("    {\n      \"frame_id\": ");
    write_json_string(out, &frame.frame_id);
    out.push_str(",\n      \"axis\": ");
    write_json_string(out, &frame.axis);
    out.push_str(",\n      \"kind\": ");
    write_json_string(out, frame.kind.as_str());
    let _ = write!(out, ",\n      \"salience\": {},\n      \"summary\": ", frame.salience);
    write_json_string(out, &frame.summary);

    out.push_str(",\n      \"regions\": [");
    for (idx, region) in frame.regions.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("\n        {\"symbol\": ");
        write_json_string(out, &region.symbol);
        out.push_str(", \"ty\": ");
        write_json_string(out, &region.ty);
        out.push_str(", \"span\": ");
        write_span(out, &region.span);
        out.push('}');
    }
    if !frame.regions.is_empty() {
        out.push_str("\n      ");
    }
    out.push_str("],\n      \"compiler_facts\": [");
    for (idx, fact) in frame.compiler_facts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("\n        {\"category\": ");
        write_json_string(out, fact.category.as_str());
        out.push_str(", \"detail\": ");
        write_json_string(out, &fact.detail);
        out.push_str(", \"span\": ");
        match &fact.span {
            Some(span) => write_span(out, span),
            None => out.push_str("null"),
        }
        out.push('}');
    }
    if !frame.compiler_facts.is_empty() {
        out.push_str("\n      ");
    }
    out.push_str("],\n      \"impact_cone\": {\n        \"methods\": [");
    write_cone_symbols(out, &frame.impact_cone.methods);
    out.push_str("],\n        \"callers\": [");
    write_cone_symbols(out, &frame.impact_cone.callers);
    out.push_str("]\n      },\n      \"obligation\": {\n        \"mode\": ");
    write_json_string(out, frame.obligation.mode.as_str());
    out.push_str(",\n        \"questions\": [");
    for (idx, question) in frame.obligation.questions.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        write_json_string(out, question);
    }
    out.push_str("]\n      },\n      \"features\": {");
    for (idx, (key, value)) in frame.features.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        write_json_string(out, key);
        let _ = write!(out, ": {value}");
    }
    out.push_str("},\n      \"fingerprint\": ");
    write_json_string(out, &frame.fingerprint);
    out.push_str("\n    }");
}

fn write_cone_symbols(out: &mut String, symbols: &[ConeSymbol]) {
    for (idx, item) in symbols.iter().enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str("{\"name\": ");
        write_json_string(out, &item.name);
        out.push_str(", \"span\": ");
        match &item.span {
            Some(span) => write_span(out, span),
            None => out.push_str("null"),
        }
        out.push('}');
    }
}

fn write_span(out: &mut String, span: &SourceSpan) {
    out.push_str("{\"file\": ");
    write_json_string(out, &span.file);
    let _ = write!(
        out,
        ", \"start_line\": {}, \"start_column\": {}, \"end_line\": {}, \"end_column\": {}}}",
        span.start_line, span.start_column, span.end_line, span.end_column
    );
}

/// Parses an [`AttentionReport`] from JSON.
pub fn report_from_json(input: &str) -> Result<AttentionReport, String> {
    let root = parse_json(input)?;
    let crate_name = required_str(&root, "crate_name")?.to_owned();
    let analyzed_adts = required_u64(&root, "analyzed_adts")?;
    let analyzed_bodies = required_u64(&root, "analyzed_bodies")?;
    let raw_frames = root
        .get("frames")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing `frames` array".to_owned())?;
    let mut frames = Vec::with_capacity(raw_frames.len());
    for raw in raw_frames {
        frames.push(parse_frame(raw)?);
    }
    Ok(AttentionReport { crate_name, analyzed_adts, analyzed_bodies, frames })
}

fn parse_frame(value: &JsonValue) -> Result<AttentionFrame, String> {
    let frame_id = required_str(value, "frame_id")?.to_owned();
    let axis = required_str(value, "axis")?.to_owned();
    let kind_str = required_str(value, "kind")?;
    let kind = ObligationKind::parse(kind_str).ok_or_else(|| format!("unknown kind `{kind_str}`"))?;
    let salience_u64 = required_u64(value, "salience")?;
    let salience = u8::try_from(salience_u64).map_err(|_| "salience out of u8 range".to_owned())?;
    let summary = required_str(value, "summary")?.to_owned();
    let fingerprint = required_str(value, "fingerprint")?.to_owned();

    let mut regions = Vec::new();
    for raw in value.get("regions").and_then(JsonValue::as_array).ok_or("missing `regions`")? {
        let span = parse_span(raw.get("span").ok_or("missing region `span`")?)?;
        regions.push(Region {
            symbol: required_str(raw, "symbol")?.to_owned(),
            ty: required_str(raw, "ty")?.to_owned(),
            span,
        });
    }

    let mut compiler_facts = Vec::new();
    for raw in value.get("compiler_facts").and_then(JsonValue::as_array).ok_or("missing `compiler_facts`")? {
        let cat_str = required_str(raw, "category")?;
        let category = FactCategory::parse(cat_str).ok_or_else(|| format!("unknown fact category `{cat_str}`"))?;
        let span = match raw.get("span") {
            Some(JsonValue::Null) | None => None,
            Some(other) => Some(parse_span(other)?),
        };
        compiler_facts.push(CompilerFact {
            category,
            detail: required_str(raw, "detail")?.to_owned(),
            span,
        });
    }

    let cone_val = value.get("impact_cone").ok_or("missing `impact_cone`")?;
    let impact_cone = ImpactCone {
        methods: parse_cone_list(cone_val.get("methods").and_then(JsonValue::as_array).ok_or("missing `methods`")?)?,
        callers: parse_cone_list(cone_val.get("callers").and_then(JsonValue::as_array).ok_or("missing `callers`")?)?,
    };

    let ob_val = value.get("obligation").ok_or("missing `obligation`")?;
    let mode_str = required_str(ob_val, "mode")?;
    let mode = ObligationMode::parse(mode_str).ok_or_else(|| format!("unknown obligation mode `{mode_str}`"))?;
    let mut questions = Vec::new();
    for raw_q in ob_val.get("questions").and_then(JsonValue::as_array).ok_or("missing `questions`")? {
        questions.push(raw_q.as_str().ok_or("question must be a string")?.to_owned());
    }

    let features = match value.get("features") {
        None | Some(JsonValue::Null) => BTreeMap::new(),
        Some(other) => {
            let obj = other.as_object().ok_or("`features` must be a JSON object")?;
            let mut parsed = BTreeMap::new();
            for (key, raw_val) in obj {
                let count_u64 = raw_val
                    .as_u64()
                    .ok_or_else(|| format!("feature `{key}` must be a non-negative integer"))?;
                let count = u32::try_from(count_u64)
                    .map_err(|_| format!("feature `{key}` exceeds u32 range"))?;
                parsed.insert(key.clone(), count);
            }
            parsed
        }
    };

    Ok(AttentionFrame {
        frame_id,
        axis,
        kind,
        salience,
        summary,
        regions,
        compiler_facts,
        impact_cone,
        obligation: Obligation { mode, questions },
        features,
        fingerprint,
    })
}

fn parse_cone_list(items: &[JsonValue]) -> Result<Vec<ConeSymbol>, String> {
    let mut out = Vec::with_capacity(items.len());
    for raw in items {
        let span = match raw.get("span") {
            Some(JsonValue::Null) | None => None,
            Some(other) => Some(parse_span(other)?),
        };
        out.push(ConeSymbol { name: required_str(raw, "name")?.to_owned(), span });
    }
    Ok(out)
}

fn parse_span(value: &JsonValue) -> Result<SourceSpan, String> {
    Ok(SourceSpan {
        file: required_str(value, "file")?.to_owned(),
        start_line: u32::try_from(required_u64(value, "start_line")?).map_err(|_| "line overflow")?,
        start_column: u32::try_from(required_u64(value, "start_column")?).map_err(|_| "column overflow")?,
        end_line: u32::try_from(required_u64(value, "end_line")?).map_err(|_| "line overflow")?,
        end_column: u32::try_from(required_u64(value, "end_column")?).map_err(|_| "column overflow")?,
    })
}

fn required_str<'a>(value: &'a JsonValue, key: &str) -> Result<&'a str, String> {
    value
        .get(key)
        .and_then(JsonValue::as_str)
        .ok_or_else(|| format!("missing string field `{key}`"))
}

fn required_u64(value: &JsonValue, key: &str) -> Result<u64, String> {
    value
        .get(key)
        .and_then(JsonValue::as_u64)
        .ok_or_else(|| format!("missing integer field `{key}`"))
}

/// Serializes a [`Ledger`] to JSON.
#[must_use]
pub fn ledger_to_json(ledger: &Ledger) -> String {
    let mut out = String::from("{\n  \"discharges\": [");
    for (idx, entry) in ledger.entries().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str("\n    {\n      \"frame_id\": ");
        write_json_string(&mut out, &entry.frame_id);
        out.push_str(",\n      \"fingerprint\": ");
        write_json_string(&mut out, &entry.fingerprint);
        out.push_str(",\n      \"reason\": ");
        write_json_string(&mut out, &entry.reason);
        out.push_str("\n    }");
    }
    if ledger.len() > 0 {
        out.push_str("\n  ");
    }
    out.push_str("]\n}\n");
    out
}

/// Parses a [`Ledger`] from JSON.
pub fn ledger_from_json(input: &str) -> Result<Ledger, String> {
    let root = parse_json(input)?;
    let items = root
        .get("discharges")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| "missing `discharges` array".to_owned())?;
    let mut ledger = Ledger::default();
    for raw in items {
        ledger.record(DischargeEntry {
            frame_id: required_str(raw, "frame_id")?.to_owned(),
            fingerprint: required_str(raw, "fingerprint")?.to_owned(),
            reason: required_str(raw, "reason")?.to_owned(),
        });
    }
    Ok(ledger)
}
