//! A refused option as a result: one diagnostic, in the JSON form rustc gives an error that has no source position.

use crate::backend::LinkDirectives;
use crate::compile::{Outcome, Status};
use crate::program::arguments::Refused;

/// The outcome of a run that stopped at a refused option.
pub fn outcome(refused: &Refused) -> Outcome {
    let message = &refused.0;
    let rendered = format!("error: {message}\n\n");
    let line = format!(
        "{{\"$message_type\":\"diagnostic\",\"message\":{},\"code\":null,\"level\":\"error\",\"spans\":[],\"children\":[],\"rendered\":{}}}\n",
        json_string(message),
        json_string(&rendered),
    );
    Outcome {
        status: Status::Errors,
        diagnostics: line.into_bytes(),
        metadata: None,
        units: Vec::new(),
        units_by_tasks: Vec::new(),
        link: LinkDirectives::default(),
        crate_types: Vec::new(),
        linked_libraries: Vec::new(),
        metadata_file: None,
    }
}

fn json_string(text: &str) -> String {
    let mut out = String::from("\"");
    for character in text.chars() {
        match character {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            control if (control as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", control as u32)),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}
