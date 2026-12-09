//! The `children` of one diagnostic line, each as the text rustc wrote.
//!
//! The link program writes a note exactly as analyse stated it, so a note is cut out of the line as text and
//! never parsed and written again, which could reorder its keys or respell a number.

/// What opens the array in a line rustc's JSON emitter writes. The diagnostic this module is given has an empty
/// message, a lint's name for a code and no span, so the first place this text stands is the diagnostic's own
/// field.
const CHILDREN: &str = "\"children\":[";

/// Each element of the diagnostic's `children` array, in order. A line without the field has none.
pub fn of_diagnostic(line: &str) -> Vec<String> {
    let Some(start) = line.find(CHILDREN) else { return Vec::new() };
    elements(&line[start + CHILDREN.len()..])
}

/// The elements of a JSON array whose text begins right after its opening bracket. Brackets, braces and commas
/// inside a string are text; a backslash in a string takes the next character with it.
fn elements(text: &str) -> Vec<String> {
    let mut found = Vec::new();
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    let mut element_start = 0;

    for (position, character) in text.char_indices() {
        if in_string {
            match character {
                _ if escaped => escaped = false,
                '\\' => escaped = true,
                '"' => in_string = false,
                _ => {}
            }
            continue;
        }

        match character {
            '"' => in_string = true,
            '[' | '{' => depth += 1,
            ']' | '}' if depth > 0 => depth -= 1,
            ',' if depth == 0 => {
                found.push(text[element_start..position].to_owned());
                element_start = position + 1;
            }
            ']' => {
                let last = &text[element_start..position];
                if !last.is_empty() {
                    found.push(last.to_owned());
                }
                return found;
            }
            _ => {}
        }
    }
    found
}
