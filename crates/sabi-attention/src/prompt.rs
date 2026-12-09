//! Renders quantized attention frames and sliced source context into an LLM review block.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::ledger::{FilterOutcome, OpenFrame};
use crate::model::SourceSpan;

/// Renders open attention frames into a compact structured prompt designed to induce focused
/// sub-space reasoning.
#[must_use]
pub fn render_prompt(outcome: &FilterOutcome, source_root: Option<&Path>) -> String {
    if outcome.open.is_empty() {
        return format!(
            "No open attention frames for crate `{}` ({} discharged justifications remain valid).\n",
            outcome.crate_name, outcome.discharged_valid
        );
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "<sabi_attention crate=\"{}\" open=\"{}\" discharged_valid=\"{}\" omitted_by_budget=\"{}\">",
        outcome.crate_name,
        outcome.open.len(),
        outcome.discharged_valid,
        outcome.budget_omitted
    );
    out.push_str(
        "The compiler surfaced the following high-salience review obligations from MIR/HIR analysis.\n\
         For each frame, enter a focused sub-space check over its impact cone:\n\
         1. If the compiler facts expose a real hazard or cleaner ownership model, refactor the code so the frame closes.\n\
         2. If the design is justified, state the exact invariant/tradeoff and discharge the frame with its fingerprint.\n\n",
    );

    for (index, item) in outcome.open.iter().enumerate() {
        render_one(&mut out, index + 1, item, source_root);
    }

    out.push_str("</sabi_attention>\n");
    out
}

fn render_one(out: &mut String, ordinal: usize, item: &OpenFrame, source_root: Option<&Path>) {
    let frame = &item.frame;
    let _ = writeln!(
        out,
        "### Frame {ordinal}: `{}` [axis={}, kind={}, salience={}/100, fingerprint={}]",
        frame.frame_id,
        frame.axis,
        frame.kind.as_str(),
        frame.salience,
        frame.fingerprint
    );
    let _ = writeln!(out, "**Summary:** {}", frame.summary);

    if let Some(previous) = &item.reopened_from_reason {
        let _ = writeln!(
            out,
            "**Reopened:** Previous justification (`{previous}`) is stale because the semantic fingerprint changed."
        );
    }

    out.push_str("**Coupled Regions:**\n");
    for region in &frame.regions {
        let _ = writeln!(out, "- `{}`: `{}` ({})", region.symbol, region.ty, region.span.display_short());
    }

    out.push_str("**Compiler-Verified MIR/HIR Facts:**\n");
    for fact in &frame.compiler_facts {
        match &fact.span {
            Some(span) => {
                let _ = writeln!(out, "- [{}] {} ({})", fact.category.as_str(), fact.detail, span.display_short());
            }
            None => {
                let _ = writeln!(out, "- [{}] {}", fact.category.as_str(), fact.detail);
            }
        }
    }

    if !frame.impact_cone.methods.is_empty() || !frame.impact_cone.callers.is_empty() {
        out.push_str("**Impact Cone:**\n");
        if !frame.impact_cone.methods.is_empty() {
            let names: Vec<String> = frame
                .impact_cone
                .methods
                .iter()
                .map(|m| match &m.span {
                    Some(span) => format!("`{}` ({})", m.name, span.display_short()),
                    None => format!("`{}`", m.name),
                })
                .collect();
            let _ = writeln!(out, "- Methods: {}", names.join(", "));
        }
        if !frame.impact_cone.callers.is_empty() {
            let names: Vec<String> = frame
                .impact_cone
                .callers
                .iter()
                .map(|c| match &c.span {
                    Some(span) => format!("`{}` ({})", c.name, span.display_short()),
                    None => format!("`{}`", c.name),
                })
                .collect();
            let _ = writeln!(out, "- Callers: {}", names.join(", "));
        }
    }

    let _ = writeln!(out, "**Obligation ({}):**", frame.obligation.mode.as_str());
    for question in &frame.obligation.questions {
        let _ = writeln!(out, "- {question}");
    }

    if let Some(root) = source_root {
        let excerpts = collect_source_excerpts(root, frame);
        if !excerpts.is_empty() {
            out.push_str("**Relevant Source Excerpts:**\n");
            for excerpt in excerpts {
                out.push_str(&excerpt);
            }
        }
    }
    out.push('\n');
}

fn collect_source_excerpts(root: &Path, frame: &crate::model::AttentionFrame) -> Vec<String> {
    let mut raw_windows: Vec<(String, u32, u32)> = Vec::new();
    for region in &frame.regions {
        raw_windows.push((
            region.span.file.clone(),
            region.span.start_line.saturating_sub(2).max(1),
            region.span.end_line.saturating_add(2),
        ));
    }
    for fact in &frame.compiler_facts {
        if let Some(span) = &fact.span {
            raw_windows.push((
                span.file.clone(),
                span.start_line.saturating_sub(2).max(1),
                span.end_line.saturating_add(2),
            ));
        }
    }
    raw_windows.sort();

    let mut merged: Vec<(String, u32, u32)> = Vec::new();
    for (file, start, end) in raw_windows {
        if let Some(last) = merged.last_mut() {
            if last.0 == file && start <= last.2.saturating_add(1) {
                last.2 = last.2.max(end);
                continue;
            }
        }
        merged.push((file, start, end));
    }

    let mut excerpts = Vec::new();
    for (file, start_line, end_line) in merged.into_iter().take(4) {
        let span = SourceSpan { file, start_line, start_column: 1, end_line, end_column: 1 };
        if let Some(block) = read_span_window(root, &span) {
            excerpts.push(block);
        }
    }
    excerpts
}

fn read_span_window(root: &Path, span: &SourceSpan) -> Option<String> {
    let trimmed = span.file.trim_start_matches('/');
    let candidate = root.join(trimmed);
    let content = fs::read_to_string(&candidate).ok()?;
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() || span.start_line == 0 {
        return None;
    }
    let first = span.start_line.max(1) as usize;
    let last = span.end_line.min(u32::try_from(lines.len()).unwrap_or(u32::MAX)) as usize;
    let mut block = format!("```rust // {}:{first}-{last}\n", span.file);
    for line_number in first..=last {
        if let Some(text) = lines.get(line_number - 1) {
            let _ = writeln!(block, "{line_number:>4} | {text}");
        }
    }
    block.push_str("```\n");
    Some(block)
}
