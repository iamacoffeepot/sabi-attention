//! Compiler-grounded multi-scale attention analysis pass invoked in `Hooks::after_analysis`.
//!
//! Walks local ADTs, types, MIR bodies, field/method cohesion graphs, and crate-wide
//! dependency graphs via `TyCtxt` to emit quantized, coupled attention frames
//! (`sabi-attention.json`) into the compiler's output directory.

#![feature(rustc_private)]

extern crate rustc_data_structures;
extern crate rustc_hir;
extern crate rustc_middle;
extern crate rustc_span;

mod blocking;
mod bounds;
mod classify;
mod cohesion;
mod hazards;
mod macro_graph;
mod mir_locks;
mod scans;
mod synthesize;

use std::fs;
use std::path::Path;

use rustc_middle::ty::TyCtxt;
use rustc_middle::ty::print::with_no_trimmed_paths;
use sabi_attention::ATTENTION_OUTPUT_FILENAME;
use sabi_attention::json::report_to_json;

/// Runs the multi-scale attention pass for the compiled crate and writes `sabi-attention.json`
/// into the current working directory (which `compile` sets to the run's output directory).
pub fn emit(tcx: TyCtxt<'_>) {
    emit_to_path(tcx, Path::new(ATTENTION_OUTPUT_FILENAME));
}

/// Runs the multi-scale attention pass for the compiled crate and writes the JSON report to `path`.
pub fn emit_to_path(tcx: TyCtxt<'_>, path: &Path) {
    if tcx.dcx().has_errors().is_some() {
        return;
    }

    // Only a run over a workspace has a directory of its own, where the reports of the crates this one depends on are.
    let reports = path.parent().filter(|directory| !directory.as_os_str().is_empty());

    let report = with_no_trimmed_paths!({
        let adts = classify::scan_local_adts(tcx);
        let mut blocking = blocking::Blocking::of_dependencies(tcx, reports);
        let mir_summary = mir_locks::analyze_crate_mir(tcx, &adts, &mut blocking);
        if let Some(reports) = reports {
            blocking.write(tcx, reports);
        }

        let cohesion_summary = cohesion::analyze_cohesion(tcx);
        let macro_summary = macro_graph::analyze_macro_graph(tcx);
        let bounds_summary = bounds::analyze_unbounded_collections(tcx);
        let hazards_summary = hazards::analyze_deep_hazards(tcx);
        synthesize::build_report(tcx, &adts, &mir_summary, &cohesion_summary, &macro_summary, &bounds_summary, &hazards_summary)
    });
    let json = report_to_json(&report);

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = fs::create_dir_all(parent);
    }

    write_report(path, json.as_bytes());
}

#[cfg(not(target_family = "wasm"))]
fn write_report(path: &Path, bytes: &[u8]) {
    let pid = std::process::id();
    let mut temp_name = path
        .file_name()
        .map_or_else(|| std::ffi::OsString::from("sabi-attention.json"), std::ffi::OsStr::to_os_string);
    temp_name.push(format!(".tmp.{pid}"));
    let temp_path = path.with_file_name(temp_name);

    if fs::write(&temp_path, bytes).is_ok() && fs::rename(&temp_path, path).is_ok() {
        return;
    }
    let _ = fs::remove_file(&temp_path);
    let _ = fs::write(path, bytes);
}

#[cfg(target_family = "wasm")]
fn write_report(path: &Path, bytes: &[u8]) {
    let _ = fs::write(path, bytes);
}
