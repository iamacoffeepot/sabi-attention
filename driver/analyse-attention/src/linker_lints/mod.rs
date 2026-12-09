//! The level of each lint rustc reports a linker's output under, stated for the link program.
//!
//! When a link succeeds and the linker printed something, upstream reports it as a diagnostic of the lint
//! `linker_messages` or `linker_info` (`rustc_codegen_ssa/src/back/link.rs`, `report_linker_output`), at the
//! level the lint has at the crate root (`CodegenLintLevelSpecs::from_tcx`), and the diagnostic ends with the
//! notes that say where that level came from (`rustc_middle::lint`, `explain_lint_level_source`). Here no linker
//! runs: the link program reports what its linker printed, and it has neither the crate's attributes nor
//! upstream's rules for levels. So both leave as data: the level, and the notes as the JSON objects rustc writes.
//!
//! The level is read with the expression upstream's link step reads it with. The notes are upstream's own: a
//! diagnostic of the lint is made by upstream's `emit_lint_base` and written, in place of the session's
//! diagnostics, into a context of this module's own whose emitter is rustc's JSON emitter over a buffer; the
//! notes are the `children` of that one line. The session never sees the diagnostic, so its warning and error
//! counts, and with them the compile's outcome and summary line, are what they would be without it.
//!
//! One thing is not carried. rustc writes each of these notes once in a session, and the context here is new, so
//! a note a diagnostic of the compile already carried is stated again. No case of that is known for these two
//! lints: each note's text names the lint, or its span is the lint's own name in an attribute.

mod children;

use sabi_contracts::{LinkerLint, LintLevel};
use rustc_errors::emitter::HumanReadableErrorType;
use rustc_errors::json::JsonEmitter;
use rustc_errors::{ColorConfig, Diag, DiagCtxt, DiagCtxtHandle, Diagnostic};
use rustc_lint_defs::builtin::{LINKER_INFO, LINKER_MESSAGES};
use rustc_lint_defs::{Level, Lint};
use rustc_middle::lint::{StableLevelSpec, emit_lint_base};
use rustc_middle::ty::TyCtxt;
use rustc_session::Session;
use rustc_span::def_id::CRATE_DEF_ID;

use crate::diagnostics::DiagnosticsBuffer;

/// The lints upstream reports a linker's output under, in the order it reports them.
fn linker_lints() -> [&'static Lint; 2] {
    [LINKER_MESSAGES, LINKER_INFO]
}

/// One entry for each linker lint, in upstream's order: its level at the crate root and the notes a diagnostic of
/// it carries.
pub fn at_crate_root(tcx: TyCtxt<'_>) -> Vec<LinkerLint> {
    linker_lints().into_iter().map(|lint| stated(tcx, lint)).collect()
}

fn stated(tcx: TyCtxt<'_>, lint: &'static Lint) -> LinkerLint {
    let crate_root = tcx.local_def_id_to_hir_id(CRATE_DEF_ID);
    let spec = tcx.lint_level_spec_at_node(lint, crate_root);

    let level = shown_level(tcx.sess, spec.level());
    let notes = if reports(level) { notes(tcx.sess, lint, spec) } else { Vec::new() };
    LinkerLint { name: lint.name_lower(), level, notes }
}

/// The level in the contract's words. A warning the session cannot emit (`-A warnings`, `--cap-lints allow`) is
/// dropped by upstream when the diagnostic is made (`emit_lint_base`, `skip`), which for the link program is
/// `Allow`.
fn shown_level(sess: &Session, level: Level) -> LintLevel {
    match level {
        Level::Allow => LintLevel::Allow,
        Level::Expect => LintLevel::Expect,
        Level::Warn if !sess.dcx().can_emit_warnings() => LintLevel::Allow,
        Level::Warn => LintLevel::Warn,
        Level::ForceWarn => LintLevel::ForceWarn,
        Level::Deny => LintLevel::Deny,
        Level::Forbid => LintLevel::Forbid,
    }
}

/// Whether a diagnostic at this level is written at all. `Expect` hides a linker's output as `Allow` does.
fn reports(level: LintLevel) -> bool {
    match level {
        LintLevel::Allow | LintLevel::Expect => false,
        LintLevel::Warn | LintLevel::ForceWarn | LintLevel::Deny | LintLevel::Forbid => true,
    }
}

/// The children upstream gives a diagnostic of `lint` at this level, each as the JSON object rustc writes.
fn notes(sess: &Session, lint: &'static Lint, spec: StableLevelSpec) -> Vec<String> {
    let buffer = DiagnosticsBuffer::default();
    let source_map = Some(sess.psess.clone_source_map());
    let rendering = HumanReadableErrorType { short: false, unicode: false };
    let emitter = JsonEmitter::new(Box::new(buffer.clone()), source_map, false, rendering, ColorConfig::Never);
    let context = DiagCtxt::new(Box::new(emitter));

    emit_lint_base(sess, lint, spec, None, OnContext { context: context.handle() });

    let line = String::from_utf8(buffer.take()).expect("rustc's JSON emitter writes UTF-8");
    children::of_diagnostic(&line)
}

/// A diagnostic with no message of its own, made on a context that is not the session's. Upstream's
/// `emit_lint_base` hands the session's context to whatever makes the diagnostic and emits what comes back on the
/// context it was made on.
struct OnContext<'a> {
    context: DiagCtxtHandle<'a>,
}

#[cfg(not(rp_rust_before_1_100))]
impl<'a> Diagnostic<'a> for OnContext<'a> {
    fn into_diag(self, _session_context: DiagCtxtHandle<'a>, level: rustc_errors::Level) -> Diag<'a> {
        Diag::new(self.context, level, "")
    }
}

/// Before Rust 1.100 a diagnostic names its emission guarantee, and `emit_lint_base` takes one that guarantees
/// nothing.
#[cfg(rp_rust_before_1_100)]
impl<'a> Diagnostic<'a, ()> for OnContext<'a> {
    fn into_diag(self, _session_context: DiagCtxtHandle<'a>, level: rustc_errors::Level) -> Diag<'a, ()> {
        Diag::new(self.context, level, "")
    }
}
