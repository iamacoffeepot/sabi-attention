//! Stages what a compilation produced and writes the result artifact.

use sabi_contracts::{AnalyseOutcome, AnalyseResult, Blob, CrateMetadata, Diagnostics, LinkDirectives, OutputFile};
use sabi_program::Run;

use crate::compile::{Outcome, Status};
use crate::program::outputs::Written;
use crate::program::{Fault, Texts};

/// Writes the result of a run: the outcome, what the compiler wrote to its two standard streams, and the files it
/// left in its output directory, already sorted by name (`outputs::gather`).
pub fn write(run: &Run, outcome: Outcome, texts: Texts, written: Vec<Written>) -> Result<(), Fault> {
    let text = String::from_utf8(outcome.diagnostics).map_err(|_| Fault::DiagnosticsText)?;
    let items = text.lines().map(str::to_owned).collect();
    let diagnostics = run.stage(&Diagnostics { items })?;

    let outcome = match outcome.status {
        Status::Errors => AnalyseOutcome::Failed {},
        // The contract has no outcome for an internal compiler error yet (asked of team harness in
        // `contracts/requests/analyse-lower-internal-error.md`). Until it has, the result is `Failed`: it holds the
        // diagnostics emitted before the panic and, in `standard_error`, the panic's message and upstream's report.
        Status::InternalError => AnalyseOutcome::Failed {},
        Status::Stopped => AnalyseOutcome::Stopped {},
        Status::Compiled => {
            // A crate type without metadata (`cdylib`, `bin`) has an empty metadata artifact: the contract's
            // field is not optional, and rustc's own encoding of "none" is no bytes.
            let metadata = run.stage(&CrateMetadata(outcome.metadata.unwrap_or_default()))?;
            // The units this compilation lowered are staged; the ones tasks lowered are artifacts already, and
            // the compilation holds one kind or the other.
            let mut units = outcome.units.iter().map(|unit| run.stage(unit)).collect::<Result<Vec<_>, _>>()?;
            units.extend(outcome.units_by_tasks);
            let link = LinkDirectives {
                exported_symbols: outcome.link.exported_symbols,
                link_args: outcome.link.link_args,
                native_libraries: outcome.link.native_libraries,
                linker_lints: outcome.link.linker_lints,
            };
            let crate_types = outcome.crate_types;
            let linked_libraries = outcome.linked_libraries;
            AnalyseOutcome::Compiled { metadata, units, link, crate_types, linked_libraries }
        }
    };

    let standard_output = run.stage(&Blob(texts.output))?;
    let standard_error = run.stage(&Blob(texts.error))?;
    let outputs = written
        .into_iter()
        .map(|Written { name, bytes }| Ok(OutputFile { name, bytes: run.stage(&Blob(bytes))? }))
        .collect::<Result<_, Fault>>()?;
    run.finish(&AnalyseResult { diagnostics, outcome, standard_output, standard_error, outputs })?;
    Ok(())
}
