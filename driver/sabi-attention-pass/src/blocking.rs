//! Which functions can block the thread they run on, for this crate and for the crates it depends on.
//!
//! A call into another crate says nothing by itself: most are a few instructions. What it does is read from the file
//! the pass wrote when it analysed that crate, so a lock held over an upstream call is reported when that call really
//! reaches a blocking operation, and not otherwise. Crates the pass has not analysed (the registry's) are judged by
//! `classify::is_blocking_call` alone, which names the blocking operations of the standard library and a few others.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_middle::ty::TyCtxt;
use rustc_span::def_id::{CrateNum, DefId, LOCAL_CRATE, LocalDefId};

/// The directory, beside the reports, that holds one file of blocking functions for each analysed crate.
const DIRECTORY: &str = "blocking";

/// What each function reaches that blocks, by the path of the operation.
#[derive(Clone, Debug, Default)]
pub(crate) struct Blocking {
    local: FxHashMap<LocalDefId, String>,
    /// Keyed by the hexadecimal `DefPathHash`, which names an item the same in every crate that sees it.
    upstream: FxHashMap<String, String>,
}

impl Blocking {
    /// The blocking functions of the analysed crates this one depends on. A crate with no file, or one that cannot be
    /// read, adds none.
    pub(crate) fn of_dependencies(tcx: TyCtxt<'_>, reports: Option<&Path>) -> Self {
        let mut upstream = FxHashMap::default();
        let Some(reports) = reports else {
            return Self::default();
        };
        for &krate in tcx.crates(()) {
            let Ok(text) = fs::read_to_string(file_of(tcx, reports, krate)) else {
                continue;
            };
            for line in text.lines() {
                if let Some((hash, operation)) = line.split_once('\t') {
                    upstream.insert(hash.to_owned(), operation.to_owned());
                }
            }
        }
        Self { local: FxHashMap::default(), upstream }
    }

    /// Takes the functions of this crate that block `direct`ly, and follows their callers.
    pub(crate) fn follow_callers(
        &mut self,
        callees_of: &FxHashMap<LocalDefId, FxHashSet<LocalDefId>>,
        direct: FxHashMap<LocalDefId, String>,
    ) {
        let mut callers_of: FxHashMap<LocalDefId, Vec<LocalDefId>> = FxHashMap::default();
        for (&caller, callees) in callees_of {
            for &callee in callees {
                callers_of.entry(callee).or_default().push(caller);
            }
        }

        // In the order of their operations, so that a function that reaches several always names the same one.
        let mut found: Vec<(LocalDefId, String)> = direct.into_iter().collect();
        found.sort_by(|left, right| left.1.cmp(&right.1).then_with(|| place_of(left.0).cmp(&place_of(right.0))));
        let mut waiting = std::collections::VecDeque::from(found);
        while let Some((function, operation)) = waiting.pop_front() {
            if self.local.contains_key(&function) {
                continue;
            }
            let mut callers = callers_of.get(&function).cloned().unwrap_or_default();
            callers.sort_by_key(|&caller| place_of(caller));
            waiting.extend(callers.into_iter().map(|caller| (caller, operation.clone())));
            self.local.insert(function, operation);
        }
    }

    /// The blocking operation a call of `function` reaches, when it is known to reach one.
    pub(crate) fn reached_by(&self, tcx: TyCtxt<'_>, function: DefId) -> Option<&str> {
        match function.as_local() {
            Some(local) => self.local.get(&local).map(String::as_str),
            None if self.upstream.is_empty() => None,
            None => self.upstream.get(&tcx.def_path_hash(function).0.to_hex()).map(String::as_str),
        }
    }

    /// Writes this crate's blocking functions beside its report, for the crates that depend on it.
    pub(crate) fn write(&self, tcx: TyCtxt<'_>, reports: &Path) {
        let mut lines: Vec<String> = self
            .local
            .iter()
            .map(|(function, operation)| {
                format!("{}\t{operation}", tcx.def_path_hash(function.to_def_id()).0.to_hex())
            })
            .collect();
        lines.sort();

        let mut text = String::new();
        for line in lines {
            let _ = writeln!(text, "{line}");
        }
        let _ = fs::create_dir_all(reports.join(DIRECTORY));
        super::write_report(&file_of(tcx, reports, LOCAL_CRATE), text.as_bytes());
    }
}

/// Where a function stands in its crate, to put functions in the same order every time.
fn place_of(function: LocalDefId) -> u32 {
    function.local_def_index.as_u32()
}

fn file_of(tcx: TyCtxt<'_>, reports: &Path, krate: CrateNum) -> PathBuf {
    let name = format!("{}-{:016x}.tsv", tcx.crate_name(krate), tcx.stable_crate_id(krate).as_u64());
    reports.join(DIRECTORY).join(name)
}
