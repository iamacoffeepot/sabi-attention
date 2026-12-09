//! Justification ledger tracking discharged attention frames by semantic fingerprint.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::json::{ledger_from_json, ledger_to_json};
use crate::model::{AttentionFrame, AttentionReport};

/// One recorded justification discharging a specific frame fingerprint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DischargeEntry {
    pub frame_id: String,
    pub fingerprint: String,
    pub reason: String,
}

/// Persistent ledger of discharged frames, keyed by `frame_id`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ledger {
    by_id: BTreeMap<String, DischargeEntry>,
}

impl Ledger {
    pub fn load(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self::default());
        }
        let text = fs::read_to_string(path).map_err(|error| format!("failed to read ledger {}: {error}", path.display()))?;
        ledger_from_json(&text)
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let json = ledger_to_json(self);
        fs::write(path, json).map_err(|error| format!("failed to write ledger {}: {error}", path.display()))
    }

    pub fn record(&mut self, entry: DischargeEntry) {
        self.by_id.insert(entry.frame_id.clone(), entry);
    }

    #[must_use]
    pub fn get(&self, frame_id: &str) -> Option<&DischargeEntry> {
        self.by_id.get(frame_id)
    }

    pub fn entries(&self) -> impl Iterator<Item = &DischargeEntry> {
        self.by_id.values()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.by_id.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.by_id.is_empty()
    }
}

/// An open frame ready for review, noting whether it reopened after a code change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenFrame {
    pub frame: AttentionFrame,
    /// Previous justification reason if this frame was discharged before its fingerprint changed.
    pub reopened_from_reason: Option<String>,
}

/// Result of filtering a report against a [`Ledger`] and an attention budget.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FilterOutcome {
    pub crate_name: String,
    pub open: Vec<OpenFrame>,
    pub discharged_valid: usize,
    pub reopened_count: usize,
    pub budget_omitted: usize,
}

/// Filters `report` against `ledger`, keeping at most `max_frames` highest-salience open frames
/// above `min_salience`.
#[must_use]
pub fn filter_report(report: &AttentionReport, ledger: &Ledger, max_frames: usize, min_salience: u8) -> FilterOutcome {
    let mut candidates = Vec::new();
    let mut discharged_valid = 0usize;
    let mut reopened_count = 0usize;

    for frame in &report.frames {
        if frame.salience < min_salience {
            continue;
        }
        match ledger.get(&frame.frame_id) {
            Some(entry) if entry.fingerprint == frame.fingerprint => {
                discharged_valid += 1;
            }
            Some(entry) => {
                reopened_count += 1;
                candidates.push(OpenFrame {
                    frame: frame.clone(),
                    reopened_from_reason: Some(entry.reason.clone()),
                });
            }
            None => {
                candidates.push(OpenFrame { frame: frame.clone(), reopened_from_reason: None });
            }
        }
    }

    candidates.sort_by(|left, right| {
        right
            .frame
            .salience
            .cmp(&left.frame.salience)
            .then_with(|| left.frame.frame_id.cmp(&right.frame.frame_id))
    });

    let total_open = candidates.len();
    let budget_omitted = total_open.saturating_sub(max_frames);
    candidates.truncate(max_frames);

    FilterOutcome {
        crate_name: report.crate_name.clone(),
        open: candidates,
        discharged_valid,
        reopened_count,
        budget_omitted,
    }
}
