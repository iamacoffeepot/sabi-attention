//! Zero-dependency `.sabi-attention.toml` configuration parser and `sabi-cost` Seam Budget evaluator.

use crate::cost_bridge::{AsymptoticClass, CostEvidence, classify_asymptotic_bound};

/// Configurable steering cadence for A/B benchmarking mid-edit vs checkpoint vs pre-PR gating.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SteeringCadence {
    /// Surface lightweight local feedback after individual edits (replacing stale cards).
    PerEdit,
    /// Gate on compilable semantic checkpoints (`cargo check` / `cargo test`).
    PerCompile,
    /// Run strictly as a pre-PR / merge-readiness gate.
    PrePr,
}

impl SteeringCadence {
    /// Returns the canonical wire label for this cadence.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PerEdit => "per-edit",
            Self::PerCompile => "per-compile",
            Self::PrePr => "pre-pr",
        }
    }

    /// Parses a cadence string (`per-edit`, `per-compile`, `pre-pr`).
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "per-edit" | "per_edit" => Some(Self::PerEdit),
            "per-compile" | "per_compile" | "checkpoint" => Some(Self::PerCompile),
            "pre-pr" | "pre_pr" | "pr" => Some(Self::PrePr),
            _ => None,
        }
    }
}

/// Complexity and proof-closure ceiling enforced on a public trait or struct seam.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeamBudget {
    /// Symbol glob pattern (supports `*` wildcards, for example `DeadlineQueue::*`).
    pub pattern: String,
    /// Maximum allowed asymptotic time class (for example `O(log N)`).
    pub max_time: Option<AsymptoticClass>,
    /// Maximum allowed asymptotic allocation class (for example `O(0)` for zero-alloc hot paths).
    pub max_allocs: Option<AsymptoticClass>,
    /// When `true`, conditional (`assumes=[...]`), empirical, or `UNPROVED` entries fail the budget.
    pub require_closed: bool,
}

/// Concrete breach emitted when a symbol violates a configured [`SeamBudget`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetViolation {
    pub symbol: String,
    pub pattern: String,
    pub reason: String,
}

/// Top-level repository configuration loaded from `.sabi-attention.toml`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttentionConfig {
    pub cadence: SteeringCadence,
    pub max_cards: usize,
    pub novelty_slots: usize,
    pub taste_profile: String,
    pub budgets: Vec<SeamBudget>,
}

impl Default for AttentionConfig {
    fn default() -> Self {
        Self {
            cadence: SteeringCadence::PerCompile,
            max_cards: 5,
            novelty_slots: 1,
            taste_profile: "taste-strict-actor-v2".to_owned(),
            budgets: Vec::new(),
        }
    }
}

impl AttentionConfig {
    /// Parses a `.sabi-attention.toml` document without external TOML crate dependencies.
    ///
    /// Supports `[attention]` settings (`cadence`, `max_cards`, `novelty_slots`, `taste_profile`)
    /// and `[budgets."<symbol_glob>"]` sections (`max_time`, `max_allocs`, `require_closed`).
    pub fn from_toml(input: &str) -> Result<Self, String> {
        let mut config = Self::default();
        let mut section = Section::Root;

        for (idx, raw_line) in input.lines().enumerate() {
            let line_no = idx + 1;
            let stripped = strip_toml_comment(raw_line).trim();
            if stripped.is_empty() {
                continue;
            }
            if stripped.starts_with('[') && stripped.ends_with(']') {
                let header = stripped[1..stripped.len() - 1].trim();
                if header == "attention" {
                    section = Section::Attention;
                } else if let Some(rest) = header.strip_prefix("budgets.") {
                    let pattern = unquote_toml(rest.trim())?;
                    config.budgets.push(SeamBudget {
                        pattern,
                        max_time: None,
                        max_allocs: None,
                        require_closed: false,
                    });
                    section = Section::Budget(config.budgets.len() - 1);
                } else {
                    return Err(format!("line {line_no}: unknown TOML section `[{header}]`"));
                }
                continue;
            }

            let Some((raw_key, raw_val)) = stripped.split_once('=') else {
                return Err(format!("line {line_no}: expected `key = value`"));
            };
            let key = raw_key.trim();
            let val = raw_val.trim();

            match section {
                Section::Root | Section::Attention => match key {
                    "cadence" => {
                        let text = unquote_toml(val)?;
                        config.cadence = SteeringCadence::parse(&text)
                            .ok_or_else(|| format!("line {line_no}: unknown cadence `{text}`"))?;
                    }
                    "max_cards" => {
                        config.max_cards = val
                            .parse::<usize>()
                            .map_err(|_| format!("line {line_no}: invalid `max_cards` `{val}`"))?;
                    }
                    "novelty_slots" => {
                        config.novelty_slots = val.parse::<usize>().map_err(|_| {
                            format!("line {line_no}: invalid `novelty_slots` `{val}`")
                        })?;
                    }
                    "taste_profile" => {
                        config.taste_profile = unquote_toml(val)?;
                    }
                    other => {
                        return Err(format!("line {line_no}: unknown `[attention]` key `{other}`"));
                    }
                },
                Section::Budget(budget_idx) => {
                    let budget = &mut config.budgets[budget_idx];
                    match key {
                        "max_time" => {
                            let bound_str = unquote_toml(val)?;
                            budget.max_time = Some(parse_budget_class(&bound_str)?);
                        }
                        "max_allocs" => {
                            let bound_str = unquote_toml(val)?;
                            budget.max_allocs = Some(parse_budget_class(&bound_str)?);
                        }
                        "require_closed" => {
                            budget.require_closed = match val {
                                "true" => true,
                                "false" => false,
                                _ => {
                                    return Err(format!(
                                        "line {line_no}: `require_closed` must be true or false"
                                    ));
                                }
                            };
                        }
                        other => {
                            return Err(format!("line {line_no}: unknown budget key `{other}`"));
                        }
                    }
                }
            }
        }

        Ok(config)
    }

    /// Evaluates every matching [`SeamBudget`] for `(crate_name, symbol)` against `cost_evidence`.
    #[must_use]
    pub fn evaluate_seam_budgets(
        &self,
        crate_name: &str,
        symbol: &str,
        cost_evidence: &CostEvidence,
    ) -> Vec<BudgetViolation> {
        let mut violations = Vec::new();
        let qualified = format!("{crate_name}::{symbol}");

        for budget in &self.budgets {
            if !glob_matches(&budget.pattern, symbol) && !glob_matches(&budget.pattern, &qualified)
            {
                continue;
            }
            let Some(entry) = cost_evidence.lookup_for_crate(crate_name, symbol) else {
                if cost_evidence.lookup_unproved_for_crate(crate_name, symbol).is_some()
                    || budget.require_closed
                {
                    violations.push(BudgetViolation {
                        symbol: symbol.to_owned(),
                        pattern: budget.pattern.clone(),
                        reason: "missing closed `sabi-cost` proof for budgeted seam".to_owned(),
                    });
                }
                continue;
            };

            if budget.require_closed && !entry.is_closed_static_proof() {
                violations.push(BudgetViolation {
                    symbol: symbol.to_owned(),
                    pattern: budget.pattern.clone(),
                    reason: format!(
                        "proof is not closed (`{}` with {} assumes)",
                        entry.proof.short_label(),
                        entry.assumes.len()
                    ),
                });
            }
            if let Some(max_time) = budget.max_time
                && entry.time_class() > max_time
            {
                violations.push(BudgetViolation {
                    symbol: symbol.to_owned(),
                    pattern: budget.pattern.clone(),
                    reason: format!(
                        "time bound `{}` exceeds seam budget `{max_time:?}`",
                        entry.time
                    ),
                });
            }
            if let Some(max_allocs) = budget.max_allocs
                && entry.allocs_class() > max_allocs
            {
                violations.push(BudgetViolation {
                    symbol: symbol.to_owned(),
                    pattern: budget.pattern.clone(),
                    reason: format!(
                        "alloc bound `{}` exceeds seam budget `{max_allocs:?}`",
                        entry.allocs
                    ),
                });
            }
        }

        violations
    }
}

#[derive(Clone, Copy)]
enum Section {
    Root,
    Attention,
    Budget(usize),
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match ch {
            '\\' if in_quotes => escaped = true,
            '"' => in_quotes = !in_quotes,
            '#' if !in_quotes => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn unquote_toml(raw: &str) -> Result<String, String> {
    if raw.len() >= 2 && raw.starts_with('"') && raw.ends_with('"') {
        Ok(raw[1..raw.len() - 1].to_owned())
    } else if raw.len() >= 2 && raw.starts_with('\'') && raw.ends_with('\'') {
        Ok(raw[1..raw.len() - 1].to_owned())
    } else {
        Ok(raw.to_owned())
    }
}

fn parse_budget_class(raw: &str) -> Result<AsymptoticClass, String> {
    let normalized = raw.trim().to_ascii_lowercase();
    match normalized.as_str() {
        "o(0)" | "zero" | "constant_zero" => Ok(AsymptoticClass::ConstantZero),
        "o(1)" | "constant" => Ok(AsymptoticClass::Constant),
        "o(log n)" | "o(log(n))" | "o(log2(n))" | "log" | "logarithmic" => {
            Ok(AsymptoticClass::Logarithmic)
        }
        "o(n)" | "o(n log n)" | "linear" => Ok(AsymptoticClass::LinearOrNLogN),
        "o(n^2)" | "superlinear" => Ok(AsymptoticClass::SuperLinear),
        "unbounded" => Ok(AsymptoticClass::Unbounded),
        _ => Ok(classify_asymptotic_bound(raw)),
    }
}

/// Deterministic `*`-wildcard matcher for symbol patterns (`DeadlineQueue::*`, `*::schedule`).
#[must_use]
pub fn glob_matches(pattern: &str, text: &str) -> bool {
    let parts: Vec<&str> = pattern.split('*').collect();
    if parts.len() == 1 {
        return pattern == text;
    }
    let mut remainder = text;
    for (idx, part) in parts.iter().enumerate() {
        if part.is_empty() {
            continue;
        }
        if idx == 0 {
            let Some(after) = remainder.strip_prefix(part) else {
                return false;
            };
            remainder = after;
        } else if idx == parts.len() - 1 {
            return remainder.ends_with(part);
        } else {
            let Some(pos) = remainder.find(part) else {
                return false;
            };
            remainder = &remainder[pos + part.len()..];
        }
    }
    true
}
