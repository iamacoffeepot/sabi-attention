//! Quantized compiler-grounded attention frames for Rust code review and agent steering.
//!
//! This crate has zero external dependencies so it compiles identically inside `sabi`'s
//! `wasm32-wasip1` compiler driver (`analyse.wasm`) and in host-side CLI / agent hook tooling.

pub mod card;
pub mod config;
pub mod cost_bridge;
pub mod delta;
pub mod dual_head;
pub mod schema;
pub mod telemetry;
pub mod verdicts;
pub mod fingerprint;
pub mod hook;
pub mod json;
pub mod ledger;
pub mod model;
pub mod prompt;

/// Standard filename emitted by `sabi`'s `analyse` pass inside the compiler output directory.
pub const ATTENTION_OUTPUT_FILENAME: &str = "sabi-attention.json";

/// Default filename for persisted justification discharges.
pub const DEFAULT_LEDGER_FILENAME: &str = ".sabi-attention-ledger.json";
