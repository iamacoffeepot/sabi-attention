//! Learned MIR salience scorer, dual-head (`objective` vs `taste`) trainer, and profile comparator.
//!
//! This crate has zero external dependencies and uses only pure `std` types in its library API,
//! allowing identical execution on native hosts and WebAssembly (`wasm32`) targets.

pub mod diff;
pub mod error;
pub mod features;
pub mod json;
pub mod profile;
pub mod train;

pub use diff::{FeatureDiff, ProfileDiff, diff_profiles, format_diff_report};
pub use error::ScorerError;
pub use features::{CANONICAL_FEATURES, FeatureVector, feature_description};
pub use profile::{AttentionProfile, ProfileKind, default_objective, default_taste_strict_actor, sigmoid};
pub use train::{
    BanditConfig, ExampleLabel, ReviewOutcome, TrainConfig, TrainSummary, TrainingExample, parse_jsonl, train_profile,
    update_from_outcome, update_from_reward,
};
