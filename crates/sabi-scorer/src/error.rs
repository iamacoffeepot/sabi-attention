//! Error types returned by parsing, scoring, and training operations.

use std::error::Error;
use std::fmt;

/// Errors produced when parsing JSON, validating feature vectors or profiles, or training models.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScorerError {
    /// Failed to parse or serialize JSON content.
    Json(String),
    /// A feature vector contained an invalid type or out-of-range value.
    InvalidFeature(String),
    /// An attention profile failed schema or numeric validation.
    InvalidProfile(String),
    /// A training dataset or configuration was invalid.
    InvalidTrainingData(String),
}

impl fmt::Display for ScorerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(message) => write!(formatter, "JSON error: {message}"),
            Self::InvalidFeature(message) => write!(formatter, "invalid feature vector: {message}"),
            Self::InvalidProfile(message) => write!(formatter, "invalid attention profile: {message}"),
            Self::InvalidTrainingData(message) => write!(formatter, "invalid training data: {message}"),
        }
    }
}

impl Error for ScorerError {}
