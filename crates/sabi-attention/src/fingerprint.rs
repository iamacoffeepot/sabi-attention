//! Deterministic 128-bit FNV-1a fingerprinting for attention frames.

use crate::model::{AttentionFrame, CompilerFact, ConeSymbol, Region};

/// Computes a deterministic 32-hex-character fingerprint over a frame's semantic content.
///
/// Line numbers are intentionally excluded so pure formatting or unrelated edits above an item
/// do not needlessly invalidate an existing justification; changes to field types, critical-section
/// facts, features, or impact-cone symbols produce a new fingerprint and automatically reopen the frame.
#[must_use]
pub fn compute_frame_fingerprint(frame: &AttentionFrame) -> String {
    let mut hasher = DualFnv1a::new();
    hasher.write_field("id", &frame.frame_id);
    hasher.write_field("axis", &frame.axis);
    hasher.write_field("kind", frame.kind.as_str());
    hasher.write_byte(frame.salience);

    for Region { symbol, ty, span } in &frame.regions {
        hasher.write_field("region.symbol", symbol);
        hasher.write_field("region.ty", ty);
        hasher.write_field("region.file", &span.file);
    }

    for CompilerFact { category, detail, .. } in &frame.compiler_facts {
        hasher.write_field("fact.category", category.as_str());
        hasher.write_field("fact.detail", detail);
    }

    for (key, value) in &frame.features {
        hasher.write_field("feature.key", key);
        hasher.write_field("feature.value", &value.to_string());
    }

    for ConeSymbol { name, .. } in &frame.impact_cone.methods {
        hasher.write_field("cone.method", name);
    }

    for ConeSymbol { name, .. } in &frame.impact_cone.callers {
        hasher.write_field("cone.caller", name);
    }

    hasher.finish_hex()
}

struct DualFnv1a {
    low: u64,
    high: u64,
}

impl DualFnv1a {
    const OFFSET_LOW: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME_LOW: u64 = 0x0000_0100_0000_01b3;
    const OFFSET_HIGH: u64 = 0x8422_2325_cbf2_9ce4;
    const PRIME_HIGH: u64 = 0x0000_0100_0000_01b5;

    const fn new() -> Self {
        Self { low: Self::OFFSET_LOW, high: Self::OFFSET_HIGH }
    }

    fn write_byte(&mut self, byte: u8) {
        self.low ^= u64::from(byte);
        self.low = self.low.wrapping_mul(Self::PRIME_LOW);
        self.high ^= u64::from(byte.wrapping_add(0x5a));
        self.high = self.high.wrapping_mul(Self::PRIME_HIGH);
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_byte(byte);
        }
        self.write_byte(0xff);
    }

    fn write_field(&mut self, tag: &str, value: &str) {
        self.write_bytes(tag.as_bytes());
        self.write_bytes(value.as_bytes());
    }

    fn finish_hex(self) -> String {
        format!("{:016x}{:016x}", self.high, self.low)
    }
}
