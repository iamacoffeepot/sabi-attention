//! End-to-end `sabi-cost` <-> `sabi-attention` Tier 1 proof bridge fixture.

/// Case A: `slice::contains` inside a fixed-count 4-iteration loop.
/// `sabi-attention` flags `quadratic_loop_op`, while `sabi-cost` proves closed `time=O(1)` -> AUTO-DISCHARGED!
pub fn fixed_window_contains(items: &[u64; 4], needles: &[u64; 4]) -> u64 {
    let mut hits = 0u64;
    let mut i = 0usize;
    while i < 4 {
        if items.contains(&needles[i]) {
            hits += 1;
        }
        i += 1;
    }
    hits
}

/// Case B: Genuine quadratic `Vec::remove(0)` loop.
/// `sabi-attention` flags `quadratic_loop_op`, and `sabi-cost` confirms super-linear/unproved -> REFUSED auto-discharge!
pub fn drain_quadratic(items: &mut Vec<u64>) -> u64 {
    let mut sum = 0u64;
    while !items.is_empty() {
        sum = sum.wrapping_add(items.remove(0));
    }
    sum
}
