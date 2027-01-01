# `sabi-attention`

Experimental **compiler-grounded code review attention & agent steering system** built on [Sabi](https://github.com/iamacoffeepot/sabi) (pure-WebAssembly `rustc 1.100.1` + Cranelift) with optional Tier-1 complexity proof discharge from `sabi-cost`.

## Core Thesis

Static linters dump flat text warnings that rot behind `#[allow(...)]`; LLM code reviewers read raw text diffs without compiler truth. `sabi-attention` turns whole-crate `rustc` MIR analysis into a **token-budgeted 3-card obligation queue** backed by **semantic-fingerprint sign-offs** that automatically reopen if the code's meaning changes later.

### Key Ideas

1. **Whole-Crate Interprocedural MIR Facts (`driver/sabi-attention-pass`)**
   - Tracks `MutexGuard` borrows across control-flow paths to detect cross-method **AB-BA lock-order inversions** (`lock_order_inversion`) and blocking/I/O calls under locks (`lock_across_blocking`, including helper callees and locks taken through a helper that returns the guard).
   - Follows blocking calls between the crates of a workspace: each crate's blocking functions are written beside its report and read when a dependent crate is analysed. A call into a crate that was not analysed is no finding.
   - Computes fixed-point transitive summaries across local helpers and combinator closures so real fixes close cleanly:
     - `unsynced_disk_mutation` follows helper calls and `.and_then(|()| sync_dir(..))` chains.
     - `async_sync_bridge` tracks `Handle::try_current()`, `runtime_flavor()`, `block_in_place` closures, and broken `core::ptr::eq` runtime checks.
     - `quadratic_loop_op` follows helper-wrapped linear scans (`slice::contains`, `Vec::remove`) inside natural MIR loops, and counts only those on a collection that outlives the loop's turn.
     - `unbounded_collection` looks at values that may live as long as the process, and not at maps one function fills and drops.
   - Ignores external-macro and `#[derive(...)]` generated `unsafe` (such as `pin-project-lite`) while catching user-written `unsafe` and local `macro_rules!` wrappers.
   - Measures crate-wide Tarjan SCC cycles between modules (a module and its own children are no cycle) and cross-module coupling hubs without penalizing clean leaf sub-component decomposition.

2. **`Defect` vs. `Hotspot` Roles (`crates/sabi-attention`)**
   - **`FrameRole::Defect`**: actionable hazards expected to close to `0` when fixed; eligible to block `Stop` / `ClaudeCodeStop` agent hooks.
   - **`FrameRole::Hotspot`**: legitimate high-risk review surfaces (intentional `unsafe` blocks, multi-lock structs, coupling hubs) that pull reviewer eyes when a PR diff edits them and close via a 1-line ledger sign-off without trapping agents in rewrite loops.

3. **Semantic-Fingerprint Sign-Offs (Living Case Law)**
   - Every ledger discharge binds a human's justification to a deterministic hash of the frame's MIR facts and regions.
   - If a future edit changes the function's MIR behavior, the frame automatically **reopens** and quotes the original engineer's justification.

4. **Dual-Head Scoring, Honest Calibration & Anti-Cheat Trajectory**
   - **Frozen `ObjectiveHead`**: strictly additive linear hazard energy (invariant to `1e-9` under function split/merge), immune to taste poisoning, and dischargeable by closed `sabi-cost` formal `O(N log N)` proofs.
   - **Adaptive `TasteHead`**: 38-feature 4-scale (`Present | Missing`) sparse pairwise ranker that starts honestly at `uncalibrated (n=0, advisory)` until real review verdicts accumulate (`verdicts.jsonl`), gated by a Golden Regression Suite.
   - **Closed-Loop Delta & Fake-Closure Guards**: catches balloon-squeeze debt displacement (`>= 1.5x`), TOCTOU lock splits, and fails loudly if a crate fails to compile or goes missing between checkpoints.

## Architecture

- **`crates/sabi-attention`** — Zero-dependency core library (`model`, `schema`, `dual_head`, `verdicts`, `delta`, `card`, `config`, `telemetry`, `cost_bridge`, `ledger`, `fingerprint`, `hook`).
- **`crates/sabi-attention-cli`** — Zero-dependency CLI (`check`, `cargo`, `report`, `delta`, `gate`, `discharge`, `verdict`, `retrain`, `health`, `timeline`, `hook --mode post-invocation|stop|claude-stop`).
- **`crates/sabi-scorer`** — Zero-dependency MIR salience scorer and profile comparator.
- **`driver/`** — Excluded standalone workspace, built on Sabi's own analyse driver through its `after_analysis` hook, building both the WASI Sabi driver (`analyse.wasm`) and native `RUSTC_WRAPPER` (`sabi-attention-rustc`) against a local [Sabi](https://github.com/iamacoffeepot/sabi) checkout.
- **`corpus/extremes/`** — Self-contained Rust MIR hazard & false-positive torture fixtures.
- **`tools/verify_model.py`** — Live 9-detector MIR Catch / Fix-Closure / Anti-Cheat verification gate (plus optional split-half repo taste stability benchmark).

## Building & Running

### Host CLI & Verification Tests (Zero External Dependencies)

```sh
cargo test
cargo build --release -p sabi-attention-cli
```

### Building the Compiler Drivers Against Sabi

```sh
# Point at a built checkout of https://github.com/iamacoffeepot/sabi
./driver/build.sh all --sabi /path/to/sabi
```

This builds:
- `driver/target/wasm32-wasip1/release/analyse.wasm` (WASI driver for `sabi-attention check`)
- `driver/target/<host-triple>/release/sabi-attention-rustc` (native `RUSTC_WRAPPER` for `sabi-attention cargo`)

### Running the Verification Gate

```sh
# 1. Dual-head invariance, calibration honesty, objective immunity & Goodhart battery
cargo test --test model_verification -- --nocapture

# 2. Live 9-detector MIR Catch / Fix-Closure / Anti-Cheat matrix, and code that must stay silent or be caught.
#    Through the native wrapper in about a second, or through analyse.wasm without `--native`.
python3 tools/verify_model.py --native driver/target/<host-triple>/release/sabi-attention-rustc
SABI_ROOT=/path/to/sabi python3 tools/verify_model.py
```

### CLI Examples

```sh
# Analyze a single file via Sabi's analyse.wasm
SABI_ROOT=/path/to/sabi sabi-attention check corpus/extremes/alpha_mir_hazards.rs --format digest

# Analyze a Cargo workspace using sabi-attention-rustc. It is checked with the wrapper's Rust version, whatever the
# workspace pins; dependencies and reports are kept in target/sabi-attention, so a later run checks only what changed.
sabi-attention cargo --manifest-path Cargo.toml --workspace --git-diff main

# Run the closed-loop checkpoint gate with optional sabi-cost proof discharge
sabi-attention gate after_reports/ --before before_reports/ --cost-ledger cost_out/

# Discharge a reviewed hotspot bound to its semantic fingerprint
sabi-attention discharge 'disk:store::launch' --fingerprint <hex> --reason 'ephemeral dir wiped on startup'

# Claude Code Stop hook (blocks only on Defect frames; guarded by stop_hook_active)
sabi-attention hook --mode claude-stop --target src/lib.rs
```

## License

Dual-licensed under MIT or Apache-2.0.
