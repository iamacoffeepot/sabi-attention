//! Compiler, pre-emitted JSON report, and Cargo workspace runners for `sabi-attention`.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{self, Path, PathBuf};
use std::process::{self, Command};
use std::time::{SystemTime, UNIX_EPOCH};

use sabi_attention::ATTENTION_OUTPUT_FILENAME;
use sabi_attention::json::{JsonValue, parse_json, report_from_json};
use sabi_attention::model::AttentionReport;

/// Resolves the `sabi` repository root without relying on hardcoded machine paths.
pub(crate) fn resolve_repo_root(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        return Ok(path.to_path_buf());
    }
    if let Ok(env_path) = env::var("SABI_ATTENTION_ROOT")
        && !env_path.trim().is_empty()
    {
        return Ok(PathBuf::from(env_path));
    }

    let cwd = env::current_dir().map_err(|error| format!("cannot read cwd: {error}"))?;
    if let Some(found) = find_repo_ancestor(&cwd) {
        return Ok(found);
    }

    if let Ok(exe_path) = env::current_exe()
        && let Some(exe_dir) = exe_path.parent()
        && let Some(found) = find_repo_ancestor(exe_dir)
    {
        return Ok(found);
    }

    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(workspace_root) = manifest_dir.parent().and_then(Path::parent)
        && looks_like_repo_root(workspace_root)
    {
        return Ok(workspace_root.to_path_buf());
    }

    Ok(cwd)
}

/// Runs `sabi`'s `analyse.wasm` attention pass on a Rust target file and returns the parsed report
/// along with the source root for excerpt rendering.
pub(crate) fn run_sabi_attention(
    repo_root: &Path,
    target_file: &Path,
    explicit_root: Option<&Path>,
) -> Result<(AttentionReport, PathBuf), String> {
    let sabi_root = resolve_sabi_root(repo_root);
    let sabi_run = find_binary(repo_root, &sabi_root, "sabi-run")?;
    let sabi_pipe = find_binary(repo_root, &sabi_root, "sabi-pipe")?;
    let analyse_wasm = resolve_analyse_wasm(repo_root, &sabi_root)?;

    let store_dir = resolve_store_dir(repo_root, &sabi_root);
    let programs_file = ensure_programs_manifest(repo_root, &sabi_root, &sabi_run, &analyse_wasm, &store_dir)?;

    let run_tmp = make_temp_run_dir("sabi-attention-check")?;
    let outputs_dir = run_tmp.join("outputs");
    fs::create_dir_all(&outputs_dir).map_err(|error| format!("failed to create temp dir: {error}"))?;

    let (source_dir, root_rel) = if let Some(dir) = explicit_root {
        let rel = target_file.strip_prefix(dir).unwrap_or(target_file).to_string_lossy().replace('\\', "/");
        (dir.to_path_buf(), rel)
    } else {
        let staged_src = run_tmp.join("src");
        fs::create_dir_all(&staged_src).map_err(|error| format!("failed to stage source: {error}"))?;
        let filename = target_file.file_name().and_then(|name| name.to_str()).unwrap_or("lib.rs");
        fs::copy(target_file, staged_src.join(filename))
            .map_err(|error| format!("failed to copy {}: {error}", target_file.display()))?;
        (staged_src, filename.to_owned())
    };

    let crate_name = target_file.file_stem().and_then(|stem| stem.to_str()).unwrap_or("target").replace('-', "_");

    let output = Command::new(&sabi_pipe)
        .args([
            "compile",
            "--programs",
            &programs_file.to_string_lossy(),
            "--store",
            &store_dir.to_string_lossy(),
            "--source",
            &source_dir.to_string_lossy(),
            "--root",
            &root_rel,
            "--stop-after",
            "analyse",
            "--out-outputs",
            &outputs_dir.to_string_lossy(),
            "--",
            "--crate-name",
            &crate_name,
            "--target=wasm32-wasip1",
            "--crate-type=lib",
            "--edition=2024",
            "--emit=metadata",
        ])
        .output()
        .map_err(|error| {
            let _ = fs::remove_dir_all(&run_tmp);
            format!("failed to execute sabi-pipe: {error}")
        })?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let _ = fs::remove_dir_all(&run_tmp);
        return Err(format!("sabi-pipe analyse failed:\n{stdout}{stderr}"));
    }

    let attention_path = outputs_dir.join(ATTENTION_OUTPUT_FILENAME);
    let raw_json = fs::read_to_string(&attention_path).map_err(|error| {
        let _ = fs::remove_dir_all(&run_tmp);
        format!("missing {} after analyse: {error}", attention_path.display())
    })?;

    let report = report_from_json(&raw_json).map_err(|error| {
        let _ = fs::remove_dir_all(&run_tmp);
        format!("failed to parse {}: {error}", attention_path.display())
    })?;
    let display_root = if explicit_root.is_some() {
        source_dir
    } else {
        target_file.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
    };
    let _ = fs::remove_dir_all(&run_tmp);
    Ok((report, display_root))
}

/// Loads one `sabi-attention.json` file or all `<crate>.json` files inside a directory.
pub(crate) fn load_reports_from_path(path: &Path) -> Result<Vec<AttentionReport>, String> {
    if !path.exists() {
        return Err(format!("report path `{}` does not exist", path.display()));
    }
    if path.is_file() {
        return Ok(vec![load_single_report(path)?]);
    }
    if path.is_dir() {
        let mut json_files = Vec::new();
        collect_json_files(path, &mut json_files)?;
        json_files.sort();
        if json_files.is_empty() {
            return Err(format!("no attention report `.json` files found in `{}`", path.display()));
        }
        let mut reports = Vec::with_capacity(json_files.len());
        for file in json_files {
            reports.push(load_single_report(&file)?);
        }
        return Ok(reports);
    }
    Err(format!("unsupported report path `{}`", path.display()))
}

/// Runs `cargo check` against `manifest_path` using `sabi-attention-rustc` as `RUSTC_WRAPPER` in an
/// isolated temporary `CARGO_TARGET_DIR` and collects all emitted `<crate>.json` reports.
pub(crate) fn run_cargo_attention(
    repo_root: &Path,
    manifest_path: &Path,
    packages: &[String],
    workspace: bool,
    all_targets: bool,
    explicit_wrapper: Option<&Path>,
) -> Result<(Vec<AttentionReport>, PathBuf), String> {
    if !manifest_path.exists() {
        return Err(format!("Cargo manifest `{}` does not exist", manifest_path.display()));
    }
    let wrapper = resolve_rustc_wrapper(repo_root, explicit_wrapper)?;

    let kept = prepare_cargo_dir(manifest_path, &wrapper)?;
    let reports_dir = kept.join("reports");

    let mut cmd = Command::new("cargo");
    cmd.args(["check", "--message-format=json-render-diagnostics", "--manifest-path"]).arg(manifest_path);
    for package in packages {
        cmd.arg("-p").arg(package);
    }
    if workspace {
        cmd.arg("--workspace");
    }
    if all_targets {
        cmd.arg("--all-targets");
    }
    // The wrapper is one version of the compiler, and reads no other version's libraries, so the toolchain the checked
    // repository pins does not apply.
    cmd.env("RUSTUP_TOOLCHAIN", driver_toolchain())
        .env("RUSTC_WRAPPER", &wrapper)
        .env("SABI_ATTENTION_OUT_DIR", &reports_dir)
        .env("CARGO_TARGET_DIR", kept.join("target"));

    let output = cmd.output().map_err(|error| format!("failed to execute `cargo check`: {error}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("`cargo check` with sabi-attention-rustc failed:\n{stderr}"));
    }

    // Cargo skips what has not changed, whose report is still there from the run that checked it. A report of a crate
    // that this run does not cover stays out.
    let covered = checked_crates(&String::from_utf8_lossy(&output.stdout));
    let mut json_files = Vec::new();
    collect_json_files(&reports_dir, &mut json_files)?;
    json_files.retain(|path| report_crate(path).is_some_and(|name| covered.contains(name)));
    if json_files.is_empty() {
        return Err(
            "`cargo check` succeeded but `sabi-attention-rustc` emitted 0 reports; refusing to treat missing output as clean"
                .to_owned(),
        );
    }
    json_files.sort();

    let reports = json_files.iter().map(|file| load_single_report(file)).collect::<Result<Vec<_>, _>>()?;
    Ok((reports, manifest_dir(manifest_path)))
}

/// The directory a manifest is in, which for a bare `Cargo.toml` is the current one and not the empty path.
fn manifest_dir(manifest_path: &Path) -> PathBuf {
    match manifest_path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// The Rust version the wrapper is built from, which `driver/build.sh` takes from the same variable.
fn driver_toolchain() -> String {
    env::var("SABI_TOOLCHAIN").ok().filter(|name| !name.trim().is_empty()).unwrap_or_else(|| "1.100.1".to_owned())
}

/// The directory that keeps a workspace's checked dependencies and its reports from one run to the next, so that a run
/// checks again only what changed. It is emptied when the wrapper is another build, whose findings may differ.
fn prepare_cargo_dir(manifest_path: &Path, wrapper: &Path) -> Result<PathBuf, String> {
    let target = env::var_os("CARGO_TARGET_DIR").filter(|dir| !dir.is_empty()).map_or_else(
        || manifest_dir(manifest_path).join("target"),
        PathBuf::from,
    );
    let kept = target.join("sabi-attention");
    let kept = path::absolute(&kept).map_err(|error| format!("failed to locate `{}`: {error}", kept.display()))?;

    let described =
        fs::metadata(wrapper).map_err(|error| format!("failed to read `{}`: {error}", wrapper.display()))?;
    let changed_nanos = described
        .modified()
        .ok()
        .and_then(|changed| changed.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |since| since.as_nanos());
    let build = format!("{} {} {changed_nanos}\n", wrapper.display(), described.len());

    let stamp = kept.join("wrapper");
    if fs::read_to_string(&stamp).is_ok_and(|known| known == build) {
        return Ok(kept);
    }
    if kept.exists() {
        fs::remove_dir_all(&kept).map_err(|error| format!("failed to empty `{}`: {error}", kept.display()))?;
    }
    fs::create_dir_all(kept.join("reports"))
        .and_then(|()| fs::write(&stamp, build))
        .map_err(|error| format!("failed to prepare `{}`: {error}", kept.display()))?;
    Ok(kept)
}

/// The names of the crates Cargo says it checked or found unchanged, from its JSON messages.
fn checked_crates(messages: &str) -> BTreeSet<String> {
    messages
        .lines()
        .filter_map(|line| parse_json(line).ok())
        .filter(|message| message.get("reason").and_then(JsonValue::as_str) == Some("compiler-artifact"))
        .filter_map(|message| {
            let name = message.get("target")?.get("name")?.as_str()?;
            Some(name.replace('-', "_"))
        })
        .collect()
}

/// The crate a report file is of: the wrapper adds `-bin` or `-test` to the name of a second target.
fn report_crate(path: &Path) -> Option<&str> {
    path.file_stem()?.to_str()?.split('-').next()
}

fn load_single_report(path: &Path) -> Result<AttentionReport, String> {
    let raw =
        fs::read_to_string(path).map_err(|error| format!("failed to read report `{}`: {error}", path.display()))?;
    report_from_json(&raw).map_err(|error| format!("failed to parse report `{}`: {error}", path.display()))
}

fn collect_json_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries =
        fs::read_dir(dir).map_err(|error| format!("failed to read directory `{}`: {error}", dir.display()))?;
    for entry_result in entries {
        let entry = entry_result.map_err(|error| format!("failed to inspect entry in `{}`: {error}", dir.display()))?;
        let path = entry.path();
        let file_name = entry.file_name();
        if file_name.to_string_lossy().starts_with('.') {
            continue;
        }
        if path.is_dir() {
            collect_json_files(&path, out)?;
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("json") {
            out.push(path);
        }
    }
    Ok(())
}

fn resolve_sabi_root(repo_root: &Path) -> PathBuf {
    if let Ok(val) = env::var("SABI_ROOT")
        && !val.trim().is_empty()
    {
        return PathBuf::from(val);
    }
    let driver_sabi = repo_root.join("driver/sabi");
    if driver_sabi.exists() {
        return driver_sabi;
    }
    if let Some(sibling) = repo_root.parent().map(|p| p.join("sabi"))
        && sibling.exists()
    {
        return sibling;
    }
    repo_root.to_path_buf()
}

fn resolve_analyse_wasm(repo_root: &Path, sabi_root: &Path) -> Result<PathBuf, String> {
    if let Ok(val) = env::var("SABI_ATTENTION_WASM")
        && !val.trim().is_empty()
    {
        let p = PathBuf::from(val);
        if p.exists() {
            return Ok(p);
        }
    }
    for candidate in [
        repo_root.join("driver/target/wasm32-wasip1/release/analyse.wasm"),
        repo_root.join("build/programs/analyse.wasm"),
        sabi_root.join("build/programs/analyse.wasm"),
    ] {
        if candidate.exists() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "missing `analyse.wasm`; build it with `./driver/build.sh wasm --sabi <sabi-root>` or set `SABI_ATTENTION_WASM`"
    ))
}

fn resolve_store_dir(repo_root: &Path, _sabi_root: &Path) -> PathBuf {
    if let Ok(val) = env::var("SABI_STORE")
        && !val.trim().is_empty()
    {
        return PathBuf::from(val);
    }
    repo_root.join("tmp/store")
}

fn resolve_rustc_wrapper(repo_root: &Path, explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        if path.exists() {
            return Ok(path.to_path_buf());
        }
        return Err(format!("missing --wrapper binary `{}`", path.display()));
    }
    if let Ok(val) = env::var("SABI_ATTENTION_RUSTC")
        && !val.trim().is_empty()
    {
        let p = PathBuf::from(val);
        if p.exists() {
            return Ok(p);
        }
    }
    let candidates = [
        repo_root.join("driver/target/x86_64-unknown-linux-gnu/release/sabi-attention-rustc"),
        repo_root.join("driver/target/aarch64-apple-darwin/release/sabi-attention-rustc"),
        repo_root.join("driver/target/release/sabi-attention-rustc"),
        repo_root.join("factory/target/x86_64-unknown-linux-gnu/release/sabi-attention-rustc"),
        repo_root.join("factory/target/release/sabi-attention-rustc"),
        repo_root.join("driver/target/debug/sabi-attention-rustc"),
    ];
    for candidate in &candidates {
        if candidate.exists() {
            return Ok(candidate.clone());
        }
    }
    Err(
        "missing `sabi-attention-rustc`; build it with `./driver/build.sh native --sabi <sabi-root>` or pass `--wrapper <path>`"
            .to_owned(),
    )
}

fn make_temp_run_dir(prefix: &str) -> Result<PathBuf, String> {
    let stamp_nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |dur| dur.as_nanos());
    let run_tmp = env::temp_dir().join(format!("{prefix}-{}-{stamp_nanos}", process::id()));
    fs::create_dir_all(&run_tmp)
        .map_err(|error| format!("failed to create temporary directory `{}`: {error}", run_tmp.display()))?;
    Ok(run_tmp)
}

fn find_repo_ancestor(start: &Path) -> Option<PathBuf> {
    for ancestor in start.ancestors() {
        if looks_like_repo_root(ancestor) {
            return Some(ancestor.to_path_buf());
        }
    }
    None
}

fn looks_like_repo_root(path: &Path) -> bool {
    path.join("build/programs/analyse.wasm").exists() || path.join("profiles/objective.json").exists()
}

fn find_binary(repo_root: &Path, sabi_root: &Path, name: &str) -> Result<PathBuf, String> {
    for base in [sabi_root, repo_root] {
        for profile in ["release", "fast", "debug"] {
            let candidate = base.join("target").join(profile).join(name);
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }
    Err(format!(
        "missing `{name}` binary under `{}/target` or `{}/target`; set `SABI_ROOT` to a built Sabi checkout",
        sabi_root.display(),
        repo_root.display()
    ))
}

fn ensure_programs_manifest(
    repo_root: &Path,
    sabi_root: &Path,
    sabi_run: &Path,
    analyse_wasm: &Path,
    store_dir: &Path,
) -> Result<PathBuf, String> {
    let tmp_dir = repo_root.join("tmp");
    let _ = fs::create_dir_all(&tmp_dir);
    let manifest_path = tmp_dir.join("attention-programs.txt");
    let libraries_digest = read_libraries_digest(repo_root, sabi_root, store_dir)?;

    let admit = Command::new(sabi_run)
        .env("SABI_STORE", store_dir)
        .args(["admit", &analyse_wasm.to_string_lossy()])
        .output()
        .map_err(|error| format!("failed to admit analyse.wasm: {error}"))?;
    if !admit.status.success() {
        return Err(format!("sabi-run admit failed: {}", String::from_utf8_lossy(&admit.stderr)));
    }
    let stdout = String::from_utf8_lossy(&admit.stdout);
    let analyse_digest = stdout
        .split_whitespace()
        .find_map(|tok| tok.strip_prefix("program="))
        .ok_or_else(|| format!("unexpected sabi-run admit output: {stdout}"))?;

    let content = format!(
        "analyse={analyse_digest}\nemit=0000000000000000000000000000000000000000000000000000000000000000\nlink=0000000000000000000000000000000000000000000000000000000000000000\nlibraries={libraries_digest}\n"
    );
    fs::write(&manifest_path, content)
        .map_err(|error| format!("failed to write {}: {error}", manifest_path.display()))?;
    Ok(manifest_path)
}

fn read_libraries_digest(
    repo_root: &Path,
    sabi_root: &Path,
    store_dir: &Path,
) -> Result<String, String> {
    let cache_path = repo_root.join("tmp/attention-libraries.txt");
    if let Ok(text) = fs::read_to_string(&cache_path)
        && let Some(line) = text.lines().find_map(|line| line.strip_prefix("libraries="))
    {
        return Ok(line.trim().to_owned());
    }
    if let Ok(sysroot_bin) = find_binary(repo_root, sabi_root, "sabi-sysroot") {
        let rustc_sysroot_out = Command::new("rustc")
            .args(["+1.100.1", "--print", "sysroot"])
            .output()
            .or_else(|_| Command::new("rustc").args(["--print", "sysroot"]).output())
            .map_err(|err| format!("failed to query rustc sysroot: {err}"))?;
        if rustc_sysroot_out.status.success() {
            let sysroot_dir = PathBuf::from(String::from_utf8_lossy(&rustc_sysroot_out.stdout).trim());
            let target_libs = sysroot_dir.join("lib/rustlib/wasm32-wasip1/lib");
            if target_libs.exists() {
                let _ = fs::create_dir_all(store_dir);
                let out = Command::new(&sysroot_bin)
                    .env("SABI_STORE", store_dir)
                    .arg(&target_libs)
                    .output()
                    .map_err(|err| format!("failed to execute sabi-sysroot: {err}"))?;
                if out.status.success() {
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    if let Some(digest) = stdout
                        .split_whitespace()
                        .find_map(|tok| tok.strip_prefix("library_set="))
                    {
                        let _ = fs::create_dir_all(repo_root.join("tmp"));
                        let _ = fs::write(&cache_path, format!("libraries={digest}\n"));
                        return Ok(digest.to_owned());
                    }
                }
            }
        }
    }
    for candidate in [
        repo_root.join("build/attention-libraries.txt"),
        sabi_root.join("build/verify/programs-wasm32-wasip1.txt"),
    ] {
        if let Ok(text) = fs::read_to_string(&candidate)
            && let Some(line) = text.lines().find_map(|line| line.strip_prefix("libraries="))
        {
            return Ok(line.trim().to_owned());
        }
    }
    Err("could not pack or locate wasm32-wasip1 sysroot libraries digest".to_owned())
}

#[cfg(test)]
mod tests {
    use sabi_attention::json::report_to_json;

    use super::*;

    // Catches a run that reports a crate it did not cover, or loses one because its package is named with a dash.
    #[test]
    fn checked_crates_are_those_cargo_names() {
        let messages = concat!(
            r#"{"reason":"compiler-artifact","target":{"kind":["lib"],"name":"some-crate"},"fresh":true}"#,
            "\n",
            r#"{"reason":"build-script-executed","package_id":"other"}"#,
            "\n",
            r#"{"reason":"build-finished","success":true}"#,
        );
        let covered = checked_crates(messages);

        assert!(covered.contains(report_crate(Path::new("reports/some_crate-bin.json")).expect("a crate's name")));
        assert_eq!(covered.len(), 1);
    }

    // Catches reports of an older build of the detectors being read as this one's.
    #[test]
    fn another_wrapper_empties_what_was_kept() {
        let dir = make_temp_run_dir("sabi-attention-kept").expect("a directory");
        let wrapper = dir.join("wrapper-binary");
        fs::write(&wrapper, "one").expect("a wrapper");
        let manifest = dir.join("Cargo.toml");

        let kept = prepare_cargo_dir(&manifest, &wrapper).expect("prepared");
        let report = kept.join("reports/some_crate.json");
        fs::write(&report, "{}").expect("a report");
        prepare_cargo_dir(&manifest, &wrapper).expect("prepared again");
        assert!(report.exists());

        fs::write(&wrapper, "another").expect("another wrapper");
        prepare_cargo_dir(&manifest, &wrapper).expect("prepared for the other");
        assert!(!report.exists());
        fs::remove_dir_all(&dir).expect("removed");
    }

    #[test]
    fn load_reports_reads_single_file_and_directory_deterministically() {
        let dir = make_temp_run_dir("sabi-cli-reports-test").expect("create temp dir");
        let report_b =
            AttentionReport { crate_name: "beta".to_owned(), analyzed_adts: 2, analyzed_bodies: 4, frames: Vec::new() };
        let report_a = AttentionReport {
            crate_name: "alpha".to_owned(),
            analyzed_adts: 1,
            analyzed_bodies: 3,
            frames: Vec::new(),
        };

        let path_b = dir.join("beta.json");
        let path_a = dir.join("alpha.json");
        let hidden = dir.join(".sabi-attention-ledger.json");
        fs::write(&path_b, report_to_json(&report_b)).expect("write beta.json");
        fs::write(&path_a, report_to_json(&report_a)).expect("write alpha.json");
        fs::write(&hidden, r#"{"entries":[]}"#).expect("write hidden ledger");

        let single = load_reports_from_path(&path_a).expect("load single report");
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].crate_name, "alpha");

        let directory = load_reports_from_path(&dir).expect("load report directory");
        assert_eq!(directory.len(), 2);
        assert_eq!(directory[0].crate_name, "alpha");
        assert_eq!(directory[1].crate_name, "beta");

        let _ = fs::remove_dir_all(&dir);
    }
}
