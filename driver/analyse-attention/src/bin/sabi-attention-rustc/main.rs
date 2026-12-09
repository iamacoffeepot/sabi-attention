//! Native `RUSTC_WRAPPER` binary that runs `sabi-analyse-driver`'s MIR attention pass
//! on arbitrary multi-file Cargo workspaces.
//!
//! Usage via Cargo:
//! ```text
//! RUSTUP_TOOLCHAIN=1.100.1 \
//! RUSTC_WRAPPER=/path/to/sabi-attention-rustc \
//! SABI_ATTENTION_OUT_DIR=/tmp/attention-out \
//! cargo check
//! ```
//!
//! Environment variables:
//! - `SABI_ATTENTION_OUT_DIR`: Directory where `<crate_name>.json` reports are written.
//!   If unset or empty, all invocations delegate directly to the wrapped `rustc`.
//! - `SABI_ATTENTION_PRIMARY_ONLY`: When `"1"` or `"true"` (or unset inside a Cargo
//!   invocation), only crates with `CARGO_PRIMARY_PACKAGE` set are analyzed; third-party
//!   dependencies delegate straight to the real `rustc`. Set to `"0"` or `"false"` to
//!   analyze non-primary crates as well (build scripts and proc-macros always delegate).
//! - `SABI_ATTENTION_STOP_AFTER_ANALYSIS`: When `"1"` or `"true"`, return
//!   `Compilation::Stop` immediately after emitting the JSON report in `after_analysis`.

#![feature(rustc_private)]

extern crate rustc_codegen_ssa;
extern crate rustc_driver_impl;
extern crate rustc_interface;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_session;

use std::any::Any;
use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use rustc_codegen_ssa::TargetConfig;
use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModules, CrateInfo};
use rustc_driver_impl::{Callbacks, Compilation};
use rustc_interface::interface;
use rustc_interface::util::DummyCodegenBackend;
use rustc_metadata::EncodedMetadata;
use rustc_middle::dep_graph::WorkProductMap;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{ErrorOutputType, OutputFilenames};
use rustc_session::{EarlyDiagCtxt, EarlySession, IncrCompSession, Session};

/// Parsed view of the `rustc` CLI flags needed to decide whether to analyze or delegate.
struct InvocationInfo {
    crate_name: Option<String>,
    crate_types: Vec<String>,
    emit_kinds: Vec<String>,
    extern_names: Vec<String>,
    has_sysroot: bool,
    is_test: bool,
    is_probe: bool,
}

impl InvocationInfo {
    fn parse(args: &[String]) -> Self {
        let mut info = Self {
            crate_name: None,
            crate_types: Vec::new(),
            emit_kinds: Vec::new(),
            extern_names: Vec::new(),
            has_sysroot: false,
            is_test: false,
            is_probe: false,
        };

        let mut index = 0;
        while index < args.len() {
            let arg = args[index].as_str();
            match arg {
                "-vV" | "-V" | "--version" | "-h" | "--help" => {
                    info.is_probe = true;
                }
                "--print" | "--explain" => {
                    info.is_probe = true;
                    index += 1;
                }
                _ if arg.starts_with("--print=") || arg.starts_with("--explain=") => {
                    info.is_probe = true;
                }
                "--crate-name" => {
                    if let Some(value) = args.get(index + 1) {
                        info.crate_name = Some(value.clone());
                        index += 1;
                    }
                }
                _ if let Some(value) = arg.strip_prefix("--crate-name=") => {
                    info.crate_name = Some(value.to_owned());
                }
                "--crate-type" => {
                    if let Some(value) = args.get(index + 1) {
                        info.push_crate_types(value);
                        index += 1;
                    }
                }
                _ if let Some(value) = arg.strip_prefix("--crate-type=") => {
                    info.push_crate_types(value);
                }
                "--emit" => {
                    if let Some(value) = args.get(index + 1) {
                        info.push_emit_kinds(value);
                        index += 1;
                    }
                }
                _ if let Some(value) = arg.strip_prefix("--emit=") => {
                    info.push_emit_kinds(value);
                }
                "--extern" => {
                    if let Some(value) = args.get(index + 1) {
                        info.push_extern_name(value);
                        index += 1;
                    }
                }
                _ if let Some(value) = arg.strip_prefix("--extern=") => {
                    info.push_extern_name(value);
                }
                "--sysroot" => {
                    info.has_sysroot = true;
                    index += 1;
                }
                _ if arg.starts_with("--sysroot=") => {
                    info.has_sysroot = true;
                }
                "--test" => {
                    info.is_test = true;
                }
                _ => {}
            }
            index += 1;
        }

        info
    }

    fn push_crate_types(&mut self, value: &str) {
        for part in value.split(',') {
            if !part.is_empty() {
                self.crate_types.push(part.to_owned());
            }
        }
    }

    fn push_emit_kinds(&mut self, value: &str) {
        for part in value.split(',') {
            let kind = part.split('=').next().unwrap_or("");
            if !kind.is_empty() {
                self.emit_kinds.push(kind.to_owned());
            }
        }
    }

    fn push_extern_name(&mut self, value: &str) {
        let spec = value.split('=').next().unwrap_or("");
        let name = spec.rsplit(':').next().unwrap_or(spec);
        if !name.is_empty() {
            self.extern_names.push(name.to_owned());
        }
    }

    fn is_proc_macro(&self) -> bool {
        self.crate_types.iter().any(|kind| kind == "proc-macro")
    }

    fn is_metadata_only(&self) -> bool {
        !self.emit_kinds.is_empty()
            && self
                .emit_kinds
                .iter()
                .all(|kind| kind == "metadata" || kind == "dep-info")
    }

    fn output_filename(&self, crate_name: &str) -> String {
        if self.is_test {
            return format!("{crate_name}-test.json");
        }
        let is_bin = self.crate_types.iter().any(|kind| kind == "bin");
        let links_same_named_lib = self.extern_names.iter().any(|name| name == crate_name);
        if is_bin && links_same_named_lib {
            return format!("{crate_name}-bin.json");
        }
        format!("{crate_name}.json")
    }
}

/// Codegen backend for metadata-only analysis runs: delegates to `DummyCodegenBackend` while
/// inheriting `CodegenBackend`'s full default `supported_crate_types` list so `cdylib`, `dylib`,
/// and `staticlib` crates check cleanly without unsupported-crate-type warnings.
struct MetadataCodegenBackend;

impl CodegenBackend for MetadataCodegenBackend {
    fn name(&self) -> &'static str {
        "sabi-attention-metadata"
    }

    fn target_config(&self, sess: &EarlySession) -> TargetConfig {
        DummyCodegenBackend.target_config(sess)
    }

    fn target_cpu(&self, sess: &Session) -> String {
        DummyCodegenBackend.target_cpu(sess)
    }

    fn codegen_crate<'tcx>(&self, tcx: TyCtxt<'tcx>) -> Box<dyn Any> {
        DummyCodegenBackend.codegen_crate(tcx)
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&IncrCompSession>,
        outputs: &OutputFilenames,
        crate_info: &CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        DummyCodegenBackend.join_codegen(ongoing_codegen, sess, incr_comp_session, outputs, crate_info)
    }

    fn link(
        &self,
        sess: &Session,
        compiled_modules: CompiledModules,
        crate_info: CrateInfo,
        metadata: EncodedMetadata,
        outputs: &OutputFilenames,
    ) {
        DummyCodegenBackend.link(sess, compiled_modules, crate_info, metadata, outputs);
    }
}

struct AttentionCallbacks {
    output_path: PathBuf,
    stop_after_analysis: bool,
}

impl Callbacks for AttentionCallbacks {
    #[allow(rustc::bad_opt_access)]
    fn config(&mut self, config: &mut interface::Config) {
        config.opts.trimmed_def_paths = true;
        config.make_codegen_backend = Some(Box::new(|_| Box::new(MetadataCodegenBackend)));
    }

    fn after_analysis<'tcx>(&mut self, _compiler: &interface::Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
        sabi_analyse_driver::attention::emit_to_path(tcx, &self.output_path);
        if self.stop_after_analysis {
            Compilation::Stop
        } else {
            Compilation::Continue
        }
    }
}

fn env_truthy(name: &str) -> Option<bool> {
    let raw = env::var(name).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(!matches!(trimmed.to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"))
}

fn should_require_primary() -> bool {
    if let Some(explicit) = env_truthy("SABI_ATTENTION_PRIMARY_ONLY") {
        return explicit;
    }
    env::var_os("CARGO").is_some() || env::var_os("CARGO_PKG_NAME").is_some()
}

fn resolve_sysroot(real_rustc: &str) -> Option<PathBuf> {
    if let Some(explicit) = env::var_os("SYSROOT")
        && !explicit.is_empty()
    {
        return Some(PathBuf::from(explicit));
    }

    let rustc_path = Path::new(real_rustc);
    if let Some(prefix) = rustc_path.parent().and_then(Path::parent)
        && prefix.join("lib/rustlib").is_dir()
    {
        return Some(prefix.to_path_buf());
    }

    let output = Command::new(real_rustc).args(["--print", "sysroot"]).output().ok()?;
    if !output.status.success() {
        return None;
    }
    let sysroot = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    if sysroot.is_empty() {
        None
    } else {
        Some(PathBuf::from(sysroot))
    }
}

fn delegate_to_rustc(real_rustc: &str, rustc_args: &[String]) -> ExitCode {
    let mut command = Command::new(real_rustc);
    command.args(rustc_args);

    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        let error = command.exec();
        eprintln!("sabi-attention-rustc: failed to exec `{real_rustc}`: {error}");
        ExitCode::FAILURE
    }

    #[cfg(not(unix))]
    {
        match command.status() {
            Ok(status) => match status.code() {
                Some(code) => ExitCode::from(u8::try_from(code).unwrap_or(1)),
                None => ExitCode::FAILURE,
            },
            Err(error) => {
                eprintln!("sabi-attention-rustc: failed to spawn `{real_rustc}`: {error}");
                ExitCode::FAILURE
            }
        }
    }
}

fn should_analyze(info: &InvocationInfo) -> Option<&str> {
    if info.is_probe || info.is_proc_macro() {
        return None;
    }

    let crate_name = info.crate_name.as_deref()?;
    if crate_name == "___" || crate_name == "build_script_build" || crate_name.starts_with("build_script_") {
        return None;
    }

    if should_require_primary() && env::var_os("CARGO_PRIMARY_PACKAGE").is_none() {
        return None;
    }

    Some(crate_name)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: sabi-attention-rustc <rustc> [rustc-args...]");
        return ExitCode::from(2);
    }

    let real_rustc = &args[1];
    let rustc_args = &args[2..];

    let out_dir = match env::var_os("SABI_ATTENTION_OUT_DIR") {
        Some(dir) if !dir.is_empty() => PathBuf::from(dir),
        _ => return delegate_to_rustc(real_rustc, rustc_args),
    };

    let info = InvocationInfo::parse(rustc_args);
    let Some(crate_name) = should_analyze(&info) else {
        return delegate_to_rustc(real_rustc, rustc_args);
    };

    let mut driver_args = Vec::with_capacity(rustc_args.len() + 3);
    driver_args.push(real_rustc.clone());
    driver_args.extend(rustc_args.iter().cloned());
    if !info.has_sysroot
        && let Some(sysroot) = resolve_sysroot(real_rustc)
    {
        driver_args.push("--sysroot".to_owned());
        driver_args.push(sysroot.to_string_lossy().into_owned());
    }

    let metadata_only = info.is_metadata_only();
    let explicit_stop = env_truthy("SABI_ATTENTION_STOP_AFTER_ANALYSIS").unwrap_or(false);
    let stop_after_analysis = explicit_stop || !metadata_only;
    let output_path = out_dir.join(info.output_filename(crate_name));

    let early_dcx = EarlyDiagCtxt::new(ErrorOutputType::default());
    rustc_driver_impl::init_rustc_env_logger(&early_dcx);
    rustc_driver_impl::install_ice_hook(rustc_driver_impl::DEFAULT_BUG_REPORT_URL, |_| ());
    rustc_driver_impl::install_ctrlc_handler();

    let mut callbacks = AttentionCallbacks {
        output_path,
        stop_after_analysis,
    };

    let exit_code = rustc_driver_impl::catch_with_exit_code(|| {
        rustc_driver_impl::run_compiler(&driver_args, &mut callbacks);
    });

    if exit_code != ExitCode::SUCCESS || metadata_only || explicit_stop {
        return exit_code;
    }

    // For full codegen/link invocations (`cargo build`, `cargo test`), we stopped after emitting
    // the attention report and now hand off to the real `rustc` to produce native objects/binaries.
    delegate_to_rustc(real_rustc, rustc_args)
}
