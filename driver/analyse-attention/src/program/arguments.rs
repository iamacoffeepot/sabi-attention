//! Rebuilds rustc's argument list from the `Options` artifact.
//!
//! `Options` is written in rustc's own vocabulary, so this is spelling only: each field becomes the flag it is
//! named after, in the order the field holds. The list is then parsed by upstream's own option tables
//! (`crate::options`), which is where a wrong value is refused, with rustc's own words.

use sabi_contracts::{LintLevel, Options};

/// `-C` options that name a host path or a process. A program has neither. `save-temps` keeps the temporary
/// directories rustc names at random among the outputs (contracts/README.md, "Output files", point 7).
const HOST_CODEGEN: &[&str] = &["dlltool", "incremental", "linker", "profile-generate", "profile-use", "save-temps"];

/// `-Z` options that name a host path or load code, or write files under a clock or a process number
/// (`dump-dep-graph`, `metrics-dir`: "Output files", point 7). `threads` is not here: upstream parses it, so a bad value is
/// refused in its words, and the compile then runs on the one thread whatever the count (`crate::compile`).
const HOST_UNSTABLE: &[&str] =
    &["codegen-backend", "dump-dep-graph", "dump-mir-dir", "metrics-dir", "profile-sample-use", "self-profile"];

/// What marks a word of the command line as the name of a file of further arguments.
const ARGUMENT_FILE_MARK: char = '@';

/// An option the program refuses, as the message of the diagnostic that says so.
#[derive(Debug, PartialEq, Eq)]
pub struct Refused(pub String);

/// The argument list native rustc would be given for these options, without input, outputs and libraries, and
/// without the flags that choose how diagnostics are written (`format_arguments`).
pub fn arguments(options: &Options) -> Result<Vec<String>, Refused> {
    let mut list = Vec::new();
    let mut flag = |name: &str, value: &str| list.extend([name.to_owned(), value.to_owned()]);

    // An empty name or edition is "not given": native rustc then takes the name from the crate's attribute or its
    // root file, and the edition 2015. The target is always given: left out, it would be the compiler's own host.
    if !options.crate_name.is_empty() {
        flag("--crate-name", &options.crate_name);
    }
    for crate_type in &options.crate_types {
        flag("--crate-type", crate_type);
    }
    if !options.edition.is_empty() {
        flag("--edition", &options.edition);
    }
    flag("--target", &options.target);
    for cfg in &options.cfgs {
        flag("--cfg", cfg);
    }
    for check_cfg in &options.check_cfgs {
        flag("--check-cfg", check_cfg);
    }

    for lint in &options.lints {
        flag(lint_flag(lint.level)?, &lint.name);
    }
    if let Some(level) = options.cap_lints {
        flag("--cap-lints", level_name(level));
    }

    for codegen in &options.codegen {
        refuse_host_option('C', codegen, HOST_CODEGEN)?;
        flag("-C", codegen);
    }
    for unstable in &options.unstable {
        refuse_host_option('Z', unstable, HOST_UNSTABLE)?;
        flag("-Z", unstable);
    }
    for native_library in &options.native_libraries {
        flag("-l", native_library);
    }

    for kind in &options.emit {
        flag("--emit", kind);
    }
    for mapping in &options.remap_path_prefix {
        flag("--remap-path-prefix", mapping);
    }
    for scope in &options.remap_path_scope {
        flag("--remap-path-scope", scope);
    }
    if let Some(width) = options.diagnostic_width {
        flag("--diagnostic-width", &width.to_string());
    }

    for print in &options.prints {
        refuse_print_to_file(print)?;
        flag("--print", print);
    }
    if let Some(code) = &options.explain {
        flag("--explain", code);
    }
    let asked =
        [(options.test, "--test"), (options.version, "--version"), (options.verbose, "--verbose"), (options.help, "--help")];
    list.extend(asked.iter().filter(|(given, _)| *given).map(|(_, name)| (*name).to_owned()));

    for word in &list {
        refuse_argument_file(word)?;
    }
    Ok(list)
}

/// The error format every compile is asked for unless the options ask for a JSON form themselves: one JSON object
/// for each diagnostic, each carrying the text rustc renders for a person.
const JSON: &str = "json";

/// The `--json` word that renders a diagnostic's text the way `--error-format` of this name writes it. `human` has
/// none: it is how the text is rendered when no word is given.
fn rendering_word(error_format: &str) -> Option<&'static str> {
    match error_format {
        "short" => Some("diagnostic-short"),
        "human-unicode" => Some("diagnostic-unicode"),
        _ => None,
    }
}

/// The flags that choose how diagnostics are written: `--error-format`, `--json`, `--color`.
///
/// `Diagnostics` is one JSON item for each diagnostic whatever the options say, and what native rustc writes on
/// standard error under a format made for a person is the items' `rendered` texts joined (`contracts/README.md`,
/// "The diagnostics under every format"). So a format made for a person is asked of rustc as JSON whose rendering
/// is that format's: `short` as `--json=diagnostic-short`, `--color=always` as `--json=diagnostic-rendered-ansi`.
/// `auto` and `never` colour nothing: a result is not a terminal.
///
/// Options that speak of JSON themselves (`error_format` is `json`, or `json` holds a word) are handed over as they
/// were given, and so is any value this function does not know: which combinations and values are allowed is
/// upstream's to say, in its words (`--json` without `--error-format=json`, `--color` beside `--json`, a format or
/// a colour it has no name for).
pub fn format_arguments(options: &Options) -> Result<Vec<String>, Refused> {
    let list = format_flags(options);
    for word in &list {
        refuse_argument_file(word)?;
    }
    Ok(list)
}

fn format_flags(options: &Options) -> Vec<String> {
    let mut list = Vec::new();
    let mut flag = |name: &str, value: &str| list.extend([name.to_owned(), value.to_owned()]);

    let format = options.error_format.as_str();
    let for_a_person = format.is_empty() || format == "human" || rendering_word(format).is_some();
    let colour_known = matches!(options.color.as_str(), "" | "auto" | "always" | "never");
    let translated = for_a_person && options.json.is_empty() && colour_known;

    if !translated {
        if !format.is_empty() {
            flag("--error-format", format);
        }
        for word in &options.json {
            flag("--json", word);
        }
        if !options.color.is_empty() {
            flag("--color", &options.color);
        }
        return list;
    }

    flag("--error-format", JSON);
    if let Some(word) = rendering_word(format) {
        flag("--json", word);
    }
    if options.color == "always" {
        flag("--json", "diagnostic-rendered-ansi");
    }
    list
}

/// `--print KIND=PATH` writes the answer to a file of the host. In a program every answer is in the result's
/// standard output, in the order the requests were given.
fn refuse_print_to_file(print: &str) -> Result<(), Refused> {
    if let Some((kind, path)) = print.split_once('=') {
        return Err(Refused(format!(
            "`--print {kind}={path}` names a file on the host, which a program does not have; `--print {kind}` puts the answer in the result"
        )));
    }
    Ok(())
}

/// Refuses a word upstream's driver would read as the name of a file of further arguments. It expands every word
/// that begins with `@`, wherever the word stands, a value after its flag included (`rustc_driver_impl/src/args.rs`,
/// `arg_expand_all`), and reads the file from the process's file system. For a program that holds its own input and
/// store and no file the options could mean; for native rustc it is a file of the host.
pub fn refuse_argument_file(word: &str) -> Result<(), Refused> {
    if word.starts_with(ARGUMENT_FILE_MARK) {
        return Err(Refused(format!("`{word}` names a file of arguments on the host, which a program does not have")));
    }
    Ok(())
}

/// The flag that sets a lint to a level. rustc has no flag for `expect`: that level exists only as an attribute.
fn lint_flag(level: LintLevel) -> Result<&'static str, Refused> {
    match level {
        LintLevel::Allow => Ok("-A"),
        LintLevel::Warn => Ok("-W"),
        LintLevel::ForceWarn => Ok("--force-warn"),
        LintLevel::Deny => Ok("-D"),
        LintLevel::Forbid => Ok("-F"),
        LintLevel::Expect => Err(Refused("the lint level `expect` cannot be given as an option; rustc has no flag for it".to_owned())),
    }
}

fn level_name(level: LintLevel) -> &'static str {
    match level {
        LintLevel::Allow => "allow",
        LintLevel::Expect => "expect",
        LintLevel::Warn => "warn",
        LintLevel::ForceWarn => "force-warn",
        LintLevel::Deny => "deny",
        LintLevel::Forbid => "forbid",
    }
}

/// rustc reads `-C opt_level` and `-C opt-level` as the same option, so the name is compared with dashes.
fn refuse_host_option(flag: char, option: &str, host_options: &[&str]) -> Result<(), Refused> {
    let name = option.split('=').next().unwrap_or(option).replace('_', "-");
    if host_options.contains(&name.as_str()) {
        return Err(Refused(format!(
            "`-{flag} {name}` names a host path or a process, which a program does not have"
        )));
    }
    Ok(())
}
