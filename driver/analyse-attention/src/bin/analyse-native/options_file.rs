//! A text form of the `Options` artifact for samples and test cases, one field value per line.
//!
//! ```text
//! crate_name demo
//! crate_type rlib
//! edition 2024
//! target wasm32-unknown-unknown
//! cfg feature="extra"
//! check_cfg cfg(feature, values("extra"))
//! lint deny unused_mut
//! cap_lints warn
//! codegen panic=abort
//! unstable no-analysis
//! unstable_features allow
//! environment CARGO_PKG_VERSION=1.2.3
//! native_library static=z
//! print cfg
//! explain E0308
//! flag version
//! diagnostic_width 80
//! json artifacts
//! color always
//! error_format short
//! emit metadata
//! remap_path_prefix src=crate
//! remap_path_scope diagnostics
//! ```
//!
//! A line is a field name, a space, and the value exactly as the artifact holds it. List fields repeat, in order.
//! An `environment` line is `<name>=<value>`; the lines may come in any order and are sorted by name, as the
//! artifact holds them. A `flag` line sets one of the fields that are true or false: `version`, `verbose`, `help`, `test`. Empty lines and lines that begin with `#` are skipped.

use sabi_contracts::{EnvironmentVariable, LintFlag, LintLevel, Options, UnstableFeatures};

pub fn parse(text: &str) -> Result<Options, String> {
    let mut options = Options {
        crate_name: String::new(),
        crate_types: Vec::new(),
        edition: String::new(),
        target: String::new(),
        cfgs: Vec::new(),
        check_cfgs: Vec::new(),
        lints: Vec::new(),
        cap_lints: None,
        codegen: Vec::new(),
        unstable: Vec::new(),
        unstable_features: UnstableFeatures::Stable,
        environment: Vec::new(),
        native_libraries: Vec::new(),
        prints: Vec::new(),
        explain: None,
        version: false,
        verbose: false,
        help: false,
        test: false,
        diagnostic_width: None,
        json: Vec::new(),
        color: String::new(),
        error_format: String::new(),
        emit: Vec::new(),
        remap_path_prefix: Vec::new(),
        remap_path_scope: Vec::new(),
    };

    let meaningful = |line: &&str| !line.is_empty() && !line.starts_with('#');
    for line in text.lines().map(str::trim).filter(meaningful) {
        let (field, value) = line.split_once(' ').ok_or_else(|| format!("no value in options line `{line}`"))?;
        let value = value.trim().to_owned();
        match field {
            "crate_name" => options.crate_name = value,
            "crate_type" => options.crate_types.push(value),
            "edition" => options.edition = value,
            "target" => options.target = value,
            "cfg" => options.cfgs.push(value),
            "check_cfg" => options.check_cfgs.push(value),
            "lint" => options.lints.push(lint(&value)?),
            "cap_lints" => options.cap_lints = Some(level(&value)?),
            "codegen" => options.codegen.push(value),
            "unstable" => options.unstable.push(value),
            "unstable_features" => options.unstable_features = unstable_features(&value)?,
            "environment" => options.environment.push(environment_variable(&value)?),
            "native_library" => options.native_libraries.push(value),
            "print" => options.prints.push(value),
            "explain" => options.explain = Some(value),
            "flag" => match value.as_str() {
                "version" => options.version = true,
                "verbose" => options.verbose = true,
                "help" => options.help = true,
                "test" => options.test = true,
                _ => return Err(format!("a flag line is `flag version`, `flag verbose`, `flag help` or `flag test`, not `flag {value}`")),
            },
            "diagnostic_width" => options.diagnostic_width = Some(width(&value)?),
            "json" => options.json.push(value),
            "color" => options.color = value,
            "error_format" => options.error_format = value,
            "emit" => options.emit.push(value),
            "remap_path_prefix" => options.remap_path_prefix.push(value),
            "remap_path_scope" => options.remap_path_scope.push(value),
            _ => return Err(format!("unknown options field `{field}`")),
        }
    }
    options.environment.sort_by(|first, second| first.name.as_bytes().cmp(second.name.as_bytes()));
    Ok(options)
}

fn width(value: &str) -> Result<u32, String> {
    value.parse().map_err(|_| format!("a diagnostic_width line is `diagnostic_width <columns>`, not `{value}`"))
}

fn environment_variable(value: &str) -> Result<EnvironmentVariable, String> {
    let (name, value) = value.split_once('=').ok_or_else(|| format!("an environment line is <name>=<value>, not `{value}`"))?;
    Ok(EnvironmentVariable { name: name.to_owned(), value: value.to_owned() })
}

fn lint(value: &str) -> Result<LintFlag, String> {
    let (level_name, name) = value.split_once(' ').ok_or_else(|| format!("a lint line is `lint <level> <name>`, not `{value}`"))?;
    Ok(LintFlag { level: level(level_name)?, name: name.trim().to_owned() })
}

fn level(name: &str) -> Result<LintLevel, String> {
    match name {
        "allow" => Ok(LintLevel::Allow),
        "expect" => Ok(LintLevel::Expect),
        "warn" => Ok(LintLevel::Warn),
        "force-warn" => Ok(LintLevel::ForceWarn),
        "deny" => Ok(LintLevel::Deny),
        "forbid" => Ok(LintLevel::Forbid),
        _ => Err(format!("unknown lint level `{name}`")),
    }
}

fn unstable_features(name: &str) -> Result<UnstableFeatures, String> {
    match name {
        "stable" => Ok(UnstableFeatures::Stable),
        "allow" => Ok(UnstableFeatures::Allow),
        _ => Err(format!("unstable_features is `stable` or `allow`, not `{name}`")),
    }
}
