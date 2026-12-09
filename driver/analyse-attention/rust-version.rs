//! Build script of `analyse-driver` and `analyse-lower`: says which Rust version's compiler source the crate is
//! compiled against, so that one tree of ours builds at every version a release ports to. The version is
//! `CFG_RELEASE`, which `factory/bin/build-environment.sh` exports for the compiler crates as upstream's build
//! system does (they read it for their own version string).
//!
//! `rp_rust_before_1_100` is set for a release older than 1.100.0. There a codegen backend is made from and
//! initialised with the `Session` (1.100 added `EarlySession` and `CodegenBackendInit`, and three methods of the
//! backend became fields of the latter), a `Diagnostic` names its emission guarantee, and Cranelift 0.134 keeps a
//! data object's section beside a Mach-O segment. `CrateType` and `NativeLibKind` live in `rustc_attr_ir` there;
//! the 1.99.0 patch `patches/rust/1.99.0/0490-rustc-structures-before-1-100.patch` gives that tree the crate
//! `rustc_structures` that re-exports them, so the manifests name one crate at every version.

fn main() {
    println!("cargo::rustc-check-cfg=cfg(rp_rust_before_1_100)");
    println!("cargo::rustc-check-cfg=cfg(rp_fills)");
    println!("cargo::rerun-if-env-changed=CFG_RELEASE");

    let release = std::env::var("CFG_RELEASE").expect("CFG_RELEASE names the compiler's release (factory/bin/build-environment.sh)");
    let mut numbers = release.split(['.', '-']).map(|part| part.parse::<u32>());
    let major = numbers.next().and_then(Result::ok).expect("a major version");
    let minor = numbers.next().and_then(Result::ok).expect("a minor version");
    let before_1_100 = (major, minor) < (1, 100);
    if before_1_100 {
        println!("cargo::rustc-cfg=rp_rust_before_1_100");
    }
}
