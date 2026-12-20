//! The front of the analyse-and-lower program.
//!
//! A library-shaped compiler driver: a request (source tree, options) goes in, results
//! (diagnostics, crate metadata, lowered units) come out. It stands in for upstream's top two
//! crates (`rustc`, `rustc_driver`) and calls the third, `rustc_driver_impl`, through the interface
//! upstream gives tools built on the compiler: `run_compiler` and its `Callbacks`.
//!
//! The crate reads nothing from its surroundings on its own: source files come from the
//! request's tree, and the only directory it writes to is the scratch directory the caller names.
//!
//! `program` is the edge that speaks contracts v1; `compile` is the compilation behind it.

#![feature(rustc_private)]

extern crate rustc_attr_parsing;
extern crate rustc_codegen_ssa;
extern crate rustc_data_structures;
extern crate rustc_driver_impl;
extern crate rustc_errors;
extern crate rustc_hir;
extern crate rustc_index;
extern crate rustc_interface;
extern crate rustc_lint_defs;
extern crate rustc_metadata;
extern crate rustc_middle;
extern crate rustc_serialize;
extern crate rustc_session;
extern crate rustc_span;
extern crate rustc_structures;
extern crate rustc_target;
extern crate rustc_type_ir;

// "The library the compiler lives in". In the factory workspace the name is given to the crate that completes the
// compiler crates at the proc macro hole (see Cargo.toml); no item of it is named here.
#[allow(unused_extern_crates)]
extern crate rustc_driver;

pub use sabi_attention_pass as attention;
pub mod backend;
mod checked;
mod copies;
mod handed;
pub mod compile;
pub mod diagnostics;
mod ice_file;
mod linked_crates;
mod linker_lints;
mod logger;
mod made;
pub mod metadata_loader;
mod native_libraries;
pub mod pause;
pub mod program;
mod relocate;
pub mod request;
pub mod source;

pub use compile::{Outcome, Status, compile};
pub use request::Request;
pub use source::SourceTree;
