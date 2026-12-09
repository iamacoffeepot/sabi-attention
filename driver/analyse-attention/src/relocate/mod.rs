//! Compiler results written so that another instance compiling the same crate reads the same values.
//!
//! What one instance of the compiler works out (the types of a body, its MIR) refers to things by where that
//! instance happens to hold them: a definition by its index, an allocation by the number it was given, a span by
//! its place among the files read so far, a hygiene context by its position in a table. Another instance, even
//! one that started from the same paused compilation, holds some of them elsewhere. Here every such reference is
//! written as the thing's own name:
//!
//! - a definition as its def path hash, and a crate as its stable id;
//! - a span as its file (the file's stable id, and the crate it belongs to) and its place within that file;
//! - an expansion as its hash, and a hygiene context as the chain of expansions that makes it;
//! - an allocation as what it is to a compilation: the content every literal of it shares, what made it and
//!   its place among what that made, or its content alone ([`crate::made`]).
//!
//! The rules are those of upstream's own cache of query results between compilations
//! (`rustc_middle::query::on_disk_cache`), whose helpers for hygiene and allocations do the work here too. That
//! cache cannot be used itself: it is built into the dependency graph of an incremental session, which a paused
//! compilation does not have.
//!
//! [`Encoder`] writes. What it wrote is [`Opened`], and a compilation reading that ([`Relocated`]) hands out a
//! decoder at any position. Names are kept in tables at the end of the bytes, each written once, and a value refers to one by
//! its number in the table. The bytes hold no number of the instance that wrote them, so two instances that work
//! out the same values write the same bytes.
//!
//! Two limits. A span keeps its place in its file, so it does not survive an edit earlier in the file. And a
//! definition or an expansion of the crate itself is looked up by its name, so the reader must hold the crate
//! as the writer did: expanded, and lowered to HIR in the same order. Lowering makes definitions (a lifetime the
//! source left out) and expansions (the `?` operator's), and where two expansions are alike in everything, as
//! those of one macro's repeated output are, only the order they were made in tells them apart. Every task
//! lowers the crate first for that reason, by the call upstream's analysis makes first (`crate::program::task`),
//! so every instance that writes or reads holds the same.

mod decode;
mod encode;

pub(crate) use decode::{Decoder, Opened, Relocated};
pub(crate) use encode::{Encoder, written_alone};

/// An allocation written as upstream's caches write one.
const ALLOCATION_AS_UPSTREAM: u8 = 0;

/// Memory shared by content: its content.
const ALLOCATION_SHARED: u8 = 1;

/// Memory that came out of MIR these bytes hold: its content.
const ALLOCATION_MADE_HERE: u8 = 2;

/// Memory that came out of something a reader does again: what made it, and its place among what that made.
const ALLOCATION_MADE_ELSEWHERE: u8 = 3;

/// A span with no place.
const SPAN_NOWHERE: u8 = 0;

/// A span placed within the span of the definition that holds it.
const SPAN_IN_PARENT: u8 = 1;

/// A span placed within a file.
const SPAN_IN_FILE: u8 = 2;

/// A symbol written out in full.
const SYMBOL_WRITTEN: u8 = 0;

/// A symbol written before: the position it was written at.
const SYMBOL_AT: u8 = 1;

/// A symbol every compiler of this version has under the same number.
const SYMBOL_PREDEFINED: u8 = 2;

/// How many bytes close what an [`Encoder`] wrote, before the mark that ends it: the position of its tables and
/// the position of its root, eight bytes each.
const CLOSING_BYTES: usize = 16;
