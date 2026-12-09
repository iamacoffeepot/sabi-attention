//! The writing half: [`Encoder`].

use std::cell::RefCell;
use std::collections::hash_map::Entry;
use std::rc::Rc;
use std::sync::Arc;

use rustc_data_structures::fx::{FxHashMap, FxHashSet, FxIndexSet};
use rustc_middle::mir::interpret::{self, AllocId};
use rustc_middle::ty::codec::TyEncoder;
use rustc_middle::ty::{self, Ty, TyCtxt};
use rustc_serialize::opaque::MAGIC_END_BYTES;
use rustc_serialize::opaque::mem_encoder::MemEncoder;
use rustc_serialize::{Encodable, Encoder as _};
use rustc_span::def_id::{CrateNum, DefId, DefIndex, DefPathHash, LOCAL_CRATE, StableCrateId};
use rustc_span::hygiene::{ExpnHash, ExpnId, HygieneEncodeContext, SyntaxContext};
use rustc_span::{BytePos, ByteSymbol, SourceFile, Span, SpanEncoder, StableSourceFileId, Symbol};

use super::{
    ALLOCATION_AS_UPSTREAM, ALLOCATION_MADE_ELSEWHERE, ALLOCATION_MADE_HERE, ALLOCATION_SHARED, SPAN_IN_FILE,
    SPAN_IN_PARENT, SPAN_NOWHERE, SYMBOL_AT, SYMBOL_PREDEFINED, SYMBOL_WRITTEN,
};
use crate::made::{self, Form, Maker, Name};

/// One value written by itself, for any instance compiling the crate: `write` writes it.
pub(crate) fn written_alone<'tcx>(tcx: TyCtxt<'tcx>, write: impl FnOnce(&mut Encoder<'tcx>)) -> Rc<[u8]> {
    let mut encoder = Encoder::new(tcx);
    write(&mut encoder);
    encoder.finish(0).into()
}

/// Writes compiler values as bytes another instance compiling the same crate can read ([`super::Relocated`]).
pub(crate) struct Encoder<'tcx> {
    tcx: TyCtxt<'tcx>,
    bytes: MemEncoder,
    type_shorthands: FxHashMap<Ty<'tcx>, usize>,
    predicate_shorthands: FxHashMap<ty::PredicateKind<'tcx>, usize>,
    /// Where each symbol written so far was written, by the symbol's number in this instance.
    symbols: FxHashMap<u32, usize>,
    /// The table of definitions: each one a value has referred to, in the order they were first met.
    definitions: FxIndexSet<DefPathHash>,
    /// The table of files: each one a span has lain in, with the crate it belongs to.
    files: FxIndexSet<(StableSourceFileId, StableCrateId)>,
    /// The file the last span lay in, and its number in the table: spans come in runs from one file.
    last_file: Option<(Arc<SourceFile>, usize)>,
    /// The table of allocations: each one a value has referred to, written after the values.
    allocations: FxIndexSet<AllocId>,
    /// The MIR written here, by the body's name and the form: an allocation that came out of one of them is
    /// written as its content, and one that came out of anything else as what made it.
    mir_written: FxHashSet<(DefPathHash, Form)>,
    /// The table of expansions: each one of this crate a value has referred to. An expansion is written where it
    /// is referred to; the table is there for a reader to see, before it reads any value, that it has them all.
    expansions: FxIndexSet<ExpnHash>,
    /// The hygiene contexts met, written after the values. Shared, as upstream's helper asks, because writing a
    /// context meets more of them.
    hygiene: Rc<RefCell<HygieneEncodeContext>>,
}

impl<'tcx> Encoder<'tcx> {
    pub(crate) fn new(tcx: TyCtxt<'tcx>) -> Self {
        Self {
            tcx,
            bytes: MemEncoder::new(),
            type_shorthands: FxHashMap::default(),
            predicate_shorthands: FxHashMap::default(),
            symbols: FxHashMap::default(),
            definitions: FxIndexSet::default(),
            files: FxIndexSet::default(),
            last_file: None,
            allocations: FxIndexSet::default(),
            mir_written: FxHashSet::default(),
            expansions: FxIndexSet::default(),
            hygiene: Rc::default(),
        }
    }

    /// The position the next value is written at.
    pub(crate) fn position(&self) -> usize {
        self.bytes.position()
    }

    /// Says that the MIR of `body` in the form `form` is written here.
    pub(crate) fn writes_mir(&mut self, body: DefId, form: Form) {
        self.mir_written.insert((self.tcx.def_path_hash(body), form));
    }

    /// Closes the bytes: the allocations and hygiene contexts the values referred to, the tables, and the
    /// position of `root`, the value a reader starts from.
    pub(crate) fn finish(mut self, root: usize) -> Vec<u8> {
        let tcx = self.tcx;

        // An allocation may refer to more allocations, which join the table as they are met.
        let mut allocation_positions: Vec<u64> = Vec::new();
        let mut allocation_kinds: Vec<u8> = Vec::new();
        while allocation_positions.len() < self.allocations.len() {
            let allocation = self.allocations[allocation_positions.len()];
            allocation_positions.push(self.position() as u64);
            let kind = match made::name_of(tcx, allocation) {
                Name::Shared(memory) => {
                    memory.encode(&mut self);
                    ALLOCATION_SHARED
                }
                Name::Made(Maker::Mir(body, form), _, memory) if self.mir_written.contains(&(body, form)) => {
                    memory.encode(&mut self);
                    ALLOCATION_MADE_HERE
                }
                Name::Made(maker, place, _) => {
                    maker.write(&mut self);
                    self.emit_usize(place);
                    ALLOCATION_MADE_ELSEWHERE
                }
                Name::AsUpstreamWritesIt => {
                    interpret::specialized_encode_alloc_id(&mut self, tcx, allocation);
                    ALLOCATION_AS_UPSTREAM
                }
            };
            allocation_kinds.push(kind);
        }

        // A context is written as the context it was made from, the expansion that made it, and how. An
        // expansion is written where it is referred to, so none is written here.
        let mut context_positions: Vec<(u32, u64)> = Vec::new();
        let hygiene = Rc::clone(&self.hygiene);
        HygieneEncodeContext::encode(
            &hygiene,
            &mut self,
            |this, number, context| {
                context_positions.push((number, this.position() as u64));
                context.encode(this);
            },
            |_, _, _, _| {},
        );
        context_positions.sort_unstable();

        let tables = self.position();
        let definitions: Vec<DefPathHash> = self.definitions.iter().copied().collect();
        definitions.encode(&mut self);
        let files: Vec<(StableSourceFileId, StableCrateId)> = self.files.iter().copied().collect();
        files.encode(&mut self);
        allocation_positions.encode(&mut self);
        allocation_kinds.encode(&mut self);
        context_positions.encode(&mut self);
        let expansions: Vec<ExpnHash> = self.expansions.iter().copied().collect();
        expansions.encode(&mut self);

        let mut bytes = self.bytes.finish();
        bytes.extend_from_slice(&(tables as u64).to_le_bytes());
        bytes.extend_from_slice(&(root as u64).to_le_bytes());
        bytes.extend_from_slice(MAGIC_END_BYTES);
        bytes
    }

    /// The number, in the table of files, of the file `position` lies in, and where that file starts.
    fn file_at(&mut self, position: BytePos) -> (usize, BytePos) {
        let holds = |file: &SourceFile| file.start_pos <= position && position <= file.end_position();
        if let Some((file, number)) = &self.last_file
            && holds(file)
        {
            return (*number, file.start_pos);
        }

        let file = self.tcx.sess.source_map().lookup_source_file(position);
        let (number, _) = self.files.insert_full((file.stable_id, self.tcx.stable_crate_id(file.cnum)));
        let start = file.start_pos;
        self.last_file = Some((file, number));
        (number, start)
    }

    /// Writes a symbol or a byte symbol of the number `number`: by that number when every compiler of this
    /// version has it, by the position of its text when it was written before, and as its text otherwise.
    fn encode_interned(&mut self, number: u32, write_text: impl Fn(&mut Self)) {
        if Symbol::is_predefined(number) {
            self.emit_u8(SYMBOL_PREDEFINED);
            self.emit_u32(number);
            return;
        }
        let next = self.position() + 1;
        match self.symbols.entry(number) {
            Entry::Occupied(written) => {
                let at = *written.get();
                self.emit_u8(SYMBOL_AT);
                self.emit_usize(at);
            }
            Entry::Vacant(first) => {
                first.insert(next);
                self.emit_u8(SYMBOL_WRITTEN);
                write_text(self);
            }
        }
    }
}

macro_rules! written_as_the_bytes_are {
    ($($name:ident($value:ty);)*) => {
        $(
            #[inline]
            fn $name(&mut self, value: $value) {
                self.bytes.$name(value);
            }
        )*
    };
}

impl rustc_serialize::Encoder for Encoder<'_> {
    written_as_the_bytes_are! {
        emit_usize(usize);
        emit_u128(u128);
        emit_u64(u64);
        emit_u32(u32);
        emit_u16(u16);
        emit_u8(u8);
        emit_isize(isize);
        emit_i128(i128);
        emit_i64(i64);
        emit_i32(i32);
        emit_i16(i16);
        emit_raw_bytes(&[u8]);
    }
}

impl SpanEncoder for Encoder<'_> {
    fn encode_span(&mut self, span: Span) {
        let span = span.data_untracked();
        span.ctxt.encode(self);
        span.parent.encode(self);
        if span.is_dummy() {
            return self.emit_u8(SPAN_NOWHERE);
        }

        let parent = span.parent.map(|parent| self.tcx.source_span_untracked(parent).data_untracked());
        if let Some(parent) = parent
            && parent.contains(span)
        {
            self.emit_u8(SPAN_IN_PARENT);
            self.emit_u32(span.lo.0 - parent.lo.0);
            self.emit_u32(span.hi.0 - parent.lo.0);
            return;
        }

        let (file, start) = self.file_at(span.lo);
        self.emit_u8(SPAN_IN_FILE);
        self.emit_usize(file);
        self.emit_u32(span.lo.0 - start.0);
        self.emit_u32(span.hi.0 - span.lo.0);
    }

    fn encode_symbol(&mut self, symbol: Symbol) {
        self.encode_interned(symbol.as_u32(), |this| this.emit_str(symbol.as_str()));
    }

    fn encode_byte_symbol(&mut self, symbol: ByteSymbol) {
        self.encode_interned(symbol.as_u32(), |this| this.emit_byte_str(symbol.as_byte_str()));
    }

    fn encode_expn_id(&mut self, expansion: ExpnId) {
        let hash = expansion.expn_hash();
        hash.encode(self);
        // An expansion of another crate is found by its hash in that crate's metadata, starting from where this
        // instance has it. One of this crate must be one the reader has made too.
        if expansion.krate != LOCAL_CRATE {
            self.emit_u32(expansion.local_id.as_u32());
        } else if !hash.is_root() {
            self.expansions.insert(hash);
        }
    }

    fn encode_syntax_context(&mut self, context: SyntaxContext) {
        let number = self.hygiene.borrow_mut().get_syntax_ctxt_encoding_index(context);
        number.encode(self);
    }

    fn encode_crate_num(&mut self, krate: CrateNum) {
        self.tcx.stable_crate_id(krate).encode(self);
    }

    fn encode_def_index(&mut self, _: DefIndex) {
        panic!("a definition's index, written without the crate it is an index of");
    }

    fn encode_def_id(&mut self, definition: DefId) {
        let (number, _) = self.definitions.insert_full(self.tcx.def_path_hash(definition));
        self.emit_usize(number);
    }
}

impl<'tcx> TyEncoder<'tcx> for Encoder<'tcx> {
    const CLEAR_CROSS_CRATE: bool = false;

    fn position(&self) -> usize {
        self.bytes.position()
    }

    fn type_shorthands(&mut self) -> &mut FxHashMap<Ty<'tcx>, usize> {
        &mut self.type_shorthands
    }

    fn predicate_shorthands(&mut self) -> &mut FxHashMap<ty::PredicateKind<'tcx>, usize> {
        &mut self.predicate_shorthands
    }

    fn encode_alloc_id(&mut self, allocation: &AllocId) {
        let (number, _) = self.allocations.insert_full(*allocation);
        self.emit_usize(number);
    }
}
