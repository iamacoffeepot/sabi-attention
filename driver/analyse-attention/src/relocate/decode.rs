//! The reading half: what was written, [`Opened`]; a compilation reading it, [`Relocated`]; and its [`Decoder`].

use std::cell::{OnceCell, RefCell};
use std::mem;
use std::sync::Arc;

use rustc_data_structures::fx::FxHashMap;
use rustc_middle::mir::interpret::{
    AllocDecodingSession, AllocDecodingState, AllocId, CTFE_ALLOC_SALT, ConstAllocation,
};
use rustc_middle::ty::codec::TyDecoder;
use rustc_middle::ty::{Ty, TyCtxt};
use rustc_serialize::opaque::{MAGIC_END_BYTES, MemDecoder};
use rustc_serialize::{Decodable, Decoder as _};
use rustc_span::def_id::{CrateNum, DefId, DefIndex, DefPathHash, LOCAL_CRATE, LocalDefId, StableCrateId};
use rustc_span::hygiene::{self, ExpnHash, ExpnId, HygieneDecodeContext, SyntaxContext, SyntaxContextKey};
use rustc_span::{AttrId, BlobDecoder, BytePos, ByteSymbol, SourceFile, Span, SpanDecoder, StableSourceFileId, Symbol};

use super::{
    ALLOCATION_AS_UPSTREAM, ALLOCATION_MADE_ELSEWHERE, ALLOCATION_MADE_HERE, ALLOCATION_SHARED, CLOSING_BYTES,
    SPAN_IN_FILE, SPAN_IN_PARENT, SPAN_NOWHERE, SYMBOL_AT, SYMBOL_PREDEFINED, SYMBOL_WRITTEN,
};
use crate::made::{self, Maker};

/// What an [`super::Encoder`] wrote, opened in this instance: its tables, and what this instance has for each
/// name it has looked up so far. It holds nothing that lives only as long as a compilation does, so it can be
/// kept from one query of a compilation to the next.
pub(crate) struct Opened {
    bytes: Box<[u8]>,
    root: usize,
    /// The table of definitions, and this instance's definition for each one looked up.
    definitions: Vec<(DefPathHash, OnceCell<DefId>)>,
    /// The table of files, and this instance's file for each one looked up.
    files: Vec<((StableSourceFileId, StableCrateId), OnceCell<Arc<SourceFile>>)>,
    /// The table of allocations, and this instance's allocation for each one read that is written as upstream's
    /// caches write one.
    allocations: AllocDecodingState,
    /// How each allocation of the table is written, where, and this instance's allocation for each one read
    /// that is written another way.
    allocations_named: Vec<(u8, usize, OnceCell<AllocId>)>,
    /// Where each hygiene context is written, by its number.
    contexts: FxHashMap<u32, usize>,
    /// This instance's context for each one read.
    hygiene: HygieneDecodeContext,
    /// The table of expansions of the crate that the values refer to.
    expansions: Vec<ExpnHash>,
}

/// A compilation reading what was [`Opened`].
pub(crate) struct Relocated<'a, 'tcx> {
    tcx: TyCtxt<'tcx>,
    opened: &'a Opened,
    /// This reading's type for each one read, by the position it is written at.
    types: RefCell<FxHashMap<usize, Ty<'tcx>>>,
}

impl Opened {
    /// Opens `bytes`, which an [`super::Encoder`] wrote.
    ///
    /// # Errors
    ///
    /// What is wrong with bytes that no encoder closed.
    pub(crate) fn open(bytes: Box<[u8]>) -> Result<Self, String> {
        let unclosed = || "the bytes are not closed as relocatable results are".to_owned();
        let written = bytes.strip_suffix(MAGIC_END_BYTES).ok_or_else(unclosed)?;
        let (_, closing) = written.split_last_chunk::<CLOSING_BYTES>().ok_or_else(unclosed)?;
        let (tables, root) = closing.split_at(CLOSING_BYTES / 2);
        let position = |bytes: &[u8]| {
            let position = bytes.try_into().map(u64::from_le_bytes).map_err(|_| unclosed())?;
            usize::try_from(position).ok().filter(|position| *position < written.len()).ok_or_else(unclosed)
        };
        let (tables, root) = (position(tables)?, position(root)?);

        let mut reader = MemDecoder::new(&bytes, tables).map_err(|()| unclosed())?;
        let definitions = Vec::<DefPathHash>::decode(&mut reader);
        let files = Vec::<(StableSourceFileId, StableCrateId)>::decode(&mut reader);
        let allocation_positions = Vec::<u64>::decode(&mut reader);
        let allocation_kinds = Vec::<u8>::decode(&mut reader);
        let context_positions = Vec::<(u32, u64)>::decode(&mut reader);
        let expansions = Vec::<ExpnHash>::decode(&mut reader);

        let (definitions, files) = (
            definitions.into_iter().map(|name| (name, OnceCell::new())).collect(),
            files.into_iter().map(|name| (name, OnceCell::new())).collect(),
        );
        let named = |(kind, at): (&u8, &u64)| (*kind, *at as usize, OnceCell::new());
        let allocations_named = allocation_kinds.iter().zip(&allocation_positions).map(named).collect();
        Ok(Self {
            bytes,
            root,
            definitions,
            files,
            allocations: AllocDecodingState::new(allocation_positions),
            allocations_named,
            contexts: context_positions.into_iter().map(|(number, at)| (number, at as usize)).collect(),
            hygiene: HygieneDecodeContext::default(),
            expansions,
        })
    }

    /// Whether the compilation of `tcx` has every definition and every expansion of the crate that the values
    /// refer to, as it stands now. Checking a body can make some (the body a coroutine closure is given when it
    /// is called by value, say), and a compilation that has not done what made them cannot read a value that
    /// names them.
    ///
    /// # Errors
    ///
    /// The first definition or expansion the compilation does not have.
    pub(crate) fn names_only_what_is_held_by(&self, tcx: TyCtxt<'_>) -> Result<(), String> {
        let unheld = |(name, _): &&(DefPathHash, OnceCell<DefId>)| tcx.def_path_hash_to_def_id(*name).is_none();
        if let Some((name, _)) = self.definitions.iter().find(unheld) {
            return Err(format!("it names the definition {name:?}, which this compilation does not have"));
        }
        if let Some(hash) = self.expansions.iter().find(|hash| ExpnId::from_hash(**hash).is_none()) {
            return Err(format!("it names the expansion {hash:?}, which this compilation does not have"));
        }
        Ok(())
    }

    /// The compilation of `tcx` reading this. Every reading of one compilation finds the same definitions,
    /// files, allocations and hygiene contexts: what one looked up, the next has.
    pub(crate) fn read_by<'tcx>(&self, tcx: TyCtxt<'tcx>) -> Relocated<'_, 'tcx> {
        Relocated { tcx, opened: self, types: RefCell::default() }
    }
}

impl<'a, 'tcx> Relocated<'a, 'tcx> {
    /// A decoder at the root: the value the writer said a reader starts from.
    pub(crate) fn root(&self) -> Decoder<'_, 'a, 'tcx> {
        self.at(self.opened.root)
    }

    /// A decoder at `position`.
    pub(crate) fn at(&self, position: usize) -> Decoder<'_, 'a, 'tcx> {
        let Ok(bytes) = MemDecoder::new(&self.opened.bytes, position) else {
            unreachable!("the bytes ended as they must when they were opened")
        };
        Decoder { from: self, bytes, allocations: self.opened.allocations.new_decoding_session() }
    }

    /// This instance's definition for the table's entry `number`.
    fn definition(&self, number: usize) -> DefId {
        let (name, found) = &self.opened.definitions[number];
        *found.get_or_init(|| {
            let found = self.tcx.def_path_hash_to_def_id(*name);
            found.unwrap_or_else(|| panic!("this compilation has no definition named {name:?}"))
        })
    }

    /// This instance's file for the table's entry `number`. A file of another crate is one this instance may not
    /// have read yet: that crate's files are read first.
    fn file(&self, number: usize) -> &SourceFile {
        let ((file, krate), found) = &self.opened.files[number];
        found.get_or_init(|| {
            let krate = self.tcx.stable_crate_id_to_crate_num(*krate);
            if krate != LOCAL_CRATE {
                self.tcx.import_source_files(krate);
            }
            let found = self.tcx.sess.source_map().source_file_by_stable_id(*file);
            found.unwrap_or_else(|| panic!("this compilation has no source file {file:?}"))
        })
    }
}

/// Reads compiler values from a [`Relocated`], as this instance's own.
pub(crate) struct Decoder<'r, 'a, 'tcx> {
    from: &'r Relocated<'a, 'tcx>,
    bytes: MemDecoder<'a>,
    allocations: AllocDecodingSession<'a>,
}

impl Decoder<'_, '_, '_> {
    /// Reads a symbol or a byte symbol: `of_number` makes one of a number every compiler has, and `read` reads
    /// one written as its text.
    fn decode_interned<S>(&mut self, of_number: impl Fn(u32) -> S, read: impl Fn(&mut MemDecoder<'_>) -> S) -> S {
        match self.read_u8() {
            SYMBOL_WRITTEN => read(&mut self.bytes),
            SYMBOL_AT => {
                let at = self.read_usize();
                self.bytes.with_position(at, |bytes| read(bytes))
            }
            SYMBOL_PREDEFINED => of_number(self.read_u32()),
            tag => panic!("a symbol written as {tag}"),
        }
    }
}

macro_rules! read_as_the_bytes_are {
    ($($name:ident -> $value:ty;)*) => {
        $(
            #[inline]
            fn $name(&mut self) -> $value {
                self.bytes.$name()
            }
        )*
    };
}

impl rustc_serialize::Decoder for Decoder<'_, '_, '_> {
    read_as_the_bytes_are! {
        read_usize -> usize;
        read_u128 -> u128;
        read_u64 -> u64;
        read_u32 -> u32;
        read_u16 -> u16;
        read_u8 -> u8;
        read_isize -> isize;
        read_i128 -> i128;
        read_i64 -> i64;
        read_i32 -> i32;
        read_i16 -> i16;
    }

    #[inline]
    fn read_raw_bytes(&mut self, length: usize) -> &[u8] {
        self.bytes.read_raw_bytes(length)
    }

    #[inline]
    fn peek_byte(&self) -> u8 {
        self.bytes.peek_byte()
    }

    #[inline]
    fn position(&self) -> usize {
        self.bytes.position()
    }
}

impl BlobDecoder for Decoder<'_, '_, '_> {
    fn decode_symbol(&mut self) -> Symbol {
        self.decode_interned(Symbol::new, |bytes| Symbol::intern(bytes.read_str()))
    }

    fn decode_byte_symbol(&mut self) -> ByteSymbol {
        self.decode_interned(ByteSymbol::new, |bytes| ByteSymbol::intern(bytes.read_byte_str()))
    }

    fn decode_def_index(&mut self) -> DefIndex {
        panic!("a definition's index, read without the crate it is an index of");
    }
}

impl SpanDecoder for Decoder<'_, '_, '_> {
    fn decode_span(&mut self) -> Span {
        let context = SyntaxContext::decode(self);
        let parent = Option::<LocalDefId>::decode(self);
        let (low, high) = match self.read_u8() {
            SPAN_NOWHERE => (BytePos(0), BytePos(0)),
            SPAN_IN_PARENT => {
                let (low, high) = (self.read_u32(), self.read_u32());
                let Some(parent) = parent else {
                    panic!("a span placed within a definition, written without the definition")
                };
                let within = self.from.tcx.source_span_untracked(parent).data_untracked().lo;
                (within + BytePos(low), within + BytePos(high))
            }
            SPAN_IN_FILE => {
                let file = self.read_usize();
                let (low, length) = (self.read_u32(), self.read_u32());
                let low = self.from.file(file).start_pos + BytePos(low);
                (low, low + BytePos(length))
            }
            tag => panic!("a span written as {tag}"),
        };
        Span::new(low, high, context, parent)
    }

    fn decode_expn_id(&mut self) -> ExpnId {
        let hash = ExpnHash::decode(self);
        if hash.is_root() {
            return ExpnId::root();
        }

        let tcx = self.from.tcx;
        let krate = tcx.stable_crate_id_to_crate_num(hash.stable_crate_id());
        if krate == LOCAL_CRATE {
            let found = ExpnId::from_hash(hash);
            return found.unwrap_or_else(|| panic!("this compilation has no expansion {hash:?}"));
        }
        let guess = self.read_u32();
        ExpnId::from_hash(hash).unwrap_or_else(|| tcx.expn_hash_to_expn_id(krate, guess, hash))
    }

    fn decode_syntax_context(&mut self) -> SyntaxContext {
        let from = self.from;
        hygiene::decode_syntax_context(self, &from.opened.hygiene, |this, number| {
            let Some(at) = from.opened.contexts.get(&number) else {
                panic!("a hygiene context of the number {number}, which the bytes do not hold")
            };
            this.with_position(*at, |this| SyntaxContextKey::decode(this))
        })
    }

    fn decode_crate_num(&mut self) -> CrateNum {
        let krate = StableCrateId::decode(self);
        self.from.tcx.stable_crate_id_to_crate_num(krate)
    }

    fn decode_def_id(&mut self) -> DefId {
        let number = self.read_usize();
        self.from.definition(number)
    }

    fn decode_attr_id(&mut self) -> AttrId {
        panic!("an attribute's number, which means nothing in another instance");
    }
}

impl<'tcx> rustc_type_ir::InternerDecoder for Decoder<'_, '_, 'tcx> {
    type Interner = TyCtxt<'tcx>;

    fn interner(&self) -> TyCtxt<'tcx> {
        self.from.tcx
    }
}

impl<'tcx> TyDecoder<'tcx> for Decoder<'_, '_, 'tcx> {
    const CLEAR_CROSS_CRATE: bool = false;

    fn cached_ty_for_shorthand<F>(&mut self, shorthand: usize, or_insert_with: F) -> Ty<'tcx>
    where
        F: FnOnce(&mut Self) -> Ty<'tcx>,
    {
        let read = self.from.types.borrow().get(&shorthand).copied();
        if let Some(read) = read {
            return read;
        }
        let read = or_insert_with(self);
        self.from.types.borrow_mut().insert(shorthand, read);
        read
    }

    fn with_position<F, R>(&mut self, position: usize, f: F) -> R
    where
        F: FnOnce(&mut Self) -> R,
    {
        let there = self.bytes.split_at(position);
        let here = mem::replace(&mut self.bytes, there);
        let read = f(self);
        self.bytes = here;
        read
    }

    fn decode_alloc_id(&mut self) -> AllocId {
        let start = self.position();
        let number = self.read_u32() as usize;
        let (kind, at, read) = &self.from.opened.allocations_named[number];
        if *kind == ALLOCATION_AS_UPSTREAM {
            // Upstream's reader reads the number itself.
            let allocations = self.allocations;
            return self.with_position(start, |this| allocations.decode_alloc_id(this));
        }
        if let Some(read) = read.get() {
            return *read;
        }

        let tcx = self.from.tcx;
        let allocation = self.with_position(*at, |this| match *kind {
            ALLOCATION_SHARED => tcx.reserve_and_set_memory_dedup(ConstAllocation::decode(this), CTFE_ALLOC_SALT),
            ALLOCATION_MADE_HERE => tcx.reserve_and_set_memory_alloc(ConstAllocation::decode(this)),
            ALLOCATION_MADE_ELSEWHERE => {
                let maker = Maker::read(this);
                let place = this.read_usize();
                made::made_by(tcx, &maker, place)
            }
            kind => panic!("an allocation written as {kind}"),
        });
        // Reading it may have read it: memory that points into what made it.
        *read.get_or_init(|| allocation)
    }
}
