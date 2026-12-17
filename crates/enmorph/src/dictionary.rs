use std::borrow::Cow;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use fst::Map;

use crate::Error;
use crate::alphabet::{Alphabet, Key};
use crate::format::{
    self, CAPITAL, HAS_PROBABILITIES, LEMMA_ONLY, Layout, MAX_LIST, OLD, PROBABILITY_SCALE, Slice,
    Storage, Strings, UD_BITS, UPPER, VARIANT,
};
use crate::rules::Rules;
use crate::ud::{UdTag, UdTags};

/// Where an analysis comes from
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Source {
    /// The word form is in the dictionary
    Dictionary,
    /// A rule gives the analysis by the shape of a token: a sign, a number, an abbreviation, a
    /// name
    Rule,
}

impl Source {
    /// Name of the source: `dictionary` or `rule`
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Dictionary => "dictionary",
            Source::Rule => "rule",
        }
    }
}

/// Analysis of a word form in the dictionary: a form of an inflection table. The numbers are valid
/// only for the dictionary that gave them: with another one they give other forms
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct Entry {
    /// Number of the table
    pub table: u16,
    /// Number of the form in the paradigm of the table
    pub form: u16,
}

/// Analysis of a word form
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Analysis {
    /// The word form as the dictionary spells it, in lower case; the token for an analysis of the
    /// rules
    pub word: String,
    /// The lemma in the case of its entry: `American`, `I`; a name of the rules as written
    pub lemma: String,
    /// Number of the UD tag for `Dictionary::ud_tag`
    pub ud: u16,
    /// Share of the analysis among the analyses of the word, by the counts of a treebank and the
    /// rules; for a word it did not see equal, unless it saw the word in another spelling or the
    /// verbs of the form in other forms. An analysis of the dictionary that a rule replaces stays
    /// with zero
    pub prob: f64,
    /// Where the analysis comes from
    pub source: Source,
    /// The form of the inflection table; none for an analysis of the rules
    pub entry: Option<Entry>,
}

/// Dictionary of word forms
///
/// The dictionary file is mapped into memory: processes with one dictionary share its memory, and
/// a copy (`clone`) shares the mapped file. While a dictionary is open, its file must not be
/// overwritten in place. A dictionary is trusted data, like code: loading rejects a damaged file,
/// but a deliberately crafted one may make the analysis panic, though memory safety holds;
/// [`Dictionary::verify`] rejects such a file
#[derive(Clone)]
pub struct Dictionary {
    storage: Arc<Storage>,
    layout: Layout,
    meta: String,
    ud: UdTags,
    alphabet: Alphabet,
    suffixes: Strings,
    /// Start of every inflection table in `tables`
    table_offsets: Vec<u32>,
    words: Map<Slice>,
    /// The rules with the UD tags of their analyses
    rules: Rules,
}

impl std::fmt::Debug for Dictionary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Dictionary")
            .field("meta", &self.meta)
            .field("word_count", &self.len())
            .field("ud_tags", &self.ud.len())
            .finish_non_exhaustive()
    }
}

impl Dictionary {
    /// Reads a dictionary from a file: a regular file is mapped into memory, while a pipe, a device
    /// and a file that cannot be mapped are read
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Error> {
        let file = std::fs::File::open(path)?;
        let metadata = file.metadata()?;
        if metadata.is_file() && metadata.len() > 0 {
            // SAFETY: the mapping is only read; the file must not be overwritten while the dictionary
            // is open (see the documentation of `Dictionary`)
            if let Ok(map) = unsafe { memmap2::Mmap::map(&file) } {
                return Self::from_storage(Storage::Mapped(map), true);
            }
        }
        Self::from_storage(format::read(file)?, true)
    }

    /// Reads a dictionary from the bytes of a dictionary file; as with `open`, the bytes must come
    /// from a trusted source
    pub fn from_bytes(data: &[u8]) -> Result<Self, Error> {
        Self::from_storage(Storage::copy(data), true)
    }

    /// Reads a dictionary from the data of the program (`include_bytes!`): bytes aligned to 8 are
    /// read without a copy
    pub fn from_static(data: &'static [u8]) -> Result<Self, Error> {
        Self::from_storage(Storage::of_static(data), true)
    }

    /// The dictionary of enMorph from the crate `enmorph-dict-en`; its structure is checked on every
    /// call, so it is made once and shared between threads. Its checksum is not: the bytes are part
    /// of the program
    #[cfg(feature = "bundled")]
    #[cfg_attr(docsrs, doc(cfg(feature = "bundled")))]
    pub fn bundled() -> Result<Self, Error> {
        if enmorph_dict_en::DICTIONARY.is_empty() {
            return Err(Error::Format(
                "the crate enmorph-dict-en is built without a dictionary file: build it with \
                 `make dictionary` in the repository of enMorph"
                    .into(),
            ));
        }
        Self::from_storage(Storage::of_static(enmorph_dict_en::DICTIONARY), false)
    }

    /// The dictionary of the bytes of a file; `checked` - the checksum of the file is compared
    fn from_storage(storage: Storage, checked: bool) -> Result<Self, Error> {
        let layout = format::layout(storage.bytes(), checked)?;
        let storage = Arc::new(storage.native(&layout));
        let bytes = |range: &Range<usize>| &storage.bytes()[range.clone()];
        let text = |range: &Range<usize>| {
            std::str::from_utf8(bytes(range))
                .map_err(|_| Error::Format("a string is not in UTF-8".into()))
        };
        let ud_tags: Vec<u16> = bytes(&layout.ud_tags)
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&pair| u16::from_le_bytes(pair))
            .collect();
        let mut dictionary = Dictionary {
            meta: text(&layout.meta)?.to_owned(),
            ud: UdTags::read(Strings::read(bytes(&layout.ud_strings))?, &ud_tags)?,
            alphabet: Alphabet::new(text(&layout.alphabet)?)?,
            suffixes: Strings::read(bytes(&layout.suffixes))?,
            words: automaton(&storage, &layout.words)?,
            table_offsets: Vec::new(),
            rules: Rules::default(),
            layout,
            storage: Arc::clone(&storage),
        };
        dictionary.check_paradigms()?;
        dictionary.table_offsets = dictionary.check_tables()?;
        dictionary.check_records()?;
        dictionary.rules = Rules::new(&mut dictionary.ud)
            .ok_or_else(|| Error::Format("no room for the UD tags of the rules".into()))?;
        Ok(dictionary)
    }

    /// Description of the source of the dictionary
    pub fn meta(&self) -> &str {
        &self.meta
    }

    /// Checks every node of the automaton as a lookup reads it, for a dictionary of a source that is
    /// not trusted: loading checks the checksum and the structure of the tables, while a crafted
    /// automaton with a right checksum loads and makes the analysis panic. A panic of the walk
    /// becomes an error, so it needs the default `panic = "unwind"`; the panic hook may still print
    /// its message
    ///
    /// # Errors
    ///
    /// [`Error::Format`] if the automaton is damaged
    pub fn verify(&self) -> Result<(), Error> {
        let walked =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| walk(self.words.as_fst())));
        if !matches!(walked, Ok(true)) {
            return Err(Error::Format(
                "the automaton of word forms is damaged".into(),
            ));
        }
        Ok(())
    }

    /// Checksum of the dictionary file: dictionaries with one checksum are one dictionary, so the
    /// numbers of the tags and the forms of their analyses agree
    pub fn checksum(&self) -> u32 {
        self.layout.checksum
    }

    /// Number of word forms in the dictionary
    pub fn len(&self) -> usize {
        self.words.len()
    }

    /// Whether the dictionary has no word forms
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }

    /// The UD tag of an analysis
    pub fn ud_tag(&self, number: u16) -> Option<UdTag<'_>> {
        self.ud.get(number)
    }

    /// UD tags of the dictionary
    pub fn ud_tags(&self) -> impl ExactSizeIterator<Item = UdTag<'_>> {
        self.ud.iter()
    }

    /// Analyses of a word form, the most probable first. The dictionary finds a word in any case
    /// and only as written otherwise: `cafe` is not `café`, while a typographic apostrophe is `'`
    /// (`don’t`). Rules analyze a token by its shape: signs, numbers, ordinals and decades in
    /// digits, Roman numerals, abbreviations, addresses, a word with a capital or in capitals that
    /// the dictionary does not have (`Qzxw`); they weigh the analyses of a word with a capital by
    /// the case of their lemmas (`May` is the month first) and add a name to them. A token that
    /// none of them fits has no analyses (`qzxw`)
    pub fn analyze(&self, word: &str) -> Vec<Analysis> {
        let word = normalized(word);
        self.rules.analyze(&word, self.found(&word), &self.ud)
    }

    /// Analyses of a normalized word form in the dictionary
    fn found(&self, word: &str) -> Vec<Analysis> {
        let Some((key, offset)) = self.lookup(word) else {
            return Vec::new();
        };
        let Some((records, probabilities)) = analyses_at(self.records(), offset) else {
            return Vec::new();
        };
        let mut spelling = self.alphabet.decode(key.bytes());
        let mut analyses = Vec::with_capacity(records.len());
        for (at, &record) in records.iter().enumerate() {
            let entry = Entry {
                table: (record >> 16) as u16,
                form: record as u16,
            };
            // Without counts every analysis has the same share
            let share = match probabilities.get(at) {
                Some(&millionths) => f64::from(millionths) / f64::from(PROBABILITY_SCALE),
                None => 1.0 / records.len() as f64,
            };
            // The last analysis takes the string
            let word = if at + 1 == records.len() {
                std::mem::take(&mut spelling)
            } else {
                spelling.clone()
            };
            if let Some(analysis) = self.analysis(word, entry, share) {
                analyses.push(analysis);
            }
        }
        // Shares are stored in millionths: their sum may miss 1 by a few of them
        let sum: f64 = analyses.iter().map(|analysis| analysis.prob).sum();
        if sum > 0.0 {
            for analysis in &mut analyses {
                analysis.prob /= sum;
            }
        }
        analyses
    }

    /// Whether the dictionary has the word form: whether `analyze` finds it there, not by the rules
    pub fn is_known(&self, word: &str) -> bool {
        self.lookup(&normalized(word)).is_some()
    }

    /// The key of a word and the start of its list of analyses
    fn lookup(&self, word: &str) -> Option<(Key, u32)> {
        let key = self.alphabet.input_key(word)?;
        let offset = u32::try_from(self.words.get(key.bytes())?).ok()?;
        Some((key, offset))
    }

    /// Analysis of a word form by a form of a table
    fn analysis(&self, word: String, entry: Entry, prob: f64) -> Option<Analysis> {
        let lexeme = self.lexeme(entry, &word)?;
        let (lemma, ud) = (
            lexeme.lemma(&self.suffixes)?,
            lexeme.ud(usize::from(entry.form))?,
        );
        Some(Analysis {
            word,
            lemma,
            ud,
            prob,
            source: Source::Dictionary,
            entry: Some(entry),
        })
    }

    /// Lexeme of the word form `word`, the form `entry` of a table
    fn lexeme<'a>(&'a self, entry: Entry, word: &'a str) -> Option<Lexeme<'a>> {
        let start = *self.table_offsets.get(usize::from(entry.table))? as usize;
        let tables = self.tables();
        let paradigm = self.paradigm(*tables.get(start)?)?;
        let cells = tables.get(start + 1..start + 1 + paradigm.len())?;
        let suffix = self
            .suffixes
            .get(*paradigm.get(usize::from(entry.form))? as usize)?;
        Some(Lexeme {
            stem: word.strip_suffix(suffix)?,
            paradigm,
            cells,
        })
    }

    fn paradigm(&self, number: u32) -> Option<&[u32]> {
        let offsets = self.paradigm_offsets();
        let at = number as usize;
        let (start, end) = (*offsets.get(at)? as usize, *offsets.get(at + 1)? as usize);
        self.paradigms().get(start..end)
    }

    fn numbers<T: bytemuck::Pod>(&self, range: &Range<usize>) -> &[T] {
        format::numbers(&self.storage.bytes()[range.clone()])
    }

    fn paradigm_offsets(&self) -> &[u32] {
        self.numbers(&self.layout.paradigm_offsets)
    }

    fn paradigms(&self) -> &[u32] {
        self.numbers(&self.layout.paradigms)
    }

    fn tables(&self) -> &[u32] {
        self.numbers(&self.layout.tables)
    }

    fn records(&self) -> &[u32] {
        self.numbers(&self.layout.records)
    }

    /// Paradigms refer only to existing suffixes
    fn check_paradigms(&self) -> Result<(), Error> {
        let (offsets, paradigms) = (self.paradigm_offsets(), self.paradigms());
        let invalid = |msg: &str| Err(Error::Format(msg.into()));
        if offsets.first() != Some(&0)
            || offsets.last().map(|&end| end as usize) != Some(paradigms.len())
        {
            return invalid("the bounds of paradigms do not match the table of paradigms");
        }
        if offsets.windows(2).any(|bounds| bounds[1] <= bounds[0]) {
            return invalid("a paradigm of a wrong length");
        }
        if paradigms
            .iter()
            .any(|&suffix| suffix as usize >= self.suffixes.len())
        {
            return invalid("a paradigm refers outside the table of suffixes");
        }
        Ok(())
    }

    /// Inflection tables refer to existing paradigms and UD tags; returns the starts of the tables
    fn check_tables(&self) -> Result<Vec<u32>, Error> {
        let invalid = |msg: &str| Err(Error::Format(msg.into()));
        let (tables, offsets) = (self.tables(), self.paradigm_offsets());
        let mut starts = Vec::new();
        let mut start = 0;
        while start < tables.len() {
            if starts.len() > usize::from(u16::MAX) {
                return invalid("more than 65 536 inflection tables");
            }
            let paradigm = tables[start] as usize;
            let Some(&[begin, end]) = paradigm
                .checked_add(2)
                .and_then(|stop| offsets.get(paradigm..stop))
            else {
                return invalid("a table refers to a missing paradigm");
            };
            let count = (end - begin) as usize;
            let Some(cells) = tables.get(start + 1..start + 1 + count) else {
                return invalid("an inflection table is truncated");
            };
            // An old form is a variant, and only the lemma has capitals of one kind
            let unknown = |at: usize, cell: u32| {
                let case = if at == 0 { CAPITAL | UPPER } else { 0 };
                cell & (OLD | VARIANT) == OLD
                    || cell & (CAPITAL | UPPER) == CAPITAL | UPPER
                    || cell & !(UD_BITS | VARIANT | LEMMA_ONLY | OLD | case) != 0
            };
            if (cells.iter().enumerate())
                .any(|(at, &cell)| unknown(at, cell) || (cell & UD_BITS) as usize >= self.ud.len())
            {
                return invalid("a table refers to a missing UD tag or has unknown flags");
            }
            starts.push(start as u32);
            start += 1 + count;
        }
        Ok(starts)
    }

    /// Lists of analyses exactly cover their section, are not longer than `MAX_LIST`, their tables
    /// and forms exist and are word forms, not only lemmas, and their probabilities are no more
    /// than one
    fn check_records(&self) -> Result<(), Error> {
        let (tables, offsets) = (self.tables(), self.paradigm_offsets());
        // The flags and UD tags of the forms of every table: tables and paradigms are checked already
        let table_forms: Vec<&[u32]> = (self.table_offsets.iter())
            .map(|&start| {
                let start = start as usize;
                let paradigm = tables[start] as usize;
                let count = (offsets[paradigm + 1] - offsets[paradigm]) as usize;
                &tables[start + 1..start + 1 + count]
            })
            .collect();
        let lists = self.records();
        let invalid = |msg: &str| Err(Error::Format(msg.into()));
        let mut start = 0;
        while start < lists.len() {
            let head = lists[start];
            let count = (head & !HAS_PROBABILITIES) as usize;
            if count > MAX_LIST {
                return invalid("a list is longer than 255 items");
            }
            let items_end = start + 1 + count;
            let end = items_end
                + if head & HAS_PROBABILITIES != 0 {
                    count
                } else {
                    0
                };
            let (Some(items), Some(probabilities)) =
                (lists.get(start + 1..items_end), lists.get(items_end..end))
            else {
                return invalid("a list is truncated");
            };
            if probabilities.iter().any(|&value| value > PROBABILITY_SCALE) {
                return invalid("a probability is greater than one");
            }
            let exists = |&record: &u32| {
                table_forms
                    .get((record >> 16) as usize)
                    .and_then(|cells| cells.get((record & 0xFFFF) as usize))
                    .is_some_and(|&cell| cell & LEMMA_ONLY == 0)
            };
            if !items.iter().all(exists) {
                return invalid("a list refers to a missing table or form or to a lemma");
            }
            start = end;
        }
        Ok(())
    }
}

/// Forms of an inflection table with the stem of a word form
struct Lexeme<'a> {
    stem: &'a str,
    /// Numbers of the suffixes of the forms
    paradigm: &'a [u32],
    /// Flags and UD tags of the forms
    cells: &'a [u32],
}

impl Lexeme<'_> {
    fn spell(&self, suffixes: &Strings, form: usize) -> Option<String> {
        let suffix = suffixes.get(*self.paradigm.get(form)? as usize)?;
        let mut word = String::with_capacity(self.stem.len() + suffix.len());
        word.push_str(self.stem);
        word.push_str(suffix);
        Some(word)
    }

    /// The lemma in its case
    fn lemma(&self, suffixes: &Strings) -> Option<String> {
        Some(cased(self.spell(suffixes, 0)?, *self.cells.first()?))
    }

    fn ud(&self, form: usize) -> Option<u16> {
        Some((*self.cells.get(form)? & UD_BITS) as u16)
    }
}

/// A lemma in lower case in the case that the flags of its form give
pub(crate) fn cased(lemma: String, flags: u32) -> String {
    if flags & UPPER != 0 {
        return lemma.to_uppercase();
    }
    if flags & CAPITAL == 0 {
        return lemma;
    }
    let mut letters = lemma.chars();
    match letters.next() {
        Some(first) => first.to_uppercase().chain(letters).collect(),
        None => lemma,
    }
}

/// List of analyses from the place `offset` of the section: the analyses and their probabilities,
/// empty if the list has none
fn analyses_at(lists: &[u32], offset: u32) -> Option<(&[u32], &[u32])> {
    let start = offset as usize + 1;
    let head = *lists.get(start - 1)?;
    let count = (head & !HAS_PROBABILITIES) as usize;
    if count > MAX_LIST {
        return None;
    }
    let (records, rest) = lists.get(start..)?.split_at_checked(count)?;
    let probabilities = if head & HAS_PROBABILITIES != 0 {
        rest.get(..count)?
    } else {
        &[]
    };
    Some((records, probabilities))
}

/// Automaton of a section of a dictionary. A damaged automaton loads without errors but panics when
/// walked; the checksum of the file catches damage, and the address of the root is checked here:
/// `Fst::new` checks it only for an empty automaton
fn automaton(storage: &Arc<Storage>, range: &Range<usize>) -> Result<Map<Slice>, Error> {
    let slice = Slice {
        storage: Arc::clone(storage),
        range: range.clone(),
    };
    let map = Map::new(slice).map_err(|err| Error::Format(err.to_string()))?;
    // The root is written last and is followed by 20 bytes: the number of keys, the address of the
    // root and a checksum
    let bytes = map.as_fst().as_bytes();
    let end = bytes.len() - 4;
    let root = u64::from_le_bytes(bytes[end - 8..end].try_into().unwrap_or_default());
    let empty = root == 0 && bytes.len() == 36;
    if !empty && root.checked_add(21) != Some(bytes.len() as u64) {
        return Err(Error::Format(
            "wrong address of the root of the automaton".into(),
        ));
    }
    Ok(map)
}

/// Reads every node of an automaton reachable from its root as `Map::get` reads it: its transitions,
/// the lookup of every byte it has and of one it has not (and of all 256 bytes in a node with an
/// index of bytes) and its final output. `false` if a lookup does not find a transition of the node,
/// a transition leads to a node written after its own, as no automaton of fst does, or the outputs
/// along a path overflow
fn walk(fst: &fst::raw::Fst<Slice>) -> bool {
    // fst indexes the bytes of a node with more transitions
    const INDEXED: usize = 32;
    let mut seen = vec![0u64; fst.as_bytes().len() / 64 + 1];
    let mut nodes = Vec::new();
    let mut stack = vec![fst.root().addr()];
    while let Some(addr) = stack.pop() {
        let Some(word) = seen.get_mut(addr / 64) else {
            return false;
        };
        if *word & (1 << (addr % 64)) != 0 {
            continue;
        }
        *word |= 1 << (addr % 64);
        nodes.push(addr);
        let node = fst.node(addr);
        let mut inputs = [false; 256];
        for i in 0..node.len() {
            let transition = node.transition(i);
            inputs[usize::from(transition.inp)] = true;
            if transition.addr >= addr || node.find_input(transition.inp) != Some(i) {
                return false;
            }
            stack.push(transition.addr);
        }
        // The values are kept: a lookup that the optimizer leaves out would not panic
        if node.len() > INDEXED {
            for byte in 0..=u8::MAX {
                std::hint::black_box(node.find_input(byte));
            }
        } else if let Some(absent) = (0..=u8::MAX).find(|&byte| !inputs[usize::from(byte)]) {
            std::hint::black_box(node.find_input(absent));
        }
    }
    // The largest output from every node to the end of a key and the number of keys after it,
    // from the nodes written first: the number of keys in the footer is not checked by fst
    nodes.sort_unstable();
    let mut largest = vec![0u64; nodes.len()];
    let mut keys = vec![0u64; nodes.len()];
    for (index, &addr) in nodes.iter().enumerate() {
        let node = fst.node(addr);
        let (mut most, mut count) = match node.is_final() {
            true => (node.final_output().value(), 1u64),
            false => (0, 0),
        };
        for transition in node.transitions() {
            let Ok(next) = nodes.binary_search(&transition.addr) else {
                return false;
            };
            match transition.out.value().checked_add(largest[next]) {
                Some(total) => most = most.max(total),
                None => return false,
            }
            match count.checked_add(keys[next]) {
                Some(total) => count = total,
                None => return false,
            }
        }
        largest[index] = most;
        keys[index] = count;
    }
    (nodes.binary_search(&fst.root().addr())).is_ok_and(|root| keys[root] == fst.len() as u64)
}

/// A query in the terms of the dictionary: invisible characters are dropped, a combining mark
/// joins its letter (also the dotless `ı` that a PDF of LaTeX gives an `i` with a mark), a hyphen of
/// Unicode is the hyphen-minus, a ligature of a PDF its letters (`ﬁne` is `fine`) and a typographic
/// apostrophe of a word the straight one (`don’t` is `don't`), while a quotation mark alone stays.
/// Tokens of a text keep them
fn normalized(word: &str) -> Cow<'_, str> {
    if word.is_ascii()
        || !word.chars().any(|c| {
            is_invisible(c)
                || is_hyphen(c)
                || ligature(c).is_some()
                || is_mark(c)
                || is_apostrophe(c)
        })
    {
        return Cow::Borrowed(word);
    }
    let in_word = word.chars().any(char::is_alphanumeric);
    let mut out = String::with_capacity(word.len());
    for c in word.chars() {
        if is_invisible(c) {
            continue;
        }
        if is_hyphen(c) {
            out.push('-');
            continue;
        }
        if in_word && is_apostrophe(c) {
            out.push('\'');
            continue;
        }
        if let Some(letters) = ligature(c) {
            out.push_str(letters);
            continue;
        }
        match out.chars().next_back().and_then(|last| combined(last, c)) {
            Some(joined) => {
                out.pop();
                out.push(joined);
            }
            None => out.push(c),
        }
    }
    Cow::Owned(out)
}

/// The letters of a Latin ligature of Unicode, which text taken from a PDF often has
fn ligature(c: char) -> Option<&'static str> {
    match c {
        '\u{FB00}' => Some("ff"),
        '\u{FB01}' => Some("fi"),
        '\u{FB02}' => Some("fl"),
        '\u{FB03}' => Some("ffi"),
        '\u{FB04}' => Some("ffl"),
        '\u{FB05}' | '\u{FB06}' => Some("st"),
        _ => None,
    }
}

/// Soft hyphen, zero width characters, marks of the direction of text, invisible operators,
/// the combining grapheme joiner and the byte order mark
fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{AD}'
            | '\u{34F}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

/// The hyphen and the non-breaking hyphen of Unicode
fn is_hyphen(c: char) -> bool {
    matches!(c, '\u{2010}' | '\u{2011}')
}

/// The right and the left single quotation marks, which texts have for the apostrophe
fn is_apostrophe(c: char) -> bool {
    matches!(c, '\u{2019}' | '\u{2018}')
}

/// Combining marks, the letters that take each and the letters they make in the same order: the
/// letters of Latin-1 with a mark
const MARKED: [(char, &str, &str); 7] = [
    ('\u{300}', "aeiouıAEIOU", "àèìòùìÀÈÌÒÙ"),
    ('\u{301}', "aeiouyıAEIOUY", "áéíóúýíÁÉÍÓÚÝ"),
    ('\u{302}', "aeiouıAEIOU", "âêîôûîÂÊÎÔÛ"),
    ('\u{303}', "anoANO", "ãñõÃÑÕ"),
    ('\u{308}', "aeiouyıAEIOUY", "äëïöüÿïÄËÏÖÜŸ"),
    ('\u{30A}', "aA", "åÅ"),
    ('\u{327}', "cC", "çÇ"),
];

/// Whether a character is a combining mark of `MARKED`
fn is_mark(c: char) -> bool {
    MARKED.iter().any(|&(mark, ..)| mark == c)
}

/// The letter of a base and a combining mark
fn combined(base: char, mark: char) -> Option<char> {
    let &(_, bases, letters) = MARKED.iter().find(|&&(known, ..)| known == mark)?;
    let at = bases.chars().position(|letter| letter == base)?;
    letters.chars().nth(at)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::Builder;
    use crate::format::tests::with_checksum;

    const PRESENT: &str = "Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin";
    const PAST: &str = "Mood=Ind|Tense=Past|VerbForm=Fin";
    const NOMINATIVE: &str = "Case=Nom|Number=Sing|Person=1|PronType=Prs";
    const ACCUSATIVE: &str = "Case=Acc|Number=Sing|Person=1|PronType=Prs";

    const FORMS: &[(&str, &str, &str, &str)] = &[
        ("house", "NOUN", "house", "Number=Sing"),
        ("house", "NOUN", "houses", "Number=Plur"),
        ("house", "VERB", "house", "VerbForm=Inf"),
        ("house", "VERB", "houses", PRESENT),
        ("mouse", "NOUN", "mouse", "Number=Sing"),
        ("mouse", "NOUN", "mice", "Number=Plur"),
        ("café", "NOUN", "café", "Number=Sing"),
        ("café", "NOUN", "cafés", "Number=Plur"),
        ("naïve", "ADJ", "naïve", "Degree=Pos"),
        ("go", "VERB", "went", PAST),
        ("I", "PRON", "i", NOMINATIVE),
        ("I", "PRON", "me", ACCUSATIVE),
        ("NASA", "PROPN", "nasa", "Number=Sing"),
        ("McDonald's", "PROPN", "mcdonald's", "Number=Sing"),
        ("x-ray", "NOUN", "x-ray", "Number=Sing"),
        ("fine", "ADJ", "fine", "Degree=Pos"),
        ("not", "PART", "n't", "Polarity=Neg"),
    ];

    pub(crate) fn bytes() -> Vec<u8> {
        let mut builder = Builder::new();
        builder.meta("{}");
        for &(lemma, pos, form, feats) in FORMS {
            builder.add_form(lemma, pos, form, feats).unwrap();
        }
        builder.build().unwrap()
    }

    fn dictionary() -> Dictionary {
        Dictionary::from_bytes(&bytes()).unwrap()
    }

    fn summary(dictionary: &Dictionary, word: &str) -> Vec<(String, String, String)> {
        dictionary
            .analyze(word)
            .into_iter()
            .map(|analysis| {
                let tag = dictionary.ud_tag(analysis.ud).unwrap();
                (analysis.word, analysis.lemma, tag.pos().to_owned())
            })
            .collect()
    }

    fn lemmas(dictionary: &Dictionary, word: &str) -> Vec<String> {
        summary(dictionary, word)
            .into_iter()
            .map(|row| row.1)
            .collect()
    }

    /// The word forms of the table of the first analysis of a word, in the order of the table
    fn table(dictionary: &Dictionary, word: &str) -> Vec<String> {
        let analysis = &dictionary.analyze(word)[0];
        let lexeme = dictionary
            .lexeme(analysis.entry.unwrap(), &analysis.word)
            .unwrap();
        (0..lexeme.paradigm.len())
            .map(|form| lexeme.spell(&dictionary.suffixes, form).unwrap())
            .collect()
    }

    #[test]
    fn analyses_of_a_form() {
        let dictionary = dictionary();
        let analyses = dictionary.analyze("houses");
        assert_eq!(analyses.len(), 2);
        assert_eq!(analyses[0].source.as_str(), "dictionary");
        assert_eq!(
            summary(&dictionary, "houses"),
            [
                ("houses".into(), "house".into(), "NOUN".into()),
                ("houses".into(), "house".into(), "VERB".into())
            ]
        );
        let tag = dictionary.ud_tag(analyses[1].ud).unwrap();
        assert_eq!(tag.feats_string(), PRESENT);
        assert_eq!(tag.feat("Person"), Some("3"));
        assert_eq!(lemmas(&dictionary, "mice"), ["mouse"]);
        assert!(dictionary.analyze("qzx").is_empty());
        assert!(dictionary.analyze("").is_empty());
        assert!(!dictionary.is_known("dog") && dictionary.is_known("mice"));
        assert!(!dictionary.is_empty());
        assert_eq!(dictionary.meta(), "{}");
        assert!(format!("{dictionary:?}").contains("word_count"));
    }

    #[test]
    fn a_list_without_probabilities_has_equal_shares() {
        let dictionary = dictionary();
        let analyses = dictionary.analyze("houses");
        assert!(analyses.iter().all(|analysis| analysis.prob == 0.5));
        assert_eq!(dictionary.analyze("mice")[0].prob, 1.0);
    }

    #[test]
    fn places_order_the_analyses_and_keep_probabilities() {
        let mut builder = Builder::new();
        for &(lemma, pos, form, feats) in FORMS {
            builder.add_form(lemma, pos, form, feats).unwrap();
        }
        // Without places the lexemes go in their order: the noun before the verb
        builder
            .place("house", "VERB", "houses", PRESENT, 0, Some(0.75))
            .unwrap();
        builder
            .place("house", "NOUN", "houses", "Number=Plur", 1, Some(0.25))
            .unwrap();
        let dictionary = Dictionary::from_bytes(&builder.build().unwrap()).unwrap();
        let analyses: Vec<(String, f64)> = (dictionary.analyze("houses").into_iter())
            .map(|analysis| {
                let tag = dictionary.ud_tag(analysis.ud).unwrap();
                (tag.pos().to_owned(), analysis.prob)
            })
            .collect();
        assert_eq!(analyses, [("VERB".into(), 0.75), ("NOUN".into(), 0.25)]);
    }

    #[test]
    fn a_wrong_probability_is_an_error() {
        let bytes = {
            let mut builder = Builder::new();
            builder.meta("{}");
            builder.add_form("a", "X", "a", "").unwrap();
            builder.add_form("a", "Y", "a", "").unwrap();
            builder.place("a", "X", "a", "", 0, Some(1.0)).unwrap();
            builder.place("a", "Y", "a", "", 1, Some(0.0)).unwrap();
            builder.build().unwrap()
        };
        let dictionary = Dictionary::from_bytes(&bytes).unwrap();
        // The probability of an analysis that exists is never zero
        let analyses = dictionary.analyze("a");
        assert!(analyses[0].prob > 0.999_99 && analyses[1].prob > 0.0);
        // The list "2 | flag, two analyses, 1 000 000, 1": a probability over one is refused
        let million = PROBABILITY_SCALE.to_le_bytes();
        let at = bytes
            .windows(4)
            .position(|window| window == million)
            .unwrap();
        let mut damaged = bytes.clone();
        damaged[at..at + 4].copy_from_slice(&(PROBABILITY_SCALE + 1).to_le_bytes());
        let error = Dictionary::from_bytes(&with_checksum(damaged)).unwrap_err();
        assert!(error.to_string().contains("probability"), "{error}");
    }

    #[test]
    fn lemma_with_no_common_start() {
        let dictionary = dictionary();
        assert_eq!(lemmas(&dictionary, "went"), ["go"]);
        // The lemma has no row of its own: it is no word form of the dictionary
        assert!(dictionary.analyze("go").is_empty());
    }

    #[test]
    fn lemmas_keep_their_case() {
        let dictionary = dictionary();
        assert_eq!(
            summary(&dictionary, "me"),
            [("me".into(), "I".into(), "PRON".into())]
        );
        assert_eq!(lemmas(&dictionary, "i"), ["I"]);
        assert_eq!(lemmas(&dictionary, "Nasa"), ["NASA"]);
        // A lemma of other capitals is a form of its table only for analyses
        assert_eq!(lemmas(&dictionary, "mcdonald's"), ["McDonald's"]);
        assert_eq!(
            table(&dictionary, "mcdonald's"),
            ["McDonald's", "mcdonald's"]
        );
        assert_eq!(table(&dictionary, "me"), ["i", "me"]);
        assert_eq!(cased("ßa".into(), CAPITAL), "SSa");
        assert_eq!(cased("café".into(), UPPER), "CAFÉ");
        assert_eq!(cased(String::new(), CAPITAL), "");
    }

    #[test]
    fn case_does_not_matter() {
        let dictionary = dictionary();
        // Not to the lookup: the rules weigh the analyses of a word with a capital
        for word in ["HOUSES", "Houses", "hOuSeS"] {
            assert_eq!(dictionary.found(word), dictionary.found("houses"));
        }
        assert_eq!(
            summary(&dictionary, "hOuSeS"),
            summary(&dictionary, "houses")
        );
        assert_eq!(summary(&dictionary, "CAFÉS")[0].0, "cafés");
        assert_eq!(summary(&dictionary, "Me")[0].0, "me");
        assert!(dictionary.is_known("MICE"));
    }

    #[test]
    fn a_word_is_found_as_written() {
        let dictionary = dictionary();
        assert_eq!(lemmas(&dictionary, "café"), ["café"]);
        assert_eq!(lemmas(&dictionary, "naïve"), ["naïve"]);
        // A word without its diacritics is another word
        assert!(dictionary.analyze("cafe").is_empty());
        assert!(!dictionary.is_known("naive"));
        assert!(dictionary.analyze("cafè").is_empty());
    }

    #[test]
    fn normalizes_queries() {
        let dictionary = dictionary();
        // Combining marks after the letter, also in capitals
        assert_eq!(lemmas(&dictionary, "cafe\u{301}"), ["café"]);
        assert_eq!(summary(&dictionary, "CAFE\u{301}S")[0].0, "cafés");
        assert_eq!(lemmas(&dictionary, "nai\u{308}ve"), ["naïve"]);
        // The dotless i with a mark of a PDF of LaTeX
        assert_eq!(lemmas(&dictionary, "na\u{131}\u{308}ve"), ["naïve"]);
        // Invisible characters
        assert_eq!(lemmas(&dictionary, "mi\u{AD}ce"), ["mouse"]);
        assert_eq!(lemmas(&dictionary, "\u{FEFF}mice\u{200B}"), ["mouse"]);
        assert!(dictionary.is_known("mi\u{AD}ce"));
        assert!(dictionary.analyze("\u{AD}").is_empty());
        // A hyphen of Unicode and a ligature of a PDF
        assert_eq!(lemmas(&dictionary, "x\u{2010}ray"), ["x-ray"]);
        assert_eq!(lemmas(&dictionary, "\u{FB01}ne"), ["fine"]);
        assert_eq!(normalized("a\u{FB03}x\u{FB06}"), "affixst");
        // A mark on a letter that does not take it
        assert!(dictionary.analyze("mic\u{301}e").is_empty());
        assert_eq!(normalized("house"), Cow::Borrowed("house"));
        assert_eq!(normalized("café"), Cow::Borrowed("café"));
        // A lone mark has nothing to join
        assert_eq!(normalized("\u{301}a"), "\u{301}a");
        for (mark, bases, letters) in MARKED {
            assert_eq!(bases.chars().count(), letters.chars().count(), "{mark:?}");
            for (base, letter) in bases.chars().zip(letters.chars()) {
                assert_eq!(combined(base, mark), Some(letter));
            }
        }
    }

    #[test]
    fn typographic_apostrophes_of_words() {
        let dictionary = dictionary();
        for (word, straight) in [
            ("n\u{2019}t", "n't"),
            ("n\u{2018}t", "n't"),
            ("N\u{2019}T", "N'T"),
        ] {
            assert_eq!(
                summary(&dictionary, word),
                summary(&dictionary, straight),
                "{word}"
            );
        }
        assert_eq!(summary(&dictionary, "n\u{2019}t")[0].0, "n't");
        assert!(dictionary.is_known("mcdonald\u{2019}s"));
        assert_eq!(normalized("\u{2018}em"), "'em");
        // A quotation mark alone is no apostrophe
        assert_eq!(normalized("\u{2019}"), "\u{2019}");
        assert_eq!(normalized("\u{2018}\u{2019}"), "\u{2018}\u{2019}");
    }

    #[test]
    fn rules_analyze_tokens_and_weigh_the_analyses_of_the_dictionary() {
        let dictionary = dictionary();
        let tagged = |word: &str| -> Vec<(String, String, String, String, Source)> {
            (dictionary.analyze(word).into_iter())
                .map(|analysis| {
                    let tag = dictionary.ud_tag(analysis.ud).unwrap();
                    assert_eq!(analysis.entry.is_none(), analysis.source == Source::Rule);
                    (
                        analysis.word,
                        analysis.lemma,
                        tag.pos().to_owned(),
                        tag.feats_string(),
                        analysis.source,
                    )
                })
                .collect()
        };
        let row = |word: &str, lemma: &str, pos: &str, feats: &str| {
            vec![(
                word.into(),
                lemma.into(),
                pos.into(),
                feats.into(),
                Source::Rule,
            )]
        };
        assert_eq!(tagged("Qzxw"), row("Qzxw", "Qzxw", "PROPN", "Number=Sing"));
        assert_eq!(
            tagged("O\u{2019}Qzxw"),
            row("O'Qzxw", "O'Qzxw", "PROPN", "Number=Sing")
        );
        assert_eq!(tagged("\u{201C}"), row("\u{201C}", "\"", "PUNCT", ""));
        assert_eq!(
            tagged("1,000"),
            row("1,000", "1000", "NUM", "NumForm=Digit|NumType=Card")
        );
        assert_eq!(Source::Rule.as_str(), "rule");
        assert!(!dictionary.is_known("Qzxw"));
        // A word with a capital keeps the analyses of the dictionary and gets a name
        let houses = tagged("Houses");
        let sources: Vec<Source> = houses.iter().map(|row| row.4).collect();
        assert_eq!(
            sources,
            [Source::Dictionary, Source::Dictionary, Source::Rule]
        );
        assert_eq!(
            (houses[2].1.as_str(), houses[2].2.as_str()),
            ("House", "PROPN")
        );
        // Nothing fits a lowercase non-word
        for token in ["qzx", "", "a b", "\u{AD}", "Q\u{FFFD}"] {
            assert!(dictionary.analyze(token).is_empty(), "{token:?}");
        }
        // A dictionary without the tags of the rules gets them on loading
        let empty = Dictionary::from_bytes(&Builder::new().build().unwrap()).unwrap();
        assert_eq!(empty.ud_tags().len(), 23);
        assert_eq!(empty.analyze("Qzxw")[0].lemma, "Qzxw");
    }

    #[test]
    fn counts_word_forms() {
        // house, houses, mouse, mice, café, cafés, naïve, went, i, me, nasa, mcdonald's, x-ray, fine,
        // n't
        assert_eq!(dictionary().len(), 15);
    }

    #[test]
    fn features_in_conllu_order() {
        let check = |dictionary: Dictionary| {
            for tag in dictionary.ud_tags() {
                let names: Vec<String> = tag.feats().map(|(name, _)| name.to_lowercase()).collect();
                assert!(names.is_sorted(), "{}", tag.feats_string());
            }
        };
        check(dictionary());
    }

    #[test]
    fn forms_go_in_the_order_of_the_paradigm() {
        let mut builder = Builder::new();
        for (form, feats) in [
            ("walked", PAST),
            ("walks", PRESENT),
            ("walk", "Mood=Ind|Tense=Pres|VerbForm=Fin"),
            ("walked", "Tense=Past|VerbForm=Part"),
            ("walking", "VerbForm=Ger"),
            ("walk", "VerbForm=Inf"),
            ("walkt", PAST),
        ] {
            builder.add_form("walk", "VERB", form, feats).unwrap();
        }
        builder.mark_old("walk", "VERB", "walkt", PAST).unwrap();
        for (form, feats) in [
            ("travelled", PAST),
            ("traveled", PAST),
            ("travel", "VerbForm=Inf"),
        ] {
            builder.add_form("travel", "VERB", form, feats).unwrap();
        }
        builder
            .mark_variant("travel", "VERB", "travelled", PAST)
            .unwrap();
        let dictionary = Dictionary::from_bytes(&builder.build().unwrap()).unwrap();
        // The lemma, the main forms by their features, then the variants
        assert_eq!(
            table(&dictionary, "walks"),
            [
                "walk", "walking", "walked", "walk", "walks", "walked", "walkt"
            ]
        );
        assert_eq!(
            table(&dictionary, "travelled"),
            ["travel", "traveled", "travelled"]
        );
        assert_eq!(lemmas(&dictionary, "walkt"), ["walk"]);
    }

    #[test]
    fn the_more_frequent_of_equal_forms_goes_first() {
        let build = |counts: &[(&str, u32)]| {
            let mut builder = Builder::new();
            builder
                .add_form("dive", "VERB", "dive", "VerbForm=Inf")
                .unwrap();
            for form in ["dived", "dove"] {
                builder.add_form("dive", "VERB", form, PAST).unwrap();
            }
            for &(form, count) in counts {
                builder
                    .set_count("dive", "VERB", form, PAST, count)
                    .unwrap();
            }
            let dictionary = Dictionary::from_bytes(&builder.build().unwrap()).unwrap();
            table(&dictionary, "dive")[1].clone()
        };
        assert_eq!(build(&[]), "dived");
        assert_eq!(build(&[("dove", 30), ("dived", 2)]), "dove");
        // A difference within chance does not count
        assert_eq!(build(&[("dove", 3), ("dived", 1)]), "dived");
        assert_eq!(build(&[("dove", 2)]), "dived");
    }

    #[test]
    fn equal_forms_go_by_their_place_in_the_source() {
        let build = |ranks: &[(&str, u32)]| {
            let mut builder = Builder::new();
            builder
                .add_form("dive", "VERB", "dive", "VerbForm=Inf")
                .unwrap();
            for form in ["dived", "dove"] {
                builder.add_form("dive", "VERB", form, PAST).unwrap();
            }
            for &(form, rank) in ranks {
                builder.set_rank("dive", "VERB", form, PAST, rank).unwrap();
            }
            let dictionary = Dictionary::from_bytes(&builder.build().unwrap()).unwrap();
            table(&dictionary, "dive")[1].clone()
        };
        // Without places the letters decide; a form with a place goes before one without
        assert_eq!(build(&[]), "dived");
        assert_eq!(build(&[("dove", 5)]), "dove");
        assert_eq!(build(&[("dove", 5), ("dived", 2)]), "dived");
    }

    #[test]
    fn marks_need_an_added_form() {
        let mut builder = Builder::new();
        builder.add_form("a", "X", "a", "").unwrap();
        assert!(builder.mark_variant("a", "X", "b", "").is_err());
        assert!(builder.mark_old("b", "X", "a", "").is_err());
        assert!(builder.set_count("a", "Y", "a", "", 1).is_err());
        assert!(builder.set_rank("a", "X", "a", "Number=Sing", 1).is_err());
        assert!(builder.mark_variant("a", "X", "a", "Number").is_err());
        assert!(builder.set_count("a", "X", "a", "", 1).is_ok());
    }

    #[test]
    fn unknown_flags_of_a_table_are_an_error() {
        let clean = bytes();
        let tables = format::layout(&clean, true).unwrap().tables;
        // The form `cafés` of the table of `café`: its UD tag and no flags
        let dictionary = dictionary();
        let entry = dictionary.analyze("cafés")[0].entry.unwrap();
        assert_eq!(entry.form, 1);
        let start = dictionary.table_offsets[usize::from(entry.table)] as usize;
        let at = tables.start + 4 * (start + 2);
        let mut damaged = clean.clone();
        damaged[at + 2] |= 0x20;
        let error = Dictionary::from_bytes(&with_checksum(damaged)).unwrap_err();
        assert!(error.to_string().contains("flags"), "{error}");
        // An old form is a variant
        let mut old = clean.clone();
        old[at + 2] |= 0x04;
        let error = Dictionary::from_bytes(&with_checksum(old)).unwrap_err();
        assert!(error.to_string().contains("flags"), "{error}");
        let mut lemma_only = clean.clone();
        lemma_only[at + 2] |= 0x02;
        let error = Dictionary::from_bytes(&with_checksum(lemma_only)).unwrap_err();
        assert!(error.to_string().contains("lemma"), "{error}");
        let mut variant = clean.clone();
        variant[at + 2] |= 0x05;
        assert!(Dictionary::from_bytes(&with_checksum(variant)).is_ok());
        // Only the lemma has capitals, of one kind
        let mut capital = clean.clone();
        capital[at + 2] |= 0x08;
        let error = Dictionary::from_bytes(&with_checksum(capital)).unwrap_err();
        assert!(error.to_string().contains("flags"), "{error}");
        let mut lemma = clean.clone();
        lemma[at - 4 + 2] |= 0x18;
        let error = Dictionary::from_bytes(&with_checksum(lemma)).unwrap_err();
        assert!(error.to_string().contains("flags"), "{error}");
        let mut lemma = clean.clone();
        lemma[at - 4 + 2] |= 0x08;
        let dictionary = Dictionary::from_bytes(&with_checksum(lemma)).unwrap();
        assert_eq!(lemmas(&dictionary, "cafés"), ["Café"]);
    }

    #[test]
    fn empty_dictionary() {
        let bytes = Builder::new().build().unwrap();
        let dictionary = Dictionary::from_bytes(&bytes).unwrap();
        assert!(dictionary.is_empty());
        assert_eq!(dictionary.len(), 0);
        assert!(dictionary.analyze("house").is_empty());
        assert!(!dictionary.is_known("house"));
        assert!(dictionary.verify().is_ok());
    }

    #[test]
    fn opens_files() {
        let dir = std::env::temp_dir().join(format!("enmorph-open-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("en.dict");
        std::fs::write(&path, bytes()).unwrap();
        let dictionary = Dictionary::open(&path).unwrap();
        assert_eq!(lemmas(&dictionary, "mice"), ["mouse"]);
        assert_eq!(
            dictionary.checksum(),
            Dictionary::from_bytes(&bytes()).unwrap().checksum()
        );
        // A copy and an analysis outlive the original
        let copy = dictionary.clone();
        drop(dictionary);
        assert_eq!(lemmas(&copy, "mice"), ["mouse"]);
        // Windows neither writes nor deletes a file mapped into memory
        drop(copy);
        assert!(matches!(
            Dictionary::open(dir.join("none")),
            Err(Error::Io(_))
        ));
        let empty = dir.join("empty.dict");
        std::fs::write(&empty, b"").unwrap();
        assert!(matches!(Dictionary::open(&empty), Err(Error::Format(_))));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn reads_static_data() {
        let data: &'static [u8] = Box::leak(bytes().into_boxed_slice());
        let dictionary = Dictionary::from_static(data).unwrap();
        assert_eq!(lemmas(&dictionary, "mice"), ["mouse"]);
        assert!(Dictionary::from_static(&[]).is_err());
    }

    #[cfg(feature = "bundled")]
    #[test]
    fn the_bundled_dictionary() {
        if enmorph_dict_en::DICTIONARY.is_empty() {
            let error = Dictionary::bundled().unwrap_err();
            assert!(
                error.to_string().contains("without a dictionary"),
                "{error}"
            );
            return;
        }
        let dictionary = Dictionary::bundled().unwrap();
        assert!(!dictionary.is_empty());
        dictionary.verify().unwrap();
        for tag in dictionary.ud_tags() {
            let names: Vec<String> = tag.feats().map(|(name, _)| name.to_lowercase()).collect();
            assert!(names.is_sorted(), "{}", tag.feats_string());
        }
    }

    #[test]
    fn number_of_keys_is_verified() {
        // The footer of an automaton: the number of keys, the address of the root, a checksum
        let clean = bytes();
        let at = format::layout(&clean, true).unwrap().words.end - 20;
        let keys = u64::from_le_bytes(clean[at..at + 8].try_into().unwrap());
        let with_keys = |keys: u64| {
            let mut data = clean.clone();
            data[at..at + 8].copy_from_slice(&keys.to_le_bytes());
            Dictionary::from_bytes(&with_checksum(data))
        };
        let dictionary = with_keys(keys).unwrap();
        assert_eq!(dictionary.len() as u64, keys);
        assert!(dictionary.verify().is_ok());
        let fewer = with_keys(keys - 1).unwrap();
        assert!(fewer.verify().is_err());
    }

    #[test]
    fn verified_automata_never_panic() {
        // A damaged automaton with the checksum written anew loads: `verify` rejects every one on
        // which the analysis of the words would panic
        let clean = bytes();
        let layout = format::layout(&clean, true).unwrap();
        let words: Vec<String> = (FORMS.iter())
            .flat_map(|&(_, _, form, _)| {
                [form.to_owned(), format!("zz{form}"), form.to_uppercase()]
            })
            .collect();
        let analyze = |dictionary: &Dictionary| {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                for word in &words {
                    let _ = dictionary.analyze(word);
                    let _ = dictionary.is_known(word);
                }
            }))
            .is_ok()
        };
        let (mut rejected, mut caught) = (0, 0);
        for at in layout.words.clone() {
            for flip in [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0xFF] {
                let mut damaged = clean.clone();
                damaged[at] ^= flip;
                let Ok(dictionary) = Dictionary::from_bytes(&with_checksum(damaged)) else {
                    continue;
                };
                if dictionary.verify().is_err() {
                    rejected += 1;
                    caught += usize::from(!analyze(&dictionary));
                    continue;
                }
                assert!(analyze(&dictionary), "byte {at} ^ {flip:#04x}");
            }
        }
        assert!(caught > 0 && rejected >= caught, "{rejected} {caught}");
        assert!(Dictionary::from_bytes(&clean).unwrap().verify().is_ok());
    }

    #[test]
    fn damaged_files_never_panic() {
        // Any byte of any section, with the checksum written anew so the checks of the sections are
        // reached; the automaton is left out: only the checksum catches damage in it
        let clean = bytes();
        let layout = format::layout(&clean, true).unwrap();
        for at in (16..clean.len()).filter(|at| !layout.words.contains(at)) {
            for flip in [0x01, 0x10, 0xFF] {
                let mut damaged = clean.clone();
                damaged[at] ^= flip;
                let Ok(dictionary) = Dictionary::from_bytes(&with_checksum(damaged)) else {
                    continue;
                };
                for &(_, _, form, _) in FORMS {
                    let _ = dictionary.analyze(form);
                    let _ = dictionary.is_known(form);
                }
            }
        }
    }
}
