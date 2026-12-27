use std::borrow::Cow;
use std::cmp::Reverse;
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
use once::BuildOnce;

mod annotate;
mod context;
#[cfg(all(test, feature = "cli", feature = "bundled"))]
pub(crate) use context::tests as context_tests;
mod guess;
mod once;
mod own;
mod paradigm;
mod weights;

#[cfg(any(test, feature = "build"))]
pub(crate) use context::{Model as ContextModel, sources as context_sources};
#[cfg(any(test, feature = "build"))]
pub(crate) use paradigm::{Model as ParadigmModel, sources as paradigm_sources};

pub use annotate::{Fields, SENTENCE_CHUNK};
#[cfg(feature = "cli")]
pub(crate) use annotate::{SENTENCE_GROUP, one_line, set_fields};
pub use guess::GuessCandidate;
pub use own::Sample;

/// Where an analysis comes from
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Source {
    /// The word form is in the dictionary
    Dictionary,
    /// A rule gives the analysis by the shape of a token: a sign, a number, an abbreviation, a
    /// name; or the token is `X`, as nothing analyzes it
    Rule,
    /// A word in lower case or with a lowercase part before a hyphen that is not in the
    /// dictionary, guessed: by its last part after a hyphen or by the words of the dictionary with
    /// its ending
    Guess,
}

impl Source {
    /// Name of the source: `dictionary`, `rule` or `guess`
    pub fn as_str(self) -> &'static str {
        match self {
            Source::Dictionary => "dictionary",
            Source::Rule => "rule",
            Source::Guess => "guess",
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

impl Entry {
    /// A form of a table by the numbers that an analysis of the same dictionary had
    pub fn new(table: u16, form: u16) -> Self {
        Entry { table, form }
    }
}

/// Parts of speech whose forms without a gender or a number agree with any
const NOMINAL: [&str; 6] = ["NOUN", "PROPN", "ADJ", "DET", "PRON", "NUM"];
/// Features of the agreement of `NOMINAL`
const AGREEMENT: [&str; 2] = ["Gender", "Number"];

/// Analysis of a word form
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct Analysis {
    /// The word form as the dictionary spells it, in lower case; for an analysis of the rules, the
    /// token in its original case
    pub word: String,
    /// The lemma in the case of its entry: `American`, `I`
    pub lemma: String,
    /// Number of the UD tag for `Dictionary::ud_tag`
    pub ud: u16,
    /// Share of the analysis among the analyses of the word, by the counts of treebanks; for a word
    /// they did not see equal, unless they saw the word in another spelling or the verbs of the
    /// form in other forms. In `analyze_sentence`, the share in the context of the sentence
    pub prob: f64,
    /// Where the analysis comes from
    pub source: Source,
    /// The form of the inflection table; none for an analysis of the rules
    pub entry: Option<Entry>,
}

impl Analysis {
    /// An analysis from its fields, as `Dictionary::analyze` gave them: for an analysis kept apart
    /// from the dictionary, whose forms are then asked for. `ud` and `entry` are numbers of the
    /// dictionary that gave the analysis and are valid only for it
    pub fn new(
        word: String,
        lemma: String,
        ud: u16,
        prob: f64,
        source: Source,
        entry: Option<Entry>,
    ) -> Self {
        Analysis {
            word,
            lemma,
            ud,
            prob,
            source,
            entry,
        }
    }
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
    /// Automaton of the endings that guess unknown words
    guesses: Map<Slice>,
    /// The rules with the UD tags of their analyses
    rules: Rules,
    /// The paradigm model, read on the first guess and shared by the copies
    paradigms: Arc<BuildOnce<Result<paradigm::Paradigms, String>>>,
    /// The context model, read on the first analysis of a sentence and shared by the copies
    context: Arc<BuildOnce<Result<context::Context, String>>>,
    /// Own words, shared by the copies until one adds others
    own_words: Arc<own::OwnWords>,
    /// The features of every UD tag in CoNLL-U, made on the first annotation and shared by the
    /// copies
    feats: Arc<BuildOnce<TagFeats>>,
}

/// The features of every UD tag in CoNLL-U by its number; `None` for a tag without features
type TagFeats = Box<[Option<Box<str>>]>;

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
            guesses: automaton(&storage, &layout.guesses)?,
            table_offsets: Vec::new(),
            rules: Rules::default(),
            paradigms: Arc::default(),
            context: Arc::default(),
            own_words: Arc::default(),
            feats: Arc::default(),
            layout,
            storage: Arc::clone(&storage),
        };
        dictionary.check_paradigms()?;
        dictionary.table_offsets = dictionary.check_tables()?;
        let table_forms = dictionary.table_forms();
        dictionary.check_records(&table_forms)?;
        dictionary.check_guesses(&table_forms)?;
        if dictionary.tag_weights().len() != dictionary.ud.len()
            || dictionary.tag_weights().contains(&0)
        {
            return Err(Error::Format(
                "the weights of the UD tags do not match the tags".into(),
            ));
        }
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
        for (name, map) in [("word forms", &self.words), ("endings", &self.guesses)] {
            let walked =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| walk(map.as_fst())));
            if !matches!(walked, Ok(true)) {
                return Err(Error::Format(format!("the automaton of {name} is damaged")));
            }
        }
        self.paradigm_model()?;
        if self.has_context() {
            self.context()?;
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
    /// digits, Roman numerals, abbreviations, addresses, codes of letters and digits (`x33907`), a
    /// word with a capital, in capitals or with a capital inside that the dictionary does not have
    /// (`Qzxw`, `wikiHow`); they weigh the analyses of a word by the case of their lemmas (`apple`
    /// is the fruit first, `May` the month) and add a name to a word with a capital. A word in
    /// lower case or with a lowercase part before a hyphen that none of them fits is guessed: by
    /// its last part after a hyphen or by the dictionary words with its ending; a token that
    /// nothing analyzes (`qzxw`, an empty string) is `X` without features, its lemma the token in
    /// lower case: the list is never empty
    pub fn analyze(&self, word: &str) -> Vec<Analysis> {
        let mut analyses = self.analyze_at(word, false);
        self.fill(word, &mut analyses);
        analyses
    }

    /// Gives a token that nothing analyzes its only analysis; a token of invisible characters
    /// keeps them
    fn fill(&self, token: &str, analyses: &mut Vec<Analysis>) {
        if !analyses.is_empty() {
            return;
        }
        let normal = normalized(token);
        let word = if normal.is_empty() { token } else { &normal };
        analyses.push(Analysis {
            word: word.to_owned(),
            lemma: word.to_lowercase(),
            ud: self.rules.other(),
            prob: 1.0,
            source: Source::Rule,
            entry: None,
        });
    }

    /// `analyze` of a word that starts a sentence or not, without the `X` of `fill`: at the start
    /// a capital says nothing of the case of the lemma
    pub(crate) fn analyze_at(&self, word: &str, start: bool) -> Vec<Analysis> {
        let word = normalized(word);
        let analyses = self
            .rules
            .analyze(&word, self.found(&word), &self.ud, start);
        if analyses.is_empty() {
            return self.guess(&word);
        }
        analyses
    }

    /// Analyses of a normalized word form in the dictionary and its own words
    fn found(&self, word: &str) -> Vec<Analysis> {
        self.with_own(word, self.in_dictionary(word))
    }

    /// Analyses of a normalized word form in the dictionary
    fn in_dictionary(&self, word: &str) -> Vec<Analysis> {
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

    /// Whether the dictionary has the word form: whether `analyze` finds it there or in the own
    /// words, not by the rules or a guess
    pub fn is_known(&self, word: &str) -> bool {
        let word = normalized(word);
        (self.lookup(&word).is_some() || self.is_own(&word)) && !Rules::replace(&word)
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

    /// Forms of the lexeme of an analysis in the order of its table: the lemma, the main forms by
    /// their features, then the variants; the probability of each is one. An analysis of the rules
    /// is its only form; an analysis whose table the dictionary does not have has none
    pub fn forms(&self, analysis: &Analysis) -> Vec<Analysis> {
        let Some(entry) = analysis.entry else {
            return vec![Analysis {
                prob: 1.0,
                ..analysis.clone()
            }];
        };
        let Some(lexeme) = self.lexeme(entry, &analysis.word) else {
            return Vec::new();
        };
        let taken = self.taken(analysis);
        (0..lexeme.cells.len())
            .filter(|&form| self.takes_form(&lexeme, form, taken))
            .filter_map(|form| self.form(&lexeme, form, analysis))
            .collect()
    }

    /// The form of the lexeme of an analysis with the features `feats` ("name", "value"): of the
    /// forms that have them, the one that keeps most of the other features of the analysis, then
    /// changes fewest of them, has fewest features more and, for a noun, a name, an adjective, a
    /// determiner, a pronoun or a numeral, lacks no gender or number of the analysis, then a
    /// variant only for a variant and an old form only for an old one, unless a main form of such a
    /// nominal is closer in spelling, then a form of the tag of the analysis, then the first in the
    /// table; of the forms with equal features, the closest in spelling to the analysis if it has
    /// such forms too. Old forms alone give nothing to a form that is not old. An infinitive and a
    /// gerund asked for features they have not become finite forms: `walk` with `Tense=Past` is
    /// `walked`. A form of such a nominal without a gender or a number takes any, though a form
    /// that has it goes first. A value of a form may list several (`Case=Acc,Nom`): any of them
    /// matches, and a plurale tantum (`Number=Ptan`) is plural. An analysis of the rules gives
    /// itself if it has the features or, as a nominal, lacks the gender or number
    pub fn inflect(&self, analysis: &Analysis, feats: &[(&str, &str)]) -> Option<Analysis> {
        let own_tag = self.ud.get(analysis.ud)?;
        let Some(entry) = analysis.entry else {
            return fits(own_tag, feats).then(|| Analysis {
                prob: 1.0,
                ..analysis.clone()
            });
        };
        let lexeme = self.lexeme(entry, &analysis.word)?;
        let taken = self.taken(analysis);
        let own_form = usize::from(entry.form);
        let own = *lexeme.cells.get(own_form)?;
        let cell = |form: usize| lexeme.cells[form];
        let mut wanted: Vec<(&str, &str)> = own_tag.feats().collect();
        let mut want = |name, value| match wanted.iter_mut().find(|(known, _)| *known == name) {
            Some(feat) => feat.1 = value,
            None => wanted.push((name, value)),
        };
        if matches!(own_tag.feat("VerbForm"), Some("Inf" | "Ger"))
            && feats.iter().all(|&(name, _)| name != "VerbForm")
            && (feats.iter()).any(|&(name, value)| !has(name, own_tag.feat(name), value))
        {
            want("VerbForm", "Fin");
        }
        for &(name, value) in feats {
            want(name, value);
        }
        // The forms of a table share the stem: their spellings differ in the suffixes
        let suffix = |form: usize| {
            (lexeme.paradigm.get(form))
                .and_then(|&suffix| self.suffixes.get(suffix as usize))
                .unwrap_or_default()
        };
        let common_prefix = |form: usize| {
            (suffix(own_form).chars().zip(suffix(form).chars()))
                .take_while(|(a, b)| a == b)
                .count()
        };
        // Of the forms of one tag the closest in spelling to the analysis, if its own tag has
        // several: `traveled` and `travelled` give `traveling` and `travelling`
        let several = (0..lexeme.cells.len())
            .filter(|&form| cell(form) == own)
            .count()
            > 1;
        let closeness = |form: usize| if several { common_prefix(form) } else { 0 };
        // Forms of one tag are one group in the place of its first form
        let group = |form: usize| {
            (0..lexeme.cells.len())
                .position(|other| cell(other) == cell(form))
                .unwrap_or(form)
        };
        let candidates = (0..lexeme.cells.len())
            .filter(|&form| self.takes_form(&lexeme, form, taken))
            .filter_map(|form| {
                let tag = self.ud.get((cell(form) & UD_BITS) as u16)?;
                if !fits(tag, feats) {
                    return None;
                }
                let nominal = NOMINAL.contains(&tag.pos());
                // A form with another value of a kept feature is worse than one without it; of
                // equally fitting nominals the one with the gender and number of the analysis
                let (mut contradicted, mut missed, mut absent) = (0, 0, 0);
                for &(name, value) in &wanted {
                    match tag.feat(name) {
                        Some(known) if has(name, Some(known), value) => {}
                        // A value of several parts shares one: `Acc` of `Acc,Nom`
                        Some(known) if shares_part(known, value) => missed += 1,
                        Some(_) => {
                            contradicted += 1;
                            missed += 1;
                        }
                        None => {
                            missed += 1;
                            if nominal && AGREEMENT.contains(&name) && own_tag.feat(name).is_some()
                            {
                                absent += 1;
                            }
                        }
                    }
                }
                // A form with a feature more is another word: `m` with `Typo=Yes` is not `am`; the
                // gender and number of a nominal are its agreement
                let extra = (tag.feats())
                    .filter(|&(name, _)| !(nominal && AGREEMENT.contains(&name)))
                    .filter(|&(name, _)| wanted.iter().all(|&(known, _)| known != name))
                    .count();
                let key = (
                    missed,
                    contradicted,
                    extra,
                    absent,
                    variety(cell(form), own),
                    cell(form) != own,
                    group(form),
                    Reverse(closeness(form)),
                    form != own_form,
                    form,
                );
                Some((key, form))
            });
        // The best form and the best main form for a variant
        let (mut best, mut main) = (None, None);
        for candidate in candidates {
            if candidate.0.4 == MAIN_FORM && main.is_none_or(|known| candidate < known) {
                main = Some(candidate);
            }
            if best.is_none_or(|known| candidate < known) {
                best = Some(candidate);
            }
        }
        let (key, mut best) = best?;
        // A nominal variant takes a main form closer in spelling than its variants; a verb keeps
        // its variety
        if let Some((main_key, main)) = main
            && own & VARIANT != 0
            && NOMINAL.contains(&own_tag.pos())
            && key.4 == SAME_KIND
            && (main_key.0, main_key.1, main_key.2, main_key.3) == (key.0, key.1, key.2, key.3)
            && common_prefix(main) > common_prefix(best)
        {
            best = main;
        }
        // Old forms alone are no forms of a word in use: `beautiful` has no `beautifuller`
        if cell(best) & OLD != 0 && own & OLD == 0 {
            return None;
        }
        self.form(&lexeme, best, analysis)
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
            table: entry.table,
            stem: word.strip_suffix(suffix)?,
            paradigm,
            cells,
        })
    }

    /// A form of the lexeme of an analysis with the lemma of the analysis, in the case of an own word
    /// too; the forms of a guessed word are guessed too
    fn form(&self, lexeme: &Lexeme, form: usize, analysis: &Analysis) -> Option<Analysis> {
        Some(Analysis {
            word: lexeme.spell(&self.suffixes, form)?,
            lemma: analysis.lemma.clone(),
            ud: lexeme.ud(form)?,
            prob: 1.0,
            source: match analysis.source {
                Source::Guess => Source::Guess,
                _ => Source::Dictionary,
            },
            entry: Some(Entry {
                table: lexeme.table,
                form: u16::try_from(form).ok()?,
            }),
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

    /// The flags and UD tags of the forms of every table: tables and paradigms are checked already
    fn table_forms(&self) -> Vec<&[u32]> {
        let (tables, offsets) = (self.tables(), self.paradigm_offsets());
        (self.table_offsets.iter())
            .map(|&start| {
                let start = start as usize;
                let paradigm = tables[start] as usize;
                let count = (offsets[paradigm + 1] - offsets[paradigm]) as usize;
                &tables[start + 1..start + 1 + count]
            })
            .collect()
    }

    /// Lists of analyses exactly cover their section, are not longer than `MAX_LIST`, their tables
    /// and forms exist and are word forms, not only lemmas, and their probabilities are no more
    /// than one
    fn check_records(&self, table_forms: &[&[u32]]) -> Result<(), Error> {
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

    /// Lists of guesses exactly cover their section, are not empty nor longer than `MAX_LIST`, and
    /// their forms exist, are word forms and have word forms with the ending
    fn check_guesses(&self, table_forms: &[&[u32]]) -> Result<(), Error> {
        let invalid = |msg: &str| Err(Error::Format(msg.into()));
        let lists = self.guess_records();
        let mut start = 0;
        while start < lists.len() {
            let Some(list) = guess_list(lists, start as u64) else {
                return invalid("a list of guesses is truncated");
            };
            let fits = |&[record, count]: &[u32; 2]| {
                count > 0
                    && (table_forms.get((record >> 16) as usize))
                        .and_then(|cells| cells.get((record & 0xFFFF) as usize))
                        .is_some_and(|&cell| cell & LEMMA_ONLY == 0)
            };
            if list.is_empty() || list.len() > MAX_LIST || !list.iter().all(fits) {
                return invalid("a wrong list of guesses");
            }
            start += 1 + 2 * list.len();
        }
        Ok(())
    }

    fn guess_records(&self) -> &[u32] {
        self.numbers(&self.layout.guess_records)
    }

    /// How often texts have every UD tag, plus one, by the number of the tag
    fn tag_weights(&self) -> &[u32] {
        self.numbers(&self.layout.tag_weights)
    }

    /// The paradigm model of the dictionary, `None` without it: read once for the dictionary and
    /// its copies
    fn paradigm_model(&self) -> Result<Option<&paradigm::Paradigms>, Error> {
        let bytes = &self.storage.bytes()[self.layout.paradigm_model.clone()];
        if bytes.is_empty() {
            return Ok(None);
        }
        let model = self.paradigms.get_or_build(|| {
            paradigm::Model::parse(bytes)
                .map(|model| paradigm::Paradigms::new(model, &self.ud, &self.suffixes))
                .map_err(|err| match err {
                    Error::Format(message) => message,
                    err => err.to_string(),
                })
        });
        model
            .as_ref()
            .map(Some)
            .map_err(|message| Error::Format(message.clone()))
    }

    /// Whether the dictionary has a paradigm model for guessing unknown words
    #[doc(hidden)]
    pub fn has_paradigm_model(&self) -> bool {
        !self.layout.paradigm_model.is_empty()
    }

    /// Whether the dictionary has a context model for `analyze_sentence`
    pub fn has_context(&self) -> bool {
        !self.layout.context.is_empty()
    }

    /// The context model of the dictionary: read once for the dictionary and its copies, by one
    /// thread when several need it at once
    fn context(&self) -> Result<&context::Context, Error> {
        let context = self.context.get_or_build(|| {
            let bytes = &self.storage.bytes()[self.layout.context.clone()];
            if bytes.is_empty() {
                Err(
                    "the dictionary has no context model: a sentence cannot be analyzed in context"
                        .into(),
                )
            } else {
                // The message without the prefix of `Error::Format`, which wraps it below
                context::Model::parse(bytes)
                    .map(|model| context::Context::new(model, &self.ud))
                    .map_err(|err| match err {
                        Error::Format(message) => message,
                        err => err.to_string(),
                    })
            }
        });
        context.as_ref().map_err(|message| {
            if self.has_context() {
                Error::Format(message.clone())
            } else {
                Error::Context(message.clone())
            }
        })
    }

    /// Tags of the parts of speech and features of the dictionary that the dictionary of the
    /// training of its context model had not: with them the model must be trained again
    #[cfg(feature = "build")]
    #[doc(hidden)]
    pub fn context_gaps(&self) -> Result<Vec<String>, Error> {
        Ok(self.context()?.gaps(&self.ud))
    }
}

/// List of forms for guessing from the place `offset` of the section: `(table << 16) | form` and
/// the number of word forms of each
fn guess_list(lists: &[u32], offset: u64) -> Option<&[[u32; 2]]> {
    let start = usize::try_from(offset).ok()?;
    let count = *lists.get(start)? as usize;
    let list = lists.get(start + 1..)?.get(..2 * count)?;
    Some(list.as_chunks::<2>().0)
}

/// Forms of an inflection table with the stem of a word form
struct Lexeme<'a> {
    table: u16,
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

/// Kinds of a form of a table for inflection from another one: of the same kind, a main form, a
/// form of another kind
const SAME_KIND: u8 = 0;
const MAIN_FORM: u8 = 1;
const OTHER_KIND: u8 = 2;

/// Kind of the form `cell` for inflection from the form `own`: a variant and an old form give forms
/// of their kind, then main ones
fn variety(cell: u32, own: u32) -> u8 {
    let kind = |cell: u32| cell & (VARIANT | OLD);
    if kind(cell) == kind(own) {
        SAME_KIND
    } else if kind(cell) == 0 {
        MAIN_FORM
    } else {
        OTHER_KIND
    }
}

/// Whether a tag has the features `feats`; a nominal without a gender or a number has any
fn fits(tag: UdTag<'_>, feats: &[(&str, &str)]) -> bool {
    let nominal = NOMINAL.contains(&tag.pos());
    feats.iter().all(|&(name, value)| {
        let known = tag.feat(name);
        has(name, known, value) || (nominal && AGREEMENT.contains(&name) && known.is_none())
    })
}

/// Whether a value of the feature `name` is `wanted` or lists it: `Acc,Nom` has `Acc`, and a
/// plurale tantum is plural (`clothes`)
fn has(name: &str, value: Option<&str>, wanted: &str) -> bool {
    value.is_some_and(|value| {
        value == wanted
            || value.split(',').any(|part| part == wanted)
            || (name, value, wanted) == ("Number", "Ptan", "Plur")
    })
}

/// Whether two values of a feature share a part: `Acc` and `Acc,Nom`
fn shares_part(value: &str, other: &str) -> bool {
    (value.split(',')).any(|part| other.split(',').any(|known| known == part))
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
        assert!(dictionary.analyze_at("qzx", false).is_empty());
        assert!(dictionary.analyze_at("", false).is_empty());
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
        assert!(dictionary.analyze_at("go", false).is_empty());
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
        assert!(dictionary.analyze_at("cafe", false).is_empty());
        assert!(!dictionary.is_known("naive"));
        assert!(dictionary.analyze_at("cafè", false).is_empty());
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
        assert!(dictionary.analyze_at("\u{AD}", false).is_empty());
        // A hyphen of Unicode and a ligature of a PDF
        assert_eq!(lemmas(&dictionary, "x\u{2010}ray"), ["x-ray"]);
        assert_eq!(lemmas(&dictionary, "\u{FB01}ne"), ["fine"]);
        assert_eq!(normalized("a\u{FB03}x\u{FB06}"), "affixst");
        // A mark on a letter that does not take it
        assert!(dictionary.analyze_at("mic\u{301}e", false).is_empty());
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
            assert_eq!(tagged(token), row(token, &token.to_lowercase(), "X", ""));
        }
        // A dictionary without the tags of the rules gets them on loading
        let empty = Dictionary::from_bytes(&Builder::new().build().unwrap()).unwrap();
        assert_eq!(empty.ud_tags().len(), 24);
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
    fn a_form_counts_in_all_the_cells_of_its_slot() {
        let first = "Mood=Ind|Number=Sing|Person=1|Tense=Past|VerbForm=Fin";
        let participle = "Tense=Past|VerbForm=Part";
        let mut builder = Builder::new();
        builder
            .add_form("stick", "VERB", "stick", "VerbForm=Inf")
            .unwrap();
        for form in ["sticked", "stuck"] {
            for feats in [first, PAST_THIRD, participle] {
                builder.add_form("stick", "VERB", form, feats).unwrap();
            }
        }
        // Four times in each person: no cell alone tells the forms apart
        for feats in [first, PAST_THIRD] {
            builder
                .set_count("stick", "VERB", "stuck", feats, 4)
                .unwrap();
        }
        let dictionary = Dictionary::from_bytes(&builder.build().unwrap()).unwrap();
        assert_eq!(
            table(&dictionary, "stick"),
            [
                "stick", "sticked", "stuck", "stuck", "sticked", "stuck", "sticked"
            ]
        );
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
        assert!(dictionary.analyze_at("house", false).is_empty());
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
        let mice = &dictionary.analyze("mice")[0];
        let mouse = dictionary.inflect(mice, &[("Number", "Sing")]).unwrap();
        assert_eq!((mouse.word.as_str(), mouse.prob), ("mouse", 1.0));
        assert!(dictionary.forms(mice).contains(&mouse));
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
                    for analysis in dictionary.analyze(form) {
                        let _ = dictionary.forms(&analysis);
                        let _ = dictionary.inflect(&analysis, &[("Number", "Plur")]);
                    }
                    let _ = dictionary.is_known(form);
                }
            }
        }
    }

    const INFINITIVE: &str = "VerbForm=Inf";
    const GERUND: &str = "VerbForm=Ger";
    const PARTICIPLE: &str = "Tense=Past|VerbForm=Part";
    const PASSIVE: &str = "Tense=Past|VerbForm=Part|Voice=Pass";
    const FIRST: &str = "Mood=Ind|Number=Sing|Person=1|Tense=Pres|VerbForm=Fin";
    const PAST_THIRD: &str = "Mood=Ind|Number=Sing|Person=3|Tense=Past|VerbForm=Fin";

    /// A dictionary of the forms "lemma, part of speech, form, features" with the variants and the
    /// old forms marked
    fn inflection_dictionary() -> Dictionary {
        let forms = [
            ("walk", "VERB", "walk", INFINITIVE),
            ("walk", "VERB", "walking", GERUND),
            ("walk", "VERB", "walked", PARTICIPLE),
            ("walk", "VERB", "walked", PASSIVE),
            ("walk", "VERB", "walk", FIRST),
            ("walk", "VERB", "walks", PRESENT),
            ("walk", "VERB", "walked", PAST_THIRD),
            ("walk", "VERB", "walkt", PAST_THIRD),
            ("walk", "VERB", "walk", "Mood=Imp|VerbForm=Fin"),
            ("travel", "VERB", "travel", INFINITIVE),
            ("travel", "VERB", "traveled", PAST_THIRD),
            ("travel", "VERB", "travelled", PAST_THIRD),
            ("travel", "VERB", "traveling", GERUND),
            ("travel", "VERB", "travelling", GERUND),
            ("dream", "VERB", "dream", INFINITIVE),
            ("dream", "VERB", "dreamed", PAST_THIRD),
            ("dream", "VERB", "dreamt", PAST_THIRD),
            ("dream", "VERB", "dreaming", GERUND),
            ("be", "AUX", "be", INFINITIVE),
            ("be", "AUX", "am", FIRST),
            ("be", "AUX", "m", &format!("{FIRST}|Typo=Yes")),
            ("go", "VERB", "went", PAST),
            ("goose", "NOUN", "goose", "Number=Sing"),
            ("goose", "NOUN", "geese", "Number=Plur"),
            ("cactus", "NOUN", "cactus", "Number=Sing"),
            ("cactus", "NOUN", "cactuses", "Number=Plur"),
            ("cactus", "NOUN", "caxtus", "Number=Sing"),
            ("cactus", "NOUN", "cacti", "Number=Plur"),
            ("fine", "ADJ", "fine", "Degree=Pos"),
            ("fine", "ADJ", "finer", "Degree=Cmp"),
            ("beautiful", "ADJ", "beautiful", "Degree=Pos"),
            ("beautiful", "ADJ", "beautifuller", "Degree=Cmp"),
            ("spell", "VERB", "spell", INFINITIVE),
            ("spell", "VERB", "spelt", PAST_THIRD),
            ("clothes", "NOUN", "clothes", "Number=Ptan"),
            ("clothes", "NOUN", "clothesies", "Number=Plur"),
            ("I", "PRON", "i", NOMINATIVE),
            ("I", "PRON", "me", ACCUSATIVE),
            ("I", "PRON", "myself", &format!("{ACCUSATIVE}|Reflex=Yes")),
            (
                "it",
                "PRON",
                "it",
                "Case=Acc,Nom|Number=Sing|Person=3|PronType=Prs",
            ),
            (
                "it",
                "PRON",
                "its",
                "Number=Sing|Person=3|Poss=Yes|PronType=Prs",
            ),
        ];
        let mut builder = Builder::new();
        for (lemma, pos, form, feats) in &forms {
            builder.add_form(lemma, pos, form, feats).unwrap();
        }
        builder
            .mark_old("walk", "VERB", "walkt", PAST_THIRD)
            .unwrap();
        builder
            .mark_variant("dream", "VERB", "dreamt", PAST_THIRD)
            .unwrap();
        builder
            .mark_old("beautiful", "ADJ", "beautifuller", "Degree=Cmp")
            .unwrap();
        builder
            .mark_variant("spell", "VERB", "spelt", PAST_THIRD)
            .unwrap();
        builder
            .mark_old("clothes", "NOUN", "clothesies", "Number=Plur")
            .unwrap();
        for (form, feats) in [("caxtus", "Number=Sing"), ("cacti", "Number=Plur")] {
            builder.mark_variant("cactus", "NOUN", form, feats).unwrap();
        }
        Dictionary::from_bytes(&builder.build().unwrap()).unwrap()
    }

    /// The analysis of a word with the part of speech and the features
    fn analysis_of(dictionary: &Dictionary, word: &str, pos: &str, feats: &str) -> Analysis {
        (dictionary.analyze(word).into_iter())
            .find(|analysis| {
                let tag = dictionary.ud_tag(analysis.ud).unwrap();
                tag.pos() == pos && tag.feats_string() == feats
            })
            .unwrap()
    }

    /// The word of the form of an analysis with the features
    fn inflected(
        dictionary: &Dictionary,
        (word, pos, feats): (&str, &str, &str),
        wanted: &[(&str, &str)],
    ) -> Option<String> {
        let analysis = analysis_of(dictionary, word, pos, feats);
        Some(dictionary.inflect(&analysis, wanted)?.word)
    }

    /// The words and the features of the forms of the lexeme of an analysis
    fn forms_of(dictionary: &Dictionary, analysis: &Analysis) -> Vec<(String, String)> {
        (dictionary.forms(analysis).into_iter())
            .map(|form| {
                let tag = dictionary.ud_tag(form.ud).unwrap();
                (form.word, tag.feats_string())
            })
            .collect()
    }

    #[test]
    fn forms_of_a_lexeme() {
        let dictionary = inflection_dictionary();
        let walks = analysis_of(&dictionary, "walks", "VERB", PRESENT);
        let forms = dictionary.forms(&walks);
        let words: Vec<&str> = forms.iter().map(|form| form.word.as_str()).collect();
        // The lemma, the main forms by their features, then the variants
        assert_eq!(
            words,
            [
                "walk", "walking", "walked", "walked", "walk", "walks", "walked", "walk", "walkt"
            ]
        );
        assert!(forms.iter().all(|form| form.prob == 1.0
            && form.lemma == "walk"
            && form.source == Source::Dictionary));
        // An analysis is one of its forms but for the probability
        assert!(forms.contains(&Analysis {
            prob: 1.0,
            ..walks.clone()
        }));
        // The forms of a form are the same
        assert_eq!(dictionary.forms(&forms[8]), forms);
        // A lemma that is no word form of the dictionary is no form
        let went = analysis_of(&dictionary, "went", "VERB", PAST);
        assert_eq!(forms_of(&dictionary, &went), [("went".into(), PAST.into())]);
        // A lemma keeps its case
        let me = analysis_of(&dictionary, "me", "PRON", ACCUSATIVE);
        assert!(dictionary.forms(&me).iter().all(|form| form.lemma == "I"));
    }

    #[test]
    fn an_analysis_kept_apart_has_its_forms() {
        let dictionary = inflection_dictionary();
        let geese = analysis_of(&dictionary, "geese", "NOUN", "Number=Plur");
        let entry = geese.entry.unwrap();
        let kept = Analysis::new(
            "geese".into(),
            "goose".into(),
            geese.ud,
            0.5,
            Source::Dictionary,
            Some(Entry::new(entry.table, entry.form)),
        );
        assert_eq!(dictionary.forms(&kept), dictionary.forms(&geese));
        assert_eq!(
            dictionary
                .inflect(&kept, &[("Number", "Sing")])
                .unwrap()
                .word,
            "goose"
        );
        // A word that is not the form of the entry has no lexeme
        let other = Analysis {
            word: "gooses".into(),
            ..kept
        };
        assert!(dictionary.forms(&other).is_empty());
        assert!(dictionary.inflect(&other, &[]).is_none());
        let lost = Analysis {
            entry: Some(Entry::new(u16::MAX, 0)),
            ..geese
        };
        assert!(dictionary.forms(&lost).is_empty());
    }

    #[test]
    fn inflect_keeps_the_other_features() {
        let dictionary = inflection_dictionary();
        let walks = ("walks", "VERB", PRESENT);
        assert_eq!(
            inflected(&dictionary, walks, &[("Tense", "Past")]).as_deref(),
            Some("walked")
        );
        assert_eq!(
            inflected(&dictionary, walks, &[("Person", "1")]).as_deref(),
            Some("walk")
        );
        // No features: the analysis itself
        assert_eq!(inflected(&dictionary, walks, &[]).as_deref(), Some("walks"));
        let geese = ("geese", "NOUN", "Number=Plur");
        assert_eq!(
            inflected(&dictionary, geese, &[("Number", "Sing")]).as_deref(),
            Some("goose")
        );
        assert_eq!(inflected(&dictionary, geese, &[("Tense", "Past")]), None);
        assert_eq!(inflected(&dictionary, geese, &[("Number", "Dual")]), None);
        assert_eq!(inflected(&dictionary, geese, &[("Unknown", "Yes")]), None);
        let fine = ("fine", "ADJ", "Degree=Pos");
        assert_eq!(
            inflected(&dictionary, fine, &[("Degree", "Cmp")]).as_deref(),
            Some("finer")
        );
        let i = ("i", "PRON", NOMINATIVE);
        assert_eq!(
            inflected(&dictionary, i, &[("Case", "Acc")]).as_deref(),
            Some("me")
        );
        // A form with a feature more is another word
        let be = ("be", "AUX", INFINITIVE);
        let first = [("Mood", "Ind"), ("Number", "Sing"), ("Person", "1")];
        assert_eq!(
            inflected(
                &dictionary,
                be,
                &[first.as_slice(), &[("Tense", "Pres")]].concat()
            )
            .as_deref(),
            Some("am")
        );
        let m = (
            "m",
            "AUX",
            "Mood=Ind|Number=Sing|Person=1|Tense=Pres|Typo=Yes|VerbForm=Fin",
        );
        assert_eq!(
            inflected(&dictionary, m, &[("VerbForm", "Inf")]).as_deref(),
            Some("be")
        );
    }

    #[test]
    fn inflect_from_the_infinitive() {
        let dictionary = inflection_dictionary();
        let walk = ("walk", "VERB", INFINITIVE);
        // A finite form for features the infinitive has not, not the participle
        let past = inflected(&dictionary, walk, &[("Tense", "Past")]);
        assert_eq!(past.as_deref(), Some("walked"));
        let analysis = analysis_of(&dictionary, "walk", "VERB", INFINITIVE);
        let form = dictionary.inflect(&analysis, &[("Tense", "Past")]).unwrap();
        assert_eq!(
            dictionary.ud_tag(form.ud).unwrap().feats_string(),
            PAST_THIRD
        );
        assert_eq!(form.prob, 1.0);
        assert_eq!(
            inflected(&dictionary, walk, &[("VerbForm", "Ger")]).as_deref(),
            Some("walking")
        );
        // Of the participles the one without a feature more
        let participle = dictionary
            .inflect(&analysis, &[("Tense", "Past"), ("VerbForm", "Part")])
            .unwrap();
        assert_eq!(
            dictionary.ud_tag(participle.ud).unwrap().feats_string(),
            PARTICIPLE
        );
        let gerund = ("walking", "VERB", GERUND);
        assert_eq!(
            inflected(&dictionary, gerund, &[("Mood", "Imp")]).as_deref(),
            Some("walk")
        );
    }

    #[test]
    fn inflect_gives_a_variant_only_for_a_variant() {
        let dictionary = inflection_dictionary();
        let gerund = [("VerbForm", "Ger")];
        // Of equal forms the closest in spelling to the analysis
        for (word, form) in [("traveled", "traveling"), ("travelled", "travelling")] {
            let analysis = (word, "VERB", PAST_THIRD);
            assert_eq!(
                inflected(&dictionary, analysis, &gerund).as_deref(),
                Some(form)
            );
        }
        let travel = ("travel", "VERB", INFINITIVE);
        assert_eq!(
            inflected(&dictionary, travel, &[("Tense", "Past")]).as_deref(),
            Some("traveled")
        );
        // A variant and an old form keep their kind where the lexeme has such a form
        let dream = ("dream", "VERB", INFINITIVE);
        assert_eq!(
            inflected(&dictionary, dream, &[("Tense", "Past")]).as_deref(),
            Some("dreamed")
        );
        let dreamt = ("dreamt", "VERB", PAST_THIRD);
        assert_eq!(
            inflected(&dictionary, dreamt, &gerund).as_deref(),
            Some("dreaming")
        );
        let walkt = ("walkt", "VERB", PAST_THIRD);
        assert_eq!(
            inflected(&dictionary, walkt, &[("Person", "3")]).as_deref(),
            Some("walkt")
        );
        assert_eq!(
            inflected(&dictionary, walkt, &[("Tense", "Pres")]).as_deref(),
            Some("walks")
        );
        let walk = ("walk", "VERB", INFINITIVE);
        assert_eq!(
            inflected(&dictionary, walk, &[("Tense", "Past"), ("Person", "3")]).as_deref(),
            Some("walked")
        );
        // A nominal variant takes a main form closer in spelling than its variants
        let cacti = ("cacti", "NOUN", "Number=Plur");
        assert_eq!(
            inflected(&dictionary, cacti, &[("Number", "Sing")]).as_deref(),
            Some("cactus")
        );
        let caxtus = ("caxtus", "NOUN", "Number=Sing");
        assert_eq!(
            inflected(&dictionary, caxtus, &[("Number", "Plur")]).as_deref(),
            Some("cacti")
        );
    }

    #[test]
    fn old_forms_alone_are_no_forms_of_a_word_in_use() {
        let dictionary = inflection_dictionary();
        let beautiful = ("beautiful", "ADJ", "Degree=Pos");
        assert_eq!(
            inflected(&dictionary, beautiful, &[("Degree", "Cmp")]),
            None
        );
        // An old form gives them, and a variant alone is a form
        let beautifuller = ("beautifuller", "ADJ", "Degree=Cmp");
        assert_eq!(
            inflected(&dictionary, beautifuller, &[]).as_deref(),
            Some("beautifuller")
        );
        assert_eq!(
            inflected(&dictionary, beautifuller, &[("Degree", "Pos")]).as_deref(),
            Some("beautiful")
        );
        let spell = ("spell", "VERB", INFINITIVE);
        assert_eq!(
            inflected(&dictionary, spell, &[("Tense", "Past")]).as_deref(),
            Some("spelt")
        );
    }

    #[test]
    fn nominals_agree_and_values_list_several() {
        let dictionary = inflection_dictionary();
        // A nominal without a gender or a number takes any
        let fine = ("fine", "ADJ", "Degree=Pos");
        assert_eq!(
            inflected(&dictionary, fine, &[("Number", "Plur"), ("Gender", "Fem")]).as_deref(),
            Some("fine")
        );
        let geese = ("geese", "NOUN", "Number=Plur");
        assert_eq!(
            inflected(&dictionary, geese, &[("Gender", "Fem")]).as_deref(),
            Some("geese")
        );
        let walks = ("walks", "VERB", PRESENT);
        assert_eq!(inflected(&dictionary, walks, &[("Gender", "Fem")]), None);
        // A value of a form may list several
        let its = ("its", "PRON", "Number=Sing|Person=3|Poss=Yes|PronType=Prs");
        for case in ["Acc", "Nom", "Acc,Nom"] {
            assert_eq!(
                inflected(&dictionary, its, &[("Case", case)]).as_deref(),
                Some("it"),
                "{case}"
            );
        }
        let it = (
            "it",
            "PRON",
            "Case=Acc,Nom|Number=Sing|Person=3|PronType=Prs",
        );
        assert_eq!(
            inflected(&dictionary, it, &[("Poss", "Yes")]).as_deref(),
            Some("its")
        );
        assert_eq!(inflected(&dictionary, it, &[("Case", "Gen")]), None);
        assert!(has("Case", Some("Acc,Nom"), "Nom") && !has("Case", None, "Nom"));
        // A plurale tantum is plural
        let clothes = ("clothes", "NOUN", "Number=Ptan");
        assert_eq!(
            inflected(&dictionary, clothes, &[("Number", "Plur")]).as_deref(),
            Some("clothes")
        );
        assert_eq!(inflected(&dictionary, clothes, &[("Number", "Sing")]), None);
        assert!(shares_part("Acc", "Acc,Nom") && !shares_part("Gen", "Acc,Nom"));
    }

    #[test]
    fn analyses_of_the_rules_are_their_only_forms() {
        let dictionary = inflection_dictionary();
        let name = dictionary.analyze("Qzxw").remove(0);
        assert_eq!(dictionary.forms(&name), std::slice::from_ref(&name));
        let inflect = |analysis: &Analysis, feats: &[(&str, &str)]| {
            dictionary.inflect(analysis, feats).map(|form| form.word)
        };
        assert_eq!(
            inflect(&name, &[("Number", "Sing")]).as_deref(),
            Some("Qzxw")
        );
        assert_eq!(
            inflect(&name, &[("Gender", "Fem")]).as_deref(),
            Some("Qzxw")
        );
        assert_eq!(inflect(&name, &[("Number", "Plur")]), None);
        let comma = dictionary.analyze(",").remove(0);
        assert_eq!(inflect(&comma, &[]).as_deref(), Some(","));
        assert_eq!(inflect(&comma, &[("Number", "Sing")]), None);
        // The probability of the form is one
        let token = dictionary.analyze("QZXW").remove(1);
        assert!(token.prob < 1.0);
        assert_eq!(dictionary.inflect(&token, &[]).unwrap().prob, 1.0);
        assert_eq!(dictionary.forms(&token)[0].prob, 1.0);
        let unknown = Analysis {
            ud: u16::MAX,
            ..name
        };
        assert!(dictionary.inflect(&unknown, &[]).is_none());
    }
}
