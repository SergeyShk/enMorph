//! Own words: a word inflects as a word of the dictionary, its sample

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use fst::{Map, MapBuilder};

use super::{Analysis, Dictionary, Entry, Lexeme, analyses_at, normalized};
use crate::Error;
use crate::alphabet::MAX_KEY;
use crate::format::{LEMMA_ONLY, OLD, UD_BITS, VARIANT};
use crate::ud::UdTags;

/// Sample of an own word: a word of the dictionary in the same form as the own word (mostly the
/// lemma) and the UD part of speech if the sample has lexemes of several (`round` is ADJ, ADP, ADV,
/// NOUN and VERB), or several parts of speech separated by commas (`"ADJ,NOUN"`)
///
/// Made from a word (`"blog".into()`) or a pair of a word and a part of speech
/// (`("round", "NOUN").into()`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct Sample<'a> {
    /// The word of the dictionary
    pub word: &'a str,
    /// The UD part of speech (`"VERB"`) or several separated by commas (`"ADJ,NOUN"`): needed if
    /// the sample has lexemes of several; an empty one is none
    pub pos: Option<&'a str>,
}

impl<'a> From<&'a str> for Sample<'a> {
    fn from(word: &'a str) -> Self {
        Sample { word, pos: None }
    }
}

impl<'a> From<(&'a str, &'a str)> for Sample<'a> {
    fn from((word, pos): (&'a str, &'a str)) -> Self {
        Sample {
            word,
            pos: Some(pos),
        }
    }
}

/// Which forms of its table a lexeme takes
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Taken {
    /// A word of the dictionary: all of them
    All,
    /// An own word: the forms of its lexeme
    Own,
    /// A guessed word, with the number of its form: the forms in use
    Guess(usize),
}

/// Whether a word that takes the table of other words takes its form `form`: no lemma only or
/// old form, and a variant only if it is the form `kept` or no main form has its features and it
/// is no abbreviation or misspelling (`learnt` is a spelling of `learned`, `octopi` the only one of
/// its features, `wan` a short `want`)
fn in_use(ud: &UdTags, cells: &[u32], form: usize, kept: usize) -> bool {
    let cell = cells[form];
    let main = |other: &u32| {
        other & (LEMMA_ONLY | VARIANT | OLD) == 0 && other & UD_BITS == cell & UD_BITS
    };
    let short = || {
        (ud.get((cell & UD_BITS) as u16))
            .is_some_and(|tag| tag.feat("Abbr").is_some() || tag.feat("Typo").is_some())
    };
    cell & (LEMMA_ONLY | OLD) == 0
        && (cell & VARIANT == 0 || form == kept || !(cells.iter().any(main) || short()))
}

/// Own words: lexemes of their own stems with the forms of their samples, found by the keys of
/// their forms. A form is the key of its stem with the key of the ending of its sample, so neither
/// spellings nor keys of forms are kept but in the automaton of keys
#[derive(Clone, Default)]
pub(super) struct OwnWords {
    /// Keys of the endings of samples, each once
    endings: Vec<Box<[u8]>>,
    /// Forms of the lexemes of samples, each shared by the own words of its sample
    samples: Vec<SampleForms>,
    /// Keys of the stems of own words one after another
    stems: Vec<u8>,
    /// Lexemes of own words in the order they were added
    lexemes: Vec<OwnLexeme>,
    /// The key of every form of an own word: the number of its lexeme or, with GROUP, the place
    /// of a group
    keys: Map<Vec<u8>>,
    /// Lexemes that have forms of one key, in the order they were added: each group is its length
    /// and its lexemes
    groups: Vec<u32>,
    /// Lexemes that the automaton has not yet, by the keys of their stems: those added by a call
    /// before it ends, which a later sample of the call may be a form of
    pending: HashMap<Box<[u8]>, Vec<u32>>,
}

/// The bit of a value of `OwnWords::keys` that gives the place of a group of lexemes
const GROUP: u64 = 1 << 32;

/// The forms of a lexeme of a sample that own words take
#[derive(Clone)]
struct SampleForms {
    table: u16,
    /// The stem of the sample, which with the table and the forms tells one sample from another
    stem: Box<str>,
    forms: Box<[SampleForm]>,
}

/// A form of a sample: its number in the table, the number of its ending in `OwnWords::endings`,
/// and the share and the place of the form among the analyses of the spelling of the sample
#[derive(Clone)]
struct SampleForm {
    form: u16,
    place: u16,
    ending: u32,
    share: f32,
}

/// A lexeme of an own word: the place and the length of the key of its stem in `OwnWords::stems`,
/// and the number of its sample
#[derive(Clone)]
struct OwnLexeme {
    stem: u32,
    sample: u32,
    len: u8,
    /// The stem in the case of the word if it has a capital: `GitHub` is no `Github`
    cased: Option<Box<str>>,
}

/// A form of an own word of a key: the form of a table, and the share and the place of that form
/// among the analyses of the spelling of the sample
pub(super) struct OwnForm {
    entry: Entry,
    share: f32,
    place: u16,
    lexeme: u32,
}

/// A lexeme of an own word as `sample_forms` finds it: the stem of the word, the table and the stem
/// of the sample, and the forms of the table it takes with the numbers of their endings
struct OwnSpec {
    stem: String,
    cased: Option<String>,
    table: u16,
    like: String,
    forms: Vec<(u16, u32)>,
}

impl OwnWords {
    pub(super) fn is_empty(&self) -> bool {
        self.lexemes.is_empty()
    }

    /// The key of the stem of a lexeme
    fn stem(&self, lexeme: &OwnLexeme) -> &[u8] {
        let start = lexeme.stem as usize;
        self.stems
            .get(start..start + usize::from(lexeme.len))
            .unwrap_or_default()
    }

    /// The forms of the own words of the bytes of a key; a form of two lexemes of one table is
    /// given once, by the lexeme added first
    fn forms(&self, bytes: &[u8]) -> Vec<OwnForm> {
        let value = self.keys.get(bytes);
        if value.is_none() && self.pending.is_empty() {
            return Vec::new();
        }
        let single = value.map(|value| [value as u32]);
        let lexemes: &[u32] = match value {
            None => &[],
            Some(value) if value & GROUP == 0 => single.as_ref().map_or(&[], |single| single),
            Some(value) => {
                let at = (value & !GROUP) as usize;
                let len = self.groups.get(at).map_or(0, |&len| len as usize);
                self.groups.get(at + 1..at + 1 + len).unwrap_or_default()
            }
        };
        // The lexemes of the automaton were added before those that it has not yet
        let mut pending: Vec<u32> = Vec::new();
        if !self.pending.is_empty() {
            for len in 1..=bytes.len() {
                pending.extend(self.pending.get(&bytes[..len]).into_iter().flatten());
            }
            pending.sort_unstable();
        }
        let mut found: Vec<OwnForm> = Vec::new();
        for &number in lexemes.iter().chain(&pending) {
            let Some(lexeme) = self.lexemes.get(number as usize) else {
                continue;
            };
            let (Some(rest), Some(sample)) = (
                bytes.strip_prefix(self.stem(lexeme)),
                self.samples.get(lexeme.sample as usize),
            ) else {
                continue;
            };
            for form in sample.forms.iter() {
                if self
                    .endings
                    .get(form.ending as usize)
                    .map(|ending| &**ending)
                    != Some(rest)
                {
                    continue;
                }
                let entry = Entry {
                    table: sample.table,
                    form: form.form,
                };
                if !found.iter().any(|own| own.entry == entry) {
                    found.push(OwnForm {
                        entry,
                        share: form.share,
                        place: form.place,
                        lexeme: number,
                    });
                }
            }
        }
        found
    }

    /// Builds the automaton of the keys of the forms of all the lexemes
    fn index(&mut self) -> Result<(), Error> {
        // The keys in one buffer, each its length and its bytes, as their places and lexemes: a key
        // is a stem and an ending. The buffers are sized first, as they take the most memory
        let forms = |lexeme: &OwnLexeme| {
            let sample = self.samples.get(lexeme.sample as usize);
            (sample.into_iter().flat_map(|sample| sample.forms.iter()))
                .filter_map(|form| self.endings.get(form.ending as usize))
        };
        let (count, size) = (self.lexemes.iter()).fold((0, 0), |(count, size), lexeme| {
            forms(lexeme).fold((count, size), |(count, size), ending| {
                (count + 1, size + 1 + usize::from(lexeme.len) + ending.len())
            })
        });
        let too_many = || Error::Word("the own words have too many forms".into());
        if u32::try_from(size).is_err() {
            return Err(too_many());
        }
        let mut bytes = Vec::with_capacity(size);
        let mut keys: Vec<(u32, u32)> = Vec::with_capacity(count);
        for (number, lexeme) in self.lexemes.iter().enumerate() {
            for ending in forms(lexeme) {
                keys.push((bytes.len() as u32, number as u32));
                bytes.push(lexeme.len + ending.len() as u8);
                bytes.extend_from_slice(self.stem(lexeme));
                bytes.extend_from_slice(ending);
            }
        }
        let key = |&(start, _): &(u32, u32)| {
            let start = start as usize;
            &bytes[start + 1..start + 1 + usize::from(bytes[start])]
        };
        keys.sort_unstable_by(|a, b| key(a).cmp(key(b)).then(a.1.cmp(&b.1)));
        keys.dedup_by(|later, first| later.1 == first.1 && key(later) == key(first));
        let mut builder = MapBuilder::memory();
        let mut groups: Vec<u32> = Vec::new();
        for run in keys.chunk_by(|a, b| key(a) == key(b)) {
            let value = match run {
                [(_, lexeme)] => u64::from(*lexeme),
                _ => {
                    let at = groups.len() as u64;
                    groups.push(run.len() as u32);
                    groups.extend(run.iter().map(|&(_, lexeme)| lexeme));
                    GROUP | at
                }
            };
            (builder.insert(key(&run[0]), value))
                .map_err(|error| Error::Word(format!("the keys of own words: {error}")))?;
        }
        self.keys = builder.into_map();
        self.groups = groups;
        self.pending = HashMap::new();
        // The vectors grew by doubling: an analyzer keeps them as long as it lives
        self.endings.shrink_to_fit();
        self.samples.shrink_to_fit();
        self.stems.shrink_to_fit();
        self.lexemes.shrink_to_fit();
        self.groups.shrink_to_fit();
        Ok(())
    }
}

impl Dictionary {
    /// The dictionary with own words: a word takes the forms of the lexemes of its sample with its
    /// own stem (`doomspend` like `spend` gives `doomspends`, `doomspent`, `doomspending`) and
    /// analyses as a word of the dictionary. The word and the sample are taken as `analyze` takes a
    /// word, but the case of the sample chooses its lexemes if it has lexemes of both (`boomer` is
    /// not `Boomer`), and a word with a capital keeps its case in the lemma of every form and every
    /// case of the form (`GitHub` like `London` is the lemma of `github` too). A sample that is a
    /// lemma gives its lexemes of that lemma; the lexemes of one part of speech are all taken. A
    /// sample may be an own word added before. A dictionary with and without own words:
    /// `dictionary.clone().with_words(...)`, the copy shares the mapped file. Every call builds the
    /// lookup of all own words anew: many words are added in one call
    ///
    /// ```
    /// # #[cfg(feature = "bundled")] {
    /// use enmorph::Dictionary;
    ///
    /// let dictionary = Dictionary::bundled()?.with_words([("doomspend", ("spend", "VERB"))])?;
    /// assert_eq!(dictionary.analyze("doomspent")[0].lemma, "doomspend");
    /// # }
    /// # Ok::<(), enmorph::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Word`] if the sample is not in the dictionary, has lexemes of several parts of
    /// speech and none is given, has no lexemes of a given part of speech, the parts of speech
    /// given have an empty one between commas, the word does not inflect as the sample (the sample
    /// has another ending or the word has no stem), or the word is no token: it has a space or a
    /// control character
    pub fn with_words<'a, S: Into<Sample<'a>>>(
        mut self,
        words: impl IntoIterator<Item = (&'a str, S)>,
    ) -> Result<Self, Error> {
        // The endings, the samples and the lexemes known: words of one sample share them, and a
        // lexeme added again is not repeated
        let mut endings: HashMap<Box<[u8]>, u32> = (self.own_words.endings.iter())
            .enumerate()
            .map(|(number, ending)| (ending.clone(), number as u32))
            .collect();
        let mut samples: HashMap<(u16, Box<str>, Vec<u16>), u32> = (self.own_words.samples.iter())
            .enumerate()
            .map(|(number, sample)| {
                let forms = sample.forms.iter().map(|form| form.form).collect();
                ((sample.table, sample.stem.clone(), forms), number as u32)
            })
            .collect();
        let mut lexemes: HashSet<(Box<[u8]>, u32)> = (self.own_words.lexemes.iter())
            .map(|lexeme| (self.own_words.stem(lexeme).into(), lexeme.sample))
            .collect();
        for (word, sample) in words {
            let specs = self.sample_forms(word, sample.into())?;
            for spec in &specs {
                let forms: Vec<u16> = spec.forms.iter().map(|&(form, _)| form).collect();
                let id = (spec.table, Box::from(spec.like.as_str()), forms);
                let sample = match samples.get(&id) {
                    Some(&number) => number,
                    None => {
                        let shares = self.sample_form_shares(spec);
                        let own = Arc::make_mut(&mut self.own_words);
                        let forms = (shares.into_iter())
                            .map(|(form, ending, share, place)| {
                                let number = *endings.entry(ending).or_insert_with_key(|ending| {
                                    own.endings.push(ending.clone());
                                    (own.endings.len() - 1) as u32
                                });
                                SampleForm {
                                    form,
                                    place,
                                    ending: number,
                                    share,
                                }
                            })
                            .collect();
                        own.samples.push(SampleForms {
                            table: spec.table,
                            stem: id.1.clone(),
                            forms,
                        });
                        let number = (own.samples.len() - 1) as u32;
                        samples.insert(id, number);
                        number
                    }
                };
                // Letters that the dictionary has not take free bytes of the alphabet of the copy
                if !self.alphabet.extend(&spec.stem) {
                    return Err(Error::Word(format!(
                        "the word {word:?} has too many letters that the dictionary has not"
                    )));
                }
                let longest = (spec.forms.iter())
                    .filter_map(|&(_, suffix)| self.suffixes.get(suffix as usize))
                    .max_by_key(|ending| ending.chars().count())
                    .unwrap_or_default();
                let fits = (self.alphabet.input_key(&spec.stem))
                    .filter(|key| key.bytes().len() + longest.chars().count() <= MAX_KEY);
                let Some(key) = fits else {
                    return Err(Error::Word(format!(
                        "the word {:?} is longer than {MAX_KEY} letters",
                        format!("{}{longest}", spec.stem)
                    )));
                };
                if lexemes.insert((key.bytes().into(), sample)) {
                    let own = Arc::make_mut(&mut self.own_words);
                    let number = own.lexemes.len() as u32;
                    own.pending
                        .entry(key.bytes().into())
                        .or_default()
                        .push(number);
                    own.lexemes.push(OwnLexeme {
                        stem: own.stems.len() as u32,
                        sample,
                        len: key.bytes().len() as u8,
                        cased: spec.cased.as_deref().map(Box::from),
                    });
                    own.stems.extend_from_slice(key.bytes());
                }
            }
        }
        Arc::make_mut(&mut self.own_words).index()?;
        Ok(self)
    }

    /// The forms of a sample with the keys of their endings, and the shares and the places of the
    /// forms among the analyses of the spellings of the sample: in `walked` the past tense goes
    /// first
    fn sample_form_shares(&self, spec: &OwnSpec) -> Vec<(u16, Box<[u8]>, f32, u16)> {
        // The forms and the shares of the analyses of each spelling of the sample: forms of one
        // spelling share them
        let mut spelled: HashMap<String, Vec<(Option<Entry>, f64)>> = HashMap::new();
        let mut forms = Vec::with_capacity(spec.forms.len());
        for &(form, suffix) in &spec.forms {
            let Some((ending, key)) = (self.suffixes.get(suffix as usize))
                .and_then(|ending| Some((ending, self.alphabet.input_key(ending)?)))
            else {
                continue;
            };
            let like = format!("{}{ending}", spec.like);
            let analyses = (spelled.entry(like)).or_insert_with_key(|like| {
                (self.found(like).into_iter())
                    .map(|analysis| (analysis.entry, analysis.prob))
                    .collect()
            });
            let entry = Entry {
                table: spec.table,
                form,
            };
            let (share, place) = (analyses.iter().enumerate())
                .find(|(_, (found, _))| *found == Some(entry))
                .map_or(
                    (1.0 / analyses.len().max(1) as f64, analyses.len()),
                    |(at, &(_, prob))| (prob, at),
                );
            let place = u16::try_from(place).unwrap_or(u16::MAX);
            forms.push((form, key.bytes().into(), share as f32, place));
        }
        forms
    }

    /// Lexemes of the word `word` like the sample: the stem of the word, the table and the stem of
    /// the sample, and the forms of the table with their endings, without the forms of the lemma
    /// only, the old forms and the variants: those are spellings of the sample (`learnt` of
    /// `learned`), but for a variant that is the sample or has features that no main form has
    fn sample_forms(&self, word: &str, sample: Sample<'_>) -> Result<Vec<OwnSpec>, Error> {
        let normal = |text: &str| normalized(text).to_lowercase();
        let spelled = normalized(word).into_owned();
        let (word, like) = (normal(word), normal(sample.word));
        let capital = |text: &str| text.chars().any(char::is_uppercase);
        let capital_sample = capital(&normalized(sample.word));
        if word.is_empty() || word.chars().any(|c| c.is_whitespace() || c.is_control()) {
            return Err(Error::Word(format!(
                "the own word {word:?} is empty or has a space or a control character: no token \
                 of a text is such"
            )));
        }
        let pos = |analysis: &Analysis| self.ud.get(analysis.ud).map_or("", |tag| tag.pos());
        let mut analyses: Vec<Analysis> = (self.found(&like).into_iter())
            .filter(|analysis| analysis.entry.is_some())
            .collect();
        if analyses.is_empty() {
            return Err(Error::Word(format!(
                "the sample {like:?} is not in the dictionary"
            )));
        }
        let mut found: Vec<&str> = analyses.iter().map(pos).collect();
        found.sort_unstable();
        found.dedup();
        // An empty part of speech is none, as an empty column of a file of the command
        let given = sample.pos.filter(|pos| !pos.trim().is_empty());
        if let Some(text) = given {
            let wanted: Vec<&str> = text.split(',').map(str::trim).collect();
            if wanted.contains(&"") {
                return Err(Error::Word(format!(
                    "the parts of speech {text:?} of the sample {like:?} have an empty one: \
                     separate them by single commas"
                )));
            }
            if let Some(missing) = wanted.iter().find(|wanted| !found.contains(wanted)) {
                return Err(Error::Word(format!(
                    "the sample {like:?} has no lexemes of {missing}, only of {}",
                    found.join(", ")
                )));
            }
            analyses.retain(|analysis| wanted.contains(&pos(analysis)));
        }
        // The lexemes that pass `test` if any do; of several parts of speech given, within each
        let prefer = |analyses: &mut Vec<Analysis>, test: &dyn Fn(&Analysis) -> bool| {
            if given.is_some() {
                let passed: Vec<&str> = analyses.iter().filter(|a| test(a)).map(pos).collect();
                analyses.retain(|analysis| test(analysis) || !passed.contains(&pos(analysis)));
            } else if analyses.iter().any(test) {
                analyses.retain(test);
            }
        };
        // The case of the sample chooses: `boomer` is not `Boomer`, while `england` is `England`
        prefer(&mut analyses, &|analysis| {
            capital(&analysis.lemma) == capital_sample
        });
        // A sample that is a lemma gives its lexemes of that lemma: `left` of `leave` is no sample
        // of an adjective
        prefer(&mut analyses, &|analysis| {
            analysis.lemma.to_lowercase() == like
        });
        if given.is_none() {
            let mut kept: Vec<&str> = analyses.iter().map(pos).collect();
            kept.sort_unstable();
            kept.dedup();
            if kept.len() > 1 {
                return Err(Error::Word(format!(
                    "the sample {like:?} has lexemes of several parts of speech ({}): give the \
                     part of speech",
                    kept.join(", ")
                )));
            }
        }
        let mut specs: Vec<OwnSpec> = Vec::new();
        // The endings of the sample that the word needs, for the error
        let mut endings: Vec<&str> = Vec::new();
        for analysis in &analyses {
            let Some(entry) = analysis.entry else {
                continue;
            };
            let Some(sample_lexeme) = self.lexeme(entry, &analysis.word) else {
                continue;
            };
            if let Some(ending) = analysis.word.strip_prefix(sample_lexeme.stem)
                && !endings.contains(&ending)
            {
                endings.push(ending);
            }
            let Some(lexeme) = self
                .lexeme(entry, &word)
                .filter(|lexeme| !lexeme.stem.is_empty())
            else {
                continue;
            };
            if (specs.iter()).any(|spec| spec.table == entry.table && spec.stem == lexeme.stem) {
                continue;
            }
            let cells = lexeme.cells;
            let forms: Vec<(u16, u32)> = (0..cells.len())
                .filter(|&form| in_use(&self.ud, cells, form, usize::from(entry.form)))
                .filter_map(|form| Some((form as u16, *lexeme.paradigm.get(form)?)))
                .filter(|&(_, suffix)| self.suffixes.get(suffix as usize).is_some())
                .collect();
            if !forms.is_empty() {
                // The stem in the case of the word, if lower case gives the same letters
                let length = lexeme.stem.chars().count();
                let cased: String = spelled.chars().take(length).collect();
                let cased =
                    (cased != lexeme.stem && cased.to_lowercase() == lexeme.stem).then_some(cased);
                specs.push(OwnSpec {
                    stem: lexeme.stem.to_owned(),
                    cased,
                    table: entry.table,
                    like: sample_lexeme.stem.to_owned(),
                    forms,
                });
            }
        }
        if specs.is_empty() {
            let endings: Vec<String> = endings.iter().map(|ending| format!("{ending:?}")).collect();
            return Err(Error::Word(format!(
                "{word:?} does not inflect as {like:?}: the word needs the ending {} of the sample \
                 and a stem before it; a sample is a word of the same part of speech with the same \
                 ending",
                endings.join(" or ")
            )));
        }
        Ok(specs)
    }

    /// The analyses of a word with its own words: those of the own words take the order and the
    /// shares of the sample; together they take the mean share of the analyses of the dictionary
    /// each and go after them on equal shares; one that the dictionary has is not repeated
    pub(super) fn with_own(&self, word: &str, mut analyses: Vec<Analysis>) -> Vec<Analysis> {
        if self.own_words.is_empty() {
            return analyses;
        }
        let Some(key) = self.alphabet.input_key(word) else {
            return analyses;
        };
        let mut forms = self.own_words.forms(key.bytes());
        if forms.is_empty() {
            return analyses;
        }
        forms.sort_by_key(|own| own.place);
        let total: f64 = forms.iter().map(|own| f64::from(own.share)).sum();
        let scale = forms.len() as f64 / analyses.len().max(1) as f64;
        let known = analyses.len();
        let spelling = self.alphabet.decode(key.bytes());
        for own in forms {
            let share = if total > 0.0 {
                f64::from(own.share) / total * scale
            } else {
                scale
            };
            let Some(mut analysis) = self.analysis(spelling.clone(), own.entry, share) else {
                continue;
            };
            let cased = (self.own_words.lexemes.get(own.lexeme as usize))
                .and_then(|lexeme| lexeme.cased.as_deref());
            if let Some(cased) = cased {
                let rest: String = (analysis.lemma.to_lowercase().chars())
                    .skip(cased.chars().count())
                    .collect();
                analysis.lemma = format!("{cased}{rest}");
            }
            let same = |other: &Analysis| {
                other.word == analysis.word
                    && other.lemma == analysis.lemma
                    && other.ud == analysis.ud
            };
            if analyses[..known].iter().any(same) {
                continue;
            }
            // Lexemes of a sample in several cases are one with the case of the word
            match analyses[known..].iter_mut().find(|other| same(other)) {
                Some(other) => other.prob += analysis.prob,
                None => analyses.push(analysis),
            }
        }
        let sum: f64 = analyses.iter().map(|analysis| analysis.prob).sum();
        if sum > 0.0 {
            for analysis in &mut analyses {
                analysis.prob /= sum;
            }
        }
        analyses.sort_by(|a, b| b.prob.total_cmp(&a.prob));
        analyses
    }

    /// Whether a form of a table is a form of its lexeme for `forms` and `inflect`: no lemma only;
    /// of the lexeme of an own word, a variant only if the dictionary or the own words have it, as
    /// an own word takes no spellings of its sample; of a guessed word, its forms in use
    pub(super) fn takes_form(&self, lexeme: &Lexeme<'_>, form: usize, taken: Taken) -> bool {
        let cell = lexeme.cells[form];
        let own = match taken {
            _ if cell & LEMMA_ONLY != 0 => return false,
            Taken::All => return true,
            Taken::Guess(kept) => {
                return form == kept || in_use(&self.ud, lexeme.cells, form, kept);
            }
            Taken::Own => cell & VARIANT != 0,
        };
        if !own {
            return true;
        }
        let entry = Entry {
            table: lexeme.table,
            form: form as u16,
        };
        lexeme.spell(&self.suffixes, form).is_some_and(|spelling| {
            self.in_automaton(&spelling, entry) || self.in_own_words(&spelling, entry)
        })
    }

    /// Which forms of its table the lexeme of an analysis takes
    pub(super) fn taken(&self, analysis: &Analysis) -> Taken {
        match (analysis.source, analysis.entry) {
            (super::Source::Guess, Some(entry)) => Taken::Guess(usize::from(entry.form)),
            _ if self.is_own_analysis(analysis) => Taken::Own,
            _ => Taken::All,
        }
    }

    /// Whether an analysis of the dictionary is of an own word: its form is no record of the
    /// automaton but one of the own words
    fn is_own_analysis(&self, analysis: &Analysis) -> bool {
        if self.own_words.is_empty() || analysis.source != super::Source::Dictionary {
            return false;
        }
        let Some(entry) = analysis.entry else {
            return false;
        };
        !self.in_automaton(&analysis.word, entry) && self.in_own_words(&analysis.word, entry)
    }

    /// Whether the automaton has the form `entry` spelled as `spelling`
    fn in_automaton(&self, spelling: &str, entry: Entry) -> bool {
        let packed = (u32::from(entry.table) << 16) | u32::from(entry.form);
        self.lookup(spelling).is_some_and(|(_, offset)| {
            analyses_at(self.records(), offset)
                .is_some_and(|(records, _)| records.contains(&packed))
        })
    }

    /// Whether the own words have the form `entry` spelled as `spelling`
    fn in_own_words(&self, spelling: &str, entry: Entry) -> bool {
        (self.alphabet.input_key(spelling)).is_some_and(|key| {
            (self.own_words.forms(key.bytes()).iter()).any(|own| own.entry == entry)
        })
    }

    /// Whether an own word is spelled as `word`
    pub(super) fn is_own(&self, word: &str) -> bool {
        !self.own_words.is_empty()
            && (self.alphabet.input_key(word))
                .is_some_and(|key| !self.own_words.forms(key.bytes()).is_empty())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Source;
    use crate::builder::Builder;

    const THIRD: &str = "Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin";
    const PAST: &str = "Mood=Ind|Tense=Past|VerbForm=Fin";
    const PARTICIPLE: &str = "Tense=Past|VerbForm=Part";

    fn dictionary() -> Dictionary {
        let mut builder = Builder::new();
        builder.meta("{}");
        let forms = [
            ("blog", "VERB", "blog", "VerbForm=Inf"),
            ("blog", "VERB", "blogs", THIRD),
            ("blog", "VERB", "blogged", PAST),
            ("blog", "NOUN", "blog", "Number=Sing"),
            ("blog", "NOUN", "blogs", "Number=Plur"),
            ("round", "ADJ", "round", "Degree=Pos"),
            ("round", "ADJ", "rounder", "Degree=Cmp"),
            ("round", "NOUN", "round", "Number=Sing"),
            ("round", "NOUN", "rounds", "Number=Plur"),
            ("house", "NOUN", "house", "Number=Sing"),
            ("house", "NOUN", "houses", "Number=Plur"),
            ("boomer", "NOUN", "boomer", "Number=Sing"),
            ("boomer", "NOUN", "boomers", "Number=Plur"),
            ("Boomer", "PROPN", "boomer", "Number=Sing"),
            ("Boomer", "NOUN", "boomer", "Number=Sing"),
            ("Boomer", "NOUN", "boomers", "Number=Plur"),
            ("mouse", "NOUN", "mouse", "Number=Sing"),
            ("mouse", "NOUN", "mice", "Number=Plur"),
            ("England", "PROPN", "england", "Number=Sing"),
        ];
        for (lemma, pos, form, feats) in forms {
            builder.add_form(lemma, pos, form, feats).unwrap();
        }
        Dictionary::from_bytes(&builder.build().unwrap()).unwrap()
    }

    fn first(dictionary: &Dictionary, word: &str) -> (String, String) {
        let analysis = dictionary.analyze(word).remove(0);
        (analysis.word, analysis.lemma)
    }

    fn words(analyses: Vec<Analysis>) -> Vec<String> {
        analyses.into_iter().map(|analysis| analysis.word).collect()
    }

    #[test]
    fn an_own_word_inflects_as_its_sample() {
        let base = dictionary();
        let dictionary = base
            .clone()
            .with_words([("vlog", ("blog", "VERB"))])
            .unwrap();
        assert_eq!(
            first(&dictionary, "vlogged"),
            ("vlogged".into(), "vlog".into())
        );
        assert_eq!(first(&dictionary, "VLOGS"), ("vlogs".into(), "vlog".into()));
        let analysis = dictionary.analyze("vlogs").remove(0);
        assert_eq!(analysis.source, Source::Dictionary);
        assert_eq!(
            words(dictionary.forms(&analysis)),
            ["vlog", "vlogs", "vlogged"]
        );
        let past = dictionary.inflect(&analysis, &[("Tense", "Past")]).unwrap();
        assert_eq!(past.word, "vlogged");
        assert!(dictionary.is_known("Vlogged"));
        // The copy without own words does not know them
        assert!(!base.is_known("vlogged"));
        assert!((base.analyze("vlogged").iter()).all(|a| a.source != Source::Dictionary));
        // The stem of the sample is its own: `louse` like `mouse` is `lice`
        let louse = base.clone().with_words([("louse", "mouse")]).unwrap();
        assert_eq!(first(&louse, "lice"), ("lice".into(), "louse".into()));
        // A name keeps the case of its sample
        let dictionary = base.with_words([("zorkland", "England")]).unwrap();
        assert_eq!(first(&dictionary, "zorkland").1, "Zorkland");
    }

    #[test]
    fn the_case_of_the_sample_chooses_its_lexemes() {
        let base = dictionary();
        let lemmas = |dictionary: &Dictionary, word: &str| -> Vec<(String, String)> {
            let analyses = dictionary.analyze(word).into_iter();
            let lemma = |analysis: Analysis| {
                let pos = dictionary
                    .ud_tags()
                    .nth(usize::from(analysis.ud))
                    .unwrap()
                    .pos();
                (analysis.lemma, pos.to_owned())
            };
            analyses.map(lemma).collect()
        };
        // A lowercase sample is the noun, not the name or the noun with a capital
        let own = base.clone().with_words([("zoomer", "boomer")]).unwrap();
        assert_eq!(lemmas(&own, "zoomers"), [("zoomer".into(), "NOUN".into())]);
        let own = base
            .clone()
            .with_words([("zoomer", ("boomer", "NOUN"))])
            .unwrap();
        assert_eq!(lemmas(&own, "zoomers"), [("zoomer".into(), "NOUN".into())]);
        // A part of speech of the capital only is taken with it
        let own = base
            .clone()
            .with_words([("zoomer", ("boomer", "NOUN,PROPN"))])
            .unwrap();
        let mut found = lemmas(&own, "zoomer");
        found.sort();
        assert_eq!(
            found,
            [
                ("Zoomer".into(), "PROPN".into()),
                ("zoomer".into(), "NOUN".into())
            ]
        );
        // A sample with a capital is the word with a capital
        let error = base.clone().with_words([("zoomer", "Boomer")]).unwrap_err();
        assert!(error.to_string().contains("(NOUN, PROPN)"), "{error}");
        let own = base.with_words([("zoomer", ("Boomer", "NOUN"))]).unwrap();
        assert_eq!(lemmas(&own, "zoomers"), [("Zoomer".into(), "NOUN".into())]);
    }

    #[test]
    fn an_own_word_with_letters_out_of_the_dictionary() {
        let dictionary = dictionary()
            .with_words([("qvlog", ("blog", "VERB"))])
            .unwrap();
        assert_eq!(
            first(&dictionary, "qvlogged"),
            ("qvlogged".into(), "qvlog".into())
        );
        // A sample may be an own word, also of the same call
        let dictionary = dictionary.with_words([("zqvlog", "qvlog")]).unwrap();
        assert_eq!(
            first(&dictionary, "zqvlogs"),
            ("zqvlogs".into(), "zqvlog".into())
        );
        let together = (super::tests::dictionary())
            .with_words([
                ("qvlog", Sample::from(("blog", "VERB"))),
                ("zqvlog", Sample::from("qvlog")),
            ])
            .unwrap();
        assert_eq!(
            first(&together, "zqvlogged"),
            ("zqvlogged".into(), "zqvlog".into())
        );
    }

    #[test]
    fn an_own_word_next_to_a_word_of_the_dictionary() {
        let dictionary = dictionary()
            .with_words([("house", ("round", "ADJ"))])
            .unwrap();
        let analyses = dictionary.analyze("house");
        assert_eq!(analyses.len(), 2);
        assert_eq!(dictionary.ud_tag(analyses[0].ud).unwrap().pos(), "NOUN");
        assert_eq!(analyses[0].prob, analyses[1].prob);
        // The same analysis is not repeated
        let again = dictionary
            .with_words([("house", ("round", "ADJ"))])
            .unwrap();
        assert_eq!(again.analyze("house").len(), 2);
    }

    #[test]
    fn an_own_word_follows_the_order_of_its_sample_and_takes_no_spellings_of_it() {
        let mut builder = Builder::new();
        builder.meta("{}");
        let forms = [
            ("walk", "VERB", "walk", "VerbForm=Inf"),
            ("walk", "VERB", "walked", PAST),
            ("walk", "VERB", "walked", PARTICIPLE),
            ("learn", "VERB", "learn", "VerbForm=Inf"),
            ("learn", "VERB", "learned", PAST),
            ("learn", "VERB", "learnt", PAST),
            ("learn", "VERB", "learned", PARTICIPLE),
            ("learn", "VERB", "learnt", PARTICIPLE),
            ("learn", "VERB", "lernt", PAST),
        ];
        for (lemma, pos, form, feats) in forms {
            builder.add_form(lemma, pos, form, feats).unwrap();
        }
        for feats in [PAST, PARTICIPLE] {
            builder
                .mark_variant("learn", "VERB", "learnt", feats)
                .unwrap();
        }
        builder.mark_old("learn", "VERB", "lernt", PAST).unwrap();
        // The sample has the past tense first
        builder
            .place("walk", "VERB", "walked", PAST, 0, Some(0.8))
            .unwrap();
        builder
            .place("walk", "VERB", "walked", PARTICIPLE, 1, Some(0.2))
            .unwrap();
        let dictionary = Dictionary::from_bytes(&builder.build().unwrap()).unwrap();
        let dictionary = dictionary
            .with_words([("zalk", "walk"), ("zearn", "learn")])
            .unwrap();
        let analyses = dictionary.analyze("zalked");
        let tag = |analysis: &Analysis| dictionary.ud_tag(analysis.ud).unwrap();
        assert_eq!(tag(&analyses[0]).feat("VerbForm"), Some("Fin"));
        assert!(
            (analyses[0].prob - 0.8).abs() < 1e-6,
            "{}",
            analyses[0].prob
        );
        // A word takes no other or old spellings of its sample: as words, forms and in inflection
        for word in ["zearnt", "zernt"] {
            assert!((dictionary.analyze(word).iter()).all(|a| a.source != Source::Dictionary));
        }
        let zearned = dictionary.analyze("zearned").remove(0);
        assert_eq!(
            words(dictionary.forms(&zearned)),
            ["zearn", "zearned", "zearned"]
        );
        let infinitive = dictionary
            .inflect(&zearned, &[("VerbForm", "Inf")])
            .unwrap();
        assert_eq!(infinitive.word, "zearn");
        // The spellings of the sample itself stay
        let learn = dictionary.analyze("learn").remove(0);
        assert_eq!(dictionary.forms(&learn).len(), 5);
        // An old form of another start does not shorten the stem of the sample
        let own = dictionary.with_words([("blorf", "learn")]).unwrap();
        assert_eq!(own.analyze("blorfed")[0].lemma, "blorf");
    }

    #[test]
    fn a_variant_that_is_the_sample_or_alone_in_its_features() {
        let mut builder = Builder::new();
        builder.meta("{}");
        let forms = [
            ("octopus", "NOUN", "octopus", "Number=Sing"),
            ("octopus", "NOUN", "octopi", "Number=Plur"),
            ("color", "NOUN", "color", "Number=Sing"),
            ("color", "NOUN", "colour", "Number=Sing"),
            ("color", "NOUN", "colors", "Number=Plur"),
            ("want", "VERB", "want", "VerbForm=Inf"),
            ("want", "VERB", "wan", "Abbr=Yes|VerbForm=Inf"),
        ];
        for (lemma, pos, form, feats) in forms {
            builder.add_form(lemma, pos, form, feats).unwrap();
        }
        builder
            .mark_variant("octopus", "NOUN", "octopi", "Number=Plur")
            .unwrap();
        builder
            .mark_variant("want", "VERB", "wan", "Abbr=Yes|VerbForm=Inf")
            .unwrap();
        builder
            .mark_variant("color", "NOUN", "colour", "Number=Sing")
            .unwrap();
        let dictionary = Dictionary::from_bytes(&builder.build().unwrap()).unwrap();
        let own = (dictionary.clone())
            .with_words([("zoctopus", "octopus"), ("zcolour", "colour")])
            .unwrap();
        for word in ["zoctopi", "zcolour", "zcolors"] {
            assert!(
                (own.analyze(word).iter()).any(|a| a.source == Source::Dictionary),
                "{word}"
            );
        }
        // A variant beside a main form of its features stays out: `zcolor` is no form of `zcolour`
        // unless the word is given so
        assert!((own.analyze("zcolor").iter()).any(|a| a.source == Source::Dictionary));
        let own = dictionary.with_words([("zcolor", "color")]).unwrap();
        assert!((own.analyze("zcolour").iter()).all(|a| a.source != Source::Dictionary));
        assert_eq!(
            words(own.forms(&own.analyze("zcolor")[0])),
            ["zcolor", "zcolors"]
        );
        // An abbreviation is no form of another word
        let own = own.with_words([("blorfant", "want")]).unwrap();
        assert_eq!(words(own.forms(&own.analyze("blorfant")[0])), ["blorfant"]);
        assert!(own.analyze_at("blorfan", false).is_empty());
    }

    #[test]
    fn samples_of_several_parts_of_speech() {
        let dictionary = dictionary();
        let both = (dictionary.clone())
            .with_words([("zound", ("round", "ADJ,NOUN"))])
            .unwrap();
        let mut found: Vec<String> = (both.analyze("zound").into_iter())
            .map(|analysis| both.ud_tag(analysis.ud).unwrap().pos().to_owned())
            .collect();
        found.sort();
        assert_eq!(found, ["ADJ", "NOUN"]);
        assert_eq!(first(&both, "zounder"), ("zounder".into(), "zound".into()));
    }

    #[test]
    fn wrong_own_words() {
        let dictionary = dictionary();
        for (word, sample, wanted) in [
            ("vlog", Sample::from("qzx"), "not in the dictionary"),
            ("vlog", Sample::from("blog"), "several parts of speech"),
            (
                "zound",
                Sample::from(("round", "VERB")),
                "no lexemes of VERB",
            ),
            (
                "zound",
                Sample::from(("round", "NOUN,VERB")),
                "no lexemes of VERB",
            ),
            ("vlog", Sample::from("mouse"), "needs the ending \"ouse\""),
            ("ouse", Sample::from("mouse"), "does not inflect"),
            ("v log", Sample::from(("blog", "VERB")), "no token"),
            ("", Sample::from(("blog", "VERB")), "no token"),
            (
                "zound",
                Sample::from(("round", "NOUN,")),
                "have an empty one",
            ),
        ] {
            let Err(error) = dictionary.clone().with_words([(word, sample)]) else {
                panic!("{word:?} like {sample:?} is no error");
            };
            assert!(matches!(error, Error::Word(_)), "{error}");
            assert!(error.to_string().contains(wanted), "{error}");
        }
        // An empty part of speech is none
        let zouse = dictionary.with_words([("zouse", ("house", " "))]).unwrap();
        assert_eq!(first(&zouse, "zouses"), ("zouses".into(), "zouse".into()));
    }
}
