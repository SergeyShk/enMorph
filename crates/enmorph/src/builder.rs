use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use fst::MapBuilder;

use crate::Error;
use crate::alphabet::{Alphabet, MAX_KEY};
use crate::dictionary::cased;
use crate::format::{
    self, CAPITAL, HAS_PROBABILITIES, LEMMA_ONLY, MAX_ENDING, MAX_LIST, MIN_ENDING_COUNT, OLD,
    PROBABILITY_SCALE, Sections, UPPER, VARIANT,
};

/// Parts of speech whose forms guess unknown words: the closed classes are in the dictionary
const GUESSED: [&str; 4] = ["NOUN", "ADJ", "VERB", "ADV"];
/// A table of fewer lexemes is more an exception than a sample for guessing
const MIN_TABLE_LEXEMES: usize = 3;
/// How many of the most frequent forms of tables an ending keeps for guessing: the paradigm model
/// chooses among them, guessing without it takes the first of them
const MAX_GUESSES: usize = 30;

/// Names of the features of Universal Dependencies: the universal ones and those of English EWT
const UD_FEATURES: [&str; 29] = [
    "Abbr",
    "Animacy",
    "Aspect",
    "Case",
    "Clusivity",
    "Definite",
    "Degree",
    "Deixis",
    "DeixisRef",
    "Evident",
    "ExtPos",
    "Foreign",
    "Gender",
    "Mood",
    "NounClass",
    "NumForm",
    "NumType",
    "Number",
    "Person",
    "Polarity",
    "Polite",
    "Poss",
    "PronType",
    "Reflex",
    "Style",
    "Tense",
    "Typo",
    "VerbForm",
    "Voice",
];

/// Builder of a dictionary from the forms of lexemes
///
/// A lexeme is the forms of one lemma and part of speech. The longest common start of its forms in
/// use is its stem and the rest are the suffixes of a paradigm; lexemes with one paradigm and the
/// same tags share an inflection table. An old form of another start has a table of its own with
/// the lemma (`ywalked` of `walk`). The forms of a table go in the order of the paradigm: the lemma, then
/// the main forms by their features (`VerbForm`, `Mood`, `Tense`, `Number`, `Person`...), then the
/// variants in the same order. A lemma with capitals (`American`, `NASA`) is its form in lower
/// case with a flag, so its table shares the paradigm of other words. An analysis of a word form
/// refers to a table and a form. The result depends only on the added forms, not on their order
#[derive(Default)]
pub struct Builder {
    meta: String,
    /// Forms of a lexeme: the form and its normalized features, and what is known of it
    lexemes: BTreeMap<(String, String), BTreeMap<(String, String), Form>>,
    /// How often texts have a part of speech with normalized features
    tag_frequencies: HashMap<(String, String), u32>,
    /// Weights of the paradigm model; empty without a model
    paradigm_model: Vec<u8>,
    /// Weights of the context model; empty without a model
    context: Vec<u8>,
}

/// Place of an analysis in the list of its word form
#[derive(Clone, Copy, Default)]
struct Place {
    number: u32,
    probability: Option<u32>,
}

/// An added form: its place among the analyses of its word, its kind (`VARIANT`, `OLD`), how often
/// texts have it and its place in the table of its source
#[derive(Clone, Default)]
struct Form {
    place: Place,
    kind: u32,
    count: u32,
    rank: Option<u32>,
}

/// A form of a lexeme in its table: its word, features and UD tag, its flags, count and rank
struct Row<'a> {
    word: &'a str,
    feats: &'a str,
    ud: u16,
    place: Place,
    flags: u32,
    count: u32,
    rank: Option<u32>,
}

impl<'a> Row<'a> {
    /// Place in a table: the main forms before the variants, then by the features; forms of equal
    /// features by their place in the table of the source, then in the order of letters
    fn order(
        &self,
    ) -> (
        u32,
        ([usize; FEATURE_ORDER.len()], &'a str),
        Reverse<bool>,
        u32,
        &'a str,
    ) {
        (
            self.flags,
            paradigm_key(self.feats),
            Reverse(self.rank.is_some()),
            self.rank.unwrap_or(0),
            self.word,
        )
    }

    /// Whether two rows are one cell of a table: the same features and kind
    fn same_cell(&self, other: &Row) -> bool {
        self.flags == other.flags && self.feats == other.feats
    }
}

/// Whether a form that texts have `more` times is more frequent than one they have `less` times
/// beyond chance: by more than twice the square root of their sum, as 30 against 2, while 3 against
/// 1 is no difference
fn more_frequent(more: u32, less: u32) -> bool {
    let (more, less) = (f64::from(more), f64::from(less));
    more - less > 2.0 * (more + less).sqrt()
}

/// Puts first in every cell of a table the form that texts have more often than every other form
/// of the cell beyond chance. A form counts in all the cells of its slot, as texts split the
/// counts of a cell by person, number and voice: `stuck` once in each is `stuck` thrice
fn frequent_first(rows: &mut [Row], pos: &str) {
    let counts: Vec<u32> = rows
        .iter()
        .map(|row| {
            let own = slot(pos, row.feats);
            (rows.iter())
                .filter(|other| other.word == row.word && slot(pos, other.feats) == own)
                .fold(0, |sum: u32, other| sum.saturating_add(other.count))
        })
        .collect();
    for (row, count) in rows.iter_mut().zip(counts) {
        row.count = count;
    }
    let mut start = 0;
    while start < rows.len() {
        let end = start
            + rows[start..]
                .iter()
                .take_while(|row| row.same_cell(&rows[start]))
                .count();
        let cell = &mut rows[start..end];
        if let Some(best) = (0..cell.len()).max_by_key(|&at| (cell[at].count, Reverse(at))) {
            let others = (0..cell.len()).filter(|&at| at != best);
            if others
                .clone()
                .all(|at| more_frequent(cell[best].count, cell[at].count))
            {
                cell[..=best].rotate_right(1);
            }
        }
        start = end;
    }
}

/// Slot of a form in its paradigm: the verb form, tense and mood of a verb, the number of a noun or
/// a name, the degree of an adjective or an adverb, all the features of another word
fn slot<'a>(pos: &str, feats: &'a str) -> [Option<&'a str>; 3] {
    let names: &[&str] = match pos {
        "VERB" | "AUX" => &["VerbForm", "Tense", "Mood"],
        "NOUN" | "PROPN" => &["Number"],
        "ADJ" | "ADV" => &["Degree"],
        _ => return [Some(feats), None, None],
    };
    let mut slot = [None; 3];
    for (value, name) in slot.iter_mut().zip(names) {
        *value = feature(feats, name);
    }
    slot
}

/// Value of the feature `name` in features in CoNLL-U notation
fn feature<'a>(feats: &'a str, name: &str) -> Option<&'a str> {
    (feats.split('|')).find_map(|feat| feat.strip_prefix(name)?.strip_prefix('='))
}

/// Order of the values of features in a paradigm: a form without a feature goes first, an unknown
/// value after the known ones
const FEATURE_ORDER: [(&str, &[&str]); 8] = [
    ("VerbForm", &["Inf", "Ger", "Part", "Fin"]),
    ("Mood", &["Ind", "Sub", "Imp"]),
    ("Tense", &["Pres", "Past"]),
    ("Number", &["Sing", "Plur"]),
    ("Person", &["1", "2", "3"]),
    ("Gender", &["Masc", "Fem", "Neut"]),
    ("Case", &["Nom", "Acc"]),
    ("Reflex", &["Yes"]),
];

/// An analysis of a word form: `(table << 16) | form` and its place
struct Listed {
    record: u32,
    place: Place,
}

impl Builder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Description of the source of the dictionary, kept in the file as it is
    pub fn meta(&mut self, meta: impl Into<String>) -> &mut Self {
        self.meta = meta.into();
        self
    }

    /// Adds a form of a lexeme: the form is in lower case and the lemma in the case of its entry
    /// (`American`, `I`), `feats` in CoNLL-U notation in any order (`Number=Sing|Person=3`, an
    /// empty string for none) with the names of the features of Universal Dependencies; the same
    /// form is added once
    pub fn add_form(
        &mut self,
        lemma: &str,
        pos: &str,
        form: &str,
        feats: &str,
    ) -> Result<(), Error> {
        for word in [lemma, form] {
            if word.is_empty() || word.contains(['\0', '\t', '\n']) {
                return Err(Error::Build(format!("wrong word {word:?}")));
            }
        }
        if form.chars().flat_map(char::to_lowercase).ne(form.chars()) {
            return Err(Error::Build(format!("form {form:?} is not in lower case")));
        }
        if pos.is_empty() || pos.contains(['\t', '\n']) {
            return Err(Error::Build(format!("wrong part of speech {pos:?}")));
        }
        let feats = normalized(feats)?;
        self.lexemes
            .entry((lemma.to_owned(), pos.to_owned()))
            .or_default()
            .entry((form.to_owned(), feats))
            .or_default();
        Ok(())
    }

    /// Sets the place of an added form among the analyses of its word: lower places go first, and
    /// equal places stay in the order of lexemes. A list with a probability keeps them for all its
    /// analyses; the others have zero
    pub fn place(
        &mut self,
        lemma: &str,
        pos: &str,
        form: &str,
        feats: &str,
        number: u32,
        probability: Option<f64>,
    ) -> Result<(), Error> {
        let feats = normalized(feats)?;
        let place = &mut self.form(lemma, pos, form, feats)?.place;
        *place = Place {
            number,
            probability: probability
                .map(|value| {
                    if (0.0..=1.0).contains(&value) {
                        // An analysis that exists is never impossible
                        Ok(((value * f64::from(PROBABILITY_SCALE)).round() as u32).max(1))
                    } else {
                        Err(Error::Build(format!(
                            "wrong probability {value} of form {form:?}"
                        )))
                    }
                })
                .transpose()?,
        };
        Ok(())
    }

    /// Marks an added form as another spelling of a form with the same features: `travelled` of
    /// `traveled`. The analyses of the form stay the same, and the table puts it after the main
    /// forms
    pub fn mark_variant(
        &mut self,
        lemma: &str,
        pos: &str,
        form: &str,
        feats: &str,
    ) -> Result<(), Error> {
        let feats = normalized(feats)?;
        self.form(lemma, pos, form, feats)?.kind = VARIANT;
        Ok(())
    }

    /// Marks an added form as an archaic, obsolete or nonstandard variant of a form with the same
    /// features: `spake` of `spoke`. The analyses of the form stay the same, and the table puts it
    /// after the other variants
    pub fn mark_old(
        &mut self,
        lemma: &str,
        pos: &str,
        form: &str,
        feats: &str,
    ) -> Result<(), Error> {
        let feats = normalized(feats)?;
        self.form(lemma, pos, form, feats)?.kind = VARIANT | OLD;
        Ok(())
    }

    /// Sets how often texts have an added form with its lemma and features: of the forms of a
    /// lexeme with the same features one that texts have more often than the others beyond chance,
    /// counted in all the cells of its slot (the persons of a past tense), goes first
    pub fn set_count(
        &mut self,
        lemma: &str,
        pos: &str,
        form: &str,
        feats: &str,
        count: u32,
    ) -> Result<(), Error> {
        let feats = normalized(feats)?;
        self.form(lemma, pos, form, feats)?.count = count;
        Ok(())
    }

    /// Sets the place of an added form in the table of its source: of the forms of a lexeme with
    /// the same features that texts do not tell apart, the one with the lower place goes first, and
    /// a form with a place before a form without one; the others go in the order of letters
    pub fn set_rank(
        &mut self,
        lemma: &str,
        pos: &str,
        form: &str,
        feats: &str,
        rank: u32,
    ) -> Result<(), Error> {
        let feats = normalized(feats)?;
        self.form(lemma, pos, form, feats)?.rank = Some(rank);
        Ok(())
    }

    /// Adds to how often texts have a part of speech with features, up to `u32::MAX`: a form of a
    /// table guesses unknown words by the number of its word forms with an ending times this
    /// number and one. Every call adds, also for features written in another order
    pub fn add_tag_frequency(
        &mut self,
        pos: &str,
        feats: &str,
        frequency: u32,
    ) -> Result<(), Error> {
        let feats = normalized(feats)?;
        let total = (self.tag_frequencies)
            .entry((pos.to_owned(), feats))
            .or_default();
        *total = total.saturating_add(frequency);
        Ok(())
    }

    /// Sets the weights of the paradigm model, a file of `scripts/train_paradigms.py`, that
    /// chooses the analyses of an unknown lowercase word among the forms of the dictionary words
    /// with its endings
    pub fn paradigm_model(&mut self, weights: Vec<u8>) -> Result<&mut Self, Error> {
        crate::dictionary::ParadigmModel::parse(&weights)?;
        self.paradigm_model = weights;
        Ok(self)
    }

    /// The data a paradigm model was trained on, a JSON object of `scripts/train_paradigms.py`
    pub fn paradigm_sources(weights: &[u8]) -> Result<String, Error> {
        crate::dictionary::paradigm_sources(weights)
    }

    /// Sets the weights of the context model, a file of `scripts/train_context.py`, that chooses
    /// the analysis of a word by its sentence
    pub fn context(&mut self, weights: Vec<u8>) -> Result<&mut Self, Error> {
        crate::dictionary::ContextModel::parse(&weights)?;
        self.context = weights;
        Ok(self)
    }

    /// The data a context model was trained on, a JSON object of `scripts/train_context.py`
    pub fn context_sources(weights: &[u8]) -> Result<String, Error> {
        crate::dictionary::context_sources(weights)
    }

    fn form(
        &mut self,
        lemma: &str,
        pos: &str,
        form: &str,
        feats: String,
    ) -> Result<&mut Form, Error> {
        self.lexemes
            .get_mut(&(lemma.to_owned(), pos.to_owned()))
            .and_then(|forms| forms.get_mut(&(form.to_owned(), feats)))
            .ok_or_else(|| Error::Build(format!("no form {form:?} of lexeme {lemma:?} {pos}")))
    }

    /// Builds the dictionary in the binary format
    pub fn build<'s>(&'s self) -> Result<Vec<u8>, Error> {
        let mut tags = Interned::default();
        let mut suffixes = Interned::default();
        let mut paradigms: Interned<Vec<u32>> = Interned::default();
        let mut tables: Interned<(u32, Vec<u32>)> = Interned::default();
        let mut words: BTreeMap<&str, Vec<Listed>> = BTreeMap::new();
        // Forms of the open classes that may guess unknown words: the word, `(table << 16) | form`
        // and the weight of the tag; and the number of lexemes of every table
        let mut samples: Vec<(&str, u32, u64)> = Vec::new();
        let mut lexemes_of: HashMap<u32, usize> = HashMap::new();
        for ((lemma, pos), forms) in &self.lexemes {
            let mut rows = Vec::with_capacity(forms.len() + 1);
            for ((form, feats), info) in forms {
                rows.push(Row {
                    word: form,
                    feats,
                    ud: tags.number((pos.clone(), feats.clone()), "UD tags", u16::MAX)? as u16,
                    place: info.place,
                    flags: info.kind,
                    count: info.count,
                    rank: info.rank,
                });
            }
            rows.sort_by(|a, b| a.order().cmp(&b.order()));
            frequent_first(&mut rows, pos);
            // The lemma is the first form of a table, its capitals a flag; a lemma that is no form
            // of its lexeme in any of these cases stays a form only for analyses
            let lower = lemma.to_lowercase();
            let case = [0, CAPITAL, UPPER]
                .into_iter()
                .find(|&case| cased(lower.clone(), case) == *lemma);
            match case.zip(rows.iter().position(|row| row.word == lower)) {
                Some((case, at)) => {
                    let mut row = rows.remove(at);
                    row.flags |= case;
                    rows.insert(0, row);
                }
                None => rows.insert(0, lemma_row(lemma, pos, &mut tags)?),
            }
            let (rows, apart) = by_stem(rows);
            let mut add = |rows: &[Row<'s>]| -> Result<u32, Error> {
                if rows.len() > 1 << 16 {
                    return Err(Error::Build(format!("lexeme {lemma:?} has too many forms")));
                }
                let (paradigm, cells) = table_of(rows, &mut suffixes, &mut paradigms)?;
                let table = tables.number((paradigm, cells), "inflection tables", u16::MAX)?;
                for (form, row) in rows.iter().enumerate() {
                    if row.flags & LEMMA_ONLY == 0 {
                        words.entry(row.word).or_default().push(Listed {
                            record: table << 16 | form as u32,
                            place: row.place,
                        });
                    }
                }
                Ok(table)
            };
            let table = add(&rows)?;
            if !apart.is_empty() {
                let alone = std::iter::once(lemma_row(lemma, pos, &mut tags)?).chain(apart);
                add(&alone.collect::<Vec<_>>())?;
            }
            // A lowercase unknown word is no name: a lemma with capitals (`American`) guesses
            // nothing
            if !GUESSED.contains(&pos.as_str()) || lemma.chars().any(char::is_uppercase) {
                continue;
            }
            *lexemes_of.entry(table).or_default() += 1;
            for (form, row) in rows.iter().enumerate() {
                if row.flags & (LEMMA_ONLY | VARIANT | OLD) == 0 {
                    let weight = self.tag_frequency(pos, row.feats);
                    samples.push((row.word, table << 16 | form as u32, u64::from(weight) + 1));
                }
            }
        }
        let (guesses, guess_records) = guess_index(&samples, &lexemes_of)?;

        let alphabet = alphabet(words.keys().copied());
        let letters = Alphabet::new(&alphabet).map_err(|err| match err {
            Error::Format(msg) => Error::Build(msg),
            err => err,
        })?;

        // Equal lists of analyses of different word forms are kept once. The bytes of letters go in
        // the order of the letters, so the keys go in the order of the words
        let mut records = Vec::new();
        let mut offsets: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut automaton = MapBuilder::memory();
        for (word, analyses) in &mut words {
            if analyses.len() > MAX_LIST {
                return Err(Error::Build(format!(
                    "word form {word:?} has more than {MAX_LIST} analyses"
                )));
            }
            let key = letters.spelling_key(word).ok_or_else(|| {
                Error::Build(format!(
                    "word form {word:?} is longer than {MAX_KEY} letters"
                ))
            })?;
            analyses.sort_by_key(|analysis| analysis.place.number);
            let offset = *offsets.entry(list_of(analyses)).or_insert_with_key(|list| {
                let offset = records.len() as u32;
                records.extend_from_slice(list);
                offset
            });
            automaton
                .insert(key.bytes(), u64::from(offset))
                .map_err(build_error)?;
        }

        let mut paradigm_offsets = vec![0u32];
        let mut paradigm_numbers = Vec::new();
        for paradigm in &paradigms.items {
            paradigm_numbers.extend_from_slice(paradigm);
            paradigm_offsets.push(paradigm_numbers.len() as u32);
        }
        let table_numbers = tables
            .items
            .iter()
            .flat_map(|(paradigm, cells)| std::iter::once(*paradigm).chain(cells.iter().copied()))
            .collect();
        let tag_weights = (tags.items.iter())
            .map(|(pos, feats)| self.tag_frequency(pos, feats).saturating_add(1))
            .collect();
        let (ud_strings, ud_tags) = ud_tables(&tags.items)?;
        Ok(format::write(&Sections {
            meta: self.meta.clone(),
            ud_strings,
            ud_tags,
            alphabet,
            suffixes: suffixes.items,
            paradigm_offsets,
            paradigms: paradigm_numbers,
            tables: table_numbers,
            words: automaton.into_inner().map_err(build_error)?,
            records,
            guesses,
            guess_records,
            tag_weights,
            paradigm_model: self.paradigm_model.clone(),
            context: self.context.clone(),
        }))
    }

    /// How often texts have a part of speech with features, as `add_tag_frequency` added them
    fn tag_frequency(&self, pos: &str, feats: &str) -> u32 {
        let key = (pos.to_owned(), feats.to_owned());
        self.tag_frequencies.get(&key).copied().unwrap_or(0)
    }
}

/// The row of a lemma that is no form of its lexeme, kept only for its analyses
fn lemma_row<'a>(
    lemma: &'a str,
    pos: &str,
    tags: &mut Interned<(String, String)>,
) -> Result<Row<'a>, Error> {
    Ok(Row {
        word: lemma,
        feats: "",
        ud: tags.number((pos.to_owned(), String::new()), "UD tags", u16::MAX)? as u16,
        place: Place::default(),
        flags: LEMMA_ONLY,
        count: 0,
        rank: None,
    })
}

/// The rows of a lexeme, the lemma first, that start with the stem of its forms in use, and its old
/// forms of another start (`ywalked` of `walk`); all the rows of an old lemma are in use
fn by_stem(rows: Vec<Row>) -> (Vec<Row>, Vec<Row>) {
    let Some(&Row { word, flags, .. }) = rows.first() else {
        return (rows, Vec::new());
    };
    let used = |row: &&Row| flags & OLD != 0 || row.flags & OLD == 0;
    let stem = &word[..common_start(rows.iter().filter(used).map(|row| row.word))];
    rows.into_iter()
        .partition(|row| row.flags & OLD == 0 || row.word.starts_with(stem))
}

/// The paradigm and the cells of the table of the rows of a lexeme
fn table_of(
    rows: &[Row],
    suffixes: &mut Interned<String>,
    paradigms: &mut Interned<Vec<u32>>,
) -> Result<(u32, Vec<u32>), Error> {
    let stem = common_start(rows.iter().map(|row| row.word));
    let mut paradigm = Vec::with_capacity(rows.len());
    for row in rows {
        let suffix = row.word[stem..].to_owned();
        paradigm.push(suffixes.number(suffix, "suffixes", u32::MAX)?);
    }
    let paradigm = paradigms.number(paradigm, "paradigms", u32::MAX)?;
    let cells = rows
        .iter()
        .map(|row| row.flags | u32::from(row.ud))
        .collect();
    Ok((paradigm, cells))
}

/// The index of guessing: an automaton of endings of word forms and the lists of the forms of
/// tables with each ending, the most frequent first, with their numbers of word forms. An ending
/// keeps only what its shorter ending does not tell: a list equal to it is left out
fn guess_index(
    samples: &[(&str, u32, u64)],
    lexemes_of: &HashMap<u32, usize>,
) -> Result<(Vec<u8>, Vec<u32>), Error> {
    // Number of word forms and their weight by the frequency of the tag
    let mut counts: BTreeMap<&str, HashMap<u32, (u32, u64)>> = BTreeMap::new();
    for &(word, record, weight) in samples {
        if lexemes_of.get(&(record >> 16)).copied().unwrap_or(0) < MIN_TABLE_LEXEMES {
            continue;
        }
        let starts: Vec<usize> = word.char_indices().map(|(at, _)| at).collect();
        // The stem of a guessed word keeps one letter at least
        for length in 1..=MAX_ENDING.min(starts.len().saturating_sub(1)) {
            let ending = &word[starts[starts.len() - length]..];
            let count = counts.entry(ending).or_default().entry(record).or_default();
            count.0 += 1;
            count.1 += weight;
        }
    }
    let lists: BTreeMap<&str, Vec<(u32, u32)>> = counts
        .into_iter()
        .filter(|(_, forms)| {
            forms.values().map(|&(count, _)| count).sum::<u32>() >= MIN_ENDING_COUNT
        })
        .map(|(ending, forms)| {
            let mut forms: Vec<(u32, (u32, u64))> = forms.into_iter().collect();
            forms.sort_by_key(|&(record, (_, weight))| (Reverse(weight), record));
            forms.truncate(MAX_GUESSES);
            let forms = (forms.into_iter())
                .map(|(record, (count, _))| (record, count))
                .collect();
            (ending, forms)
        })
        .collect();
    let mut records = Vec::new();
    let mut offsets: HashMap<&[(u32, u32)], u64> = HashMap::new();
    let mut automaton = MapBuilder::memory();
    for (ending, forms) in &lists {
        let shorter = ending.char_indices().nth(1).map(|(at, _)| &ending[at..]);
        if shorter.is_some_and(|shorter| lists.get(shorter) == Some(forms)) {
            continue;
        }
        let offset = *offsets.entry(forms).or_insert_with(|| {
            let offset = records.len() as u64;
            records.push(forms.len() as u32);
            for &(record, count) in forms.iter() {
                records.extend([record, count]);
            }
            offset
        });
        automaton
            .insert(ending.as_bytes(), offset)
            .map_err(build_error)?;
    }
    Ok((automaton.into_inner().map_err(build_error)?, records))
}

/// List of analyses as the section `records` keeps it
fn list_of(analyses: &[Listed]) -> Vec<u32> {
    let weighted = analyses
        .iter()
        .any(|analysis| analysis.place.probability.is_some());
    let flag = if weighted { HAS_PROBABILITIES } else { 0 };
    let mut list = Vec::with_capacity(1 + analyses.len() * if weighted { 2 } else { 1 });
    list.push(analyses.len() as u32 | flag);
    list.extend(analyses.iter().map(|analysis| analysis.record));
    if weighted {
        list.extend(
            analyses
                .iter()
                .map(|analysis| analysis.place.probability.unwrap_or(0)),
        );
    }
    list
}

/// Numbers of values in the order of their first appearance
struct Interned<T> {
    items: Vec<T>,
    numbers: HashMap<T, u32>,
}

impl<T> Default for Interned<T> {
    fn default() -> Self {
        Interned {
            items: Vec::new(),
            numbers: HashMap::new(),
        }
    }
}

impl<T: Clone + Eq + std::hash::Hash> Interned<T> {
    fn number(&mut self, value: T, what: &str, last: impl Into<u64>) -> Result<u32, Error> {
        if let Some(&number) = self.numbers.get(&value) {
            return Ok(number);
        }
        let number = self.items.len() as u64;
        let last = last.into();
        if number > last {
            return Err(Error::Build(format!("more than {} {what}", last + 1)));
        }
        self.items.push(value.clone());
        self.numbers.insert(value, number as u32);
        Ok(number as u32)
    }
}

/// Place of features in a paradigm: the ranks of the values of `FEATURE_ORDER`, then the features
fn paradigm_key(feats: &str) -> ([usize; FEATURE_ORDER.len()], &str) {
    let ranks = FEATURE_ORDER.map(|(name, values)| match feature(feats, name) {
        None => 0,
        Some(value) => values
            .iter()
            .position(|&known| known == value)
            .map_or(values.len() + 1, |at| at + 1),
    });
    (ranks, feats)
}

/// Features in the order of CoNLL-U: alphabetical without regard to case
fn normalized(feats: &str) -> Result<String, Error> {
    let invalid = || Error::Build(format!("wrong UD features {feats:?}"));
    let mut pairs = Vec::new();
    for feat in feats.split('|').filter(|_| !feats.is_empty()) {
        match feat.split_once('=') {
            Some((name, value)) if !name.is_empty() && !value.is_empty() => {
                if !UD_FEATURES.contains(&name) {
                    return Err(Error::Build(format!(
                        "{name:?} of {feats:?} is no feature of Universal Dependencies"
                    )));
                }
                pairs.push((name, value));
            }
            _ => return Err(invalid()),
        }
    }
    pairs.sort_by_cached_key(|&(name, _)| (name.to_ascii_lowercase(), name));
    if pairs.windows(2).any(|pair| pair[0].0 == pair[1].0) || feats.contains(['\t', '\n']) {
        return Err(invalid());
    }
    Ok(pairs
        .iter()
        .map(|(name, value)| format!("{name}={value}"))
        .collect::<Vec<_>>()
        .join("|"))
}

/// Length in bytes of the longest common start of the words, on a boundary of letters
fn common_start<'a>(mut words: impl Iterator<Item = &'a str>) -> usize {
    let Some(first) = words.next() else {
        return 0;
    };
    let mut len = first.len();
    for word in words {
        len = first[..len]
            .char_indices()
            .zip(word.chars())
            .find(|((_, a), b)| a != b)
            .map_or(len.min(word.len()), |((at, _), _)| at);
        // A shorter word ends inside the start only on a boundary of its own letters
        while !first.is_char_boundary(len) {
            len -= 1;
        }
    }
    len
}

/// Letters of the word forms in order
fn alphabet<'a>(words: impl Iterator<Item = &'a str>) -> String {
    let letters: BTreeSet<char> = words.flat_map(str::chars).collect();
    letters.into_iter().collect()
}

/// Strings and UD tags as numbers of strings
fn ud_tables(tags: &[(String, String)]) -> Result<(Vec<String>, Vec<u16>), Error> {
    let mut strings = Vec::new();
    let mut numbers = HashMap::new();
    let mut number = |text: &str| -> Result<u16, Error> {
        if let Some(&number) = numbers.get(text) {
            return Ok(number);
        }
        let number = u16::try_from(strings.len())
            .map_err(|_| Error::Build("more than 65 536 strings in UD tags".into()))?;
        strings.push(text.to_owned());
        numbers.insert(text.to_owned(), number);
        Ok(number)
    };
    let mut out = Vec::new();
    for (pos, feats) in tags {
        let feats: Vec<(&str, &str)> = feats
            .split('|')
            .filter_map(|feat| feat.split_once('='))
            .collect();
        out.push(number(pos)?);
        out.push(feats.len() as u16);
        for (name, value) in feats {
            out.extend([number(name)?, number(value)?]);
        }
    }
    Ok((strings, out))
}

fn build_error(err: fst::Error) -> Error {
    Error::Build(err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_forms() {
        let mut builder = Builder::new();
        assert!(
            builder
                .add_form("house", "NOUN", "houses", "Number=Plur")
                .is_ok()
        );
        assert!(builder.add_form("I", "PRON", "me", "Case=Acc").is_ok());
        for (lemma, pos, form) in [
            ("", "NOUN", "a"),
            ("a", "NOUN", ""),
            ("a\tb", "NOUN", "a"),
            ("a", "NOUN", "a\0"),
            ("a", "", "a"),
            ("a", "NO\tUN", "a"),
            ("house", "NOUN", "House"),
            ("house", "NOUN", "HOUSES"),
        ] {
            assert!(
                builder.add_form(lemma, pos, form, "").is_err(),
                "{lemma:?} {pos:?} {form:?}"
            );
        }
        for feats in [
            "Number",
            "=Plur",
            "Number=",
            "Number=Plur|",
            "Number=Plur|Number=Sing",
            "Number=Plur\t",
        ] {
            assert!(
                builder.add_form("a", "NOUN", "a", feats).is_err(),
                "{feats}"
            );
        }
    }

    #[test]
    fn places_are_checked() {
        let mut builder = Builder::new();
        builder.add_form("a", "X", "a", "").unwrap();
        assert!(builder.place("a", "X", "b", "", 0, None).is_err());
        assert!(builder.place("b", "X", "a", "", 0, None).is_err());
        assert!(builder.place("a", "X", "a", "", 0, Some(1.5)).is_err());
        assert!(builder.place("a", "X", "a", "", 0, Some(-0.5)).is_err());
        assert!(builder.place("a", "X", "a", "", 0, Some(f64::NAN)).is_err());
        assert!(builder.place("a", "X", "a", "", 0, Some(1.0)).is_ok());
    }

    #[test]
    fn features_in_conllu_order() {
        // Alphabetical without regard to case: Number comes before NumForm and NumType
        let ordered = "Number=Sing|NumForm=Digit|NumType=Card";
        assert_eq!(normalized(ordered).unwrap(), ordered);
        assert_eq!(
            normalized("NumType=Card|NumForm=Digit|Number=Sing").unwrap(),
            ordered
        );
        assert_eq!(normalized("").unwrap(), "");
    }

    #[test]
    fn features_are_those_of_universal_dependencies() {
        let mut builder = Builder::new();
        let error = builder.add_form("a", "X", "a", "Numbr=Sing").unwrap_err();
        assert!(error.to_string().contains("\"Numbr\""), "{error}");
        // A feature of English EWT beside the universal ones
        assert!(
            builder
                .add_form("a", "X", "a", "Style=Coll|Typo=Yes")
                .is_ok()
        );
    }

    #[test]
    fn common_start_stops_on_letters() {
        let start = |words: &[&str]| common_start(words.iter().copied());
        assert_eq!(start(&["house", "houses"]), 5);
        assert_eq!(start(&["houses", "house"]), 5);
        assert_eq!(start(&["mouse", "mice"]), 1);
        assert_eq!(start(&["go", "went"]), 0);
        assert_eq!(start(&["café", "cafés", "caf"]), 3);
        assert_eq!(start(&["é", "ée"]), "é".len());
        // Letters that share their first byte differ on the second one
        assert_eq!(start(&["éa", "èa"]), 0);
        assert_eq!(start(&[]), 0);
    }

    #[test]
    fn independent_of_the_order_of_forms() {
        let forms = [
            ("house", "NOUN", "house", "Number=Sing"),
            ("house", "NOUN", "houses", "Number=Plur"),
            ("house", "VERB", "houses", "Person=3"),
            ("I", "PRON", "me", "Case=Acc"),
            ("NASA", "PROPN", "nasa", "Number=Sing"),
        ];
        let build = |forms: &[(&str, &str, &str, &str)]| {
            let mut builder = Builder::new();
            for &(lemma, pos, form, feats) in forms {
                builder.add_form(lemma, pos, form, feats).unwrap();
            }
            builder.build().unwrap()
        };
        let reversed: Vec<_> = forms.iter().rev().copied().collect();
        assert_eq!(build(&forms), build(&reversed));
    }

    #[test]
    fn limits_lists_the_dictionary_reads() {
        let mut builder = Builder::new();
        for number in 0..=MAX_LIST {
            builder
                .add_form(&format!("a{number}"), "NOUN", "a", "")
                .unwrap();
        }
        let err = builder.build().err().unwrap();
        assert!(err.to_string().contains("\"a\" has more than"), "{err}");

        let mut builder = Builder::new();
        let word = "a".repeat(MAX_KEY + 1);
        builder.add_form(&word, "NOUN", &word, "").unwrap();
        assert!(
            builder
                .build()
                .err()
                .unwrap()
                .to_string()
                .contains("longer")
        );
        // A lemma that is no form of its lexeme is no key: its length does not matter
        let mut builder = Builder::new();
        builder.add_form(&word, "NOUN", "a", "").unwrap();
        assert!(builder.build().is_ok());
    }
}
