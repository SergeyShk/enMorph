//! Guessing of lowercase words that the dictionary does not have: a word with a hyphen by its last
//! part (`pre-meeting`) or as a compound with a name or a decade (`anti-American`, `mid-1980s`), and
//! any other by the forms of the dictionary words with the same ending and their inflection tables.
//! The lemma and the forms are those of the whole word

use super::paradigm::{Features, Paradigms};
use super::{Analysis, Dictionary, Entry, Source, guess_list};
use crate::format::{LEMMA_ONLY, MAX_ENDING, MIN_ENDING_COUNT, OLD, VARIANT};

/// Parts of speech that the last part of a word with a hyphen keeps: `all-the` is no determiner
const HYPHENATED: [&str; 5] = ["NOUN", "ADJ", "VERB", "ADV", "NUM"];

/// First parts of a word with a hyphen that make verbs of verbs: `re-trained` is no adjective
const VERB_PREFIXES: [&str; 3] = ["co", "de", "re"];

/// Shares of the adjective and the name of a word with a hyphen whose last part has a capital, by
/// EWT and GUM train: 19 and 5 of 24 (`anti-American`, `pro-Beijing`; `mini-MMPI`)
const NAMED_COMPOUND: [f64; 2] = [0.792, 0.208];

/// The shortest word guessed by its ending, in letters: an ending of a shorter word tells nothing
const MIN_GUESSED: usize = 3;

/// A longer word is not guessed: its ending tells nothing, and copies of it are costly
const MAX_GUESSED: usize = 64;

/// How many forms of the list of the longest ending guess a word without the paradigm model
const MAX_COUNTED: usize = 10;

/// The most analyses of a word that the paradigm model gives, and the least weight of one against
/// the first
const MAX_MODEL_GUESSES: usize = 10;
const MIN_MODEL_SHARE: f64 = 0.01;

/// A form of a table from the lists of the endings of an unknown word
#[derive(Clone, Copy, Debug, PartialEq)]
struct Candidate {
    entry: Entry,
    /// Length of the longest ending of the word whose list has the form
    length: usize,
    /// Number of word forms of the dictionary with this ending and form
    count: u32,
    /// Share of the form in the list of this ending
    share: f32,
}

/// The UD tag, the lemma and the numbers of the suffixes of the lemma and the form of a candidate
#[derive(Clone, Debug)]
struct Cell {
    ud: u16,
    lemma: String,
    lemma_suffix: usize,
    form_suffix: usize,
}

/// A candidate of an example of the training of the paradigm model: its lemma and UD tag, its
/// features and whether it is right
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct GuessCandidate {
    pub lemma: String,
    pub ud: u16,
    pub lemma_suffix: String,
    pub form_suffix: String,
    pub length: usize,
    pub count: u32,
    pub share: f32,
    pub gold: bool,
}

impl Dictionary {
    /// Analyses of an unknown lowercase word, the most probable first; empty if nothing fits
    pub(super) fn guess(&self, word: &str) -> Vec<Analysis> {
        if let Some(analyses) = self.of_name_or_decade(word) {
            return analyses;
        }
        if !word
            .chars()
            .all(|c| (c.is_alphabetic() && !c.is_uppercase()) || c == '-')
            || word.chars().count() > MAX_GUESSED
        {
            return Vec::new();
        }
        if word.contains('-') {
            return self.hyphenated(word);
        }
        self.by_ending(word)
    }

    /// A word with a hyphen after a lowercase first part whose last part is a name or a decade: an
    /// adjective or a name (`anti-American`, `pro-Beijing`) beside the plurals of the last part with
    /// their share (`non-Indians`), a noun (`mid-1980s`); `None` for another word
    fn of_name_or_decade(&self, word: &str) -> Option<Vec<Analysis>> {
        let (head, last) = word.rsplit_once('-')?;
        if head.is_empty()
            || head.starts_with('-')
            || head.ends_with('-')
            || !head.chars().all(|c| c.is_lowercase() || c == '-')
            || word.chars().count() > MAX_GUESSED
        {
            return None;
        }
        let row = |lemma: String, ud: u16, prob: f64| Analysis {
            word: word.to_owned(),
            lemma,
            ud,
            prob,
            source: Source::Guess,
            entry: None,
        };
        let first = last.chars().next()?;
        if first.is_uppercase() && last.chars().all(char::is_alphabetic) {
            // The plurals of the last part keep their share: `non-Indians` of `non-Indian`
            let mut analyses: Vec<Analysis> = Vec::new();
            for analysis in self.analyze(last) {
                let plural = self.ud.get(analysis.ud).is_some_and(|tag| {
                    matches!(tag.pos(), "NOUN" | "PROPN")
                        && matches!(tag.feat("Number"), Some("Plur" | "Ptan"))
                });
                let lemma = format!("{head}-{}", analysis.lemma);
                match analyses
                    .iter_mut()
                    .find(|row| (&row.lemma, row.ud) == (&lemma, analysis.ud))
                {
                    Some(row) => row.prob += analysis.prob,
                    None if plural && analysis.entry.is_some() => {
                        analyses.push(row(lemma, analysis.ud, analysis.prob));
                    }
                    None => {}
                }
            }
            let rest = (1.0 - analyses.iter().map(|analysis| analysis.prob).sum::<f64>()).max(0.0);
            let [adjective, name] = NAMED_COMPOUND;
            analyses.push(row(
                word.to_owned(),
                self.rules.adjective(),
                adjective * rest,
            ));
            analyses.push(row(word.to_owned(), self.rules.name(), name * rest));
            analyses.sort_by(|a, b| b.prob.total_cmp(&a.prob));
            return Some(analyses);
        }
        if !first.is_ascii_digit() {
            return None;
        }
        let decade = self.rules.decade();
        let analyses = (self.rules.analyze(last, Vec::new(), &self.ud, false))
            .into_iter()
            .filter(|analysis| analysis.ud == decade)
            .map(|analysis| row(format!("{head}-{}", analysis.lemma), decade, 1.0))
            .collect();
        Some(analyses)
    }

    /// A word with a hyphen: the analyses of its last part, whose stem takes the first part; a
    /// verb in it is first an adjective of the whole word if the part can be a participle
    /// (`blue-eyed`, `good-looking`) and the first part makes no verb
    fn hyphenated(&self, word: &str) -> Vec<Analysis> {
        let Some((head, last)) = word.rsplit_once('-') else {
            return Vec::new();
        };
        if head.is_empty() || head.starts_with('-') || head.ends_with('-') || last.is_empty() {
            return Vec::new();
        }
        let mut analyses: Vec<Analysis> = self
            .analyze(last)
            .into_iter()
            .filter(|analysis| analysis.entry.is_some() && self.lower_lemma(analysis))
            .filter(|analysis| {
                self.ud
                    .get(analysis.ud)
                    .is_some_and(|tag| HYPHENATED.contains(&tag.pos()))
            })
            .map(|analysis| Analysis {
                word: format!("{head}-{}", analysis.word),
                lemma: format!("{head}-{}", analysis.lemma),
                source: Source::Guess,
                ..analysis
            })
            .collect();
        let verb = |analysis: &Analysis| {
            self.ud
                .get(analysis.ud)
                .is_some_and(|tag| tag.pos() == "VERB")
        };
        let participle = |analysis: &Analysis| {
            verb(analysis)
                && (self.ud.get(analysis.ud))
                    .is_some_and(|tag| tag.feat("VerbForm") == Some("Part"))
        };
        if analyses.first().is_some_and(verb)
            && analyses.iter().any(participle)
            && !VERB_PREFIXES.contains(&head)
        {
            let weight: f64 = (analyses.iter().filter(|analysis| verb(analysis)))
                .map(|analysis| analysis.prob)
                .sum();
            let adjective = self.rules.adjective();
            match (analyses.iter_mut())
                .find(|analysis| analysis.ud == adjective && analysis.lemma == word)
            {
                Some(known) => known.prob += weight,
                // First of equal weights
                None => analyses.insert(
                    0,
                    Analysis {
                        word: word.to_owned(),
                        lemma: word.to_owned(),
                        ud: adjective,
                        prob: weight,
                        source: Source::Guess,
                        entry: None,
                    },
                ),
            }
        }
        normalized(analyses)
    }

    /// Whether the lemma of an analysis is in lower case: a lowercase word takes no lemma of a name
    /// (`unamerican` is no `unAmerican`)
    fn lower_lemma(&self, analysis: &Analysis) -> bool {
        !analysis.lemma.chars().any(char::is_uppercase)
    }

    /// Analyses by the endings of the word: with the paradigm model the forms of the lists of all
    /// its endings chosen by the model, without it the forms of the longest ending that the index
    /// has forms for, by their numbers of word forms and how often texts have their tags
    fn by_ending(&self, word: &str) -> Vec<Analysis> {
        if word.chars().count() < MIN_GUESSED {
            return Vec::new();
        }
        let found = match self.paradigm_model() {
            Ok(Some(model)) => self.by_model(model, word),
            // A damaged model is an error of `verify`; the lists guess without it
            _ => self.by_counts(word),
        };
        // Forms of one lemma and tag in several tables are one analysis
        let mut analyses: Vec<Analysis> = Vec::with_capacity(found.len());
        for (cell, entry, weight) in found {
            match (analyses.iter_mut())
                .find(|known| known.lemma == cell.lemma && known.ud == cell.ud)
            {
                Some(known) => known.prob += weight,
                None => analyses.push(Analysis {
                    word: word.to_owned(),
                    lemma: cell.lemma,
                    ud: cell.ud,
                    prob: weight,
                    source: Source::Guess,
                    entry: Some(entry),
                }),
            }
        }
        let total: f64 = analyses.iter().map(|analysis| analysis.prob).sum();
        for analysis in &mut analyses {
            analysis.prob /= total;
        }
        analyses.sort_by(|a, b| b.prob.total_cmp(&a.prob));
        analyses
    }

    /// The forms of the longest ending of the word that has forms for it, with their weights: the
    /// number of word forms times how often texts have the tag
    fn by_counts(&self, word: &str) -> Vec<(Cell, Entry, f64)> {
        let starts: Vec<usize> = word.char_indices().map(|(at, _)| at).collect();
        let weights = self.tag_weights();
        for length in (1..=MAX_ENDING.min(starts.len() - 1)).rev() {
            let ending = &word[starts[starts.len() - length]..];
            let Some(forms) = (self.guesses.get(ending.as_bytes()))
                .and_then(|offset| guess_list(self.guess_records(), offset))
            else {
                continue;
            };
            let found: Vec<(Cell, Entry, f64)> = (forms.iter().take(MAX_COUNTED))
                .filter_map(|&[record, count]| {
                    let entry = unpack(record);
                    let cell = self.guess_cell(entry, word)?;
                    let weight = weights.get(usize::from(cell.ud)).copied().unwrap_or(1);
                    Some((cell, entry, f64::from(count) * f64::from(weight)))
                })
                .collect();
            if !found.is_empty() {
                return found;
            }
        }
        Vec::new()
    }

    /// The forms of the lists of all endings of the word chosen by the paradigm model: no more
    /// than `MAX_MODEL_GUESSES` of the most probable, with their weights
    fn by_model(&self, model: &Paradigms, word: &str) -> Vec<(Cell, Entry, f64)> {
        let found: Vec<(Candidate, Cell)> = (self.guess_candidates(word, &[]).into_iter())
            .filter_map(|candidate| Some((candidate, self.guess_cell(candidate.entry, word)?)))
            .collect();
        let Some(longest) = found.iter().map(|(candidate, _)| candidate.length).max() else {
            return Vec::new();
        };
        let vector = model.word(word);
        let scores: Vec<f64> = (found.iter())
            .map(|(candidate, cell)| {
                let features = Features {
                    ud: cell.ud,
                    lemma_suffix: cell.lemma_suffix,
                    form_suffix: cell.form_suffix,
                    length: candidate.length,
                    count: candidate.count,
                    share: candidate.share,
                    longest: candidate.length == longest,
                };
                f64::from(model.score(&vector, &features))
            })
            .collect();
        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        // Forms of one table with one suffix are one lexeme with one stem. The model chooses the
        // lexeme, and its forms of one spelling (`walked` of seven tags) it tells apart at random:
        // in training all of them are right. The weight of a lexeme goes to its forms by their
        // numbers of word forms and how often texts have their tags, as without the model
        let lexeme = |at: usize| (found[at].0.entry.table, found[at].1.form_suffix);
        let tag_weights = self.tag_weights();
        let share = |at: usize| {
            let tag = tag_weights.get(usize::from(found[at].1.ud)).copied();
            f64::from(found[at].0.count) * f64::from(tag.unwrap_or(1))
        };
        let mut order: Vec<usize> = (0..found.len()).collect();
        order.sort_by_key(|&at| lexeme(at));
        let mut weights = vec![0.0; found.len()];
        for group in order.chunk_by(|&a, &b| lexeme(a) == lexeme(b)) {
            let mass: f64 = group.iter().map(|&at| (scores[at] - top).exp()).sum();
            let shares: f64 = group.iter().map(|&at| share(at)).sum();
            for &at in group {
                weights[at] = mass * share(at) / shares;
            }
        }
        // Equal weights keep the order of the lists
        order.sort_unstable();
        order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
        let least = weights[order[0]] * MIN_MODEL_SHARE;
        let mut found: Vec<Option<(Candidate, Cell)>> = found.into_iter().map(Some).collect();
        (order.into_iter())
            .take(MAX_MODEL_GUESSES)
            .take_while(|&at| weights[at] >= least)
            .filter_map(|at| {
                let (candidate, cell) = found[at].take()?;
                Some((cell, candidate.entry, weights[at]))
            })
            .collect()
    }

    /// The UD tag, the lemma and the suffixes of the form `entry` for the unknown word `word`;
    /// `None` if the word does not end with the suffix of the form or its stem has no vowel: such
    /// a stem is a coincidence, not a sample
    fn guess_cell(&self, entry: Entry, word: &str) -> Option<Cell> {
        let lexeme = self.lexeme(entry, word)?;
        if !lexeme.stem.chars().any(vowel) {
            return None;
        }
        Some(Cell {
            ud: lexeme.ud(usize::from(entry.form))?,
            lemma: lexeme.spell(&self.suffixes, 0)?,
            lemma_suffix: *lexeme.paradigm.first()? as usize,
            form_suffix: *lexeme.paradigm.get(usize::from(entry.form))? as usize,
        })
    }

    /// The forms of tables of the lists of all endings of the word, from the longest ending; a
    /// form comes from the longest ending whose list has it. The forms `exclude` are the analyses
    /// of a word of the dictionary: the word form added one to its form at each of its endings, and
    /// without these ones the lists are as if the dictionary had not the word
    fn guess_candidates(&self, word: &str, exclude: &[Entry]) -> Vec<Candidate> {
        // The starts of the endings of 1..=MAX_ENDING letters, each shorter than the word
        let mut starts = [0; MAX_ENDING];
        let mut endings = 0;
        for (at, _) in word.char_indices().rev().take(MAX_ENDING) {
            if at == 0 {
                break;
            }
            starts[endings] = at;
            endings += 1;
        }
        let mut candidates: Vec<Candidate> = Vec::with_capacity(128);
        let mut list: Vec<(Entry, u32)> = Vec::with_capacity(64);
        for length in (1..=endings).rev() {
            let ending = &word[starts[length - 1]..];
            let Some(forms) = (self.guesses.get(ending.as_bytes()))
                .and_then(|offset| guess_list(self.guess_records(), offset))
            else {
                continue;
            };
            list.clear();
            list.extend(forms.iter().filter_map(|&[record, count]| {
                let entry = unpack(record);
                let count = count - u32::from(exclude.contains(&entry)).min(count);
                (count > 0).then_some((entry, count))
            }));
            let total: u32 = list.iter().map(|&(_, count)| count).sum();
            if total < MIN_ENDING_COUNT {
                continue;
            }
            candidates.extend(list.iter().map(|&(entry, count)| Candidate {
                entry,
                length,
                count,
                share: count as f32 / total as f32,
            }));
        }
        // A form of a shorter ending that a longer one gave stays with the longer one. The forms
        // seen are kept by open addressing in at least twice as many slots: 0 is an empty one
        let mut seen = vec![0u64; (2 * candidates.len()).next_power_of_two()];
        let mask = seen.len() - 1;
        candidates.retain(|candidate| {
            let Entry { table, form } = candidate.entry;
            let key = ((u64::from(table) << 16) | u64::from(form)) + 1;
            let mut at = (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & mask;
            loop {
                match seen[at] {
                    0 => {
                        seen[at] = key;
                        return true;
                    }
                    known if known == key => return false,
                    _ => at = (at + 1) & mask,
                }
            }
        });
        candidates
    }

    /// Examples of the training of the paradigm model: the candidates of a lowercase word of the
    /// dictionary as if the dictionary had not the word, and whether each is right - the form of
    /// a table of an analysis of the dictionary, or its lemma and UD tag
    #[doc(hidden)]
    pub fn guess_examples(&self, word: &str) -> Vec<GuessCandidate> {
        let own = self.found(word);
        let all: Vec<Entry> = own.iter().filter_map(|analysis| analysis.entry).collect();
        // The forms whose word forms the lists count: a variant and an old form guess nothing
        let entries: Vec<Entry> = (all.iter().copied())
            .filter(|&entry| {
                (self.lexeme(entry, word))
                    .and_then(|lexeme| lexeme.cells.get(usize::from(entry.form)).copied())
                    .is_some_and(|flags| flags & (VARIANT | OLD | LEMMA_ONLY) == 0)
            })
            .collect();
        (self.guess_candidates(word, &entries).into_iter())
            .filter_map(|candidate| {
                let cell = self.guess_cell(candidate.entry, word)?;
                let gold = all.contains(&candidate.entry)
                    || (own.iter()).any(|known| known.ud == cell.ud && known.lemma == cell.lemma);
                Some(GuessCandidate {
                    lemma_suffix: self.suffixes.get(cell.lemma_suffix)?.to_owned(),
                    form_suffix: self.suffixes.get(cell.form_suffix)?.to_owned(),
                    lemma: cell.lemma,
                    ud: cell.ud,
                    length: candidate.length,
                    count: candidate.count,
                    share: candidate.share,
                    gold,
                })
            })
            .collect()
    }
}

/// The form of a table of a record of a list of guesses, `(table << 16) | form`
fn unpack(record: u32) -> Entry {
    Entry {
        table: (record >> 16) as u16,
        form: record as u16,
    }
}

fn vowel(c: char) -> bool {
    "aeiouy".contains(c)
}

/// Analyses with probabilities that sum to one, the most probable first
fn normalized(mut analyses: Vec<Analysis>) -> Vec<Analysis> {
    let total: f64 = analyses.iter().map(|analysis| analysis.prob).sum();
    let count = analyses.len() as f64;
    for analysis in &mut analyses {
        analysis.prob = if total > 0.0 {
            analysis.prob / total
        } else {
            1.0 / count
        };
    }
    analyses.sort_by(|a, b| b.prob.total_cmp(&a.prob));
    analyses
}

#[cfg(test)]
mod tests {
    use crate::builder::Builder;
    use crate::{Analysis, Dictionary, Source};

    const THIRD: &str = "Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin";
    const PARTICIPLE: &str = "Tense=Past|VerbForm=Part";

    fn nouns(builder: &mut Builder, nouns: &[&str]) {
        for noun in nouns {
            builder.add_form(noun, "NOUN", noun, "Number=Sing").unwrap();
            builder
                .add_form(noun, "NOUN", &format!("{noun}s"), "Number=Plur")
                .unwrap();
        }
    }

    fn dictionary(tag_frequency: Option<u32>) -> Dictionary {
        let mut builder = Builder::new();
        nouns(&mut builder, &["cat", "dog", "hat"]);
        // A table of one lexeme is no sample, and a lemma with capitals neither
        builder
            .add_form("chaos", "NOUN", "chaos", "Number=Sing")
            .unwrap();
        for noun in ["Pam", "Tam", "Sam"] {
            let form = noun.to_lowercase();
            builder
                .add_form(noun, "NOUN", &form, "Number=Sing")
                .unwrap();
            builder
                .add_form(noun, "NOUN", &format!("{form}en"), "Number=Plur")
                .unwrap();
        }
        for verb in ["walk", "talk", "jump", "look"] {
            builder
                .add_form(verb, "VERB", verb, "VerbForm=Inf")
                .unwrap();
            builder
                .add_form(verb, "VERB", &format!("{verb}s"), THIRD)
                .unwrap();
            builder
                .add_form(verb, "VERB", &format!("{verb}ed"), PARTICIPLE)
                .unwrap();
        }
        builder.add_form("the", "DET", "the", "").unwrap();
        if let Some(frequency) = tag_frequency {
            builder
                .add_tag_frequency("NOUN", "Number=Plur", frequency)
                .unwrap();
        }
        Dictionary::from_bytes(&builder.build().unwrap()).unwrap()
    }

    fn summary(dictionary: &Dictionary, word: &str) -> Vec<(String, String, String)> {
        dictionary
            .analyze(word)
            .into_iter()
            .map(|analysis| {
                assert_eq!(analysis.source, Source::Guess);
                let tag = dictionary.ud_tag(analysis.ud).unwrap();
                (analysis.word, analysis.lemma, tag.pos().to_owned())
            })
            .collect()
    }

    fn words(analyses: Vec<Analysis>) -> Vec<String> {
        analyses.into_iter().map(|analysis| analysis.word).collect()
    }

    #[test]
    fn guesses_by_the_ending_and_its_tables() {
        let dictionary = dictionary(None);
        // Four verbs against three nouns: no longer ending has forms
        let poses: Vec<String> = (summary(&dictionary, "zoras").into_iter())
            .map(|(_, _, pos)| pos)
            .collect();
        assert_eq!(poses, ["VERB", "NOUN"]);
        let zora = &dictionary.analyze("zoras")[1];
        assert_eq!(zora.lemma, "zora");
        assert!((zora.prob - 3.0 / 7.0).abs() < 1e-9);
        assert_eq!(words(dictionary.forms(zora)), ["zora", "zoras"]);
        // Texts have nouns more often: the frequency of a tag weighs its forms
        let dictionary = self::dictionary(Some(10));
        assert_eq!(summary(&dictionary, "zoras")[0].2, "NOUN");
    }

    #[test]
    fn guesses_a_word_with_a_hyphen_by_its_last_part() {
        let dictionary = dictionary(None);
        assert_eq!(
            summary(&dictionary, "cat-dogs"),
            [("cat-dogs".into(), "cat-dog".into(), "NOUN".into())]
        );
        let forms = dictionary.forms(&dictionary.analyze("cat-dogs")[0]);
        assert_eq!(words(forms), ["cat-dog", "cat-dogs"]);
    }

    #[test]
    fn a_compound_with_a_participle_is_an_adjective() {
        let dictionary = dictionary(None);
        assert_eq!(
            summary(&dictionary, "sun-walked"),
            [
                ("sun-walked".into(), "sun-walked".into(), "ADJ".into()),
                ("sun-walked".into(), "sun-walk".into(), "VERB".into()),
            ]
        );
        let adjective = &dictionary.analyze("sun-walked")[0];
        assert_eq!(adjective.entry, None);
        assert_eq!(words(dictionary.forms(adjective)), ["sun-walked"]);
        let positive = dictionary.inflect(adjective, &[("Degree", "Pos")]);
        assert_eq!(positive.unwrap().word, "sun-walked");
        // A first part that makes verbs of verbs keeps the verb
        assert_eq!(summary(&dictionary, "re-walked")[0].2, "VERB");
        // A verb that is no participle is no adjective
        assert_eq!(summary(&dictionary, "sun-walks")[0].2, "VERB");
    }

    #[test]
    fn a_compound_with_a_name_or_a_decade() {
        let dictionary = dictionary(None);
        assert_eq!(
            summary(&dictionary, "anti-Qzxw"),
            [
                ("anti-Qzxw".into(), "anti-Qzxw".into(), "ADJ".into()),
                ("anti-Qzxw".into(), "anti-Qzxw".into(), "PROPN".into()),
            ]
        );
        assert_eq!(
            summary(&dictionary, "mid-1980s"),
            [("mid-1980s".into(), "mid-1980s".into(), "NOUN".into())]
        );
        // A plural keeps the plurals of its last part with their share
        assert_eq!(
            summary(&dictionary, "non-Pamen"),
            [
                ("non-Pamen".into(), "non-Pam".into(), "NOUN".into()),
                ("non-Pamen".into(), "non-Pamen".into(), "ADJ".into()),
                ("non-Pamen".into(), "non-Pamen".into(), "PROPN".into()),
            ]
        );
        // Neither a year nor a part with digits and letters, nor a first part with a capital
        for word in ["mid-2004", "pre-Qz1", "Anti-Qzxw", "q1-Qzxw", "-Qzxw"] {
            assert!(
                (dictionary.analyze(word).iter()).all(|analysis| analysis.source != Source::Guess),
                "{word}"
            );
        }
    }

    #[test]
    fn the_forms_of_a_guessed_word_are_guessed() {
        let dictionary = dictionary(Some(10));
        let zoras = &dictionary.analyze("zoras")[0];
        let forms = dictionary.forms(zoras);
        assert!(forms.iter().all(|form| form.source == Source::Guess));
        assert_eq!(dictionary.inflect(&forms[1], &[]).unwrap().word, "zoras");
        let singular = dictionary.inflect(zoras, &[("Number", "Sing")]);
        assert_eq!(singular.unwrap().word, "zora");
    }

    #[test]
    fn heavy_weights_neither_overflow_nor_lose_their_order() {
        let dictionary = dictionary(Some(u32::MAX));
        let analyses = dictionary.analyze("zoras");
        assert_eq!(dictionary.ud_tag(analyses[0].ud).unwrap().pos(), "NOUN");
        let total: f64 = analyses.iter().map(|analysis| analysis.prob).sum();
        assert!((total - 1.0).abs() < 1e-9, "{total}");
    }

    #[test]
    fn a_variant_parts_other_lexemes_from_their_table() {
        let mut builder = Builder::new();
        nouns(&mut builder, &["cat", "dog", "hat"]);
        builder
            .add_form("cat", "NOUN", "kat", "Number=Sing")
            .unwrap();
        builder
            .mark_variant("cat", "NOUN", "kat", "Number=Sing")
            .unwrap();
        let dictionary = Dictionary::from_bytes(&builder.build().unwrap()).unwrap();
        // `dog` and `hat` are two lexemes of a table: no sample
        assert!(dictionary.analyze_at("zoras", false).is_empty());
    }

    #[test]
    fn a_guessed_word_takes_the_forms_in_use() {
        let mut builder = Builder::new();
        let past = "Mood=Ind|Tense=Past|VerbForm=Fin";
        let forms = [
            ("learn", "VerbForm=Inf"),
            ("learned", past),
            ("learnt", past),
            ("lernt", past),
        ];
        for (form, feats) in forms {
            builder.add_form("learn", "VERB", form, feats).unwrap();
        }
        builder
            .mark_variant("learn", "VERB", "learnt", past)
            .unwrap();
        builder.mark_old("learn", "VERB", "lernt", past).unwrap();
        let dictionary = Dictionary::from_bytes(&builder.build().unwrap()).unwrap();
        let words = |word: &str| -> Vec<String> {
            let analysis = &dictionary.analyze(word)[0];
            let forms = dictionary.forms(analysis).into_iter();
            forms.map(|form| form.word).collect()
        };
        // Neither another spelling of the same features nor an old form, but its own
        assert_eq!(words("re-learned"), ["re-learn", "re-learned"]);
        assert_eq!(words("re-learnt"), ["re-learn", "re-learned", "re-learnt"]);
        // A word of the dictionary has all of them but an old form of another start, which has a
        // table of its own
        assert_eq!(words("learned"), ["learn", "learned", "learnt"]);
        assert_eq!(words("lernt"), ["lernt"]);
        assert_eq!(dictionary.analyze("lernt")[0].lemma, "learn");
    }

    #[test]
    fn damaged_guesses_never_panic() {
        let mut builder = Builder::new();
        nouns(&mut builder, &["cat", "dog", "hat"]);
        let clean = builder.build().unwrap();
        let layout = crate::format::layout(&clean, true).unwrap();
        // The automata are left out: only the checksum catches damage in them
        let automata = |at: &usize| layout.words.contains(at) || layout.guesses.contains(at);
        for at in (16..clean.len()).filter(|at| !automata(at)) {
            for flip in [0x01, 0x10, 0xFF] {
                let mut damaged = clean.clone();
                damaged[at] ^= flip;
                let damaged = crate::format::tests::with_checksum(damaged);
                let Ok(dictionary) = Dictionary::from_bytes(&damaged) else {
                    continue;
                };
                for word in ["zoras", "cat-dogs", "zora"] {
                    for analysis in dictionary.analyze(word) {
                        let _ = dictionary.forms(&analysis);
                        let _ = dictionary.inflect(&analysis, &[("Number", "Sing")]);
                    }
                }
            }
        }
    }

    #[test]
    fn what_is_not_guessed() {
        let dictionary = dictionary(None);
        // A table of one lexeme gives no guess: `zaos` is not `chaos`
        assert!(
            !dictionary
                .analyze_at("zaos", false)
                .iter()
                .any(|a| a.lemma == "zaos")
        );
        // Nor does a lemma with capitals: `zammen` is no `Zammen`
        assert!(dictionary.analyze_at("zammen", false).is_empty());
        // A stem without a vowel, a word shorter than three letters, other tokens
        for word in ["zrks", "ks", "-s", "s-", "a1s"] {
            assert!(
                dictionary
                    .analyze(word)
                    .iter()
                    .all(|analysis| analysis.source != Source::Guess),
                "{word}"
            );
        }
        let long = "a".repeat(70) + "s";
        assert!(dictionary.analyze_at(&long, false).is_empty());
        // The last part of a word with a hyphen is no word of a closed class
        assert!(dictionary.analyze_at("all-the", false).is_empty());
    }
}
