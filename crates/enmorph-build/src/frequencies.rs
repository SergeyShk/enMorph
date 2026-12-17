//! Order and probabilities of the analyses of a word form by the counts of a treebank: the
//! probability is P(part of speech | form) P(lemma | form, part of speech) P(features | form, part
//! of speech, lemma). What the treebank did not see of a form falls back on its last letters and on
//! the features of its part of speech; the lemmas of a verb form are also weighed by their
//! frequency in all their forms

use std::collections::{HashMap, HashSet};

use enmorph::Error;

/// How many letters of the end of a form tell its part of speech if the form is unseen
const SUFFIX: usize = 3;
/// Weight of what the treebank did not see against the counts of a form, as that many words
const PRIOR: f64 = 1.0;
/// Weight of the frequency of a verb in all its forms against its counts in a form, as that many
/// words: a form the treebank saw keeps the order it gives, unless the verb is rare beside a
/// frequent one (RARE, FREQUENT)
const LEXEME_PRIOR: f64 = 3.0;
/// Shares of verbs of a form among all its verbs: the counts of the form are not those of a rare
/// verb beside a frequent one, as a few mistakes of the treebank would make `found` the verb `found`
/// rather than `find`
const RARE: f64 = 0.2;
const FREQUENT: f64 = 0.6;

/// An analysis of a form
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Row<'a> {
    pub lemma: &'a str,
    pub pos: &'a str,
    pub feats: &'a str,
}

/// Analyses of a form, the most probable first
#[derive(Debug, PartialEq)]
pub struct Ranked<'a> {
    pub rows: Vec<Row<'a>>,
    /// Probabilities of the rows; `None` if the treebank saw neither the form nor, for a form of
    /// several verbs, those verbs in other forms
    pub probabilities: Option<Vec<f64>>,
}

/// Counts of the treebank
#[derive(Default)]
pub struct Counts {
    /// Form and part of speech
    parts: HashMap<(String, String), u32>,
    /// Form, part of speech and lemma
    lemmas: HashMap<(String, String, String), u32>,
    /// Part of speech and lemma: all its forms
    lexemes: HashMap<(String, String), u32>,
    /// Form, part of speech, lemma and features
    analyses: HashMap<(String, String, String, String), u32>,
    /// End of a form and part of speech
    suffixes: HashMap<(String, String), u32>,
    /// Part of speech and features
    tags: HashMap<(String, String), u32>,
}

fn number(line: &str, text: &str) -> Result<u32, Error> {
    text.parse()
        .map_err(|_| Error::Build(format!("wrong count in {line:?}")))
}

/// Adds a count to a total, which must fit 32 bits
fn add(total: &mut u32, count: u32) -> Result<(), Error> {
    *total = total
        .checked_add(count)
        .ok_or_else(|| Error::Build(format!("the counts add up beyond {}", u32::MAX)))?;
    Ok(())
}

/// An error of a line of a file of counts with its place
fn at_line(file: &str, number: usize, err: Error) -> Error {
    match err {
        Error::Build(message) => Error::Build(format!("{file}:{}: {message}", number + 1)),
        err => err,
    }
}

/// The last letters of a form
fn suffix(form: &str) -> &str {
    let start = form
        .char_indices()
        .rev()
        .nth(SUFFIX - 1)
        .map_or(0, |(at, _)| at);
    &form[start..]
}

impl Counts {
    /// Counts from the text of `analyses.tsv` (form, part of speech, lemma, features, count) and
    /// `pos.tsv` (form, part of speech, count)
    pub fn read(analyses: &str, parts: &str) -> Result<Self, Error> {
        let mut counts = Counts::default();
        for (at, line) in analyses.lines().enumerate() {
            let line_error = |err| at_line("analyses.tsv", at, err);
            let &[form, pos, lemma, feats, count] = line.split('\t').collect::<Vec<_>>().as_slice()
            else {
                return Err(line_error(Error::Build(format!("wrong line {line:?}"))));
            };
            let count = number(line, count).map_err(line_error)?;
            add(
                (counts.lemmas)
                    .entry((form.to_owned(), pos.to_owned(), lemma.to_owned()))
                    .or_default(),
                count,
            )
            .map_err(line_error)?;
            add(
                (counts.lexemes)
                    .entry((pos.to_owned(), lemma.to_owned()))
                    .or_default(),
                count,
            )
            .map_err(line_error)?;
            add(
                (counts.tags)
                    .entry((pos.to_owned(), feats.to_owned()))
                    .or_default(),
                count,
            )
            .map_err(line_error)?;
            counts.analyses.insert(
                (
                    form.to_owned(),
                    pos.to_owned(),
                    lemma.to_owned(),
                    feats.to_owned(),
                ),
                count,
            );
        }
        for (at, line) in parts.lines().enumerate() {
            let line_error = |err| at_line("pos.tsv", at, err);
            let &[form, pos, count] = line.split('\t').collect::<Vec<_>>().as_slice() else {
                return Err(line_error(Error::Build(format!("wrong line {line:?}"))));
            };
            let count = number(line, count).map_err(line_error)?;
            counts
                .parts
                .insert((form.to_owned(), pos.to_owned()), count);
            add(
                (counts.suffixes)
                    .entry((suffix(form).to_owned(), pos.to_owned()))
                    .or_default(),
                count,
            )
            .map_err(line_error)?;
        }
        Ok(counts)
    }

    /// How many times the treebank has an analysis of a form
    pub fn count(&self, form: &str, row: Row) -> u32 {
        let key = (
            form.to_owned(),
            row.pos.to_owned(),
            row.lemma.to_owned(),
            row.feats.to_owned(),
        );
        self.analyses.get(&key).copied().unwrap_or(0)
    }

    fn part(&self, form: &str, pos: &str) -> f64 {
        let key = (form.to_owned(), pos.to_owned());
        f64::from(self.parts.get(&key).copied().unwrap_or(0))
    }

    fn lemma(&self, form: &str, pos: &str, lemma: &str) -> f64 {
        let key = (form.to_owned(), pos.to_owned(), lemma.to_owned());
        f64::from(self.lemmas.get(&key).copied().unwrap_or(0))
    }

    fn lexeme(&self, pos: &str, lemma: &str) -> f64 {
        let key = (pos.to_owned(), lemma.to_owned());
        f64::from(self.lexemes.get(&key).copied().unwrap_or(0)) + 1.0
    }

    fn analysis(&self, form: &str, row: Row) -> f64 {
        f64::from(self.count(form, row))
    }

    fn ending(&self, form: &str, pos: &str) -> f64 {
        let key = (suffix(form).to_owned(), pos.to_owned());
        f64::from(self.suffixes.get(&key).copied().unwrap_or(0)) + 1.0
    }

    fn tag(&self, row: Row) -> f64 {
        let key = (row.pos.to_owned(), row.feats.to_owned());
        f64::from(self.tags.get(&key).copied().unwrap_or(0)) + 1.0
    }

    /// Analyses of a form in their order. Equal probabilities prefer the word as its own lemma,
    /// then the shorter lemma
    pub fn rank<'a>(&self, form: &str, rows: &[Row<'a>]) -> Ranked<'a> {
        let distinct = |pick: fn(&Row<'a>) -> &'a str, of: &[Row<'a>]| -> Vec<&'a str> {
            let mut seen = HashSet::new();
            of.iter().map(pick).filter(|&v| seen.insert(v)).collect()
        };
        let poses = distinct(|row| row.pos, rows);
        let seen_pos: f64 = poses.iter().map(|pos| self.part(form, pos)).sum();
        let endings: f64 = poses.iter().map(|pos| self.ending(form, pos)).sum();
        let mut scored = Vec::with_capacity(rows.len());
        // Verbs the treebank saw in other forms tell the order of an unseen form
        let mut seen_lexeme = false;
        for &pos in &poses {
            let of_pos: Vec<Row<'a>> = rows.iter().copied().filter(|r| r.pos == pos).collect();
            let prior = PRIOR * self.ending(form, pos) / endings;
            let p_pos = (self.part(form, pos) + prior) / (seen_pos + PRIOR);
            let lemmas = distinct(|row| row.lemma, &of_pos);
            // The lemmas of a verb form are other verbs (`found` of `find` and `found`), weighed by
            // their frequency; those of other words are mostly variants of one word, equal
            let verb = pos == "VERB";
            let lexemes: f64 = lemmas.iter().map(|l| self.lexeme(pos, l)).sum();
            let frequent = verb
                && lemmas.len() > 1
                && (lemmas.iter()).any(|l| self.lexeme(pos, l) > FREQUENT * lexemes);
            let counted = |lemma: &str| match frequent && self.lexeme(pos, lemma) < RARE * lexemes {
                true => 0.0,
                false => self.lemma(form, pos, lemma),
            };
            let seen_lemma: f64 = lemmas.iter().map(|l| counted(l)).sum();
            seen_lexeme |= verb && lemmas.len() > 1 && lexemes > lemmas.len() as f64;
            let weight = if verb { LEXEME_PRIOR } else { PRIOR };
            for &lemma in &lemmas {
                let of_lemma: Vec<Row<'a>> = of_pos
                    .iter()
                    .copied()
                    .filter(|r| r.lemma == lemma)
                    .collect();
                let prior = if verb {
                    weight * self.lexeme(pos, lemma) / lexemes
                } else {
                    weight / lemmas.len() as f64
                };
                let p_lemma = (counted(lemma) + prior) / (seen_lemma + weight);
                let seen_tag: f64 = of_lemma.iter().map(|&r| self.analysis(form, r)).sum();
                let tags: f64 = of_lemma.iter().map(|&r| self.tag(r)).sum();
                for &row in &of_lemma {
                    let prior = PRIOR * self.tag(row) / tags;
                    let p_tag = (self.analysis(form, row) + prior) / (seen_tag + PRIOR);
                    scored.push((row, p_pos * p_lemma * p_tag));
                }
            }
        }
        scored.sort_by(|(a, pa), (b, pb)| {
            pb.total_cmp(pa)
                .then_with(|| (b.lemma == form).cmp(&(a.lemma == form)))
                .then_with(|| a.lemma.len().cmp(&b.lemma.len()))
                .then_with(|| (a.lemma, a.pos, a.feats).cmp(&(b.lemma, b.pos, b.feats)))
        });
        let (rows, values) = scored.into_iter().unzip();
        Ranked {
            rows,
            probabilities: (seen_pos > 0.0 || seen_lexeme).then_some(values),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAST: &str = "Mood=Ind|Tense=Past|VerbForm=Fin";
    const ANALYSES: &str = "that\tPRON\tthat\tPronType=Rel\t60\n\
                            that\tSCONJ\tthat\t_\t40\n\
                            found\tVERB\tfind\tMood=Ind|Tense=Past|VerbForm=Fin\t2\n";
    const PARTS: &str = "that\tPRON\t60\n\
                         that\tSCONJ\t140\n\
                         found\tVERB\t2\n\
                         houses\tNOUN\t10\n\
                         roses\tNOUN\t10\n\
                         uses\tVERB\t2\n";

    #[test]
    fn errors_name_the_line_and_counts_do_not_overflow() {
        let error = Counts::read("a\tNOUN\ta\t_\tmany\n", "").err().unwrap();
        assert!(error.to_string().contains("analyses.tsv:1:"), "{error}");
        let error = Counts::read("", "a\tNOUN\t1\nb\n").err().unwrap();
        assert!(error.to_string().contains("pos.tsv:2:"), "{error}");
        let big = "a\tNOUN\ta\t_\t4294967295\na\tNOUN\ta\tNumber=Sing\t1\n";
        let error = Counts::read(big, "").err().unwrap();
        assert!(
            error
                .to_string()
                .contains("analyses.tsv:2: the counts add up"),
            "{error}"
        );
    }

    fn counts() -> Counts {
        Counts::read(ANALYSES, PARTS).unwrap()
    }

    fn row<'a>(lemma: &'a str, pos: &'a str, feats: &'a str) -> Row<'a> {
        Row { lemma, pos, feats }
    }

    #[test]
    fn the_part_of_speech_goes_by_its_counts() {
        let ranked = counts().rank(
            "that",
            &[
                row("that", "PRON", "PronType=Rel"),
                row("that", "SCONJ", "_"),
            ],
        );
        assert_eq!(ranked.rows[0].pos, "SCONJ");
        let probabilities = ranked.probabilities.unwrap();
        assert!(probabilities[0] > probabilities[1]);
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert_eq!(counts().count("found", row("find", "VERB", PAST)), 2);
    }

    #[test]
    fn unseen_form_has_an_order_and_no_probabilities() {
        let rows = [row("nose", "VERB", "_"), row("nose", "NOUN", "_")];
        let ranked = counts().rank("noses", &rows);
        assert_eq!(ranked.rows[0].pos, "NOUN");
        assert_eq!(ranked.probabilities, None);
    }

    #[test]
    fn the_frequency_of_a_verb_outweighs_a_few_counts_of_a_form() {
        let analyses = "found\tVERB\tfound\tMood=Ind|Tense=Past|VerbForm=Fin\t1\n\
                        finds\tVERB\tfind\tMood=Ind|Tense=Pres|VerbForm=Fin\t40\n\
                        find\tVERB\tfind\tVerbForm=Inf\t20\n";
        let counts = Counts::read(analyses, "found\tVERB\t1\nfinds\tVERB\t40\n").unwrap();
        let rows = [row("found", "VERB", PAST), row("find", "VERB", PAST)];
        let ranked = counts.rank("found", &rows);
        assert_eq!(ranked.rows[0].lemma, "find");
        // An unseen form of verbs seen in other forms has their probabilities
        let counts = Counts::read(&analyses[analyses.find("finds").unwrap()..], "").unwrap();
        let ranked = counts.rank("found", &rows);
        assert_eq!(ranked.rows[0].lemma, "find");
        assert!(ranked.probabilities.is_some());
        // The lemmas of a noun are variants of one word: the frequent one does not win
        let counts = Counts::read("axis\tNOUN\taxis\tNumber=Sing\t40\n", "").unwrap();
        let rows = [row("axis", "NOUN", "_"), row("axe", "NOUN", "_")];
        assert_eq!(counts.rank("axes", &rows).rows[0].lemma, "axe");
    }

    #[test]
    fn equal_probabilities_prefer_the_own_lemma() {
        let rows = [row("datum", "NOUN", "F"), row("data", "NOUN", "F")];
        assert_eq!(counts().rank("data", &rows).rows[0].lemma, "data");
    }

    #[test]
    fn features_of_the_part_of_speech_decide_for_an_unseen_row() {
        let rows = [
            row("walk", "VERB", "Tense=Past|VerbForm=Part"),
            row("walk", "VERB", PAST),
        ];
        assert_eq!(counts().rank("walked", &rows).rows[0].feats, PAST);
    }

    #[test]
    fn short_forms_have_a_suffix() {
        assert_eq!(suffix("a"), "a");
        assert_eq!(suffix("the"), "the");
        assert_eq!(suffix("houses"), "ses");
        assert_eq!(suffix("café"), "afé");
    }

    #[test]
    fn wrong_counts_are_errors() {
        assert!(Counts::read("that\tPRON\n", "").is_err());
        assert!(Counts::read("", "that\tPRON\tmany\n").is_err());
    }
}
