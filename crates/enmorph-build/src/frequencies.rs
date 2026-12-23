//! Order and probabilities of the analyses of a word form by the counts of a treebank: the
//! probability is P(part of speech | form) P(lemma | form, part of speech) P(features | form, part
//! of speech, lemma). What the treebank did not see of a form falls back on its last letters, on
//! the features of its part of speech and on the weights of its lemmas, by their frequency in all
//! their forms and their senses in use; a form of a lemma with another spelling takes the counts of
//! that spelling

use std::collections::{HashMap, HashSet};

use enmorph::Error;

/// How many letters of the end of a form tell its part of speech if the form is unseen
const SUFFIX: usize = 3;
/// Weight of what the treebank did not see against the counts of a form, as that many words
const PRIOR: f64 = 1.0;
/// Weight of the lemmas of a verb form against their counts in the form, as that many words: a form
/// the treebank saw keeps the order it gives, unless the verb is rare beside a frequent one (RARE,
/// FREQUENT)
const VERB_PRIOR: f64 = 3.0;
/// Weight of a lemma that the treebank did not see and that has no sense in use, as that many words
/// or senses; a power of two keeps equal shares exactly equal
const UNUSED: f64 = 0.25;
/// Weight of a lemma that goes after another lemma of the form whatever its counts and senses
const BEHIND: f64 = 0.125;
/// Forms with the lemma that goes first, though another one has more senses: `cola` is hardly ever
/// the plural of `colon`, and the verb `stank` is Scots
const FIRST: [(&str, &str, &str); 23] = [
    ("acoustics", "NOUN", "acoustics"),
    ("alba", "NOUN", "alba"),
    ("amends", "NOUN", "amends"),
    ("capita", "NOUN", "capita"),
    ("cola", "NOUN", "cola"),
    ("duchesses", "NOUN", "duchess"),
    ("gallows", "NOUN", "gallows"),
    ("gi", "NOUN", "gi"),
    ("gps", "NOUN", "GPS"),
    ("mrs", "NOUN", "Mrs"),
    ("nappies", "NOUN", "nappy"),
    ("nova", "NOUN", "nova"),
    ("pasties", "NOUN", "pasty"),
    ("plowing", "VERB", "plow"),
    ("pms", "NOUN", "PMS"),
    ("sap", "NOUN", "sap"),
    ("skied", "VERB", "ski"),
    ("sms", "NOUN", "SMS"),
    ("stank", "VERB", "stink"),
    ("summons", "NOUN", "summons"),
    ("umma", "NOUN", "umma"),
    ("vhs", "NOUN", "VHS"),
    ("whiskies", "NOUN", "whisky"),
];
/// Shares of verbs of a form in the weight of all its verbs: the counts of the form are not those of
/// a rare verb beside a frequent one, as a few mistakes of the treebank would make `found` the verb
/// `found` rather than `find`
const RARE: f64 = 0.2;
const FREQUENT: f64 = 0.6;
/// Share of its probability that an old analysis keeps behind the analyses in use, and the least
/// probability it keeps
const OLD_SHARE: f64 = 1e-3;
const LEAST_OLD: f64 = 1e-6;

/// How an analysis of a form is used, for `Counts::rank_in_use`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Usage {
    /// A main form of a lowercase lemma: `found` of `found`
    Main,
    /// An old or nonstandard form: `founded` of `find`
    Old,
    /// Neither: a variant, a nonstandard lemma, a form of a lemma with capitals (`Dost`)
    Other,
}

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
    /// End of a form (`ending`) and part of speech: how many forms have them
    endings: HashMap<(String, String), u32>,
    /// Part of speech and features
    tags: HashMap<(String, String), u32>,
    /// Form, part of speech, lemma in lower case and features
    folded: HashMap<(String, String, String, String), u32>,
    /// Forms the treebank saw
    seen: HashSet<String>,
    /// Part of speech and lemma: its senses in use
    senses: HashMap<(String, String), u32>,
}

/// Other spellings of lemmas (`colour` and `color`) and the forms of their lexemes
#[derive(Default)]
pub struct Spellings<'a> {
    /// Lemma: the part of speech and the lemma of another spelling, all in lower case
    links: HashMap<&'a str, Vec<(&'a str, &'a str)>>,
    /// Lemma of `links`, part of speech and features: the forms
    forms: HashMap<(&'a str, &'a str, &'a str), Vec<&'a str>>,
}

impl<'a> Spellings<'a> {
    /// Spellings from the text of `variants.tsv`: lemma, part of speech, the lemma of another
    /// spelling
    pub fn read(text: &'a str) -> Result<Self, Error> {
        let mut spellings = Spellings::default();
        for (at, line) in text.lines().enumerate() {
            let &[lemma, pos, other] = line.split('\t').collect::<Vec<_>>().as_slice() else {
                let error = Error::Build(format!("wrong line {line:?}"));
                return Err(at_line("variants.tsv", at, error));
            };
            spellings.links.entry(lemma).or_default().push((pos, other));
        }
        Ok(spellings)
    }

    /// Adds a form of a lexeme: the forms of the lemmas with other spellings are kept
    pub fn add_form(&mut self, form: &'a str, row: Row<'a>) {
        let lemma = row.lemma.to_lowercase();
        if let Some((&lemma, links)) = self.links.get_key_value(lemma.as_str())
            && links.iter().any(|&(pos, _)| pos == row.pos)
        {
            let key = (lemma, row.pos, row.feats);
            self.forms.entry(key).or_default().push(form);
        }
    }

    /// The other spellings of a lemma in lower case and their forms with the same part of speech
    /// and features
    fn forms(&self, lemma: &str, row: Row<'a>) -> impl Iterator<Item = (&'a str, &'a str)> {
        (self.links.get(lemma).into_iter().flatten())
            .filter(move |&&(pos, _)| pos == row.pos)
            .flat_map(move |&(_, other)| {
                let forms = self.forms.get(&(other, row.pos, row.feats));
                forms.into_iter().flatten().map(move |&form| (other, form))
            })
    }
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

/// The last letters of a form, after `un-` if it starts so: `unwilling` is an adjective, though most
/// words in `-ing` are verbs
fn ending(form: &str) -> String {
    let (negation, rest) = match form.strip_prefix("un") {
        Some(rest) if rest.chars().count() >= SUFFIX => ("un-", rest),
        _ => ("", form),
    };
    let start = rest
        .char_indices()
        .rev()
        .nth(SUFFIX - 1)
        .map_or(0, |(at, _)| at);
    format!("{negation}{}", &rest[start..])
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
            add(
                (counts.folded)
                    .entry((
                        form.to_owned(),
                        pos.to_owned(),
                        lemma.to_lowercase(),
                        feats.to_owned(),
                    ))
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
            counts.seen.insert(form.to_owned());
            *(counts.endings)
                .entry((ending(form), pos.to_owned()))
                .or_default() += 1;
        }
        Ok(counts)
    }

    /// Adds the senses in use from the text of `senses.tsv`: lemma, part of speech, how many senses
    pub fn read_senses(&mut self, text: &str) -> Result<(), Error> {
        for (at, line) in text.lines().enumerate() {
            let line_error = |err| at_line("senses.tsv", at, err);
            let &[lemma, pos, count] = line.split('\t').collect::<Vec<_>>().as_slice() else {
                return Err(line_error(Error::Build(format!("wrong line {line:?}"))));
            };
            let count = number(line, count).map_err(line_error)?;
            self.senses
                .insert((pos.to_owned(), lemma.to_owned()), count);
        }
        Ok(())
    }

    /// How many times the treebank has every part of speech with features
    pub fn tags(&self) -> impl Iterator<Item = (&str, &str, u32)> {
        self.tags
            .iter()
            .map(|((pos, feats), &count)| (pos.as_str(), feats.as_str(), count))
    }

    /// Whether the treebank saw a form
    pub fn seen(&self, form: &str) -> bool {
        self.seen.contains(form)
    }

    /// Gives a form the treebank did not see the counts of the forms of the other spellings of its
    /// lemmas that it saw with the same part of speech and features (`colours` those of `colors`),
    /// with the counts of their parts of speech
    pub fn borrow<'a>(&mut self, form: &str, rows: &[Row<'a>], spellings: &Spellings<'a>) {
        let mut borrowed = Vec::new();
        let mut lenders = HashSet::new();
        for &row in rows {
            let mut count = 0u32;
            for (other, lender) in spellings.forms(&row.lemma.to_lowercase(), row) {
                if lender == form || !self.seen(lender) {
                    continue;
                }
                let key = (
                    lender.into(),
                    row.pos.into(),
                    other.into(),
                    row.feats.into(),
                );
                count = count.saturating_add(self.folded.get(&key).copied().unwrap_or(0));
                lenders.insert((lender, row.pos));
            }
            if count > 0 {
                borrowed.push((row, count));
            }
        }
        if borrowed.is_empty() {
            return;
        }
        for (lender, pos) in lenders {
            let count = self.parts.get(&(lender.into(), pos.into())).copied();
            let total = self.parts.entry((form.into(), pos.into())).or_default();
            *total = total.saturating_add(count.unwrap_or(0));
        }
        for (row, count) in borrowed {
            let (pos, lemma, feats) = (row.pos.to_owned(), row.lemma.to_owned(), row.feats);
            let total = (self.lemmas)
                .entry((form.into(), pos.clone(), lemma.clone()))
                .or_default();
            *total = total.saturating_add(count);
            self.analyses
                .insert((form.into(), pos, lemma, feats.into()), count);
        }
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

    /// Weight of a lemma among the lemmas of a form
    fn weight(&self, pos: &str, lemma: &str) -> f64 {
        let key = (pos.to_owned(), lemma.to_owned());
        let of = |counts: &HashMap<_, u32>| f64::from(counts.get(&key).copied().unwrap_or(0));
        of(&self.lexemes) + of(&self.senses) + UNUSED
    }

    /// Senses that a lemma with a capital lacks to have those of the same letters in capitals: the
    /// case of a word in a text, not the senses, tells `Mr` from `MR`
    fn lacking(&self, pos: &str, lemma: &str) -> f64 {
        let senses = |lemma: String| self.senses.get(&(pos.to_owned(), lemma)).copied();
        let mut rest = lemma.chars();
        if !rest.next().is_some_and(char::is_uppercase) || rest.any(char::is_uppercase) {
            return 0.0;
        }
        let capitals = senses(lemma.to_uppercase()).unwrap_or(0);
        f64::from(capitals.saturating_sub(senses(lemma.to_owned()).unwrap_or(0)))
    }

    /// Whether a lemma goes after another one of the same part of speech: by FIRST, as the other case
    /// of a letter (`E` of `e`), or, if the form is a lemma in use itself, as the lemma of a
    /// superlative in -most (`utter` of `utmost`) or of a singular (`data` of `datum`)
    fn is_behind(&self, form: &str, lemma: &str, of_pos: &[Row]) -> bool {
        let pos = of_pos[0].pos;
        if let Some((_, _, first)) = FIRST.iter().find(|(f, p, _)| *f == form && *p == pos) {
            return lemma != *first && of_pos.iter().any(|row| row.lemma == *first);
        }
        if lemma == form || of_pos.iter().all(|row| row.lemma != form) {
            return false;
        }
        if form.chars().count() == 1 {
            return true;
        }
        if lemma.to_lowercase() == form || self.weight(pos, form) <= UNUSED {
            return false;
        }
        let singular = |row: &Row| row.feats == "Number=Sing";
        (pos == "ADJ" && form.ends_with("most"))
            || (pos == "NOUN" && of_pos.iter().filter(|r| r.lemma == lemma).all(singular))
    }

    fn analysis(&self, form: &str, row: Row) -> f64 {
        f64::from(self.count(form, row))
    }

    fn ending(&self, form: &str, pos: &str) -> f64 {
        let key = (ending(form), pos.to_owned());
        f64::from(self.endings.get(&key).copied().unwrap_or(0)) + 1.0
    }

    fn tag(&self, row: Row) -> f64 {
        let key = (row.pos.to_owned(), row.feats.to_owned());
        f64::from(self.tags.get(&key).copied().unwrap_or(0)) + 1.0
    }

    /// Analyses of a form in their order. Equal probabilities prefer the word as its own lemma,
    /// then the shorter lemma, then the one with fewer capitals
    pub fn rank<'a>(&self, form: &str, rows: &[Row<'a>]) -> Ranked<'a> {
        let distinct = |pick: fn(&Row<'a>) -> &'a str, of: &[Row<'a>]| -> Vec<&'a str> {
            let mut seen = HashSet::new();
            of.iter().map(pick).filter(|&v| seen.insert(v)).collect()
        };
        let poses = distinct(|row| row.pos, rows);
        let seen_pos: f64 = poses.iter().map(|pos| self.part(form, pos)).sum();
        let lemmas_of = |pos: &str| -> Vec<&'a str> {
            let of_pos: Vec<Row<'a>> = rows.iter().copied().filter(|r| r.pos == pos).collect();
            distinct(|row| row.lemma, &of_pos)
        };
        let weigh = |pos: &str| {
            let lemmas = lemmas_of(pos);
            let weight: f64 = lemmas.iter().map(|l| self.weight(pos, l)).sum();
            self.ending(form, pos) * weight
        };
        let total: f64 = poses.iter().map(|pos| weigh(pos)).sum();
        let mut scored = Vec::with_capacity(rows.len());
        // Verbs the treebank saw in other forms tell the order of an unseen form
        let mut seen_lexeme = false;
        for &pos in &poses {
            let of_pos: Vec<Row<'a>> = rows.iter().copied().filter(|r| r.pos == pos).collect();
            let prior = PRIOR * weigh(pos) / total;
            let p_pos = (self.part(form, pos) + prior) / (seen_pos + PRIOR);
            let lemmas = lemmas_of(pos);
            // The lemmas of a verb form are other verbs (`found` of `find` and `found`), those of
            // other words are mostly variants of one word
            let several = pos == "VERB" && lemmas.len() > 1;
            let weight = |lemma: &str| match self.is_behind(form, lemma, &of_pos) {
                true => BEHIND,
                false => self.weight(pos, lemma) + self.lacking(pos, lemma),
            };
            let weights: f64 = lemmas.iter().map(|l| weight(l)).sum();
            let frequent = several && lemmas.iter().any(|l| weight(l) > FREQUENT * weights);
            let counted = |lemma: &str| match frequent && weight(lemma) < RARE * weights {
                true => 0.0,
                false => self.lemma(form, pos, lemma),
            };
            let seen_lemma: f64 = lemmas.iter().map(|l| counted(l)).sum();
            seen_lexeme |= several
                && (lemmas.iter())
                    .any(|&l| self.lexemes.contains_key(&(pos.to_owned(), l.to_owned())));
            let prior_lemma = if pos == "VERB" { VERB_PRIOR } else { PRIOR };
            for &lemma in &lemmas {
                let of_lemma: Vec<Row<'a>> = of_pos
                    .iter()
                    .copied()
                    .filter(|r| r.lemma == lemma)
                    .collect();
                let prior = prior_lemma * weight(lemma) / weights;
                let p_lemma = (counted(lemma) + prior) / (seen_lemma + prior_lemma);
                let seen_tag: f64 = of_lemma.iter().map(|&r| self.analysis(form, r)).sum();
                let tags: f64 = of_lemma.iter().map(|&r| self.tag(r)).sum();
                for &row in &of_lemma {
                    let prior = PRIOR * self.tag(row) / tags;
                    let p_tag = (self.analysis(form, row) + prior) / (seen_tag + PRIOR);
                    scored.push((row, p_pos * p_lemma * p_tag));
                }
            }
        }
        let capitals = |lemma: &str| lemma.chars().filter(|c| c.is_uppercase()).count();
        scored.sort_by(|(a, pa), (b, pb)| {
            pb.total_cmp(pa)
                .then_with(|| (b.lemma == form).cmp(&(a.lemma == form)))
                .then_with(|| a.lemma.len().cmp(&b.lemma.len()))
                .then_with(|| capitals(a.lemma).cmp(&capitals(b.lemma)))
                .then_with(|| (a.lemma, a.pos, a.feats).cmp(&(b.lemma, b.pos, b.feats)))
        });
        let (rows, values) = scored.into_iter().unzip();
        Ranked {
            rows,
            probabilities: (seen_pos > 0.0 || seen_lexeme).then_some(values),
        }
    }

    /// `rank` in which an old analysis that the treebank did not see in the form goes after the
    /// other analyses with a thousandth of its probability, if the form is also a main form of
    /// another lemma or part of speech: `founded` is the past of `found` before an obsolete one of
    /// `find`. A form the treebank did not see gives such analyses a thousandth of an equal share,
    /// and the others equal shares
    pub fn rank_in_use<'a>(&self, form: &str, rows: &[Row<'a>], usage: &[Usage]) -> Ranked<'a> {
        let used: Vec<(&str, &str)> = (rows.iter().zip(usage))
            .filter(|&(_, &usage)| usage == Usage::Main)
            .map(|(row, _)| (row.lemma, row.pos))
            .collect();
        let demoted: Vec<Row<'a>> = (rows.iter().zip(usage))
            .filter(|&(&row, &usage)| {
                usage == Usage::Old
                    && self.count(form, row) == 0
                    && used.iter().any(|&word| word != (row.lemma, row.pos))
            })
            .map(|(&row, _)| row)
            .collect();
        if demoted.is_empty() {
            return self.rank(form, rows);
        }
        let kept: Vec<Row<'a>> = (rows.iter().copied())
            .filter(|row| !demoted.contains(row))
            .collect();
        let mut ranked = self.rank(form, &kept);
        let all = self.rank(form, rows);
        let equal = 1.0 / rows.len() as f64;
        let mut shares = Vec::with_capacity(demoted.len());
        for (at, &row) in all.rows.iter().enumerate() {
            if demoted.contains(&row) {
                ranked.rows.push(row);
                let probability = all
                    .probabilities
                    .as_ref()
                    .map_or(equal, |values| values[at]);
                shares.push((probability * OLD_SHARE).max(LEAST_OLD));
            }
        }
        let rest = 1.0 - shares.iter().sum::<f64>();
        let mut values = (ranked.probabilities.take())
            .unwrap_or_else(|| vec![1.0 / kept.len() as f64; kept.len()]);
        values.iter_mut().for_each(|value| *value *= rest);
        values.extend(shares);
        ranked.probabilities = Some(values);
        ranked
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
    }

    #[test]
    fn a_lemma_weighs_by_its_senses_in_use() {
        let mut counts = Counts::default();
        let rows = [
            row("rais", "NOUN", "Number=Plur"),
            row("raise", "NOUN", "Number=Plur"),
        ];
        assert_eq!(counts.rank("raises", &rows).rows[0].lemma, "rais");
        counts
            .read_senses("raise\tNOUN\t5\nraise\tVERB\t30\nstole\tNOUN\t1\nsteal\tVERB\t9\n")
            .unwrap();
        let ranked = counts.rank("raises", &rows);
        assert_eq!(ranked.rows[0].lemma, "raise");
        assert_eq!(ranked.probabilities, None);
        // The senses also weigh the parts of speech
        let rows = [
            row("stole", "NOUN", "Number=Sing"),
            row("steal", "VERB", PAST),
        ];
        assert_eq!(counts.rank("stole", &rows).rows[0].lemma, "steal");
        // Equal lemmas of one length prefer the one with fewer capitals, and the senses of the
        // capitals do not tell them
        let rows = [row("MR", "NOUN", "_"), row("Mr", "NOUN", "_")];
        assert_eq!(counts.rank("mrs", &rows).rows[0].lemma, "Mr");
        counts.read_senses("MR\tNOUN\t15\nMr\tNOUN\t2\n").unwrap();
        assert_eq!(counts.rank("mrs", &rows).rows[0].lemma, "Mr");
        let error = counts.read_senses("raise\tNOUN\n").err().unwrap();
        assert!(error.to_string().contains("senses.tsv:1:"), "{error}");
    }

    #[test]
    fn a_lemma_goes_behind_the_form_itself() {
        let first = |senses: &str, form: &str, rows: [Row<'static>; 2]| {
            let mut counts = Counts::default();
            counts.read_senses(senses).unwrap();
            counts.rank(form, &rows).rows[0].lemma
        };
        let (sing, plur, sup) = ("Number=Sing", "Number=Plur", "Degree=Sup");
        let data = [row("data", "NOUN", sing), row("datum", "NOUN", sing)];
        assert_eq!(
            first("data\tNOUN\t2\ndatum\tNOUN\t1\n", "datum", data),
            "datum"
        );
        // A lemma without a sense in use gives way
        assert_eq!(first("data\tNOUN\t2\n", "datum", data), "data");
        let strata = [row("strata", "NOUN", sing), row("stratum", "NOUN", plur)];
        let senses = "strata\tNOUN\t2\nstratum\tNOUN\t8\n";
        assert_eq!(first(senses, "strata", strata), "stratum");
        let utmost = [row("utter", "ADJ", sup), row("utmost", "ADJ", "Degree=Pos")];
        assert_eq!(
            first("utter\tADJ\t2\nutmost\tADJ\t1\n", "utmost", utmost),
            "utmost"
        );
        let cola = [row("colon", "NOUN", plur), row("cola", "NOUN", sing)];
        assert_eq!(
            first("colon\tNOUN\t5\ncola\tNOUN\t3\n", "cola", cola),
            "cola"
        );
        let letter = [row("E", "NOUN", sing), row("e", "NOUN", sing)];
        assert_eq!(first("E\tNOUN\t4\ne\tNOUN\t2\n", "e", letter), "e");
        let stank = [
            row("stank", "VERB", "VerbForm=Inf"),
            row("stink", "VERB", PAST),
        ];
        assert_eq!(
            first("stank\tVERB\t9\nstink\tVERB\t4\n", "stank", stank),
            "stink"
        );
    }

    #[test]
    fn an_ending_counts_every_form_once() {
        let parts = "being\tVERB\t90\nbuilding\tNOUN\t2\nmeeting\tNOUN\t2\nunkind\tADJ\t1\n\
                     unending\tADJ\t1\n";
        let counts = Counts::read("", parts).unwrap();
        let rows = [row("rating", "NOUN", "_"), row("rate", "VERB", "_")];
        assert_eq!(counts.rank("rating", &rows).rows[0].pos, "NOUN");
        let rows = [row("unwill", "VERB", "_"), row("unwilling", "ADJ", "_")];
        assert_eq!(counts.rank("unwilling", &rows).rows[0].pos, "ADJ");
    }

    #[test]
    fn an_unseen_old_analysis_gives_way_to_another_word() {
        let analyses = "founded\tVERB\tfound\tMood=Ind|Tense=Past|VerbForm=Fin\t1\n\
                        finds\tVERB\tfind\tMood=Ind|Tense=Pres|VerbForm=Fin\t40\n";
        let counts = Counts::read(analyses, "founded\tVERB\t1\nfinds\tVERB\t40\n").unwrap();
        let rows = [row("find", "VERB", PAST), row("found", "VERB", PAST)];
        assert_eq!(counts.rank("founded", &rows).rows[0].lemma, "find");
        let ranked = counts.rank_in_use("founded", &rows, &[Usage::Old, Usage::Main]);
        assert_eq!(ranked.rows, [rows[1], rows[0]]);
        let probabilities = ranked.probabilities.unwrap();
        assert!(probabilities[1] < 1e-3);
        assert!((probabilities.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        // An old analysis the treebank saw keeps its place, and so does one of the only word
        let seen = [row("found", "VERB", PAST), row("find", "VERB", PAST)];
        let ranked = counts.rank_in_use("founded", &seen, &[Usage::Old, Usage::Main]);
        assert_eq!(ranked, counts.rank("founded", &seen));
        let alone = [
            row("find", "VERB", PAST),
            row("find", "VERB", "Tense=Past|VerbForm=Part"),
        ];
        let ranked = counts.rank_in_use("founded", &alone, &[Usage::Old, Usage::Main]);
        assert_eq!(ranked, counts.rank("founded", &alone));
        // An unseen form has probabilities for the old analysis to give way
        let unseen = [row("be", "VERB", PAST), row("bee", "NOUN", "Number=Sing")];
        assert_eq!(counts.rank("bee", &unseen).probabilities, None);
        let ranked = counts.rank_in_use("bee", &unseen, &[Usage::Old, Usage::Main]);
        assert_eq!(ranked.rows, [unseen[1], unseen[0]]);
        assert_eq!(ranked.probabilities, Some(vec![0.9995, 0.0005]));
        // A variant or a name is no word in use: `dost` stays a form of `do` before `Dost`
        let other = [row("do", "VERB", PAST), row("Dost", "PROPN", "Number=Sing")];
        let ranked = counts.rank_in_use("dost", &other, &[Usage::Old, Usage::Other]);
        assert_eq!(ranked, counts.rank("dost", &other));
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
    fn an_unseen_spelling_takes_the_counts_of_another() {
        let analyses = "color\tVERB\tcolor\tVerbForm=Inf\t9\n\
                        color\tNOUN\tColor\tNumber=Sing\t1\n";
        let mut counts = Counts::read(analyses, "color\tVERB\t9\ncolor\tNOUN\t1\n").unwrap();
        let links = "colour\tNOUN\tcolor\ncolour\tVERB\tcolor\n\
                     color\tNOUN\tcolour\ncolor\tVERB\tcolour\n";
        let mut spellings = Spellings::read(links).unwrap();
        let rows = [
            row("colour", "NOUN", "Number=Sing"),
            row("colour", "VERB", "VerbForm=Inf"),
        ];
        for row in rows {
            spellings.add_form("colour", row);
            spellings.add_form(
                "color",
                Row {
                    lemma: "Color",
                    ..row
                },
            );
        }
        assert_eq!(counts.rank("colour", &rows).rows[0].pos, "NOUN");
        assert!(counts.seen("color") && !counts.seen("colour"));
        counts.borrow("colour", &rows, &spellings);
        let ranked = counts.rank("colour", &rows);
        assert_eq!(ranked.rows[0].pos, "VERB");
        assert!(ranked.probabilities.unwrap()[0] > 0.8);
        assert_eq!(counts.count("colour", rows[1]), 9);
        // A lemma without another spelling borrows nothing
        let rows = [
            row("hue", "NOUN", "Number=Sing"),
            row("hue", "VERB", "VerbForm=Inf"),
        ];
        counts.borrow("hue", &rows, &spellings);
        assert_eq!(counts.rank("hue", &rows).probabilities, None);
        let error = Spellings::read("colour\tNOUN\n").err().unwrap();
        assert!(error.to_string().contains("variants.tsv:1:"), "{error}");
    }

    #[test]
    fn the_ending_of_a_form() {
        assert_eq!(ending("a"), "a");
        assert_eq!(ending("the"), "the");
        assert_eq!(ending("houses"), "ses");
        assert_eq!(ending("café"), "afé");
        assert_eq!(ending("unwilling"), "un-ing");
        assert_eq!(ending("unit"), "nit");
    }

    #[test]
    fn wrong_counts_are_errors() {
        assert!(Counts::read("that\tPRON\n", "").is_err());
        assert!(Counts::read("", "that\tPRON\tmany\n").is_err());
    }
}
