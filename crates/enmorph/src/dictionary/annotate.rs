//! The analyses of the words of a sentence and the analysis of a document of the anySeg segmenter

use std::ops::Range;

use super::{Analysis, Dictionary, context, is_apostrophe};
use crate::Error;

/// Length of a part of a sentence in the analysis in context: the model analyzes a long sentence
/// by parts, so its memory does not grow with the input
pub const SENTENCE_CHUNK: usize = 256;
/// Sentences of a document that the analysis in context takes at a time
#[cfg(feature = "anyseg")]
pub(crate) const SENTENCE_GROUP: usize = 64;

/// Kinds of the pronouns after which `'s` is a verb: `it's`, `that's`, `what's`, `who's`,
/// `everything's`; after an indefinite pronoun it is a possessive (`someone's`)
const VERB_HOSTS: [&str; 5] = ["Prs", "Dem", "Int", "Rel", "Tot"];

/// The fields of a word in CoNLL-U by its most probable analysis
#[doc(hidden)]
#[derive(Clone, Debug, PartialEq)]
pub struct Fields<'d> {
    pub lemma: String,
    pub pos: &'d str,
    /// `None` without features
    pub feats: Option<&'d str>,
    /// The probability of the analysis; 0 without analyses
    pub prob: f64,
}

impl Dictionary {
    /// The analyses of the words of a sentence, each token given by its words, pushed to
    /// `analyses` in the order of the words: as `analyze` gives them, but the first word with a
    /// letter or a digit starts the sentence, where a capital says nothing of the case of the
    /// lemma (`The`, `May`), and the words of a token of several have the analyses that fit the
    /// token, with their shares among them: the word before `not` is an auxiliary (`do` of
    /// `don't`), `'s` after a pronoun or `that` is a verb (`it's`), after `let` the pronoun `us`
    /// and after another word a possessive (`Bush's`); another clitic is an auxiliary, a particle
    /// or a pronoun (`re` of `youre`), and the word before a verb a pronoun (`that` of `that's`)
    #[doc(hidden)]
    pub fn sentence_analyses<S: AsRef<str>>(
        &self,
        tokens: &[&[S]],
        analyses: &mut Vec<Vec<Analysis>>,
    ) {
        let mut start = true;
        for words in tokens {
            let first = analyses.len();
            for word in words.iter() {
                let word = word.as_ref();
                let starts = start && word.chars().any(char::is_alphanumeric);
                start &= !starts;
                analyses.push(self.analyze_at(word, starts));
            }
            for at in first + 1..analyses.len() {
                let (before, after) = analyses.split_at_mut(at);
                if let (Some(host), Some(clitic)) = (before.last_mut(), after.first_mut()) {
                    self.by_token(host, clitic, words[at - first].as_ref());
                }
            }
        }
    }

    /// The analyses of the words of sentences, each token given by its words: in context, as
    /// `analyze_sentences` orders them, or as `sentence_analyses` does
    #[doc(hidden)]
    pub fn sentences_analyses<S: AsRef<str>>(
        &self,
        sentences: &[&[&[S]]],
        context: bool,
    ) -> Result<Vec<Vec<Vec<Analysis>>>, Error> {
        if context {
            return self.analyze_sentences(sentences);
        }
        Ok((sentences.iter())
            .map(|tokens| {
                let mut analyses = Vec::new();
                self.sentence_analyses(tokens, &mut analyses);
                analyses
            })
            .collect())
    }

    /// The fields of CoNLL-U of the words of sentences by the first of their analyses, as
    /// `sentences_analyses` orders them, pushed to `fields`; a word without analyses is in lower
    /// case with the part of speech X
    #[doc(hidden)]
    pub fn sentences_fields<'d, S: AsRef<str>>(
        &'d self,
        sentences: &[&[&[S]]],
        context: bool,
        fields: &mut Vec<Fields<'d>>,
    ) -> Result<(), Error> {
        let analyses = self.sentences_analyses(sentences, context)?;
        let words =
            (sentences.iter()).flat_map(|tokens| tokens.iter().flat_map(|words| words.iter()));
        for (word, analyses) in words.zip(analyses.into_iter().flatten()) {
            fields.push(self.fields(word.as_ref(), analyses.into_iter().next()));
        }
        Ok(())
    }

    /// Analyses of the words of a sentence in context: the analyses of `analyze` ordered by the
    /// context model of the dictionary, by the probability of their part of speech and features
    /// in the sentence. Analyses that differ only in the lemma or in features the model does not
    /// read (`dog` and `Dog`) share that probability by their probabilities without context and
    /// keep their order, and a guess also weighs by its probability without context. The analyses
    /// that the chosen analyses of the neighbors rule out are left out: `'s` before `been` or
    /// `got` and `'d` before a past participle are only `have` (`it's been`, `I'd seen`), and
    /// `was` after `I` is of the first person. The first word with a letter or a digit starts the
    /// sentence, where a capital says nothing of the case of the lemma (`The`, `May`); a sentence
    /// longer than `SENTENCE_CHUNK` words is analyzed by parts. The model is read on the first
    /// call
    ///
    /// ```
    /// # #[cfg(feature = "bundled")] {
    /// let dictionary = enmorph::Dictionary::bundled()?;
    /// let sentence = dictionary.analyze_sentence(&["I", "can", "fish"])?;
    /// let pos = |analysis: &enmorph::Analysis| dictionary.ud_tag(analysis.ud).unwrap().pos();
    /// assert_eq!(pos(&sentence[1][0]), "AUX");
    /// assert_eq!(pos(&sentence[2][0]), "VERB");
    /// # }
    /// # Ok::<(), enmorph::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Context`] if the dictionary has no context model, [`Error::Format`] if its model
    /// is damaged
    pub fn analyze_sentence<S: AsRef<str>>(
        &self,
        words: &[S],
    ) -> Result<Vec<Vec<Analysis>>, Error> {
        let tokens: Vec<&[S]> = words.iter().map(std::slice::from_ref).collect();
        let mut sentences = self.analyze_sentences(&[&tokens])?;
        Ok(sentences.pop().unwrap_or_default())
    }

    /// Analyses in context of the words of sentences, each token given by its words: the
    /// analyses of `sentence_analyses` ordered as `analyze_sentence` orders them. The model runs
    /// over four sentences at once, and the analyses are those of every sentence alone
    #[doc(hidden)]
    pub fn analyze_sentences<S: AsRef<str>>(
        &self,
        sentences: &[&[&[S]]],
    ) -> Result<Vec<Vec<Vec<Analysis>>>, Error> {
        let context = self.context()?;
        let words: Vec<Vec<&str>> = (sentences.iter())
            .map(|tokens| {
                (tokens
                    .iter()
                    .flat_map(|words| words.iter())
                    .map(AsRef::as_ref))
                .collect()
            })
            .collect();
        // The parts of the sentences: the number of the sentence, its words and their analyses
        let mut parts = Vec::new();
        for (number, tokens) in sentences.iter().enumerate() {
            let mut analyses = Vec::with_capacity(words[number].len());
            self.sentence_analyses(tokens, &mut analyses);
            let mut analyses = analyses.into_iter();
            for range in sentence_parts(words[number].len(), SENTENCE_CHUNK) {
                let part: Vec<Vec<Analysis>> = analyses.by_ref().take(range.len()).collect();
                parts.push((number, range, part));
            }
        }
        let numbers: Vec<usize> = parts.iter().map(|&(number, _, _)| number).collect();
        let pieces = (parts.into_iter())
            .map(|(number, range, analyses)| context::Sentence {
                words: words[number][range.clone()].to_vec(),
                analyses,
                first: range.start == 0,
            })
            .collect();
        let mut result: Vec<Vec<Vec<Analysis>>> = words
            .iter()
            .map(|words| Vec::with_capacity(words.len()))
            .collect();
        for (number, analyses) in numbers.into_iter().zip(context.rank(pieces)) {
            result[number].extend(analyses);
        }
        for (words, analyses) in words.iter().zip(&mut result) {
            self.by_neighbors(words, analyses);
        }
        Ok(result)
    }

    /// The analyses in context that the analyses chosen for the next or the previous word rule
    /// out, which the model does not tell apart: `'s` before `been` and `got` is `has` (`it's
    /// been`, `there's been`), `'d` before a past participle is `had` (`I'd seen`), not `would`,
    /// and `was` after `I` is of the first person
    fn by_neighbors(&self, words: &[&str], analyses: &mut [Vec<Analysis>]) {
        let tag = |analysis: &Analysis| self.ud_tag(analysis.ud);
        let pos = |analysis: &Analysis| tag(analysis).map(|tag| tag.pos());
        let feat = |analysis: &Analysis, name: &str| tag(analysis).and_then(|tag| tag.feat(name));
        let have = |analysis: &Analysis| analysis.lemma == "have" && pos(analysis) == Some("AUX");
        for at in 0..analyses.len() {
            let Some(first) = analyses[at].first() else {
                continue;
            };
            // The next word but adverbs and `not`
            let next = || {
                (at + 1..analyses.len()).find(|&next| {
                    analyses[next]
                        .first()
                        .is_none_or(|first| !matches!(pos(first), Some("ADV" | "PART")))
                })
            };
            if matches!(first.lemma.as_str(), "be" | "'s" | "have") && s_clitic(words[at]) {
                let perfect = next().is_some_and(|next| {
                    let word = words[next].to_lowercase();
                    matches!(word.as_str(), "been" | "got" | "gotten")
                });
                if perfect {
                    // The token leaves no `have` after `there` and a noun (`there's been`)
                    if !analyses[at].iter().any(have) {
                        let found = self.analyze(words[at]);
                        if found.iter().any(have) {
                            analyses[at] = found;
                        }
                    }
                    fit(&mut analyses[at], have);
                }
            } else if matches!(first.lemma.as_str(), "would" | "have") && d_clitic(words[at]) {
                let participle = next().and_then(|next| Some((next, analyses[next].first()?)));
                if let Some((next, verb)) = participle
                    && matches!(pos(verb), Some("VERB" | "AUX"))
                    && feat(verb, "VerbForm") == Some("Part")
                    && feat(verb, "Tense") == Some("Past")
                    // `put` and `cut` are also the infinitive after `would`
                    && !words[next].eq_ignore_ascii_case(&verb.lemma)
                {
                    fit(&mut analyses[at], have);
                }
            } else if at > 0
                && first.lemma == "be"
                && feat(first, "Tense") == Some("Past")
                && feat(first, "Number") == Some("Sing")
                && analyses[at - 1].first().is_some_and(|before| {
                    pos(before) == Some("PRON")
                        && feat(before, "Person") == Some("1")
                        && feat(before, "Number") == Some("Sing")
                        && feat(before, "Case") == Some("Nom")
                })
            {
                let chosen = pos(first);
                fit(&mut analyses[at], |analysis| {
                    pos(analysis) == chosen
                        && analysis.lemma == "be"
                        && feat(analysis, "Person") == Some("1")
                        && feat(analysis, "Number") == Some("Sing")
                });
            }
        }
    }

    /// The analyses of a host and of the clitic `word` after it in one token that fit the token
    fn by_token(&self, host: &mut Vec<Analysis>, clitic: &mut Vec<Analysis>, word: &str) {
        let tag = |analysis: &Analysis| self.ud_tag(analysis.ud);
        let pos = |analysis: &Analysis| tag(analysis).map(|tag| tag.pos());
        let is =
            |analysis: &Analysis, parts: &[&str]| pos(analysis).is_some_and(|p| parts.contains(&p));
        if clitic
            .first()
            .is_some_and(|first| pos(first) == Some("PART") && first.lemma == "not")
        {
            fit(host, |analysis| is(analysis, &["AUX"]));
            return;
        }
        let verb = if s_clitic(word) {
            let Some(first) = host.first() else { return };
            let kind = tag(first).and_then(|tag| tag.feat("PronType"));
            if pos(first) == Some("VERB") && first.lemma == "let" {
                fit(clitic, |analysis| is(analysis, &["PRON"]));
                false
            } else if pos(first) == Some("SCONJ")
                || kind.is_some_and(|kind| VERB_HOSTS.contains(&kind))
            {
                // The verb of the existential `there` is a verb, not an auxiliary
                if pos(first) == Some("PRON") && first.lemma == "there" {
                    fit(clitic, |analysis| {
                        is(analysis, &["VERB"]) && analysis.lemma == "be"
                    });
                } else {
                    fit(clitic, |analysis| is(analysis, &["AUX", "VERB"]));
                }
                true
            } else {
                fit(clitic, |analysis| is(analysis, &["PART"]));
                false
            }
        } else {
            fit(clitic, |analysis| is(analysis, &["AUX", "PART", "PRON"]));
            clitic.first().is_some_and(|first| is(first, &["AUX"]))
        };
        if verb {
            fit(host, |analysis| is(analysis, &["PRON"]));
            // The `that` of `that's` is mostly a demonstrative, not a relative
            fit(host, |analysis| {
                is(analysis, &["PRON"])
                    && tag(analysis).and_then(|tag| tag.feat("PronType")) != Some("Rel")
            });
        }
    }

    /// The fields of CoNLL-U of an analysis of a word
    fn fields(&self, word: &str, analysis: Option<Analysis>) -> Fields<'_> {
        let tag = analysis
            .as_ref()
            .and_then(|analysis| self.ud_tag(analysis.ud));
        match (analysis, tag) {
            (Some(analysis), Some(tag)) => {
                let feats = self.feats.get_or_build(|| {
                    (self.ud_tags())
                        .map(|tag| (tag.feats().len() > 0).then(|| tag.feats_string().into()))
                        .collect()
                });
                let feats = feats
                    .get(usize::from(analysis.ud))
                    .and_then(Option::as_deref);
                Fields {
                    pos: tag.pos(),
                    feats,
                    prob: analysis.prob,
                    lemma: lemma_line(analysis.lemma),
                }
            }
            _ => Fields {
                lemma: lemma_line(word.to_lowercase()),
                pos: "X",
                feats: None,
                prob: 0.0,
            },
        }
    }

    /// Fills the columns LEMMA, UPOS and FEATS of the words of a document of the anySeg segmenter
    /// (the crate is `enmorph::anyseg`) with the most probable analysis of every word in the
    /// context of its sentence, as `analyze_sentence` orders the analyses; the earlier values of
    /// the columns are replaced. The words of a multiword token are analyzed by the token: `do`
    /// of `don't` is an auxiliary, `'s` after a pronoun is a verb (`it's`), after `let` the
    /// pronoun `us` and after a noun a possessive (`Bush's`), and `that` of `that's` is a
    /// pronoun. A word without analyses gets its lower case as the lemma and the part of speech X
    ///
    /// ```
    /// # #[cfg(feature = "bundled")] {
    /// use enmorph::anyseg::{Column, Segmenter};
    ///
    /// let dictionary = enmorph::Dictionary::bundled()?;
    /// let mut document = Segmenter::new("en").unwrap().segment("That's Bush's dog.");
    /// dictionary.annotate(&mut document)?;
    /// let lemmas: Vec<_> = (0..document.word_count())
    ///     .map(|word| document.column(Column::Lemma, word).unwrap())
    ///     .collect();
    /// assert_eq!(lemmas, ["that", "be", "Bush", "'s", "dog", "."]);
    /// # }
    /// # Ok::<(), enmorph::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// [`Error::Context`] if the dictionary has no context model, [`Error::Format`] if its model
    /// is damaged, [`Error::Document`] if the document does not take the columns
    #[cfg(feature = "anyseg")]
    #[cfg_attr(docsrs, doc(cfg(feature = "anyseg")))]
    pub fn annotate(&self, document: &mut anyseg::Document) -> Result<(), Error> {
        let fields = self.document_fields(document, true)?;
        set_fields(document, &fields)
    }

    /// `annotate` without the context model: the analyses of every word are ordered as
    /// `analyze` orders them, with the words of multiword tokens and the start of a sentence read
    /// as there
    ///
    /// # Errors
    ///
    /// [`Error::Document`] if the document does not take the columns
    #[cfg(feature = "anyseg")]
    #[cfg_attr(docsrs, doc(cfg(feature = "anyseg")))]
    pub fn annotate_without_context(&self, document: &mut anyseg::Document) -> Result<(), Error> {
        let fields = self.document_fields(document, false)?;
        set_fields(document, &fields)
    }

    /// The fields of every word of a document of the anySeg segmenter, as `annotate` gives them
    /// in context or without it
    #[cfg(feature = "anyseg")]
    pub(crate) fn document_fields(
        &self,
        document: &anyseg::Document,
        context: bool,
    ) -> Result<Vec<Fields<'_>>, Error> {
        if context {
            self.context()?;
        }
        let mut fields = Vec::with_capacity(document.word_count());
        let count = document.sentence_count();
        for start in (0..count).step_by(SENTENCE_GROUP) {
            let sentences = start..count.min(start + SENTENCE_GROUP);
            let words = (sentences.clone()).flat_map(|sentence| document.sentence(sentence).words);
            let analyses = self.document_analyses(document, sentences, context)?;
            for (word, list) in words.zip(analyses.into_iter().flatten()) {
                fields.push(self.fields(document.form(word), list.into_iter().next()));
            }
        }
        Ok(fields)
    }

    /// The analyses of the words of the sentences `sentences` of a document, in context or as
    /// `sentence_analyses` gives them
    #[cfg(feature = "anyseg")]
    pub(crate) fn document_analyses(
        &self,
        document: &anyseg::Document,
        sentences: Range<usize>,
        context: bool,
    ) -> Result<Vec<Vec<Vec<Analysis>>>, Error> {
        let forms: Vec<Vec<&str>> = (sentences.clone())
            .map(|sentence| {
                let words = document.sentence(sentence).words;
                words.map(|word| document.form(word)).collect()
            })
            .collect();
        let tokens: Vec<Vec<&[&str]>> = (sentences.zip(&forms))
            .map(|(sentence, forms)| {
                let sentence = document.sentence(sentence);
                let base = sentence.words.start;
                (sentence.tokens)
                    .map(|token| {
                        let words = document.token_words(token);
                        &forms[words.start - base..words.end - base]
                    })
                    .collect()
            })
            .collect();
        let sentences: Vec<&[&[&str]]> = tokens.iter().map(Vec::as_slice).collect();
        self.sentences_analyses(&sentences, context)
    }
}

/// Parts of a sentence of `len` words of `size` words each, except a tail of one word, which
/// would have no neighbors: the last two parts are then of `size - 1` and 2 words
fn sentence_parts(len: usize, size: usize) -> impl Iterator<Item = Range<usize>> {
    debug_assert!(size > 2);
    let count = len.div_ceil(size);
    let last = (count.max(1) - 1) * size;
    let bound = move |at: usize| at - usize::from(at == last && len > 1 && len % size == 1);
    (0..count).map(move |part| bound(part * size)..bound(((part + 1) * size).min(len)))
}

/// The columns LEMMA, UPOS and FEATS of the words of a document from their fields
#[cfg(feature = "anyseg")]
pub(crate) fn set_fields(
    document: &mut anyseg::Document,
    fields: &[Fields],
) -> Result<(), crate::Error> {
    use anyseg::Column;

    // The values go to the document as they are read: no column is copied first
    let values = |column| {
        fields.iter().map(move |word| match column {
            Column::Lemma => Some(word.lemma.as_str()),
            Column::Upos => Some(word.pos),
            _ => word.feats,
        })
    };
    let columns =
        [Column::Lemma, Column::Upos, Column::Feats].map(|column| (column, values(column)));
    document
        .set_columns(columns, None)
        .map_err(|err| crate::Error::Document(err.to_string()))
}

/// Keeps the analyses that `fits` takes, with their shares among them, if there are such
fn fit(analyses: &mut Vec<Analysis>, fits: impl Fn(&Analysis) -> bool) {
    if !analyses.iter().any(&fits) {
        return;
    }
    analyses.retain(&fits);
    let total: f64 = analyses.iter().map(|analysis| analysis.prob).sum();
    if total > 0.0 {
        for analysis in analyses.iter_mut() {
            analysis.prob /= total;
        }
    }
}

/// Whether a clitic is `'s` or its apostrophe alone: `it's`, `its` split as `it` + `s`, `James'`
fn s_clitic(word: &str) -> bool {
    let plain: String = (word.chars())
        .map(|c| {
            if is_apostrophe(c) || c == '`' {
                '\''
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect();
    matches!(plain.as_str(), "'s" | "s" | "'")
}

/// Whether a word is the clitic `'d`
fn d_clitic(word: &str) -> bool {
    let mut chars = word.chars();
    let apostrophe = chars
        .next()
        .is_some_and(|c| is_apostrophe(c) || c == '\'' || c == '`');
    apostrophe && matches!((chars.next(), chars.next()), (Some('d' | 'D'), None))
}

/// Tabs and line breaks, which a line of CoNLL-U cannot hold
const BREAKS: [char; 8] = [
    '\t', '\n', '\r', '\u{b}', '\u{c}', '\u{85}', '\u{2028}', '\u{2029}',
];

/// A word as one line of CoNLL-U, as anySeg writes a form there: a tab or a line break (CR LF
/// together) is a space
#[cfg(feature = "cli")]
pub(crate) fn one_line(word: &str) -> String {
    lemma_line(word.to_owned())
}

/// A lemma as one line of CoNLL-U, as `one_line`
fn lemma_line(lemma: String) -> String {
    if lemma.contains(BREAKS) {
        lemma.replace("\r\n", " ").replace(BREAKS, " ")
    } else {
        lemma
    }
}

#[cfg(all(test, feature = "bundled"))]
mod tests {
    use crate::{Analysis, Dictionary};

    /// The lemma and the part of speech of the first analysis of every word of a sentence of
    /// tokens, and the sum of the shares of the analyses of every word
    fn firsts(tokens: &[&[&str]]) -> Vec<(String, String, f64)> {
        let dictionary = Dictionary::bundled().unwrap();
        let mut analyses: Vec<Vec<Analysis>> = Vec::new();
        dictionary.sentence_analyses(tokens, &mut analyses);
        (analyses.iter())
            .map(|analyses| {
                let total: f64 = analyses.iter().map(|analysis| analysis.prob).sum();
                let first = &analyses[0];
                let pos = dictionary.ud_tag(first.ud).unwrap().pos();
                (
                    first.lemma.clone(),
                    pos.to_owned(),
                    (total * 1e9).round() / 1e9,
                )
            })
            .collect()
    }

    fn row(lemma: &str, pos: &str) -> (String, String, f64) {
        (lemma.into(), pos.into(), 1.0)
    }

    #[test]
    fn words_of_a_token() {
        for (tokens, expected) in [
            (
                &[&["do", "n't"][..], &["go"]][..],
                [row("do", "AUX"), row("not", "PART")],
            ),
            (&[&["it", "'s"]], [row("it", "PRON"), row("be", "AUX")]),
            (&[&["That", "’s"]], [row("that", "PRON"), row("be", "AUX")]),
            (
                &[&["Bush", "'s"]],
                [row("Bush", "PROPN"), row("'s", "PART")],
            ),
            (
                &[&["someone", "'s"]],
                [row("someone", "PRON"), row("'s", "PART")],
            ),
            (
                &[&["James", "'"]],
                [row("James", "PROPN"), row("'s", "PART")],
            ),
            (&[&["let", "'s"]], [row("let", "VERB"), row("we", "PRON")]),
            (
                &[&["there", "'s"]],
                [row("there", "PRON"), row("be", "VERB")],
            ),
            (&[&["you", "re"]], [row("you", "PRON"), row("be", "AUX")]),
            (&[&["I", "'m"]], [row("I", "PRON"), row("be", "AUX")]),
        ] {
            assert_eq!(firsts(tokens)[..2], expected, "{tokens:?}");
        }
        // Without an analysis that fits the token a word keeps all of its own
        assert_eq!(firsts(&[&["dog", "n't"]])[0], firsts(&[&["dog"]])[0]);
        let dictionary = Dictionary::bundled().unwrap();
        let mut fields = Vec::new();
        (dictionary.sentences_fields(&[&[&["That", "'s"]]], false, &mut fields)).unwrap();
        assert_eq!(fields[0].feats, Some("Number=Sing|PronType=Dem"));
    }

    #[test]
    fn by_the_neighbors() {
        let dictionary = Dictionary::bundled().unwrap();
        // The lemmas and persons of all analyses of a word of a sentence of tokens in context
        let all = |tokens: &[&[&str]], at: usize| -> Vec<(String, Option<String>)> {
            let sentence = dictionary.analyze_sentences(&[tokens]).unwrap().remove(0);
            (sentence[at].iter())
                .map(|analysis| {
                    let person = dictionary.ud_tag(analysis.ud).unwrap().feat("Person");
                    (analysis.lemma.clone(), person.map(str::to_owned))
                })
                .collect()
        };
        let lemmas = |tokens: &[&[&str]], at: usize| -> Vec<String> {
            all(tokens, at)
                .into_iter()
                .map(|(lemma, _)| lemma)
                .collect()
        };
        // `'s` and `'d` of a perfect are only `have`, also where the token rules it out
        for (tokens, at) in [
            (
                &[&["It", "'s"][..], &["been"], &["a"], &["while"], &["."]][..],
                1,
            ),
            (
                &[&["There", "'s"], &["been"], &["a"], &["mistake"], &["."]],
                1,
            ),
            (
                &[&["The"], &["weather", "'s"], &["been"], &["bad"], &["."]],
                2,
            ),
            (&[&["I", "'d"], &["seen"], &["it"], &["."]], 1),
            (
                &[&["He", "'d"], &["been"], &["there"], &["before"], &["."]],
                1,
            ),
        ] {
            let found = lemmas(tokens, at);
            assert!(
                found.iter().all(|lemma| lemma == "have"),
                "{tokens:?}: {found:?}"
            );
        }
        assert_eq!(
            lemmas(&[&["I", "'d"], &["put"], &["it"], &["."]], 1)[0],
            "would"
        );
        assert_eq!(lemmas(&[&["There", "'s"], &["time"], &["."]], 1)[0], "be");
        // `was` after `I` is only of the first person
        for tokens in [
            &[&["I"][..], &["was"], &["there"], &["."]][..],
            &[&["I"], &["was"], &["appalled"], &["."]],
        ] {
            let found = all(tokens, 1);
            let first = |(lemma, person): &(String, Option<String>)| {
                lemma == "be" && person.as_deref() == Some("1")
            };
            assert!(found.iter().all(first), "{tokens:?}: {found:?}");
        }
    }

    #[test]
    fn start_of_a_sentence() {
        let dictionary = Dictionary::bundled().unwrap();
        // The first word with a letter or a digit: a capital there says nothing of the lemma
        let started = firsts(&[&["\""], &["May"], &["I"], &["go"]]);
        assert_eq!(started[1].0, "may");
        let inside = firsts(&[&["in"], &["May"]]);
        assert_eq!(inside[1].0, dictionary.analyze("May")[0].lemma);
        assert_eq!(firsts(&[&["Glass"]])[0].0, "glass");
    }

    #[cfg(feature = "anyseg")]
    #[test]
    fn annotate() {
        use anyseg::{Column, Segmenter, read_conllu};

        let dictionary = Dictionary::bundled().unwrap();
        let segmenter = Segmenter::new("en").unwrap();
        let columns = |document: &anyseg::Document| -> Vec<(String, String, String)> {
            (0..document.word_count())
                .map(|word| {
                    let column = |name| document.column(name, word).unwrap_or("_").to_owned();
                    (
                        column(Column::Lemma),
                        column(Column::Upos),
                        column(Column::Feats),
                    )
                })
                .collect()
        };
        let mut document = segmenter.segment("I don't know.\n\nThey're here.");
        dictionary.annotate(&mut document).unwrap();
        let annotated = columns(&document);
        let lemmas: Vec<&str> = annotated
            .iter()
            .map(|(lemma, _, _)| lemma.as_str())
            .collect();
        assert_eq!(
            lemmas,
            ["I", "do", "not", "know", ".", "they", "be", "here", "."]
        );
        assert_eq!(annotated[2].2, "Polarity=Neg");
        assert_eq!(annotated[4].2, "_");
        // The columns of a document read from CoNLU-U are replaced; a line break of a form is a
        // space of its lemma, and a word without analyses is in lower case
        let mut read = read_conllu(
            "1\tQzxw\tx\tNOUN\t_\tA=B\t_\t_\t_\t_\n2\tq\u{2028}Z\t_\t_\t_\t_\t_\t_\t_\t_\n\n",
        )
        .unwrap()
        .remove(0);
        dictionary.annotate(&mut read).unwrap();
        assert_eq!(
            columns(&read),
            [
                ("Qzxw".into(), "PROPN".into(), "Number=Sing".into()),
                ("q z".into(), "X".into(), "_".into())
            ]
        );
        let mut empty = segmenter.segment(" \n");
        dictionary.annotate(&mut empty).unwrap();
        assert_eq!(empty.word_count(), 0);
    }
}
