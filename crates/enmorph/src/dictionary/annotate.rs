//! The analyses of the words of a sentence and the analysis of a document of the anySeg segmenter

use super::{Analysis, Dictionary, is_apostrophe};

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

    /// The fields of CoNLL-U of the words of a sentence by the first of their analyses, as
    /// `sentence_analyses` orders them, pushed to `fields`; a word without analyses is in lower
    /// case with the part of speech X
    #[doc(hidden)]
    pub fn sentence_fields<'d, S: AsRef<str>>(
        &'d self,
        tokens: &[&[S]],
        fields: &mut Vec<Fields<'d>>,
    ) {
        let mut analyses = Vec::new();
        self.sentence_analyses(tokens, &mut analyses);
        let words = tokens.iter().flat_map(|words| words.iter());
        for (word, analyses) in words.zip(analyses) {
            fields.push(self.fields(word.as_ref(), analyses.into_iter().next()));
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
    /// (the crate is `enmorph::anyseg`) with the most probable analysis of every word. The first
    /// word with a letter or a digit starts its sentence: a capital there says nothing of the case
    /// of the lemma (`The`, `May`). The words of a multiword token are analyzed by the token:
    /// `do` of `don't` is an auxiliary, `'s` after a pronoun is a verb (`it's`), after `let` the
    /// pronoun `us` and after a noun a possessive (`Bush's`), and `that` of `that's` is a pronoun.
    /// A word without analyses gets its lower case as the lemma and the part of speech X; the
    /// earlier values of the columns are replaced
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
    /// [`Error::Document`](crate::Error::Document) if the document does not take the columns
    #[cfg(feature = "anyseg")]
    #[cfg_attr(docsrs, doc(cfg(feature = "anyseg")))]
    pub fn annotate(&self, document: &mut anyseg::Document) -> Result<(), crate::Error> {
        let fields = self.document_fields(document);
        set_fields(document, &fields)
    }

    /// The fields of every word of a document of the anySeg segmenter, as `annotate` gives them
    #[cfg(feature = "anyseg")]
    pub(crate) fn document_fields(&self, document: &anyseg::Document) -> Vec<Fields<'_>> {
        let mut fields = Vec::with_capacity(document.word_count());
        for sentence in 0..document.sentence_count() {
            with_tokens(document, sentence, |tokens| {
                self.sentence_fields(tokens, &mut fields);
            });
        }
        fields
    }
}

/// Calls `f` with the forms of the words of every token of a sentence of a document
#[cfg(feature = "anyseg")]
pub(crate) fn with_tokens<T>(
    document: &anyseg::Document,
    sentence: usize,
    f: impl FnOnce(&[&[&str]]) -> T,
) -> T {
    let sentence = document.sentence(sentence);
    let forms: Vec<&str> = (sentence.words.clone())
        .map(|word| document.form(word))
        .collect();
    let base = sentence.words.start;
    let tokens: Vec<&[&str]> = (sentence.tokens)
        .map(|token| {
            let words = document.token_words(token);
            &forms[words.start - base..words.end - base]
        })
        .collect();
    f(&tokens)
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
        dictionary.sentence_fields(&[&["That", "'s"]], &mut fields);
        assert_eq!(fields[0].feats, Some("Number=Sing|PronType=Dem"));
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
