//! Context model: the choice of the analysis of a word by the words of its sentence. The input of
//! a word is its shape, its form, its endings and the tags of its analyses; a BiLSTM runs over the
//! sentence, and the score of an analysis is a dot product with the vector of its word. The
//! weights are a section of the dictionary, the file of `scripts/train_context.py`: a signature,
//! a version and entries "name, kind, data", numbers little-endian

use std::collections::HashMap;
use std::fmt::Write;

use super::weights::{
    self, BATCH, Entries, FUSED, Lstm, MAX_DIM, Matrix, Tiled, Value, add, bilstm, dot,
};
use super::{Analysis, Source};
use crate::Error;
use crate::ud::UdTags;

const MAGIC: &[u8; 8] = b"ENMCTX\0\0";
const FORMAT: u32 = 1;
const WHAT: &str = "context model";
/// Rows of the table of word shapes (`shape`)
const SHAPES: usize = 64;
/// Sources of analyses in the order of the rows of the table `source`
const SOURCES: [Source; 3] = [Source::Dictionary, Source::Rule, Source::Guess];

fn invalid(message: &str) -> Error {
    weights::invalid(WHAT, message)
}

/// Entries of the file of weights of the context model
fn read(data: &[u8]) -> Result<Entries<'_>, Error> {
    weights::read(data, MAGIC, FORMAT, WHAT)
}

/// Weights of the context model
#[derive(Debug)]
pub(crate) struct Model {
    kmax: usize,
    suffix_max: usize,
    words: HashMap<String, u32>,
    suffixes: HashMap<String, u32>,
    /// Number of a tag of an analysis from 1: `P=` part of speech, `F=` feature and value, `C=`
    /// part of speech and features together
    tags: HashMap<String, u32>,
    /// Tags of the parts of speech and features of the dictionary the model was trained with
    #[cfg_attr(not(feature = "build"), allow(dead_code))]
    inventory: Vec<String>,
    word: Matrix,
    suffix: Matrix,
    shape: Matrix,
    tag_in: Matrix,
    tag_out: Matrix,
    tag_bias: Matrix,
    source: Matrix,
    input: Tiled,
    input_bias: Vec<f32>,
    lstm: Vec<[Lstm; 2]>,
    norm_weight: Vec<f32>,
    norm_bias: Vec<f32>,
    query: Matrix,
    query_bias: Vec<f32>,
}

/// The data the model was trained on: the entry `sources` of the file of weights, a JSON string
#[cfg(any(test, feature = "build"))]
pub(crate) fn sources(data: &[u8]) -> Result<String, Error> {
    match read(data)?.take("sources")? {
        Value::Strings(strings) if strings.len() == 1 => Ok(strings[0].to_owned()),
        _ => Err(invalid("sources are not one string")),
    }
}

impl Model {
    /// Weights from a file of `scripts/train_context.py`: the sizes of all matrices are checked
    pub fn parse(data: &[u8]) -> Result<Self, Error> {
        let mut entries = read(data)?;
        let Value::Numbers(config) = entries.take("config")? else {
            return Err(invalid("config are not numbers"));
        };
        let &[d, layers, dw, ds, dc, dshape, kmax, suffix_max] = config.as_slice() else {
            return Err(invalid("config are not 8 numbers"));
        };
        let [d, layers, dw, ds, dc, dshape, kmax, suffix_max] =
            [d, layers, dw, ds, dc, dshape, kmax, suffix_max].map(|value| value as usize);
        if [d, dw, ds, dc, dshape, kmax, suffix_max]
            .iter()
            .any(|&value| value == 0 || value > MAX_DIM)
            || layers == 0
            || layers > 8
            || d % 2 != 0
            || suffix_max > 16
        {
            return Err(invalid("wrong sizes in config"));
        }
        // Rows 0 and 1 of the tables of words and endings are the empty and the unknown one, row 0
        // of tags is the empty one
        let words = entries.index("words", 2)?;
        let suffixes = entries.index("suffixes", 2)?;
        let tags = entries.index("tags", 1)?;
        let inventory = (entries.strings("inventory")?.iter())
            .map(|text| (*text).to_owned())
            .collect();
        let hidden = d / 2;
        let din = dshape + dc + dw + suffix_max * ds;
        let mut lstm = Vec::with_capacity(layers);
        for layer in 0..layers {
            let mut cell = |direction: &str| -> Result<Lstm, Error> {
                let prefix = format!("lstm.{layer}.{direction}");
                Ok(Lstm {
                    input: Tiled::new(&entries.matrix(&format!("{prefix}.ih"), 4 * hidden, d)?),
                    hidden: Tiled::new(&entries.matrix(
                        &format!("{prefix}.hh"),
                        4 * hidden,
                        hidden,
                    )?),
                    bias: entries.vector(&format!("{prefix}.bias"), 4 * hidden)?,
                })
            };
            lstm.push([cell("forward")?, cell("backward")?]);
        }
        Ok(Model {
            kmax,
            suffix_max,
            word: entries.matrix("word", words.len() + 2, dw)?,
            suffix: entries.matrix("suffix", suffixes.len() + 2, ds)?,
            shape: entries.matrix("shape", SHAPES, dshape)?,
            tag_in: entries.matrix("tag_in", tags.len() + 1, dc)?,
            tag_out: entries.matrix("tag_out", tags.len() + 1, dc)?,
            tag_bias: entries.matrix("tag_bias", tags.len() + 1, 1)?,
            source: entries.matrix("source", SOURCES.len(), dc)?,
            input: Tiled::new(&entries.matrix("input.weight", d, din)?),
            input_bias: entries.vector("input.bias", d)?,
            lstm,
            norm_weight: entries.vector("norm.weight", d)?,
            norm_bias: entries.vector("norm.bias", d)?,
            query: entries.matrix("query.weight", dc, d)?,
            query_bias: entries.vector("query.bias", dc)?,
            words,
            suffixes,
            tags,
            inventory,
        })
    }
}

/// A sentence or a part of it for `Context::rank`: its words, their analyses and whether they
/// start the sentence
#[derive(Debug)]
pub(crate) struct Sentence<'a> {
    pub words: Vec<&'a str>,
    pub analyses: Vec<Vec<Analysis>>,
    pub first: bool,
}

/// The model and, for every UD tag of the dictionary, the sums of the rows of the tags of an
/// analysis: input, output and bias
#[derive(Debug)]
pub(crate) struct Context {
    model: Model,
    tag_in: Vec<f32>,
    tag_out: Vec<f32>,
    tag_bias: Vec<f32>,
    /// Number of the part of speech and features the model reads of every UD tag: tags of one
    /// number differ only in features it does not read
    class: Vec<u32>,
}

impl Context {
    pub fn new(model: Model, ud: &UdTags) -> Self {
        let dc = model.tag_in.cols;
        let size = ud.len();
        let mut context = Context {
            tag_in: vec![0.0; size * dc],
            tag_out: vec![0.0; size * dc],
            tag_bias: vec![0.0; size],
            class: Vec::with_capacity(size),
            model,
        };
        let mut classes: HashMap<String, u32> = HashMap::new();
        let mut feats: Vec<(&str, &str)> = Vec::new();
        let mut name = String::new();
        let mut rows = Vec::new();
        for (number, tag) in ud.iter().enumerate() {
            feats.clear();
            feats.extend(tag.model_feats());
            // As `sorted` of Python orders them in the training script: by the bytes of the name
            feats.sort_unstable();
            let joined = (feats.iter())
                .map(|(feat, value)| format!("{feat}={value}"))
                .collect::<Vec<_>>()
                .join("|");
            rows.clear();
            let mut find = |name: &str| rows.extend(context.model.tags.get(name).copied());
            name.clear();
            let _ = write!(name, "P={}", tag.pos());
            find(&name);
            for (feat, value) in &feats {
                name.clear();
                let _ = write!(name, "F={feat}={value}");
                find(&name);
            }
            name.clear();
            let _ = write!(name, "C={}|{joined}", tag.pos());
            find(&name);
            let next = classes.len() as u32;
            context
                .class
                .push(*classes.entry(name.clone()).or_insert(next));
            for &row in &rows {
                let row = row as usize;
                add(
                    &mut context.tag_in[number * dc..(number + 1) * dc],
                    context.model.tag_in.row(row),
                );
                add(
                    &mut context.tag_out[number * dc..(number + 1) * dc],
                    context.model.tag_out.row(row),
                );
                context.tag_bias[number] += context.model.tag_bias.row(row)[0];
            }
        }
        context
    }

    /// Tags of the parts of speech and features of the dictionary `ud` that the dictionary of
    /// the training of the model had not
    #[cfg(feature = "build")]
    pub fn gaps(&self, ud: &UdTags) -> Vec<String> {
        let known: std::collections::HashSet<&str> =
            self.model.inventory.iter().map(String::as_str).collect();
        let mut gaps: Vec<String> = (ud.iter())
            .flat_map(|tag| {
                std::iter::once(format!("P={}", tag.pos())).chain(
                    tag.model_feats()
                        .map(|(name, value)| format!("F={name}={value}")),
                )
            })
            .filter(|name| !known.contains(name.as_str()))
            .collect();
        gaps.sort_unstable();
        gaps.dedup();
        gaps
    }

    /// Place of the sums of an analysis among the sums of the tags
    fn slot(&self, analysis: &Analysis) -> Option<usize> {
        let at = usize::from(analysis.ud);
        (at < self.tag_bias.len()).then_some(at)
    }

    fn sums<'a>(&self, table: &'a [f32], analysis: &Analysis) -> &'a [f32] {
        let dc = self.model.tag_in.cols;
        self.slot(analysis)
            .map_or(&[], |at| &table[at * dc..(at + 1) * dc])
    }

    /// Analyses of the words of sentences by the score of the model, highest first; the
    /// probability is the share in the context. A sentence is its words, their analyses and
    /// whether they start the sentence (`first`): its start is the first word with a letter or a
    /// digit. The model sees the first `kmax` analyses of a word, the others follow them with the
    /// probability 0. The BiLSTM runs over four sentences at once, and the analyses of a sentence
    /// are those of it alone to the last bit
    pub fn rank(&self, sentences: Vec<Sentence<'_>>) -> Vec<Vec<Vec<Analysis>>> {
        // A build for x86-64 knows no fused multiply-add and no AVX2: a processor that has them
        // takes the copy of the model built for them, whose scores are those of arm64 to the last
        // bit
        #[cfg(target_arch = "x86_64")]
        if !FUSED && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the processor has the features of the function
            return unsafe { self.rank_fused(sentences) };
        }
        self.rank_with::<FUSED>(sentences)
    }

    /// `rank` with the instructions of AVX2 and the fused multiply-add
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn rank_fused(&self, sentences: Vec<Sentence<'_>>) -> Vec<Vec<Vec<Analysis>>> {
        self.rank_with::<true>(sentences)
    }

    /// `rank` with the fused multiply-add if `FMA`; inlined into each copy with its instructions.
    /// The products go in loops, not in closures: a closure that is not inlined has none of the
    /// instructions of the copy
    #[inline(always)]
    fn rank_with<const FMA: bool>(&self, sentences: Vec<Sentence<'_>>) -> Vec<Vec<Vec<Analysis>>> {
        let mut hidden = Vec::with_capacity(sentences.len());
        for sentence in &sentences {
            hidden.push(self.input::<FMA>(sentence));
        }
        // Four sentences of close lengths go together: the longest first, so the steps of a batch
        // are mostly those of all four
        let mut order: Vec<usize> = (0..sentences.len()).collect();
        order.sort_by_key(|&at| std::cmp::Reverse(sentences[at].words.len()));
        let d = self.model.input.rows;
        for batch in order.chunks(BATCH) {
            let mut states: Vec<Vec<f32>> = (batch.iter())
                .map(|&at| std::mem::take(&mut hidden[at]))
                .collect();
            for layer in &self.model.lstm {
                states = bilstm::<FMA>(layer, &states, d);
            }
            for (&at, states) in batch.iter().zip(states) {
                hidden[at] = states;
            }
        }
        let mut result = Vec::with_capacity(sentences.len());
        for (sentence, hidden) in sentences.into_iter().zip(&hidden) {
            result.push(self.scores(sentence.analyses, hidden));
        }
        result
    }

    /// The input of the BiLSTM for the words of a sentence, `n × d`: the input of a word is its
    /// shape, the mean of the tags of its analyses, the form and its endings
    #[inline(always)]
    fn input<const FMA: bool>(&self, sentence: &Sentence<'_>) -> Vec<f32> {
        let model = &self.model;
        let (words, n) = (sentence.words.as_slice(), sentence.words.len());
        let (d, dc) = (model.input.rows, model.tag_in.cols);
        let din = model.input.cols;
        let mut x = vec![0.0f32; n * din];
        let lead = (words.iter().position(|word| kind(word) != 0)).filter(|_| sentence.first);
        // The capitals of a sentence all in capitals say nothing of its words
        let shouted = in_capitals(words);
        let (mut normal, mut key) = (String::new(), String::new());
        for (t, (word, list)) in words.iter().zip(&sentence.analyses).enumerate() {
            let row = &mut x[t * din..(t + 1) * din];
            let (shape_row, rest) = row.split_at_mut(model.shape.cols);
            lowercase(word, &mut normal);
            let form = if shouted { normal.as_str() } else { word };
            shape_row.copy_from_slice(model.shape.row(shape(form, lead == Some(t))));
            let (mean, rest) = rest.split_at_mut(dc);
            let seen = &list[..list.len().min(model.kmax)];
            for analysis in seen {
                add(mean, self.sums(&self.tag_in, analysis));
            }
            for value in mean.iter_mut() {
                *value /= seen.len().max(1) as f32;
            }
            let (word_row, rest) = rest.split_at_mut(model.word.cols);
            let number = model.words.get(normal.as_str()).copied().unwrap_or(1);
            word_row.copy_from_slice(model.word.row(number as usize));
            let letters = normal.chars().count();
            for (n, out) in (1..=model.suffix_max).zip(rest.chunks_exact_mut(model.suffix.cols)) {
                suffix_key(&normal, letters, n, &mut key);
                let number = model.suffixes.get(key.as_str()).copied().unwrap_or(1);
                out.copy_from_slice(model.suffix.row(number as usize));
            }
        }
        let mut hidden = vec![0.0f32; n * d];
        model
            .input
            .apply_all::<FMA>(&x, &model.input_bias, &mut hidden);
        for value in &mut hidden {
            *value = value.max(0.0);
        }
        hidden
    }

    /// The analyses of the words of a sentence by their scores for the output of the BiLSTM
    #[inline(always)]
    fn scores(&self, analyses: Vec<Vec<Analysis>>, hidden: &[f32]) -> Vec<Vec<Analysis>> {
        let model = &self.model;
        let (d, dc) = (model.input.rows, model.tag_in.cols);
        let mut query = vec![0.0f32; dc];
        let mut normed = vec![0.0f32; d];
        let mut result = Vec::with_capacity(analyses.len());
        for (t, mut list) in analyses.into_iter().enumerate() {
            let h = &hidden[t * d..(t + 1) * d];
            let (mut sum, mut squares) = (0.0f32, 0.0f32);
            for value in h {
                sum += value;
            }
            let mean = sum / d as f32;
            for value in h {
                squares += (value - mean) * (value - mean);
            }
            let variance = squares / d as f32;
            let scale = 1.0 / (variance + 1e-5).sqrt();
            for (i, value) in normed.iter_mut().enumerate() {
                *value = (h[i] - mean) * scale * model.norm_weight[i] + model.norm_bias[i];
            }
            model.query.apply(&normed, &mut query);
            add(&mut query, &model.query_bias);
            let seen = list.len().min(model.kmax);
            let shares = self.shares(&list[..seen]);
            let mut scored: Vec<(Analysis, f64)> = list.drain(..seen).zip(shares).collect();
            for (analysis, _) in &mut scored {
                // The model reads the tags of a guess, not the endings it comes from
                let prior = match analysis.source {
                    Source::Guess => analysis.prob.max(f64::MIN_POSITIVE).ln(),
                    _ => 0.0,
                };
                analysis.prob = f64::from(self.score(&query, analysis)) + prior;
            }
            for analysis in &mut list {
                analysis.prob = 0.0;
            }
            softmax(&mut scored);
            list.splice(0..0, scored.into_iter().map(|(analysis, _)| analysis));
            result.push(list);
        }
        result
    }

    /// For every analysis, its part of the probability of the analyses that the model cannot tell
    /// from it, of one source and of a UD tag of one class: they differ in the lemma or in
    /// features the model does not read (`dog` and `Dog`, `'s` of `be` and of `have`), and their
    /// probability in context goes to them by their probabilities before it. A guess is told from
    /// the others by its probability, which its score has
    fn shares(&self, analyses: &[Analysis]) -> Vec<f64> {
        let key = |analysis: &Analysis| {
            let class = self.class.get(usize::from(analysis.ud)).copied();
            (class, analysis.source)
        };
        (analyses.iter())
            .map(|analysis| {
                if analysis.source == Source::Guess {
                    return 1.0;
                }
                let alike = || (analyses.iter()).filter(|other| key(other) == key(analysis));
                let (count, total) = alike().fold((0usize, 0.0), |(count, total), other| {
                    (count + 1, total + other.prob)
                });
                if total > 0.0 {
                    analysis.prob / total
                } else {
                    1.0 / count as f64
                }
            })
            .collect()
    }

    /// Score of an analysis for the query vector of its word
    #[inline(always)]
    fn score(&self, query: &[f32], analysis: &Analysis) -> f32 {
        let source = (SOURCES.iter())
            .position(|&source| source == analysis.source)
            .unwrap_or(0);
        let bias = self.slot(analysis).map_or(0.0, |at| self.tag_bias[at]);
        dot(query, self.sums(&self.tag_out, analysis))
            + dot(query, self.model.source.row(source))
            + bias
    }
}

/// Analyses with their scores in `prob` by the score, highest first, with the probabilities of
/// softmax over the groups of analyses the model cannot tell apart, each group once, shared by
/// the shares of its analyses; equal scores keep the dictionary order
fn softmax(analyses: &mut [(Analysis, f64)]) {
    analyses.sort_by(|a, b| b.0.prob.total_cmp(&a.0.prob));
    let Some(top) = analyses.first().map(|(analysis, _)| analysis.prob) else {
        return;
    };
    let mut total = 0.0;
    for (analysis, share) in analyses.iter_mut() {
        analysis.prob = (analysis.prob - top).exp() * *share;
        total += analysis.prob;
    }
    for (analysis, _) in analyses {
        analysis.prob /= total;
    }
}

/// A word in lower case, as `str::to_lowercase` gives it, into `out`
fn lowercase(word: &str, out: &mut String) {
    out.clear();
    // Only the final sigma depends on the letters around it
    if word.contains('Σ') {
        out.push_str(&word.to_lowercase());
    } else {
        out.extend(word.chars().flat_map(char::to_lowercase));
    }
}

/// Words with letters that a sentence all in capitals has at least: a shorter one is mostly a
/// heading of names
const SHOUTED_WORDS: usize = 8;

/// Whether a sentence is all in capitals: no lowercase letter, `SHOUTED_WORDS` words with letters
/// or more, two of them of several letters
fn in_capitals(words: &[&str]) -> bool {
    let (mut cased, mut long) = (0, 0);
    for word in words {
        if word.chars().any(char::is_lowercase) {
            return false;
        }
        let letters = word.chars().filter(|c| c.is_alphabetic()).count();
        cased += usize::from(letters > 0);
        long += usize::from(letters > 1);
    }
    cased >= SHOUTED_WORDS && long >= 2
}

/// Key of the ending of `n` letters of a word of `letters` letters with the start mark `^`: the
/// length and the ending
fn suffix_key(word: &str, letters: usize, n: usize, key: &mut String) {
    key.clear();
    let _ = write!(key, "{n}");
    if n > letters {
        key.push('^');
        key.push_str(word);
    } else {
        let start = (word.char_indices().nth(letters - n)).map_or(0, |(at, _)| at);
        key.push_str(&word[start..]);
    }
}

/// Shape of a word, as `shape` of `scripts/train_context.py`: no letters and digits, ASCII digits
/// only, with digits, lower case, upper case, a capital letter first or mixed; the start of the
/// sentence, a hyphen and a dot in a word longer than one character
fn shape(word: &str, first: bool) -> usize {
    kind(word) * 8
        + 4 * usize::from(first)
        + 2 * usize::from(word.contains('-'))
        + usize::from(word.contains('.') && word.chars().nth(1).is_some())
}

/// Kind of the letters and digits of a word for `shape`: 5 is a capital letter first
fn kind(word: &str) -> usize {
    let (mut chars, mut digits, mut letters, mut upper, mut lower) = (0, 0, 0, 0, 0);
    // Whether the first letter is a capital one and whether another one is
    let (mut first, mut later) = (false, false);
    for c in word.chars() {
        chars += 1;
        digits += usize::from(c.is_ascii_digit());
        if c.is_alphabetic() {
            let capital = c.is_uppercase();
            if letters == 0 {
                first = capital;
            } else {
                later |= capital;
            }
            letters += 1;
            upper += usize::from(capital);
            lower += usize::from(c.is_lowercase());
        }
    }
    if digits == 0 && letters == 0 {
        0
    } else if digits == chars {
        1
    } else if digits > 0 {
        2
    } else if upper == 0 {
        3
    } else if lower == 0 && letters > 1 {
        4
    } else if first && !later {
        5
    } else {
        6
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::Dictionary;
    use crate::builder::Builder;
    use crate::dictionary::weights::tests::{entry, matrix, strings};

    const DEMONSTRATIVE: &str = "Number=Sing|PronType=Dem";

    /// Weights of a small model (d = 2): all weights are zeros but the biases of the tags `bias`,
    /// so the tags order the analyses
    pub(crate) fn weights(bias: &[(&str, f32)]) -> Vec<u8> {
        let tags: Vec<&str> = bias.iter().map(|&(tag, _)| tag).collect();
        let n = tags.len() + 1;
        let mut entries = Vec::new();
        let mut count = 0u32;
        let mut add = |name: &str, kind: u8, body: Vec<u8>| {
            entry(&mut entries, name, kind, &body);
            count += 1;
        };
        let config = [2u32, 1, 1, 1, 1, 1, 32, 4];
        let mut body = (config.len() as u32).to_le_bytes().to_vec();
        config
            .iter()
            .for_each(|value| body.extend_from_slice(&value.to_le_bytes()));
        add("config", 3, body);
        add("sources", 0, strings(&[r#"{"release": "r2.19"}"#]));
        add("words", 0, strings(&["that"]));
        add("suffixes", 0, strings(&[]));
        add("tags", 0, strings(&tags));
        add("inventory", 0, strings(&["P=PRON", "P=SCONJ", "P=VERB"]));
        let biases: Vec<f32> = std::iter::once(0.0)
            .chain(bias.iter().map(|&(_, b)| b))
            .collect();
        for (name, rows, cols, values) in [
            ("word", 3, 1, &[][..]),
            ("suffix", 2, 1, &[]),
            ("shape", SHAPES, 1, &[]),
            ("tag_in", n, 1, &[]),
            ("tag_out", n, 1, &[]),
            ("tag_bias", n, 1, &biases[..]),
            ("source", SOURCES.len(), 1, &[]),
            ("input.weight", 2, 7, &[]),
            ("input.bias", 1, 2, &[]),
            ("lstm.0.forward.ih", 4, 2, &[]),
            ("lstm.0.forward.hh", 4, 1, &[]),
            ("lstm.0.forward.bias", 1, 4, &[]),
            ("lstm.0.backward.ih", 4, 2, &[]),
            ("lstm.0.backward.hh", 4, 1, &[]),
            ("lstm.0.backward.bias", 1, 4, &[]),
            ("norm.weight", 1, 2, &[]),
            ("norm.bias", 1, 2, &[]),
            ("query.weight", 1, 2, &[]),
            ("query.bias", 1, 1, &[]),
        ] {
            add(name, 1, matrix(rows, cols, values));
        }
        let mut data = MAGIC.to_vec();
        data.extend_from_slice(&FORMAT.to_le_bytes());
        data.extend_from_slice(&count.to_le_bytes());
        data.extend_from_slice(&entries);
        data
    }

    /// A dictionary of `that` (a conjunction and a pronoun) and `came` with the model of
    /// `weights`
    pub(crate) fn dictionary(model: Option<Vec<u8>>) -> Dictionary {
        Dictionary::from_bytes(&dictionary_bytes(model)).unwrap()
    }

    pub(crate) fn dictionary_bytes(model: Option<Vec<u8>>) -> Vec<u8> {
        let mut builder = Builder::new();
        builder.meta("{}");
        let verb = "Mood=Ind|Number=Sing|Person=3|Tense=Past|VerbForm=Fin";
        builder.add_form("that", "SCONJ", "that", "").unwrap();
        builder
            .add_form("that", "PRON", "that", DEMONSTRATIVE)
            .unwrap();
        builder.add_form("come", "VERB", "came", verb).unwrap();
        if let Some(model) = model {
            builder.context(model).unwrap();
        }
        builder.build().unwrap()
    }

    fn pos<'d>(dictionary: &'d Dictionary, analysis: &Analysis) -> &'d str {
        dictionary.ud_tag(analysis.ud).unwrap().pos()
    }

    /// Analyses of a sentence in the order of the model alone
    fn ranked(dictionary: &Dictionary, words: &[&str]) -> Vec<Vec<Analysis>> {
        let analyses = words.iter().map(|word| dictionary.analyze(word)).collect();
        let sentence = Sentence {
            words: words.to_vec(),
            analyses,
            first: true,
        };
        let context = dictionary.context().unwrap();
        context.rank(vec![sentence]).pop().unwrap()
    }

    #[test]
    fn training_sources() {
        let data = weights(&[("P=PRON", 0.0)]);
        assert_eq!(sources(&data).unwrap(), r#"{"release": "r2.19"}"#);
        assert!(Model::parse(&data).is_ok());
        assert_eq!(
            Builder::context_sources(&data).unwrap(),
            r#"{"release": "r2.19"}"#
        );
    }

    #[test]
    fn orders_by_context_model() {
        let dictionary = dictionary(Some(weights(&[("P=PRON", 2.0)])));
        let sentence = dictionary.analyze_sentence(&["that", "came"]).unwrap();
        let that = &sentence[0];
        assert_eq!(that.len(), 2);
        assert_eq!(pos(&dictionary, &that[0]), "PRON");
        let expected = 1.0 / (1.0 + (-2.0f64).exp());
        assert!((that[0].prob - expected).abs() < 1e-6, "{}", that[0].prob);
        assert!((that[0].prob + that[1].prob - 1.0).abs() < 1e-9);
        assert_eq!(sentence[1][0].prob, 1.0);
        // An empty sentence, a word without neighbors, a copy - the same model
        assert!(dictionary.analyze_sentence::<&str>(&[]).unwrap().is_empty());
        let alone = dictionary.analyze_sentence(&["that"]).unwrap();
        assert_eq!(pos(&dictionary, &alone[0][0]), "PRON");
        assert!((alone[0][0].prob - expected).abs() < 1e-6);
        let copy = dictionary.clone();
        assert_eq!(
            copy.analyze_sentence(&["that", "came"]).unwrap()[0][0].ud,
            that[0].ud
        );
        assert!(dictionary.has_context());
    }

    #[test]
    fn combined_tags() {
        // The tag of the part of speech and features together outweighs the conjunction
        let pronoun = format!("C=PRON|{DEMONSTRATIVE}");
        let dictionary = dictionary(Some(weights(&[("P=SCONJ", 2.0), (&pronoun, 3.0)])));
        let sentence = ranked(&dictionary, &["that", "came"]);
        assert_eq!(pos(&dictionary, &sentence[0][0]), "PRON");
        // A tag of other features does not fit the pronoun
        let plural = "C=PRON|Number=Plur|PronType=Dem";
        let dictionary =
            super::tests::dictionary(Some(weights(&[("P=SCONJ", 2.0), (plural, 3.0)])));
        let sentence = ranked(&dictionary, &["that", "came"]);
        assert_eq!(pos(&dictionary, &sentence[0][0]), "SCONJ");
        // The tag of a part of speech without features ends with its bar
        let dictionary =
            super::tests::dictionary(Some(weights(&[("P=PRON", 2.0), ("C=SCONJ|", 3.0)])));
        let sentence = ranked(&dictionary, &["that", "came"]);
        assert_eq!(pos(&dictionary, &sentence[0][0]), "SCONJ");
    }

    #[test]
    fn analyses_the_model_cannot_tell_apart() {
        // Two lemmas of one tag share the probability of the tag, counted once, by their
        // probabilities before
        let dictionary = dictionary(Some(weights(&[("P=PRON", 2.0)])));
        let mut that = dictionary.analyze("that");
        let at = (that.iter())
            .position(|analysis| pos(&dictionary, analysis) == "PRON")
            .unwrap();
        let mut other = that[at].clone();
        other.lemma = "That".into();
        for analysis in &mut that {
            analysis.prob = if pos(&dictionary, analysis) == "PRON" {
                0.4
            } else {
                0.5
            };
        }
        other.prob = 0.1;
        that.push(other);
        let sentence = Sentence {
            words: vec!["that", "came"],
            analyses: vec![that, dictionary.analyze("came")],
            first: true,
        };
        let ranked = dictionary.context().unwrap().rank(vec![sentence]).remove(0);
        let found: Vec<(&str, &str)> = (ranked[0].iter())
            .map(|analysis| (analysis.lemma.as_str(), pos(&dictionary, analysis)))
            .collect();
        assert_eq!(
            found,
            [("that", "PRON"), ("That", "PRON"), ("that", "SCONJ")]
        );
        let pron = 2.0f64.exp() / (1.0 + 2.0f64.exp());
        let probs: Vec<f64> = ranked[0].iter().map(|analysis| analysis.prob).collect();
        for (prob, wanted) in probs.iter().zip([pron * 0.8, pron * 0.2, 1.0 - pron]) {
            assert!((prob - wanted).abs() < 1e-6, "{probs:?}");
        }
    }

    #[test]
    fn guesses_by_their_probabilities() {
        // A guess weighs in context with its probability without it
        let dictionary = dictionary(Some(weights(&[("P=PRON", 2.0)])));
        let mut guesses = dictionary.analyze("that");
        for analysis in &mut guesses {
            analysis.source = Source::Guess;
            analysis.prob = if pos(&dictionary, analysis) == "PRON" {
                0.1
            } else {
                0.9
            };
        }
        let mut again = guesses.clone();
        for analysis in &mut again {
            analysis.lemma = "thatt".into();
        }
        guesses.extend(again);
        let sentence = Sentence {
            words: vec!["that"],
            analyses: vec![guesses],
            first: true,
        };
        let ranked = dictionary.context().unwrap().rank(vec![sentence]).remove(0);
        let found: Vec<(&str, &str)> = (ranked[0].iter())
            .map(|analysis| (analysis.lemma.as_str(), pos(&dictionary, analysis)))
            .collect();
        assert_eq!(
            found,
            [
                ("that", "SCONJ"),
                ("thatt", "SCONJ"),
                ("that", "PRON"),
                ("thatt", "PRON")
            ]
        );
        let conj = 0.9 / (0.9 + 0.1 * 2.0f64.exp()) / 2.0;
        let probs: Vec<f64> = ranked[0].iter().map(|analysis| analysis.prob).collect();
        for (prob, wanted) in probs.iter().zip([conj, conj, 0.5 - conj, 0.5 - conj]) {
            assert!((prob - wanted).abs() < 1e-6, "{probs:?}");
        }
    }

    #[test]
    fn sentences_in_capitals() {
        let words = |text: &'static str| text.split(' ').collect::<Vec<_>>();
        assert!(in_capitals(&words("THE CAT SAT ON THE MAT IN MAY .")));
        assert!(!in_capitals(&words("THE CAT SAT ON THE MAT .")));
        assert!(!in_capitals(&words("THE CAT SAT ON THE MAT IN may .")));
        assert!(!in_capitals(&words("A B C D E F G H")));
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "Miri perturbs `exp` on purpose, so equal scores differ in the last bits"
    )]
    fn long_sentence_in_chunks() {
        // Only the first part starts the sentence; a tail of one word goes with the part before
        let dictionary = dictionary(Some(weights(&[("P=PRON", 2.0)])));
        for len in [crate::SENTENCE_CHUNK + 1, crate::SENTENCE_CHUNK + 3] {
            let words: Vec<&str> = ["that", "came"].into_iter().cycle().take(len).collect();
            let whole = dictionary.analyze_sentence(&words).unwrap();
            assert_eq!(whole.len(), len);
            assert!(whole.iter().all(|analyses| analyses[0].prob > 0.5));
            assert_eq!(pos(&dictionary, &whole[len - 1][0]), "PRON");
        }
    }

    #[test]
    fn verify_reads_the_model() {
        // A model damaged under a right checksum: loading takes it, `verify` does not
        let data = dictionary_bytes(Some(weights(&[("P=PRON", 1234.5)])));
        assert!(Dictionary::from_bytes(&data).unwrap().verify().is_ok());
        let damage = |pattern: &[u8], with: &[u8]| {
            let mut damaged = data.clone();
            let at = (damaged.windows(pattern.len()))
                .position(|window| window == pattern)
                .unwrap();
            damaged[at..at + with.len()].copy_from_slice(with);
            Dictionary::from_bytes(&crate::format::tests::with_checksum(damaged)).unwrap()
        };
        for weight in [f32::NAN, f32::INFINITY, 3e38] {
            let wrong = damage(&1234.5f32.to_le_bytes(), &weight.to_le_bytes());
            let err = wrong.verify().unwrap_err();
            assert!(err.to_string().contains("out of range"), "{weight}: {err}");
            let err = wrong.analyze_sentence(&["that", "came"]).unwrap_err();
            assert!(matches!(err, Error::Format(_)), "{err}");
        }
        let unsigned = damage(MAGIC, b"X");
        let err = unsigned.verify().unwrap_err();
        assert!(err.to_string().contains("no signature"), "{err}");
    }

    #[test]
    fn dictionary_without_model() {
        let dictionary = dictionary(None);
        assert!(!dictionary.has_context());
        assert!(dictionary.verify().is_ok());
        let err = dictionary.analyze_sentence(&["that"]).unwrap_err();
        assert!(matches!(err, Error::Context(_)), "{err}");
        assert!(err.to_string().contains("no context model"), "{err}");
    }

    #[cfg(feature = "build")]
    #[test]
    fn tags_the_model_has_not() {
        let dictionary = dictionary(Some(weights(&[("P=PRON", 2.0)])));
        let gaps = dictionary.context_gaps().unwrap();
        assert!(gaps.contains(&"F=PronType=Dem".to_owned()), "{gaps:?}");
        assert!(!gaps.contains(&"P=PRON".to_owned()), "{gaps:?}");
    }

    #[test]
    fn word_shapes() {
        assert_eq!(shape(",", false), 0);
        assert_eq!(shape("...", false), 1);
        assert_eq!(shape("1999", false), 8);
        assert_eq!(shape("1,5", false), 16);
        assert_eq!(shape("2-1", false), 18);
        assert_eq!(shape("cat", false), 24);
        assert_eq!(shape("NASA", false), 32);
        assert_eq!(shape("London", true), 44);
        assert_eq!(shape("Mr.", false), 41);
        assert_eq!(shape("U.S.", false), 33);
        assert_eq!(shape("McDonald", false), 48);
        assert_eq!(shape("Anglo-Saxon", false), 50);
        assert_eq!(shape("a", true), 28);
        assert_eq!(shape("I", false), 40);
        assert_eq!(kind("Émile"), 5);
    }

    #[test]
    fn word_suffixes() {
        let keys = |word: &str| -> Vec<String> {
            let mut key = String::new();
            (1..=4)
                .map(|n| {
                    suffix_key(word, word.chars().count(), n, &mut key);
                    key.clone()
                })
                .collect()
        };
        assert_eq!(keys("cats"), ["1s", "2ts", "3ats", "4cats"]);
        assert_eq!(keys("né"), ["1é", "2né", "3^né", "4^né"]);
        assert_eq!(keys(""), ["1^", "2^", "3^", "4^"]);
    }

    #[test]
    fn lower_case() {
        let mut out = String::new();
        for word in ["CAT", "Émile", "İstanbul", "ΣΟΦΟΣ", "ΣΑ Σ", "ǅ"] {
            lowercase(word, &mut out);
            assert_eq!(out, word.to_lowercase());
        }
    }

    #[test]
    fn repeated_strings() {
        // A repeated tag: the number of the row of the second would leave the table of tags
        let data = weights(&[("P=PRON", 1.0), ("P=PRON", 2.0)]);
        let err = Model::parse(&data).unwrap_err().to_string();
        assert!(err.contains("tags repeat a string"), "{err}");
    }

    #[test]
    fn broken_weights() {
        assert!(Model::parse(b"").is_err());
        assert!(Model::parse(b"ENMCTX\0\0\x02\0\0\0\0\0\0\0").is_err());
        let mut data = MAGIC.to_vec();
        data.extend_from_slice(&FORMAT.to_le_bytes());
        data.extend_from_slice(&0u32.to_le_bytes());
        let err = Model::parse(&data).unwrap_err().to_string();
        assert!(err.contains("no entry config"), "{err}");
        // Any cut of good weights is an error, not a panic
        let data = weights(&[("P=PRON", 2.0)]);
        for end in 0..data.len() {
            assert!(Model::parse(&data[..end]).is_err(), "{end}");
        }
        let mut longer = data.clone();
        longer.push(0);
        assert!(Model::parse(&longer).is_err());
        // A damaged model is an error of the format, not a missing model
        let mut builder = Builder::new();
        builder.add_form("that", "SCONJ", "that", "").unwrap();
        assert!(builder.context(data[..data.len() - 1].to_vec()).is_err());
    }
}
