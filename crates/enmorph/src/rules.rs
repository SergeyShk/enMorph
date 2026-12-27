//! Rules that analyze a token by its shape and weigh the analyses of the dictionary: signs,
//! numbers, ordinals and decades in digits, Roman numerals, abbreviations, addresses, names and the
//! case of a word. Parts of speech, features and lemmas follow the UD guidelines and the treebank
//! UD English EWT; the shares are its counts in the training part

use crate::dictionary::{Analysis, Source};
use crate::ud::UdTags;

/// The UD tag of an analysis of the rules: the row of `TAGS` at its place
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Tag {
    Punct,
    Symbol,
    /// A symbol read as a noun: `%`, `#`
    NounSymbol,
    /// `@` read as `at`
    AtSymbol,
    Conjunction,
    Cardinal,
    /// A decimal fraction: `3.14`
    Decimal,
    Roman,
    Name,
    /// A name in the plural: `Smiths`
    Names,
    Noun,
    /// An ordinal in digits: `4th`
    OrdinalAdjective,
    OrdinalNoun,
    OrdinalAdverb,
    /// A decade in digits: `1990s`
    Decade,
    /// An abbreviated name of a month or a day: `Sept.`
    ShortName,
    /// `etc.`
    ShortNouns,
    /// `al.` of `et al.` and a token that nothing analyzes
    Other,
    /// `thx`
    ShortNoun,
    Interjection,
    Adverb,
    /// `w/`
    ShortAdposition,
    /// `b/c`
    ShortConjunction,
    /// A compound with a participle: `blue-eyed`
    Adjective,
}

/// Parts of speech and features of the tags in the order of `Tag`, the features in CoNLL-U order
const TAGS: [(&str, &[(&str, &str)]); 24] = [
    ("PUNCT", &[]),
    ("SYM", &[]),
    ("SYM", &[("Number", "Sing")]),
    ("SYM", &[("Abbr", "Yes")]),
    ("CCONJ", &[]),
    ("NUM", &[("NumForm", "Digit"), ("NumType", "Card")]),
    ("NUM", &[("NumForm", "Digit"), ("NumType", "Frac")]),
    ("NUM", &[("NumForm", "Roman"), ("NumType", "Card")]),
    ("PROPN", &[("Number", "Sing")]),
    ("PROPN", &[("Number", "Plur")]),
    ("NOUN", &[("Number", "Sing")]),
    (
        "ADJ",
        &[("Degree", "Pos"), ("NumForm", "Combi"), ("NumType", "Ord")],
    ),
    (
        "NOUN",
        &[("Number", "Sing"), ("NumForm", "Combi"), ("NumType", "Ord")],
    ),
    ("ADV", &[("NumForm", "Combi"), ("NumType", "Ord")]),
    (
        "NOUN",
        &[
            ("Number", "Ptan"),
            ("NumForm", "Combi"),
            ("NumType", "Card"),
        ],
    ),
    ("PROPN", &[("Abbr", "Yes"), ("Number", "Sing")]),
    ("NOUN", &[("Abbr", "Yes"), ("Number", "Plur")]),
    ("X", &[]),
    ("NOUN", &[("Abbr", "Yes"), ("Number", "Sing")]),
    ("INTJ", &[]),
    ("ADV", &[]),
    ("ADP", &[("Abbr", "Yes")]),
    ("SCONJ", &[("Abbr", "Yes")]),
    ("ADJ", &[("Degree", "Pos")]),
];

/// Signs that EWT train analyzes otherwise than their class of Unicode: the sign, the lemma, the
/// tag and the share by the counts of the sign
const SIGNS: [(&str, &str, Tag, f64); 19] = [
    ("-", "-", Tag::Punct, 0.929), // 1313 of 1414
    ("-", "-", Tag::Symbol, 0.071),
    ("/", "/", Tag::Symbol, 0.692), // 146 of 211
    ("/", "/", Tag::Punct, 0.308),
    ("+", "+", Tag::Symbol, 0.889), // 16 of 18
    ("+", "+", Tag::Punct, 0.111),
    ("=", "=", Tag::Punct, 0.75), // 6 of 8
    ("=", "=", Tag::Symbol, 0.25),
    ("~", "~", Tag::Punct, 0.6), // 3 of 5
    ("~", "~", Tag::Symbol, 0.4),
    ("<", "<", Tag::Punct, 1.0),
    (">", ">", Tag::Punct, 1.0),
    ("<<", "<<", Tag::Punct, 1.0),
    (">>", ">>", Tag::Punct, 1.0),
    ("|", "|", Tag::Punct, 1.0),
    ("#", "#", Tag::NounSymbol, 1.0),
    ("%", "%", Tag::NounSymbol, 1.0),
    ("@", "at", Tag::AtSymbol, 1.0),
    ("&", "&", Tag::Conjunction, 1.0),
];

/// Shares of PUNCT `'` among the analyses of the signs that the dictionary has, by EWT train:
/// `'` 199 of 237, `’` 2 of 5
const KNOWN_SIGNS: [(&str, f64); 2] = [("'", 0.840), ("\u{2019}", 0.40)];

/// Typographic signs whose lemma is a plain sign: `“` is `"`, `—` is `-`, `…` is `...`
const PLAIN_SIGNS: [(char, &str); 15] = [
    ('“', "\""),
    ('”', "\""),
    ('„', "\""),
    ('‟', "\""),
    ('″', "\""),
    ('‘', "'"),
    ('’', "'"),
    ('‚', "'"),
    ('‛', "'"),
    ('′', "'"),
    ('—', "-"),
    ('–', "-"),
    ('‒', "-"),
    ('―', "-"),
    ('…', "..."),
];

/// Shares of the analyses of an ordinal in digits, by EWT and GUM train: ADJ 111, NOUN 54 and
/// ADV 3 of 168
const ORDINAL: [(Tag, f64); 3] = [
    (Tag::OrdinalAdjective, 0.661),
    (Tag::OrdinalNoun, 0.321),
    (Tag::OrdinalAdverb, 0.018),
];

/// Share of NUM among the analyses of a Roman numeral that the dictionary has, by EWT train: 24
/// of 27
const ROMAN: f64 = 0.889;

/// Abbreviations of months and days and the names they stand for
const MONTHS_AND_DAYS: [(&str, &str); 22] = [
    ("jan", "January"),
    ("feb", "February"),
    ("mar", "March"),
    ("apr", "April"),
    ("jun", "June"),
    ("jul", "July"),
    ("aug", "August"),
    ("sep", "September"),
    ("sept", "September"),
    ("oct", "October"),
    ("nov", "November"),
    ("dec", "December"),
    ("mon", "Monday"),
    ("tue", "Tuesday"),
    ("tues", "Tuesday"),
    ("wed", "Wednesday"),
    ("thu", "Thursday"),
    ("thur", "Thursday"),
    ("thurs", "Thursday"),
    ("fri", "Friday"),
    ("sat", "Saturday"),
    ("sun", "Sunday"),
];

/// Shares of the abbreviations without a period that EWT train has with a capital at least twice
/// (`Jan` 5 of 9, `Oct` 8 of 14, the others every time); the rest are left to the dictionary
const UNDOTTED: [(&str, f64); 9] = [
    ("jan", 0.556),
    ("feb", 1.0),
    ("mar", 1.0),
    ("apr", 1.0),
    ("sept", 1.0),
    ("oct", 0.571),
    ("nov", 1.0),
    ("dec", 1.0),
    ("fri", 1.0),
];

/// Share of `a.m.` among the analyses of `AM`, by EWT train: 80 of 81
const AM: f64 = 0.988;

/// Shorthands of the internet in lower case: the lemma, the tag and the share by EWT train
/// (`thanx` 1 of 3, the others every time)
const SHORTHANDS: [(&str, &str, Tag, f64); 12] = [
    ("thx", "thanks", Tag::ShortNoun, 1.0),
    ("thanx", "thanks", Tag::ShortNoun, 0.333),
    ("pls", "pls", Tag::Interjection, 1.0),
    ("plz", "plz", Tag::Interjection, 1.0),
    ("btw", "btw", Tag::Adverb, 1.0),
    ("fyi", "fyi", Tag::Adverb, 1.0),
    ("imo", "imo", Tag::Adverb, 1.0),
    ("tbh", "tbh", Tag::Adverb, 1.0),
    ("w/", "with", Tag::ShortAdposition, 1.0),
    ("w/o", "without", Tag::ShortAdposition, 1.0),
    ("b/t", "between", Tag::ShortAdposition, 1.0),
    ("b/c", "because", Tag::ShortConjunction, 1.0),
];

/// The longest abbreviation of the tables: `thurs.`
const LONGEST_ABBREVIATION: usize = 6;

/// Extensions of the names of files
const EXTENSIONS: [&str; 22] = [
    "doc", "docx", "xls", "xlsx", "ppt", "pptx", "pdf", "txt", "rtf", "csv", "htm", "html", "jpg",
    "jpeg", "gif", "png", "zip", "exe", "wav", "mp3", "mpg", "mpeg",
];

/// Hierarchies of the newsgroups of Usenet: `comp.lang.c`
const NEWSGROUPS: [&str; 9] = [
    "alt",
    "comp",
    "humanities",
    "misc",
    "news",
    "rec",
    "sci",
    "soc",
    "talk",
];

/// Domains of the top level that a name of a site ends in without `www.`
const DOMAINS: [&str; 28] = [
    "com", "org", "net", "edu", "gov", "mil", "int", "info", "biz", "io", "co", "us", "uk", "ca",
    "au", "de", "fr", "ru", "jp", "cn", "in", "nl", "it", "es", "ch", "se", "tv", "me",
];

/// Share of the plural among the names of an unknown word with a capital that ends in `s`, by EWT
/// train: 12 of 54
const PLURAL_NAME: f64 = 0.222;

/// Share of PROPN among the analyses of an unknown word in capitals, by EWT train: 104 of 161, the
/// rest NOUN
const CAPS_NAME: f64 = 0.646;

/// Likelihoods of a lemma in lower case, with a capital and in capitals for a word with a capital,
/// (k + 1) / (n + 3) by EWT train: 11044 of 151595, 9084 of 10159, 113 of 1326
const CAPITAL_WORD: [f64; 3] = [0.07286, 0.89402, 0.08578];

/// The same for a word in capitals: 1367 of 151595, 165 of 10159, 1106 of 1326
const UPPER_WORD: [f64; 3] = [0.00902, 0.01634, 0.83296];

/// The same for a lowercase word: 139184 of 151595, 910 of 10159, 107 of 1326
const LOWER_WORD: [f64; 3] = [0.91815, 0.08966, 0.08126];

/// Share of the noun among the analyses of an unknown code of letters and digits, the rest a name,
/// by EWT and GUM train: 26 of 45 (`x33907`, `83N`; `32A`)
const CODE_NOUN: f64 = 0.578;

/// Shares of the name added to the analyses of a word with a capital and of a word in capitals
/// that have none, by EWT train: 940 of 6619, 36 of 599
const ADDED_NAME: [f64; 2] = [0.142, 0.060];

/// The same for a word with a capital at the start of a sentence, by EWT train: 25 of 3867
const STARTING_NAME: f64 = 0.006;

/// The case of a word or a lemma by its letters
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Case {
    /// No capital first letter: `house`, `iPhone`, `1990`
    Lower,
    /// A capital first letter: `London`, `McDonald`, `I`
    Capital,
    /// Two letters or more, all capitals: `NASA`
    Upper,
}

/// The rules with the numbers of their UD tags in the tags of a dictionary
#[derive(Clone, Debug, Default)]
pub(crate) struct Rules([u16; TAGS.len()]);

impl Rules {
    /// Finds the tags of the rules in `tags` and adds the missing ones; `None` if the table of tags
    /// is full
    pub fn new(tags: &mut UdTags) -> Option<Self> {
        let mut numbers = [0; TAGS.len()];
        for (number, &(pos, feats)) in numbers.iter_mut().zip(&TAGS) {
            *number = tags.find_or_add(pos, feats)?;
        }
        Some(Rules(numbers))
    }

    /// The tag of an adjective of the positive degree
    pub fn adjective(&self) -> u16 {
        self.0[Tag::Adjective as usize]
    }

    /// The tag of a name in the singular
    pub fn name(&self) -> u16 {
        self.0[Tag::Name as usize]
    }

    /// The tag of a token that nothing analyzes
    pub fn other(&self) -> u16 {
        self.0[Tag::Other as usize]
    }

    /// The tag of a decade in digits
    pub fn decade(&self) -> u16 {
        self.0[Tag::Decade as usize]
    }

    /// Whether the rules give a token their analyses in place of those of the dictionary: an
    /// emoticon, an ordinal or a decade in digits
    pub fn replace(token: &str) -> bool {
        readable(token) && (emoticon(token) || ordinal(token) || decade(token))
    }

    /// Analyses of a token, the most probable first: `found` are those of the dictionary; `start` -
    /// the token starts a sentence
    pub fn analyze(
        &self,
        token: &str,
        found: Vec<Analysis>,
        tags: &UdTags,
        start: bool,
    ) -> Vec<Analysis> {
        if !readable(token) {
            return found;
        }
        let row = |lemma: &str, tag: Tag, prob: f64| self.row(token, lemma, tag, prob);
        if emoticon(token) {
            return vec![row(token, Tag::Symbol, 1.0)];
        }
        if ordinal(token) {
            let lemma = token.to_ascii_lowercase();
            return (ORDINAL.iter())
                .map(|&(tag, share)| row(&lemma, tag, share))
                .collect();
        }
        if decade(token) {
            let lemma = match token.strip_suffix("'s") {
                Some(number) => format!("{number}s"),
                None => token.to_owned(),
            };
            return vec![row(&lemma, Tag::Decade, 1.0)];
        }
        if !token.chars().any(char::is_alphanumeric) {
            return match KNOWN_SIGNS.iter().find(|&&(sign, _)| sign == token) {
                _ if found.is_empty() => self.sign(token),
                Some(&(_, share)) => merge(found, self.sign(token), share),
                None => found,
            };
        }
        let mut analyses = found;
        if let Some((lemma, tag, share)) = abbreviation(token) {
            analyses = merge(analyses, vec![row(lemma, tag, 1.0)], share);
        }
        if roman(token) {
            analyses = merge(analyses, vec![row(token, Tag::Roman, 1.0)], ROMAN);
        }
        if analyses.is_empty() {
            return self.unknown(token);
        }
        self.by_case(token, analyses, tags, start)
    }

    fn row(&self, token: &str, lemma: &str, tag: Tag, prob: f64) -> Analysis {
        Analysis {
            word: token.to_owned(),
            lemma: lemma.to_owned(),
            ud: self.0[tag as usize],
            prob,
            source: Source::Rule,
            entry: None,
        }
    }

    /// Analyses of a token without letters and digits: by `SIGNS` or by its class of Unicode,
    /// punctuation or a symbol
    fn sign(&self, token: &str) -> Vec<Analysis> {
        let listed: Vec<Analysis> = (SIGNS.iter())
            .filter(|&&(sign, ..)| sign == token)
            .map(|&(_, lemma, tag, share)| self.row(token, lemma, tag, share))
            .collect();
        if !listed.is_empty() {
            return listed;
        }
        if token == "``" {
            return vec![self.row(token, "\"", Tag::Punct, 1.0)];
        }
        if token.chars().all(punctuation) {
            return vec![self.row(token, &plain(token), Tag::Punct, 1.0)];
        }
        vec![self.row(token, token, Tag::Symbol, 1.0)]
    }

    /// Analyses of a token that neither the dictionary nor the tables have: a number, a year, an
    /// address, initials, a word with a capital, in capitals or with a capital inside, a code of
    /// letters and digits; none for another token
    fn unknown(&self, token: &str) -> Vec<Analysis> {
        let row = |lemma: &str, tag: Tag, prob: f64| vec![self.row(token, lemma, tag, prob)];
        if let Some((lemma, tag)) = number(token) {
            return row(&lemma, tag, 1.0);
        }
        if year(token) {
            return row(token, Tag::Cardinal, 1.0);
        }
        if email(token) || url(token) || hashtag(token) {
            return row(token, Tag::Name, 1.0);
        }
        if file(token) || newsgroup(token) {
            return row(&token.to_lowercase(), Tag::Noun, 1.0);
        }
        if domain(token) || initials(token) {
            return row(token, Tag::Name, 1.0);
        }
        match case(token) {
            Case::Capital if token.starts_with(char::is_uppercase) && plural(token) => {
                let singular = &token[..token.len() - 1];
                vec![
                    self.row(token, token, Tag::Name, 1.0 - PLURAL_NAME),
                    self.row(token, singular, Tag::Names, PLURAL_NAME),
                ]
            }
            Case::Capital if token.starts_with(char::is_uppercase) => row(token, Tag::Name, 1.0),
            Case::Upper => vec![
                self.row(token, token, Tag::Name, CAPS_NAME),
                self.row(token, token, Tag::Noun, 1.0 - CAPS_NAME),
            ],
            // A name of a brand or a product with a capital inside: `wikiHow`, `eSpeak`
            Case::Lower
                if token.chars().any(char::is_uppercase)
                    && token.chars().all(|c| c.is_alphabetic() || c == '\'') =>
            {
                row(token, Tag::Name, 1.0)
            }
            _ if code(token) => vec![
                self.row(token, &token.to_lowercase(), Tag::Noun, CODE_NOUN),
                self.row(token, token, Tag::Name, 1.0 - CODE_NOUN),
            ],
            _ => Vec::new(),
        }
    }

    /// The analyses of a word of two letters or more weighed by the case of their lemmas, so that a
    /// lowercase word is rarely a name (`apple`); a word with a capital or in capitals has a name if
    /// they have none (`Smiths` may be the plural of `Smith`). At the start of a sentence a capital
    /// comes from the position: the case of the lemmas does not weigh, and the name is rare
    fn by_case(
        &self,
        token: &str,
        mut analyses: Vec<Analysis>,
        tags: &UdTags,
        start: bool,
    ) -> Vec<Analysis> {
        let (likelihoods, share) = match case(token) {
            // Lemmas of one case weigh the same
            Case::Lower
                if (analyses.iter()).all(|analysis| case(&analysis.lemma) == Case::Lower) =>
            {
                return analyses;
            }
            Case::Lower => (Some(LOWER_WORD), None),
            Case::Capital if start => (None, Some(STARTING_NAME)),
            Case::Capital => (Some(CAPITAL_WORD), Some(ADDED_NAME[0])),
            Case::Upper => (Some(UPPER_WORD), Some(ADDED_NAME[1])),
        };
        if token.chars().filter(|c| c.is_alphabetic()).nth(1).is_none() {
            return analyses;
        }
        if let Some(likelihoods) = likelihoods {
            for analysis in &mut analyses {
                analysis.prob *= likelihoods[case(&analysis.lemma) as usize];
            }
            let total: f64 = analyses.iter().map(|analysis| analysis.prob).sum();
            if total > 0.0 {
                for analysis in &mut analyses {
                    analysis.prob /= total;
                }
            }
            sort(&mut analyses);
        }
        let Some(share) = share else {
            return analyses;
        };
        let pos = |analysis: &Analysis| tags.get(analysis.ud).map(|tag| tag.pos());
        let named = (analyses.iter())
            .any(|analysis| pos(analysis) == Some("PROPN") || case(&analysis.lemma) != Case::Lower);
        if named {
            return analyses;
        }
        let noun = (analyses.iter())
            .find(|&analysis| pos(analysis) == Some("NOUN"))
            .filter(|noun| tags.get(noun.ud).and_then(|tag| tag.feat("Number")) == Some("Plur"));
        let name = match noun {
            Some(noun) if !token.to_lowercase().ends_with("ss") => {
                let start: String = token.chars().take(noun.lemma.chars().count()).collect();
                let lemma = match start.to_lowercase() == noun.lemma.to_lowercase() {
                    true => start,
                    false => capitalized(&noun.lemma),
                };
                self.row(token, &lemma, Tag::Names, 1.0)
            }
            _ => self.row(token, token, Tag::Name, 1.0),
        };
        merge(analyses, vec![name], share)
    }
}

/// The analyses take `1 - share` and the rows of a rule `share` by their own shares, alone if
/// there are no analyses; a row takes the place of an equal analysis with the sum of their shares
fn merge(mut analyses: Vec<Analysis>, rows: Vec<Analysis>, share: f64) -> Vec<Analysis> {
    if analyses.is_empty() {
        return rows;
    }
    for analysis in &mut analyses {
        analysis.prob *= 1.0 - share;
    }
    let total: f64 = rows.iter().map(|row| row.prob).sum();
    for mut row in rows {
        row.prob *= share / total;
        match analyses.iter_mut().find(|analysis| same(analysis, &row)) {
            // The rule keeps its lemma: `a.m.`, not `A.M.` of the dictionary
            Some(analysis) => {
                *analysis = Analysis {
                    prob: analysis.prob + row.prob,
                    ..row
                }
            }
            None => analyses.push(row),
        }
    }
    sort(&mut analyses);
    analyses
}

/// The most probable first, equal ones in their order
fn sort(analyses: &mut [Analysis]) {
    analyses.sort_by(|a, b| b.prob.total_cmp(&a.prob));
}

/// Analyses with the same tag and the same lemma but for case
fn same(analysis: &Analysis, other: &Analysis) -> bool {
    analysis.ud == other.ud && analysis.lemma.to_lowercase() == other.lemma.to_lowercase()
}

fn case(text: &str) -> Case {
    let mut letters = text.chars().filter(|c| c.is_alphabetic());
    match letters.next() {
        Some(first) if first.is_uppercase() => {
            let mut rest = letters.peekable();
            match rest.peek().is_some() && rest.all(char::is_uppercase) {
                true => Case::Upper,
                false => Case::Capital,
            }
        }
        _ => Case::Lower,
    }
}

fn capitalized(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// Whether the rules read a token: not empty, without control characters and spaces, and without
/// the replacement character, a lost character of the text rather than a sign
fn readable(token: &str) -> bool {
    !token.is_empty()
        && !(token.chars()).any(|c| c.is_control() || c.is_whitespace() || c == '\u{FFFD}')
}

/// Whether a token is an emoticon: eyes, maybe a nose and a mouth (`:)`, `;-P`, `:'(`, `:)))`,
/// `:D`), a reversed face (`(:`), `^_^`, `<3` or `XD`
fn emoticon(token: &str) -> bool {
    const EYES: &str = ":;=";
    const NOSES: &str = "-'^o";
    const MOUTHS: [&str; 2] = ["()[]{}|/\\*@$", "DPpOo3"];
    let mouth = |rest: &str| {
        !rest.is_empty() && (MOUTHS.iter()).any(|mouths| rest.chars().all(|c| mouths.contains(c)))
    };
    let mut chars = token.chars();
    let (Some(first), rest) = (chars.next(), chars.as_str()) else {
        return false;
    };
    if EYES.contains(first) {
        let nosed = rest.strip_prefix(|c| NOSES.contains(c));
        return mouth(rest) || nosed.is_some_and(mouth);
    }
    if "()[]".contains(first) {
        let rest = rest.strip_prefix(|c| "-'^".contains(c)).unwrap_or(rest);
        return rest.len() == 1 && EYES.contains(rest);
    }
    match first {
        '^' => rest.trim_start_matches('_') == "^",
        '<' => !rest.is_empty() && rest.bytes().all(|b| b == b'3'),
        'x' | 'X' => !rest.is_empty() && rest.bytes().all(|b| b == b'D'),
        _ => false,
    }
}

/// Whether a character is punctuation of Unicode (the category P) of ASCII, Latin-1, the blocks
/// of punctuation and the forms of CJK texts; the grave and the acute accent count as punctuation
fn punctuation(c: char) -> bool {
    matches!(
        c,
        '!'..='#'
            | '%'..='*'
            | ','..='/'
            | ':'
            | ';'
            | '?'
            | '@'
            | '['..=']'
            | '_'
            | '`'
            | '{'
            | '}'
            | '¡'
            | '§'
            | '«'
            | '´'
            | '¶'
            | '·'
            | '»'
            | '¿'
            | '\u{2010}'..='\u{2027}'
            | '\u{2030}'..='\u{2043}'
            | '\u{2045}'..='\u{2051}'
            | '\u{2053}'..='\u{205E}'
            | '\u{2E00}'..='\u{2E2E}'
            | '\u{2E30}'..='\u{2E4F}'
            | '\u{2E52}'..='\u{2E5D}'
            | '\u{3001}'..='\u{3003}'
            | '\u{3008}'..='\u{3011}'
            | '\u{3014}'..='\u{301F}'
            | '\u{3030}'
            | '\u{303D}'
            | '\u{30A0}'
            | '\u{30FB}'
            | '\u{FE10}'..='\u{FE19}'
            | '\u{FE30}'..='\u{FE52}'
            | '\u{FE54}'..='\u{FE61}'
            | '\u{FE63}'
            | '\u{FE68}'
            | '\u{FE6A}'..='\u{FE6B}'
            | '\u{FF01}'..='\u{FF03}'
            | '\u{FF05}'..='\u{FF0A}'
            | '\u{FF0C}'..='\u{FF0F}'
            | '\u{FF1A}'..='\u{FF1B}'
            | '\u{FF1F}'..='\u{FF20}'
            | '\u{FF3B}'..='\u{FF3D}'
            | '\u{FF3F}'
            | '\u{FF5B}'
            | '\u{FF5D}'
            | '\u{FF5F}'..='\u{FF65}'
    )
}

/// The lemma of punctuation: its typographic signs are plain ones
fn plain(token: &str) -> String {
    let mut lemma = String::with_capacity(token.len());
    for c in token.chars() {
        match PLAIN_SIGNS.iter().find(|&&(sign, _)| sign == c) {
            Some(&(_, sign)) => lemma.push_str(sign),
            None => lemma.push(c),
        }
    }
    lemma
}

/// Whether a token is an ordinal in digits: `1st`, `22nd`, `4TH`
fn ordinal(token: &str) -> bool {
    let bytes = token.as_bytes();
    let Some((&[last, a, b], digits)) = bytes
        .split_last_chunk::<3>()
        .map(|(digits, end)| (end, digits))
    else {
        return false;
    };
    let suffix = [a.to_ascii_lowercase(), b.to_ascii_lowercase()];
    digits.iter().all(u8::is_ascii_digit)
        && last.is_ascii_digit()
        && match &suffix {
            b"st" => last == b'1',
            b"nd" => last == b'2',
            b"rd" => last == b'3',
            b"th" => true,
            _ => false,
        }
}

/// Whether a token is a decade in digits: `80s`, `1980s`, `'80s`, `80's`
fn decade(token: &str) -> bool {
    let Some(number) = token.strip_suffix('s') else {
        return false;
    };
    let number = number.strip_suffix('\'').unwrap_or(number);
    match number.strip_suffix('0').map(str::as_bytes) {
        Some([digit] | [b'\'', digit]) => digit.is_ascii_digit(),
        Some(digits @ [_, _, _]) => digits.iter().all(u8::is_ascii_digit),
        _ => false,
    }
}

/// The lemma, the tag and the share of an abbreviation of the tables: a month or a day (`Sept.`,
/// `Feb`), `etc.`, `al.`, `a.m.` and `p.m.` (`AM`), a shorthand of the internet (`thx`)
fn abbreviation(token: &str) -> Option<(&'static str, Tag, f64)> {
    if token.len() > LONGEST_ABBREVIATION {
        return None;
    }
    let is = |key: &str| key.eq_ignore_ascii_case(token);
    let name = |key: &str| {
        (MONTHS_AND_DAYS.iter())
            .find(|&&(short, _)| short.eq_ignore_ascii_case(key))
            .map(|&(_, name)| name)
    };
    if let Some(name) = token.strip_suffix('.').and_then(name) {
        return Some((name, Tag::ShortName, 1.0));
    }
    if token.starts_with(char::is_uppercase)
        && let Some(&(key, share)) = UNDOTTED.iter().find(|&&(key, _)| is(key))
    {
        return Some((name(key)?, Tag::ShortName, share));
    }
    if is("etc.") || is("etc") {
        return Some(("etc.", Tag::ShortNouns, 1.0));
    }
    if is("al.") {
        return Some(("al.", Tag::Other, 1.0));
    }
    if is("a.m.") || is("a.m") || token == "AM" {
        return Some(("a.m.", Tag::Noun, if token == "AM" { AM } else { 1.0 }));
    }
    if is("p.m.") || is("p.m") || token == "PM" {
        return Some(("p.m.", Tag::Noun, 1.0));
    }
    (SHORTHANDS.iter())
        .find(|&&(shorthand, ..)| is(shorthand))
        .map(|&(_, lemma, tag, share)| (lemma, tag, share))
}

/// Whether a token is a Roman numeral of two letters or more of `I`, `V` and `X` up to `XXXIX`, all
/// capital or all small: `II`, `XIV`, `iii`
fn roman(token: &str) -> bool {
    let numeral = |x: char, v: char, i: char| {
        let units = token.trim_start_matches(x);
        let ones = units.strip_prefix(v).unwrap_or(units);
        token.len() >= 2
            && token.len() - units.len() <= 3
            && (units
                .strip_prefix(i)
                .is_some_and(|last| last.len() == 1 && last.starts_with([x, v]))
                || (ones.len() <= 3 && ones.chars().all(|c| c == i)))
    };
    numeral('X', 'V', 'I') || numeral('x', 'v', 'i')
}

/// The lemma and the tag of a number in digits: groups of digits joined by `.`, `,`, `:`, `/` or
/// `-` (`15:30`, `01/12/2001`, `555-1234`) or a fraction (`.5`), maybe after a sign. Digits with
/// one period are a decimal fraction (`3.14`); the commas of thousands leave the lemma (`1,000`
/// is `1000`)
fn number(token: &str) -> Option<(String, Tag)> {
    let unsigned = token.strip_prefix(['+', '-']).unwrap_or(token);
    let digits = |group: &str| !group.is_empty() && group.bytes().all(|b| b.is_ascii_digit());
    let number = match unsigned.strip_prefix('.') {
        Some(fraction) => digits(fraction),
        None => unsigned.split(['.', ',', ':', '/', '-']).all(digits),
    };
    if !number {
        return None;
    }
    let (whole, fraction) = match unsigned.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (unsigned, None),
    };
    if fraction.is_some_and(digits) && (whole.is_empty() || digits(whole)) {
        return Some((token.to_owned(), Tag::Decimal));
    }
    let mut groups = whole.split(',');
    let thousands = whole.contains(',')
        && fraction.is_none_or(digits)
        && groups
            .next()
            .is_some_and(|first| first.len() <= 3 && digits(first))
        && groups.all(|group| group.len() == 3 && digits(group));
    let lemma = match thousands {
        true => token.replace(',', ""),
        false => token.to_owned(),
    };
    Some((lemma, Tag::Cardinal))
}

/// Whether a token is a year of two digits after an apostrophe: `'72`
fn year(token: &str) -> bool {
    matches!(token.as_bytes(), [b'\'', a, b] if a.is_ascii_digit() && b.is_ascii_digit())
}

/// Characters of a name of a host or of an address: `[A-Za-z0-9_-]`
fn host_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_' || c == '-'
}

/// Whether a token is an address of e-mail: `name@example.com`, `mailto:name@example.com`
fn email(token: &str) -> bool {
    let address = token.strip_prefix("mailto:").unwrap_or(token);
    let Some((user, host)) = address.split_once('@') else {
        return false;
    };
    let Some((name, top)) = host.rsplit_once('.') else {
        return false;
    };
    !user.is_empty()
        && user.chars().all(|c| host_char(c) || ".%+'".contains(c))
        && name
            .split('.')
            .all(|part| !part.is_empty() && part.chars().all(host_char))
        && top.len() >= 2
        && top.bytes().all(|b| b.is_ascii_alphabetic())
}

/// Whether a token is a web address: `http://...`, `https://...`, `ftp://...`, `www....`
fn url(token: &str) -> bool {
    ["http://", "https://", "ftp://", "www."]
        .iter()
        .any(|start| {
            token.len() > start.len()
                && token.is_char_boundary(start.len())
                && token[..start.len()].eq_ignore_ascii_case(start)
        })
}

/// Whether a token is a hashtag or a mention: `#tbt`, `@user`
fn hashtag(token: &str) -> bool {
    let Some(name) = token.strip_prefix(['#', '@']) else {
        return false;
    };
    name.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_')
        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Whether a token is the name of a file with a known extension: `report.pdf`
fn file(token: &str) -> bool {
    token.rsplit_once('.').is_some_and(|(name, extension)| {
        (name.chars().next_back()).is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
            && (EXTENSIONS.iter()).any(|known| known.eq_ignore_ascii_case(extension))
    })
}

/// Whether a token is the name of a newsgroup: `comp.lang.c`
fn newsgroup(token: &str) -> bool {
    let mut parts = token.split('.');
    let lower = |c: char| c.is_ascii_lowercase() || c.is_ascii_digit();
    parts.next().is_some_and(|top| NEWSGROUPS.contains(&top))
        && token.contains('.')
        && parts.all(|part| {
            part.starts_with(lower) && part.chars().all(|c| lower(c) || c == '+' || c == '-')
        })
}

/// Whether a token is the name of a site with a known domain of the top level, maybe with a path:
/// `example.com`, `bbc.co.uk/news`
fn domain(token: &str) -> bool {
    let host = token.split_once('/').map_or(token, |(host, _)| host);
    let Some((name, top)) = host.rsplit_once('.') else {
        return false;
    };
    name.starts_with(|c: char| c.is_ascii_alphanumeric())
        && name
            .split('.')
            .all(|part| !part.is_empty() && part.chars().all(host_char))
        && (DOMAINS.iter()).any(|known| known.eq_ignore_ascii_case(top))
}

/// Whether a token is initials or an abbreviation of letters with periods: `J.`, `U.S`, `a.k.a.`
fn initials(token: &str) -> bool {
    let bytes = token.as_bytes();
    let alternate = (bytes.iter().enumerate()).all(|(at, &b)| {
        if at % 2 == 0 {
            b.is_ascii_alphabetic()
        } else {
            b == b'.'
        }
    });
    alternate
        && match bytes {
            [letter, _] => letter.is_ascii_uppercase(),
            _ => bytes.len() >= 3,
        }
}

/// Whether a token is a code of ASCII letters and digits, both: `x33907`, `32A`, `dc10`
fn code(token: &str) -> bool {
    token.chars().all(|c| c.is_ascii_alphanumeric())
        && token.chars().any(|c| c.is_ascii_digit())
        && token.chars().any(|c| c.is_ascii_alphabetic())
}

/// Whether a word with a capital may be a name in the plural: it ends in `s`, not in `ss`, `us` or
/// `is`, after a lowercase letter (`Smiths`, not `Davis`)
fn plural(token: &str) -> bool {
    let mut end = token.chars().rev();
    matches!(
        (end.next(), end.next(), end.next()),
        (Some('s'), Some(before), Some(letter))
            if !"sui".contains(before) && letter.is_ascii_lowercase()
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dictionary::Entry;
    use crate::format::tests::table;

    /// An analysis: lemma, part of speech, features and share
    type Row = (String, String, String, f64);
    /// An analysis of a dictionary: lemma, part of speech, features and share
    type Known = (
        &'static str,
        &'static str,
        &'static [(&'static str, &'static str)],
        f64,
    );

    /// Analyses of a token by the rules over analyses of a dictionary: lemma, part of speech,
    /// features in CoNLL-U notation and share; the source is checked
    fn analyze(token: &str, found: &[Known]) -> Vec<Row> {
        analyze_at(token, found, false)
    }

    /// The same for a token that starts a sentence or not
    fn analyze_at(token: &str, found: &[Known], start: bool) -> Vec<Row> {
        let mut tags = UdTags::read(table(&[]), &[]).unwrap();
        let found: Vec<Analysis> = (found.iter())
            .map(|&(lemma, pos, feats, prob)| Analysis {
                word: token.to_lowercase(),
                lemma: lemma.into(),
                ud: tags.find_or_add(pos, feats).unwrap(),
                prob,
                source: Source::Dictionary,
                entry: Some(Entry { table: 0, form: 0 }),
            })
            .collect();
        let dictionary: Vec<(String, u16)> = (found.iter())
            .map(|analysis| (analysis.lemma.clone(), analysis.ud))
            .collect();
        let rules = Rules::new(&mut tags).unwrap();
        (rules.analyze(token, found, &tags, start).into_iter())
            .map(|analysis| {
                match analysis.source {
                    Source::Dictionary => {
                        let known = (analysis.lemma.clone(), analysis.ud);
                        assert!(dictionary.contains(&known), "{token} {analysis:?}");
                        assert!(analysis.entry.is_some(), "{token} {analysis:?}");
                    }
                    Source::Rule => {
                        assert_eq!((analysis.word.as_str(), analysis.entry), (token, None));
                    }
                    Source::Guess => unreachable!("rules guess nothing: {analysis:?}"),
                }
                let tag = tags.get(analysis.ud).unwrap();
                let prob = (analysis.prob * 1e6).round() / 1e6;
                (analysis.lemma, tag.pos().into(), tag.feats_string(), prob)
            })
            .collect()
    }

    fn row(lemma: &str, pos: &str, feats: &str, prob: f64) -> Row {
        (lemma.into(), pos.into(), feats.into(), prob)
    }

    /// The first analysis of a token: lemma, part of speech and features
    fn first(token: &str, found: &[Known]) -> (String, String, String) {
        let (lemma, pos, feats, _) = analyze(token, found).swap_remove(0);
        (lemma, pos, feats)
    }

    fn one(lemma: &str, pos: &str, feats: &str) -> Vec<Row> {
        vec![row(lemma, pos, feats, 1.0)]
    }

    const CARDINAL: &str = "NumForm=Digit|NumType=Card";
    const SING: &[(&str, &str)] = &[("Number", "Sing")];
    const PLUR: &[(&str, &str)] = &[("Number", "Plur")];

    #[test]
    fn punctuation_and_symbols() {
        for sign in [
            ",", ".", "...", "?!", "--", "(", "\"", "*", "<", ">>", "|", "¿", "「", "！",
        ] {
            assert_eq!(analyze(sign, &[]), one(sign, "PUNCT", ""), "{sign}");
        }
        // Typographic signs have plain lemmas
        for (sign, lemma) in [
            ("“", "\""),
            ("``", "\""),
            ("‘’", "''"),
            ("—", "-"),
            ("…", "..."),
            ("?…", "?..."),
        ] {
            assert_eq!(analyze(sign, &[]), one(lemma, "PUNCT", ""), "{sign}");
        }
        for sign in ["$", "€", "^", "°", "™", "→", "😀", "$$"] {
            assert_eq!(analyze(sign, &[]), one(sign, "SYM", ""), "{sign}");
        }
        assert_eq!(analyze("%", &[]), one("%", "SYM", "Number=Sing"));
        assert_eq!(analyze("@", &[]), one("at", "SYM", "Abbr=Yes"));
        assert_eq!(analyze("&", &[]), one("&", "CCONJ", ""));
        // Signs of two analyses
        assert_eq!(
            analyze("/", &[]),
            [row("/", "SYM", "", 0.692), row("/", "PUNCT", "", 0.308)]
        );
        assert_eq!(
            analyze("-", &[]),
            [row("-", "PUNCT", "", 0.929), row("-", "SYM", "", 0.071)]
        );
        assert_eq!(analyze("=", &[])[0], row("=", "PUNCT", "", 0.75));
        assert_eq!(analyze("+", &[])[0], row("+", "SYM", "", 0.889));
    }

    #[test]
    fn signs_of_the_dictionary() {
        let part: &[Known] = &[
            ("'s", "PART", &[], 0.9),
            ("'s", "PART", &[("Typo", "Yes")], 0.1),
        ];
        assert_eq!(
            analyze("'", part),
            [
                row("'", "PUNCT", "", 0.84),
                row("'s", "PART", "", 0.144),
                row("'s", "PART", "Typo=Yes", 0.016)
            ]
        );
        assert_eq!(
            analyze("\u{2019}", &[("'s", "PART", &[], 1.0)]),
            [row("'s", "PART", "", 0.6), row("'", "PUNCT", "", 0.4)]
        );
        // Another sign keeps the analyses of the dictionary
        assert_eq!(
            analyze("&", &[("&", "CCONJ", &[], 1.0)]),
            one("&", "CCONJ", "")
        );
    }

    #[test]
    fn emoticons() {
        for face in [
            ":)", ":(", ";)", ":D", ":P", ":p", ":-)", ":'(", ":)))", ":/", ":o", ":-O", "=]",
            "(:", "(-:", "):", "^_^", "^^", "<3", "<333", "XD", "xDD",
        ] {
            assert!(emoticon(face), "{face}");
            assert_eq!(analyze(face, &[]), one(face, "SYM", ""), "{face}");
        }
        for token in [
            ":", "::", ":-", "D:", "a:)", ")", "8)", "^", "<", "X", "xd", "(:-",
        ] {
            assert!(!emoticon(token), "{token}");
        }
        // An emoticon replaces the analyses of the dictionary
        assert_eq!(
            analyze("XD", &[("XD", "PROPN", SING, 1.0)]),
            one("XD", "SYM", "")
        );
    }

    #[test]
    fn ordinals_and_decades() {
        let ordinal = |lemma: &str| {
            vec![
                row(lemma, "ADJ", "Degree=Pos|NumForm=Combi|NumType=Ord", 0.661),
                row(
                    lemma,
                    "NOUN",
                    "Number=Sing|NumForm=Combi|NumType=Ord",
                    0.321,
                ),
                row(lemma, "ADV", "NumForm=Combi|NumType=Ord", 0.018),
            ]
        };
        for token in ["1st", "22nd", "3rd", "4th", "11th", "100th"] {
            assert_eq!(analyze(token, &[]), ordinal(token), "{token}");
        }
        // The rule replaces the analyses of the dictionary
        let found: &[Known] = &[("21st", "ADJ", &[], 1.0)];
        assert_eq!(analyze("21ST", found), ordinal("21st"));
        for token in ["2st", "st", "4thh", "4 th", "a4th", "4tth", "½th"] {
            assert!(!super::ordinal(token), "{token}");
        }
        let decade = |lemma: &str| one(lemma, "NOUN", "Number=Ptan|NumForm=Combi|NumType=Card");
        for (token, lemma) in [
            ("80s", "80s"),
            ("1980s", "1980s"),
            ("'80s", "'80s"),
            ("80's", "80s"),
        ] {
            assert_eq!(analyze(token, &[]), decade(lemma), "{token}");
        }
        for token in ["9s", "85s", "1985s", "980s", "80S", "''80s", "s"] {
            assert!(!super::decade(token), "{token}");
        }
    }

    #[test]
    fn numbers() {
        for token in [
            "1999",
            "15:30",
            "01/12/2001",
            "555-1234",
            "1.2.3",
            "-5",
            "+34",
            "1,5",
            "1234,567",
            "1,000,00",
        ] {
            assert_eq!(analyze(token, &[]), one(token, "NUM", CARDINAL), "{token}");
        }
        for (token, lemma) in [
            ("1,000", "1000"),
            ("1,234,567", "1234567"),
            ("1,234.5", "1234.5"),
            ("-1,000", "-1000"),
        ] {
            assert_eq!(analyze(token, &[]), one(lemma, "NUM", CARDINAL), "{token}");
        }
        for token in ["3.14", "0.10", "-2.5", ".5", "+.5"] {
            let fraction = one(token, "NUM", "NumForm=Digit|NumType=Frac");
            assert_eq!(analyze(token, &[]), fraction, "{token}");
        }
        assert_eq!(analyze("'72", &[]), one("'72", "NUM", CARDINAL));
        for token in ["1.", "1..2", "--5", "−5", "½", "'7", "'720", "١٢"] {
            assert!(number(token).is_none() && !year(token), "{token}");
            assert!(analyze(token, &[]).is_empty(), "{token}");
        }
    }

    #[test]
    fn roman_numerals() {
        for token in ["II", "IV", "IX", "XIV", "VIII", "XXXIX", "ii", "xiv"] {
            let numeral = one(token, "NUM", "NumForm=Roman|NumType=Card");
            assert_eq!(analyze(token, &[]), numeral, "{token}");
        }
        for token in [
            "I", "X", "IIII", "VX", "VV", "XXXX", "XL", "MMXXVI", "CD", "IIX", "Iii", "xIV",
        ] {
            assert!(!roman(token), "{token}");
        }
        // A numeral of the dictionary is first a number
        let found: &[Known] = &[
            ("II", "NOUN", SING, 0.4),
            ("II", "PROPN", SING, 0.3),
            ("Ii", "PROPN", SING, 0.3),
        ];
        assert_eq!(first("II", found).1, "NUM");
        // An equal analysis takes the share of the rule
        let found: &[Known] = &[(
            "XIV",
            "NUM",
            &[("NumForm", "Roman"), ("NumType", "Card")],
            1.0,
        )];
        assert_eq!(
            analyze("XIV", found),
            one("XIV", "NUM", "NumForm=Roman|NumType=Card")
        );
    }

    #[test]
    fn abbreviations() {
        let short = |name: &str| one(name, "PROPN", "Abbr=Yes|Number=Sing");
        for (token, name) in [
            ("Sept.", "September"),
            ("sep.", "September"),
            ("THURS.", "Thursday"),
            ("Feb", "February"),
            ("DEC", "December"),
        ] {
            assert_eq!(analyze(token, &[]), short(name), "{token}");
        }
        // The dictionary keeps a share of a spelling that is also a word
        let jan = analyze("Jan", &[("Jan", "PROPN", SING, 1.0)]);
        assert_eq!(
            jan,
            [
                row("January", "PROPN", "Abbr=Yes|Number=Sing", 0.556),
                row("Jan", "PROPN", "Number=Sing", 0.444)
            ]
        );
        // A share of one leaves the analyses of the dictionary with zero
        let sept = analyze("Sept.", &[("Sept.", "PROPN", SING, 1.0)]);
        assert_eq!(sept[1], row("Sept.", "PROPN", "Number=Sing", 0.0));
        // Days and months without a period are words of their own, also in lower case
        for token in ["Sun", "Wed", "Jun", "feb", "dec"] {
            assert!(abbreviation(token).is_none(), "{token}");
        }
        assert_eq!(
            analyze("etc", &[("ETC", "NOUN", SING, 1.0)])[0],
            row("etc.", "NOUN", "Abbr=Yes|Number=Plur", 1.0)
        );
        assert_eq!(analyze("al.", &[]), one("al.", "X", ""));
        // a.m. and p.m. with periods or in capitals
        for (token, lemma) in [
            ("a.m.", "a.m."),
            ("A.M", "a.m."),
            ("PM", "p.m."),
            ("p.m", "p.m."),
        ] {
            let wanted = (lemma.into(), "NOUN".into(), "Number=Sing".into());
            assert_eq!(first(token, &[]), wanted, "{token}");
        }
        let am = analyze("AM", &[("be", "AUX", &[], 0.7), ("AM", "NOUN", SING, 0.3)]);
        assert_eq!(am[0].0, "a.m.");
        // The lemma of the rule replaces the one of the dictionary in another case
        let found: &[Known] = &[
            ("p.m.", "NOUN", SING, 0.9),
            ("P.M.", "NOUN", SING, 0.07),
            ("P.M.", "PROPN", SING, 0.03),
        ];
        for token in ["p.m.", "P.M."] {
            assert_eq!(
                analyze(token, found)[0],
                row("p.m.", "NOUN", "Number=Sing", 1.0),
                "{token}"
            );
        }
        let found: &[Known] = &[("A.M.", "NOUN", SING, 0.98), ("a.m.", "ADV", &[], 0.02)];
        assert_eq!(
            analyze("a.m.", found)[0],
            row("a.m.", "NOUN", "Number=Sing", 1.0)
        );
        for token in ["am", "Am", "pm", "Pm"] {
            assert!(abbreviation(token).is_none(), "{token}");
        }
        // Shorthands of the internet
        let thanks = one("thanks", "NOUN", "Abbr=Yes|Number=Sing");
        assert_eq!(analyze("thx", &[("thx", "INTJ", &[], 1.0)])[0], thanks[0]);
        assert_eq!(analyze("thanx", &[]), thanks);
        let thanx = analyze("thanx", &[("thanx", "INTJ", &[], 1.0)]);
        assert_eq!(
            thanx[1],
            row("thanks", "NOUN", "Abbr=Yes|Number=Sing", 0.333)
        );
        assert_eq!(analyze("w/", &[]), one("with", "ADP", "Abbr=Yes"));
        assert_eq!(analyze("b/c", &[]), one("because", "SCONJ", "Abbr=Yes"));
        assert_eq!(analyze("btw", &[]), one("btw", "ADV", ""));
        // A row that the dictionary has takes its place
        let found: &[Known] = &[(
            "September",
            "PROPN",
            &[("Abbr", "Yes"), ("Number", "Sing")],
            1.0,
        )];
        assert_eq!(analyze("Sept.", found), short("September"));
    }

    #[test]
    fn addresses() {
        let name = |token: &str| one(token, "PROPN", "Number=Sing");
        for token in [
            "john.smith@example.com",
            "mailto:a_b@mail.co.uk",
            "http://example.com/a?b=c",
            "HTTPS://example.com",
            "www.example.com",
            "#tbt",
            "@user_1",
            "example.com",
            "bbc.co.uk/news",
            "Example.ORG",
        ] {
            assert_eq!(analyze(token, &[]), name(token), "{token}");
        }
        for (token, lemma) in [
            ("Report.PDF", "report.pdf"),
            ("comp.lang.c++", "comp.lang.c++"),
        ] {
            assert_eq!(
                analyze(token, &[]),
                one(lemma, "NOUN", "Number=Sing"),
                "{token}"
            );
        }
        for token in [
            "a@b", "a@b.c", "www.", "#1", ".pdf", "news", "x.zz", "-a.com",
        ] {
            assert!(analyze(token, &[]).is_empty(), "{token}");
        }
    }

    #[test]
    fn initials() {
        for token in ["J.", "U.S", "U.S.A", "a.k.a."] {
            assert_eq!(
                analyze(token, &[]),
                one(token, "PROPN", "Number=Sing"),
                "{token}"
            );
        }
        for token in ["j.", "AB", "A.B..", ".A", "A"] {
            assert!(!super::initials(token), "{token}");
        }
    }

    #[test]
    fn unknown_words_with_capitals() {
        for token in [
            "Qzxw", "O'Qzxw", "McQzxw", "F-16", "Qzxwss", "Qzxwus", "QzxwS",
        ] {
            assert_eq!(
                analyze(token, &[]),
                one(token, "PROPN", "Number=Sing"),
                "{token}"
            );
        }
        assert_eq!(
            analyze("Qzxws", &[]),
            [
                row("Qzxws", "PROPN", "Number=Sing", 0.778),
                row("Qzxw", "PROPN", "Number=Plur", 0.222)
            ]
        );
        assert_eq!(
            analyze("QZXW", &[]),
            [
                row("QZXW", "PROPN", "Number=Sing", 0.646),
                row("QZXW", "NOUN", "Number=Sing", 0.354)
            ]
        );
        assert_eq!(analyze("iQzxw", &[]), one("iQzxw", "PROPN", "Number=Sing"));
        for (token, lemma) in [("1Qzxw", "1qzxw"), ("x33907", "x33907"), ("1a", "1a")] {
            assert_eq!(
                analyze(token, &[]),
                [
                    row(lemma, "NOUN", "Number=Sing", 0.578),
                    row(token, "PROPN", "Number=Sing", 0.422)
                ],
                "{token}"
            );
        }
        for token in [
            "qzxw",
            "i-Qzxw",
            "1-Qzxw",
            "",
            "a b",
            "Q\u{0}",
            "Q\u{FFFD}",
            "円",
        ] {
            assert!(analyze(token, &[]).is_empty(), "{token:?}");
        }
    }

    #[test]
    fn known_words_with_capitals() {
        let may: &[Known] = &[("may", "AUX", &[], 0.778), ("May", "PROPN", SING, 0.222)];
        assert_eq!(first("May", may).0, "May");
        assert_eq!(first("may", may).0, "may");
        let us: &[Known] = &[("we", "PRON", &[], 0.511), ("US", "PROPN", SING, 0.489)];
        assert_eq!(first("US", us).0, "US");
        assert_eq!(first("us", us).0, "we");
        // A lowercase word is rarely a name
        let apple: &[Known] = &[
            ("Apple", "PROPN", SING, 0.81),
            ("apple", "NOUN", SING, 0.19),
        ];
        assert_eq!(
            analyze("apple", apple),
            [
                row("apple", "NOUN", "Number=Sing", 0.70606),
                row("Apple", "PROPN", "Number=Sing", 0.29394)
            ]
        );
        // A name is added to the analyses of a word without one
        let children = analyze("Children", &[("child", "NOUN", PLUR, 1.0)]);
        assert_eq!(
            children,
            [
                row("child", "NOUN", "Number=Plur", 0.858),
                row("Child", "PROPN", "Number=Plur", 0.142)
            ]
        );
        let mice = analyze("MICE", &[("mouse", "NOUN", PLUR, 1.0)]);
        assert_eq!(mice[1], row("Mouse", "PROPN", "Number=Plur", 0.06));
        let glass = analyze("Glass", &[("glass", "NOUN", SING, 1.0)]);
        assert_eq!(glass[1], row("Glass", "PROPN", "Number=Sing", 0.142));
        let glasses: &[Known] = &[("glass", "NOUN", PLUR, 1.0)];
        assert_eq!(analyze("Glasses", glasses)[1].0, "Glass");
        // A word of one letter, in lower case or with a name keeps its analyses
        for (token, found) in [
            ("A", &[("a", "DET", &[][..], 1.0)][..]),
            ("children", &[("child", "NOUN", PLUR, 1.0)]),
            ("Paris", &[("Paris", "PROPN", SING, 1.0)]),
            (
                "Bills",
                &[("bill", "NOUN", PLUR, 0.5), ("Bill", "NOUN", PLUR, 0.5)],
            ),
        ] {
            assert_eq!(analyze(token, found).len(), found.len(), "{token}");
        }
    }

    #[test]
    fn capitals_at_the_start_of_a_sentence() {
        // The case of the lemmas does not weigh, and the name added is rare
        let may: &[Known] = &[("may", "AUX", &[], 0.778), ("May", "PROPN", SING, 0.222)];
        assert_eq!(
            analyze_at("May", may, true)[0],
            row("may", "AUX", "", 0.778)
        );
        let glass = analyze_at("Glass", &[("glass", "NOUN", SING, 1.0)], true);
        assert_eq!(
            glass,
            [
                row("glass", "NOUN", "Number=Sing", 0.994),
                row("Glass", "PROPN", "Number=Sing", 0.006)
            ]
        );
        // Capitals and a word without analyses are as elsewhere
        let us: &[Known] = &[("we", "PRON", &[], 0.511), ("US", "PROPN", SING, 0.489)];
        assert_eq!(analyze_at("US", us, true), analyze("US", us));
        assert_eq!(analyze_at("Qzxw", &[], true), analyze("Qzxw", &[]));
        assert_eq!(analyze_at("A", &[("a", "DET", &[], 1.0)], true).len(), 1);
    }

    #[test]
    fn cases() {
        for (text, wanted) in [
            ("house", Case::Lower),
            ("iPhone", Case::Lower),
            ("1990", Case::Lower),
            ("", Case::Lower),
            ("London", Case::Capital),
            ("McDonald", Case::Capital),
            ("I", Case::Capital),
            ("1A", Case::Capital),
            ("NASA", Case::Upper),
            ("U.S.", Case::Upper),
        ] {
            assert_eq!(case(text), wanted, "{text}");
        }
        assert_eq!(capitalized("x-ray"), "X-ray");
        assert_eq!(capitalized(""), "");
    }

    #[test]
    fn tags_of_the_rules() {
        let mut tags = UdTags::read(table(&[]), &[]).unwrap();
        let rules = Rules::new(&mut tags).unwrap();
        assert_eq!(tags.len(), TAGS.len());
        for (number, (pos, feats)) in rules.0.iter().zip(TAGS) {
            let tag = tags.get(*number).unwrap();
            assert_eq!(tag.pos(), pos);
            assert!(tag.feats().eq(feats.iter().copied()));
            let names: Vec<String> = feats.iter().map(|(name, _)| name.to_lowercase()).collect();
            assert!(names.is_sorted(), "{feats:?}");
        }
        // Adding again finds the same tags
        assert_eq!(Rules::new(&mut tags).unwrap().0, rules.0);
        assert_eq!(tags.len(), TAGS.len());
    }

    #[test]
    fn shares_sum_to_one() {
        for token in ["/", "-", "+", "=", "~", "4th", "QZXW", "Qzxws"] {
            let total: f64 = analyze(token, &[]).iter().map(|row| row.3).sum();
            assert!((total - 1.0).abs() < 1e-9, "{token}");
        }
        for (_, share) in KNOWN_SIGNS.iter().chain(&UNDOTTED) {
            assert!(*share > 0.0 && *share <= 1.0);
        }
    }
}
