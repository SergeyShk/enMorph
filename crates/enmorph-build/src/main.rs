//! Builder of the dictionary of enMorph: `enmorph-build <export directory> <counts directory>
//! <dictionary file> [<paradigm model> [<context model>]]`. The export is `lexemes.tsv` (lemma,
//! part of speech, form, features, `variant` for another spelling or a rare form, `old` for an old
//! form, `nonstandard` for a nonstandard one or `_`, the place in the table of the source or `_`),
//! `variants.tsv` (lemma, part of speech, the lemma of its spelling in another region, in lower
//! case), `senses.tsv` (lemma, part of speech, how many senses in use) and `meta.json`, written by `scripts/export_wiktionary.py`; the counts are `analyses.tsv`,
//! `pos.tsv` and `sources.json`, written by `scripts/export_ud.py`; the paradigm model is a file of
//! `scripts/train_paradigms.py` and the context model of `scripts/train_context.py`, `-` or none
//! for a dictionary without it

mod frequencies;

use std::fs;
use std::path::Path;
use std::process::ExitCode;

use enmorph::{Builder, Error};
use frequencies::{Counts, Row, Spellings, Usage};

fn read(path: &Path) -> Result<String, Error> {
    fs::read_to_string(path).map_err(|err| Error::Build(format!("{}: {err}", path.display())))
}

/// An error of a file with its path: `counts: analyses.tsv:3: wrong count`
fn within(path: &Path, err: Error) -> Error {
    let message = match err {
        Error::Build(message) | Error::Format(message) => message,
        err => err.to_string(),
    };
    Error::Build(format!("{}: {message}", path.display()))
}

/// An error of a line of a file with its place: `lexemes.tsv:2: form "House" is not in lower case`
fn at_line(path: &Path, number: usize, err: Error) -> Error {
    within(
        &path.with_file_name(format!("{}:{}", file_name(path), number + 1)),
        err,
    )
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
}

/// Description of the dictionary: the description of its export with the sources of the counts,
/// both objects of JSON
fn joined(meta: &str, sources: &str) -> Result<String, Error> {
    for (name, text) in [("the export", meta), ("the counts", sources)] {
        if !json_object(text) {
            return Err(Error::Build(format!(
                "the description of {name} is not an object of JSON: {text:?}"
            )));
        }
    }
    let fields = meta
        .trim_end()
        .strip_suffix('}')
        .ok_or_else(|| Error::Build(format!("wrong description of the export {meta:?}")))?;
    let separator = if fields.trim_end().ends_with('{') {
        ""
    } else {
        ", "
    };
    Ok(format!(
        "{fields}{separator}\"counts\": {}}}",
        sources.trim_end()
    ))
}

/// The text is an object of JSON
fn json_object(text: &str) -> bool {
    let mut json = Json {
        bytes: text.as_bytes(),
        at: 0,
    };
    // Only the whitespace of JSON may go around it
    json.space();
    if json.bytes.get(json.at) != Some(&b'{') || !json.value(0) {
        return false;
    }
    json.space();
    json.at == json.bytes.len()
}

/// A reader of JSON that only checks it
struct Json<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Json<'_> {
    fn space(&mut self) {
        while matches!(self.bytes.get(self.at), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.at += 1;
        }
    }

    fn take(&mut self, byte: u8) -> bool {
        self.space();
        let found = self.bytes.get(self.at) == Some(&byte);
        self.at += usize::from(found);
        found
    }

    fn value(&mut self, depth: usize) -> bool {
        self.space();
        match self.bytes.get(self.at) {
            _ if depth > 64 => false,
            Some(b'{') => self.items(b'}', |json| {
                json.space();
                json.string() && json.take(b':') && json.value(depth + 1)
            }),
            Some(b'[') => self.items(b']', |json| json.value(depth + 1)),
            Some(b'"') => self.string(),
            Some(b't') => self.word(b"true"),
            Some(b'f') => self.word(b"false"),
            Some(b'n') => self.word(b"null"),
            Some(_) => self.number(),
            None => false,
        }
    }

    /// The items of an object or an array after its opening bracket
    fn items(&mut self, close: u8, mut item: impl FnMut(&mut Self) -> bool) -> bool {
        self.at += 1;
        if self.take(close) {
            return true;
        }
        loop {
            if !item(self) {
                return false;
            }
            if self.take(close) {
                return true;
            }
            if !self.take(b',') {
                return false;
            }
        }
    }

    fn string(&mut self) -> bool {
        if self.bytes.get(self.at) != Some(&b'"') {
            return false;
        }
        self.at += 1;
        while let Some(&byte) = self.bytes.get(self.at) {
            self.at += 1;
            match byte {
                b'"' => return true,
                b'\\' => match self.bytes.get(self.at) {
                    Some(b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => self.at += 1,
                    Some(b'u') => match self.bytes.get(self.at + 1..self.at + 5) {
                        Some(hex) if hex.iter().all(u8::is_ascii_hexdigit) => self.at += 5,
                        _ => return false,
                    },
                    _ => return false,
                },
                0..=0x1F => return false,
                _ => {}
            }
        }
        false
    }

    fn word(&mut self, word: &[u8]) -> bool {
        let found = self.bytes[self.at..].starts_with(word);
        self.at += if found { word.len() } else { 0 };
        found
    }

    /// `-? (0 | [1-9][0-9]*) (. [0-9]+)? ([eE] [+-]? [0-9]+)?`
    fn number(&mut self) -> bool {
        let start = self.at;
        let digits = |json: &mut Self| {
            let from = json.at;
            while json.bytes.get(json.at).is_some_and(u8::is_ascii_digit) {
                json.at += 1;
            }
            json.at > from
        };
        self.take(b'-');
        let first = self.at;
        if !digits(self) || (self.bytes[first] == b'0' && self.at - first > 1) {
            return false;
        }
        if self.bytes.get(self.at) == Some(&b'.') {
            self.at += 1;
            if !digits(self) {
                return false;
            }
        }
        if matches!(self.bytes.get(self.at), Some(b'e' | b'E')) {
            self.at += 1;
            if matches!(self.bytes.get(self.at), Some(b'+' | b'-')) {
                self.at += 1;
            }
            if !digits(self) {
                return false;
            }
        }
        self.at > start
    }
}

/// The weights of a model and the data it was trained on, a JSON object that `sources` reads
fn model(
    path: &Path,
    sources: fn(&[u8]) -> Result<String, Error>,
) -> Result<(Vec<u8>, String), Error> {
    let weights =
        fs::read(path).map_err(|err| Error::Build(format!("{}: {err}", path.display())))?;
    let sources = sources(&weights).map_err(|err| within(path, err))?;
    if !json_object(&sources) {
        return Err(within(
            path,
            Error::Build("the sources of the model are not an object of JSON".into()),
        ));
    }
    Ok((weights, sources))
}

fn build(
    export: &Path,
    counts: &Path,
    output: &Path,
    paradigms: Option<&Path>,
    context: Option<&Path>,
) -> Result<usize, Error> {
    let mut builder = Builder::new();
    let mut meta = joined(
        &read(&export.join("meta.json"))?,
        &read(&counts.join("sources.json"))?,
    )?;
    // The description ends with the object of the counts that `joined` closed
    meta.truncate(meta.len() - 1);
    if let Some(paradigms) = paradigms {
        let (weights, sources) = model(paradigms, Builder::paradigm_sources)?;
        meta.push_str(&format!(", \"paradigms\": {sources}"));
        (builder.paradigm_model(weights)).map_err(|err| within(paradigms, err))?;
    }
    if let Some(context) = context {
        let (weights, sources) = model(context, Builder::context_sources)?;
        meta.push_str(&format!(", \"context\": {sources}"));
        (builder.context(weights)).map_err(|err| within(context, err))?;
    }
    meta.push('}');
    builder.meta(meta);
    let mut counts = Counts::read(
        &read(&counts.join("analyses.tsv"))?,
        &read(&counts.join("pos.tsv"))?,
    )
    .map_err(|err| within(counts, err))?;
    counts
        .read_senses(&read(&export.join("senses.tsv"))?)
        .map_err(|err| within(export, err))?;
    for (pos, feats, count) in counts.tags() {
        builder.add_tag_frequency(pos, plain(feats), count)?;
    }
    let variants = read(&export.join("variants.tsv"))?;
    let mut spellings = Spellings::read(&variants).map_err(|err| within(export, err))?;
    let lexemes = export.join("lexemes.tsv");
    let table = read(&lexemes)?;
    // The rows of every form for its counts, a tuple a row: a map of vectors takes much more
    let mut forms: Vec<(&str, Row, Usage)> = Vec::new();
    for (number, line) in table.lines().enumerate() {
        let at = |err| at_line(&lexemes, number, err);
        let fields: Vec<&str> = line.split('\t').collect();
        let &[lemma, pos, form, feats, kind, rank] = fields.as_slice() else {
            return Err(at(Error::Build(format!(
                "expected 6 fields, got {}",
                fields.len()
            ))));
        };
        builder
            .add_form(lemma, pos, form, plain(feats))
            .map_err(at)?;
        match kind {
            "_" => {}
            "variant" => builder
                .mark_variant(lemma, pos, form, plain(feats))
                .map_err(at)?,
            "old" | "nonstandard" => builder
                .mark_old(lemma, pos, form, plain(feats))
                .map_err(at)?,
            _ => {
                return Err(at(Error::Build(format!(
                    "the kind is `variant`, `nonstandard`, `old` or `_`, not {kind:?}"
                ))));
            }
        }
        if rank != "_" {
            let rank = rank.parse().map_err(|_| {
                at(Error::Build(format!(
                    "the place is a number or `_`, not {rank:?}"
                )))
            })?;
            builder
                .set_rank(lemma, pos, form, plain(feats), rank)
                .map_err(at)?;
        }
        let row = Row { lemma, pos, feats };
        spellings.add_form(form, row);
        // A nonstandard lemma keeps its share (`Daddy`), its forms of inflection do not
        let usage = match kind {
            "old" => Usage::Old,
            "nonstandard" if form != lemma.to_lowercase() => Usage::Old,
            "_" if !lemma.chars().any(char::is_uppercase) => Usage::Main,
            _ => Usage::Other,
        };
        forms.push((form, row, usage));
    }
    if forms.is_empty() {
        return Err(Error::Build(format!("{}: no rows", lexemes.display())));
    }
    // The rows of a form go together in the order of the table
    forms.sort_by_key(|&(form, ..)| form);
    for group in forms.chunk_by(|a, b| a.0 == b.0) {
        let form = group[0].0;
        let rows: Vec<Row> = group.iter().map(|&(_, row, _)| row).collect();
        for &row in &rows {
            let count = counts.count(form, row);
            if count > 0 {
                builder.set_count(row.lemma, row.pos, form, plain(row.feats), count)?;
            }
        }
        if rows.len() < 2 {
            continue;
        }
        if !counts.seen(form) {
            counts.borrow(form, &rows, &spellings);
        }
        let usage: Vec<Usage> = group.iter().map(|&(.., usage)| usage).collect();
        let ranked = counts.rank_in_use(form, &rows, &usage);
        for (place, row) in ranked.rows.iter().enumerate() {
            let probability = ranked.probabilities.as_ref().map(|values| values[place]);
            builder.place(
                row.lemma,
                row.pos,
                form,
                plain(row.feats),
                place as u32,
                probability,
            )?;
        }
    }
    // The builder keeps its own copies: the table and the counts go before it builds
    drop((forms, counts, spellings));
    drop((table, variants));
    let bytes = builder.build()?;
    if context.is_some() {
        let gaps = enmorph::Dictionary::from_bytes(&bytes)?.context_gaps()?;
        if !gaps.is_empty() {
            return Err(Error::Build(format!(
                "the context model was trained with a dictionary without the tags {}: build the \
                 dictionary without the context model, train the model with it \
                 (scripts/train_context.py --dictionary) and build the dictionary with the new model",
                gaps.join(", ")
            )));
        }
    }
    let failed = |err: std::io::Error| Error::Build(format!("{}: {err}", output.display()));
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent).map_err(failed)?;
    }
    // The file of an open dictionary must not change in place: a mapping keeps its old file
    let temporary = output.with_extension("tmp");
    if let Err(err) = fs::write(&temporary, &bytes).and_then(|()| fs::rename(&temporary, output)) {
        // Nothing is left of a failed writing
        let _ = fs::remove_file(&temporary);
        return Err(failed(err));
    }
    Ok(bytes.len())
}

/// Features for the builder: `_` is none
fn plain(feats: &str) -> &str {
    if feats == "_" { "" } else { feats }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    fn model(path: &str) -> Option<&Path> {
        (path != "-").then(|| Path::new(path))
    }
    let (export, counts, output, paradigms, context) = match args.as_slice() {
        [export, counts, output] => (export, counts, output, None, None),
        [export, counts, output, paradigms] => (export, counts, output, model(paradigms), None),
        [export, counts, output, paradigms, context] => {
            (export, counts, output, model(paradigms), model(context))
        }
        _ => {
            eprintln!(
                "usage: enmorph-build <export directory> <counts directory> <dictionary file> \
                 [<paradigm model> [<context model>]], - for no model"
            );
            return ExitCode::FAILURE;
        }
    };
    match build(
        Path::new(export),
        Path::new(counts),
        Path::new(output),
        paradigms,
        context,
    ) {
        Ok(size) => {
            println!("{output}: {size} bytes");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("{err}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn description_names_the_sources_of_the_counts() {
        assert_eq!(
            joined("{\"source\": \"a\"}\n", "{\"release\": \"b\"}\n").unwrap(),
            "{\"source\": \"a\", \"counts\": {\"release\": \"b\"}}"
        );
        assert_eq!(joined("{}", "{}").unwrap(), "{\"counts\": {}}");
        assert!(joined("no", "{}").is_err());
        assert!(joined("this is not json}", "{}").is_err());
        assert!(joined("{}", "[]").is_err());
    }

    #[test]
    fn descriptions_are_objects_of_json() {
        for text in [
            "{}",
            " {\"a\": [1, -2.5e+3, 0, true, false, null, {\"b\": \"\\u00e9\\n\"}]}\n",
        ] {
            assert!(json_object(text), "{text}");
        }
        for text in [
            "",
            "[]",
            "\"a\"",
            "{",
            "{}}",
            "{\"a\"}",
            "{\"a\": 01}",
            "{\"a\": 1.}",
            "{\"a\": .5}",
            "{\"a\": tru}",
            "{\"a\": [1,]}",
            "{a: 1}",
            "{\"a\": \"\\x\"}",
            "{\"a\": \"\n\"}",
            "{\"a\": 1} {}",
            "\x0c{}",
            "{}\u{a0}",
            "\u{feff}{}",
        ] {
            assert!(!json_object(text), "{text}");
        }
        let deep = "[".repeat(100) + &"]".repeat(100);
        assert!(!json_object(&format!("{{\"a\": {deep}}}")));
    }

    /// Directories of an export and of counts with empty files
    fn sources(name: &str) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!("enmorph-build-{name}-{}", std::process::id()));
        let (export, counts) = (dir.join("export"), dir.join("counts"));
        fs::create_dir_all(&export).unwrap();
        fs::create_dir_all(&counts).unwrap();
        fs::write(export.join("meta.json"), "{}").unwrap();
        fs::write(export.join("variants.tsv"), "").unwrap();
        fs::write(export.join("senses.tsv"), "").unwrap();
        for name in ["analyses.tsv", "pos.tsv"] {
            fs::write(counts.join(name), "").unwrap();
        }
        fs::write(counts.join("sources.json"), "{}").unwrap();
        (dir, export, counts)
    }

    #[test]
    fn errors_name_files_and_lines() {
        let (dir, export, counts) = sources("errors");
        let output = dir.join("en.dict");
        let error = |lexemes: &str, output: &Path| {
            fs::write(export.join("lexemes.tsv"), lexemes).unwrap();
            build(&export, &counts, output, None, None)
                .unwrap_err()
                .to_string()
        };
        let line = "house\tNOUN\thouse\t_\t_\t_\n";
        let message = error(&format!("{line}house\tNOUN\tHouses\t_\t_\t_\n"), &output);
        assert!(message.contains("lexemes.tsv:2:"), "{message}");
        assert!(error("", &output).contains("no rows"));
        for (row, wanted) in [
            ("house\tNOUN\thouse\t_\t_\n", "expected 6 fields, got 5"),
            ("house\tNOUN\thouse\t_\tspoken\t_\n", "not \"spoken\""),
            ("house\tNOUN\thouse\t_\t_\tfirst\n", "not \"first\""),
            ("house\tNOUN\thouse\tNumbr=Sing\t_\t_\n", "\"Numbr\""),
        ] {
            let message = error(row, &output);
            assert!(message.contains("lexemes.tsv:1:"), "{message}");
            assert!(message.contains(wanted), "{message}");
        }
        // A directory in place of the dictionary file: the error names it and leaves no file
        let taken = dir.join("taken.dict");
        fs::create_dir_all(&taken).unwrap();
        assert!(error(line, &taken).contains("taken.dict"));
        assert!(!dir.join("taken.tmp").exists());
        fs::write(export.join("lexemes.tsv"), line).unwrap();
        // An error of the counts names its file once
        fs::write(counts.join("analyses.tsv"), "a\tNOUN\ta\t_\tmany\n").unwrap();
        let message = build(&export, &counts, &output, None, None)
            .unwrap_err()
            .to_string();
        assert!(message.contains("analyses.tsv:1: wrong count"), "{message}");
        assert_eq!(message.matches("build error").count(), 1, "{message}");
        fs::write(counts.join("analyses.tsv"), "").unwrap();
        fs::write(export.join("variants.tsv"), "colour\tNOUN\n").unwrap();
        let message = build(&export, &counts, &output, None, None)
            .unwrap_err()
            .to_string();
        assert!(message.contains("variants.tsv:1: wrong line"), "{message}");
        fs::write(export.join("variants.tsv"), "").unwrap();
        fs::write(export.join("meta.json"), "[]").unwrap();
        assert!(error(line, &output).contains("not an object of JSON"));
        fs::write(export.join("meta.json"), "{}").unwrap();
        assert!(build(&export, &counts, &output, None, None).is_ok());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn counts_order_the_analyses() {
        let (dir, export, counts) = sources("counts");
        let lexemes = "find\tVERB\tfind\tVerbForm=Inf\t_\t0\n\
                       find\tVERB\tfound\tMood=Ind|Tense=Past|VerbForm=Fin\t_\t1\n\
                       found\tVERB\tfound\tVerbForm=Inf\t_\t0\n\
                       found\tVERB\tfounded\tMood=Ind|Tense=Past|VerbForm=Fin\t_\t1\n\
                       house\tNOUN\thouse\tNumber=Sing\t_\t0\n\
                       house\tVERB\thouse\tVerbForm=Inf\t_\t0\n\
                       I\tPRON\ti\tCase=Nom\t_\t_\n\
                       dive\tVERB\tdive\tVerbForm=Inf\t_\t_\n\
                       dive\tVERB\tdove\tMood=Ind|Tense=Past|VerbForm=Fin\tvariant\t_\n\
                       dive\tVERB\tdived\tMood=Ind|Tense=Past|VerbForm=Fin\t_\t_\n\
                       color\tNOUN\tcolor\tNumber=Sing\t_\t0\n\
                       color\tVERB\tcolor\tVerbForm=Inf\t_\t0\n\
                       colour\tNOUN\tcolour\tNumber=Sing\t_\t0\n\
                       colour\tVERB\tcolour\tVerbForm=Inf\t_\t0\n";
        fs::write(export.join("lexemes.tsv"), lexemes).unwrap();
        let links =
            "color\tNOUN\tcolour\ncolor\tVERB\tcolour\ncolour\tNOUN\tcolor\ncolour\tVERB\tcolor\n";
        fs::write(export.join("variants.tsv"), links).unwrap();
        fs::write(export.join("meta.json"), "{\"source\": \"Wiktionary\"}").unwrap();
        fs::write(
            counts.join("analyses.tsv"),
            "found\tVERB\tfind\tMood=Ind|Tense=Past|VerbForm=Fin\t30\n\
             house\tNOUN\thouse\tNumber=Sing\t9\nhouse\tVERB\thouse\tVerbForm=Inf\t1\n\
             i\tPRON\tI\tCase=Nom\t50\n\
             color\tVERB\tcolor\tVerbForm=Inf\t9\ncolor\tNOUN\tcolor\tNumber=Sing\t1\n",
        )
        .unwrap();
        fs::write(
            counts.join("pos.tsv"),
            "found\tVERB\t30\nhouse\tNOUN\t9\nhouse\tVERB\t1\ni\tPRON\t50\n\
             color\tVERB\t9\ncolor\tNOUN\t1\n",
        )
        .unwrap();
        fs::write(counts.join("sources.json"), "{\"release\": \"r2.19\"}").unwrap();
        let output = dir.join("en.dict");
        build(&export, &counts, &output, None, None).unwrap();
        let dictionary = enmorph::Dictionary::open(&output).unwrap();
        assert_eq!(
            dictionary.meta(),
            "{\"source\": \"Wiktionary\", \"counts\": {\"release\": \"r2.19\"}}"
        );
        let found = dictionary.analyze("found");
        assert_eq!(found[0].lemma, "find");
        assert!(found[0].prob > 0.9, "{found:?}");
        let house = dictionary.analyze("house");
        let tag = dictionary.ud_tag(house[0].ud).unwrap();
        assert_eq!(tag.pos(), "NOUN");
        assert!(house[0].prob > house[1].prob);
        assert_eq!(dictionary.analyze("I")[0].lemma, "I");
        // A variant is a form of its lemma
        assert_eq!(dictionary.analyze("dove")[0].lemma, "dive");
        // A spelling of another region has the order of the one the treebank saw
        let colour = dictionary.analyze("colour");
        assert_eq!(dictionary.ud_tag(colour[0].ud).unwrap().pos(), "VERB");
        assert!(colour[0].prob > 0.8, "{colour:?}");
        // Windows deletes no file mapped into memory
        drop(dictionary);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_file_names_its_path() {
        let error = read(Path::new("no/such/file.tsv")).unwrap_err();
        assert!(error.to_string().contains("no/such/file.tsv"), "{error}");
    }
}
