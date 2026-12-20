# enmorph

Fast English morphological analyzer written in Rust, the core of the
[enMorph](https://github.com/SergeyShk/enMorph) library for Python.

- The analyses of a word form by a dictionary built from Wiktionary and a treebank, the most probable first: the lemma,
  the part of speech and the [Universal Dependencies](https://universaldependencies.org/) features.
- The dictionary finds a word in any case, and a lemma keeps the case of its entry: `NASA`, `I`. Rules analyze signs,
  numbers, abbreviations, addresses and names by the shape of a token and weigh the analyses of a word by the case of
  their lemmas: `apple` is the fruit first, `May` the month.
- The forms of the lexeme of an analysis and the form with given features: `geese` in the singular is `goose`, `walk`
  in the past `walked`.
- The analyses of the words of a sentence ordered by a context model, a small BiLSTM of the dictionary: `book` of
  `Please book a room` is a verb, of `The book is here` a noun.
- The dictionary is mapped into memory or read from the data of the program without copies.
- Documents of the [anySeg](https://crates.io/crates/anyseg) segmenter get the lemma, the part of speech and the
  features of every word in context in one call, the words of a contraction analyzed by their token.

## Installation

```toml
[dependencies]
enmorph = "0.1"
```

The dictionary is in the crate [`enmorph-dict-en`](https://crates.io/crates/enmorph-dict-en), used through the feature
`bundled` (on by default). Without it the dictionary is read from a file:

```rust,ignore
let dictionary = enmorph::Dictionary::open("en.dict")?;
```

## Example

```rust,no_run
use enmorph::Dictionary;

fn main() -> Result<(), enmorph::Error> {
    let dictionary = Dictionary::bundled()?;
    for analysis in dictionary.analyze("mice") {
        let tag = dictionary.ud_tag(analysis.ud).unwrap();
        println!("{} {} {} {:.2}", analysis.lemma, tag.pos(), tag.feats_string(), analysis.prob);
    }
    assert_eq!(dictionary.analyze("Went")[0].lemma, "go");
    let geese = &dictionary.analyze("geese")[0];
    let goose = dictionary.inflect(geese, &[("Number", "Sing")]).unwrap();
    assert_eq!(goose.word, "goose");
    let forms: Vec<String> = dictionary.forms(geese).into_iter().map(|form| form.word).collect();
    assert_eq!(forms[..2], ["goose", "geese"]);
    let sentence = dictionary.analyze_sentence(&["Please", "book", "a", "room"])?;
    assert_eq!(dictionary.ud_tag(sentence[1][0].ud).unwrap().pos(), "VERB");
    Ok(())
}
```

## The enmorph command

The feature `cli` builds the command `enmorph`, which analyzes text from files and the standard input and writes lemmas,
CoNLL-U, TSV or JSON Lines:

```bash
cargo install enmorph --features cli
echo "The children didn't see it." | enmorph
```

## Documents of anySeg

With the feature `anyseg` the dictionary fills the columns of the words of a document of the segmenter
[anySeg](https://crates.io/crates/anyseg), whose crate is `enmorph::anyseg`. The segmenter splits contractions and
possessives into words, and the words of such a token are analyzed by the token: `do` of `don't` is an auxiliary, `'s`
of `it's` a verb and of `Bush's` a possessive.

```toml
[dependencies]
enmorph = { version = "0.1", features = ["anyseg"] }
```

```rust
use enmorph::anyseg::{Column, Segmenter};

fn main() -> Result<(), enmorph::Error> {
    let dictionary = enmorph::Dictionary::bundled()?;
    let mut document = Segmenter::new("en").unwrap().segment("It's Bush's dog.");
    dictionary.annotate(&mut document)?;
    assert_eq!(document.column(Column::Lemma, 1), Some("be"));
    Ok(())
}
```

## License

The code is distributed under the [MIT](https://github.com/SergeyShk/enMorph/blob/master/LICENSE.txt) license. The
dictionary is under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
