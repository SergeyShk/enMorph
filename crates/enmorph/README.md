# enmorph

Fast English morphological analyzer written in Rust, the core of the
[enMorph](https://github.com/SergeyShk/enMorph) library for Python.

- The analyses of a word form by a dictionary built from Wiktionary and a treebank, the most probable first: the lemma,
  the part of speech and the [Universal Dependencies](https://universaldependencies.org/) features.
- The dictionary finds a word in any case, and a lemma keeps the case of its entry: `NASA`, `I`. Rules analyze signs,
  numbers, abbreviations, addresses and names by the shape of a token and weigh the analyses of a word with a capital
  by the case of their lemmas: `May` is the month first.
- The forms of the lexeme of an analysis and the form with given features: `geese` in the singular is `goose`, `walk`
  in the past `walked`.
- The dictionary is mapped into memory or read from the data of the program without copies.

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
    Ok(())
}
```

## License

The code is distributed under the [MIT](https://github.com/SergeyShk/enMorph/blob/master/LICENSE.txt) license. The
dictionary is under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
