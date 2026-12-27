<p align="center">
  <img src="https://raw.githubusercontent.com/SergeyShk/enMorph/master/docs/img/enmorph.png" alt="enMorph" width="480">
</p>

<h1 align="center">enMorph</h1>

<p align="center">
  A fast English morphological analyzer written in Rust with a Python API
</p>

<p align="center">
  <a href="https://sergeyshk.github.io/enMorph/">Documentation</a> ·
  <a href="https://pypi.org/project/enmorph/">PyPI</a> ·
  <a href="https://crates.io/crates/enmorph">crates.io</a>
</p>

<p align="center">
  <a href="https://pypi.org/project/enmorph/"><img src="https://img.shields.io/pypi/v/enmorph?logo=pypi&logoColor=FFE873" alt="Version"></a>
  <a href="https://pypi.org/project/enmorph/"><img src="https://img.shields.io/pypi/pyversions/enmorph.svg?logo=python&logoColor=FFE873" alt="Supported Python versions"></a>
  <a href="https://crates.io/crates/enmorph"><img src="https://img.shields.io/crates/v/enmorph?logo=rust" alt="Crate"></a>
  <a href="https://github.com/SergeyShk/enMorph/actions/workflows/ci.yml"><img src="https://github.com/SergeyShk/enMorph/actions/workflows/ci.yml/badge.svg" alt="Build"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="https://github.com/SergeyShk/enMorph/blob/master/LICENSE.txt"><img src="https://img.shields.io/github/license/sergeyshk/enmorph.svg" alt="License"></a>
  <a href="https://doi.org/10.5281/zenodo.25465590"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25465590.svg" alt="DOI"></a>
</p>

---

**enMorph** is a morphological analyzer of English: a Rust core with a Python API. For a word form it finds the analyses in a dictionary built from [Wiktionary](https://en.wiktionary.org) - the lemma, the part of speech and the [Universal Dependencies](https://universaldependencies.org/) features - orders them by probability, chooses among them by the sentence and builds the forms of the word: plurals, verb forms and degrees of comparison.

It chooses the analysis of a word by its sentence with a small context model: its first analysis has the right part of speech, features and lemma for 93.26 % of the words of the test parts of UD English EWT and 87.97 % of GENTLE, against 94.37 % and 88.64 % for Stanza and 73.27 % and 68.85 % for spaCy. It analyzes 179 thousand tokens per second in context and 952 thousand without, 4.8 and 25 times faster than spaCy; it lemmatizes 2.3 times slower than simplemma, whose lemmas are right less often on the UD test sets of EWT, GUM, PUD and GENTLE. Parts of speech, features and lemmas follow the UD guidelines and the conventions of the EWT treebank, so the results can be compared with spaCy, Stanza and other UD tools.

* **[Analyzer](https://sergeyshk.github.io/enMorph/analyzer/)** - the analyses of a word form by probability, the analyses of a sentence in context, lists of words and lemmatization, documents of the [anySeg](https://github.com/SergeyShk/anySeg) segmenter, own words by a sample word
* **[Universal Dependencies](https://sergeyshk.github.io/enMorph/analysis/#ud)** - parts of speech, features and lemmas by the UD guidelines and the conventions of the EWT treebank, the words of contractions as the segmenter splits them (`do` + `n't`); numbers, signs, abbreviations, addresses and names by rules, British and American spellings
* **[Unknown words](https://sergeyshk.github.io/enMorph/analysis/#guess)** - analyses by a hyphen or by the ending, chosen by a small [model](https://sergeyshk.github.io/enMorph/models/), and the forms of guessed words
* **[Inflection](https://sergeyshk.github.io/enMorph/inflection/)** - the forms of a lexeme and the form with given UD features: plurals, verb forms and degrees of comparison
* **[The enmorph command](https://sergeyshk.github.io/enMorph/cli/)** - lemmas, CoNLL-U, TSV or JSON Lines of text, tokens or CoNLL-U from files and the standard input
* **[Comparison](https://sergeyshk.github.io/enMorph/comparison/)** - accuracy, inflection and speed compared with simplemma, spaCy, Stanza and LemmInflect

## Installation

Python 3.11 or newer is required:

```bash
pip install enmorph
```

Wheels are built for Linux (Alpine included), macOS and Windows and for the free-threaded Python 3.14t and 3.15t; on other platforms building from source requires [Rust](https://www.rust-lang.org/tools/install) 1.88 or newer. See the [Installation](https://sergeyshk.github.io/enMorph/installation/) page.

## Usage

```pycon
>>> from enmorph import Analyzer

>>> morph = Analyzer()
>>> analysis = morph.analyze("Geese")[0]
>>> analysis.lemma, analysis.pos, analysis.feats
('goose', 'NOUN', {'Number': 'Plur'})
>>> analysis.inflect(Number="Sing")
'goose'
>>> [form.word for form in morph.analyze("happier")[0].forms()]
['happy', 'happier', 'happiest']
>>> morph.lemmatize(["The", "children", "went", "home"])
['the', 'child', 'go', 'home']
>>> morph.analyze("glorpiest")[0].lemma  # a guess
'glorpy'
>>> Analyzer(words={"doomspend": ("spend", "VERB")}).analyze("doomspent")[0].lemma
'doomspend'
>>> [analyses[0].pos for analyses in morph.analyze_sentence(["Please", "book", "a", "room"])]
['INTJ', 'VERB', 'DET', 'NOUN']

>>> from anyseg import Segmenter  # pip install anyseg

>>> morph.annotate(Segmenter("en").segment("It's Bush's dog.")).column("lemma")
['it', 'be', 'Bush', "'s", 'dog', '.']
```

The `enmorph` command analyzes text from files and the standard input and writes lemmas, CoNLL-U, TSV or JSON Lines:

```bash
echo "The children didn't see it." | enmorph
```

```
the child do not see it .
```

The analyzer, the analyses, the forms of a lexeme and the command are described on the [Analyzer](https://sergeyshk.github.io/enMorph/analyzer/), [Word analysis](https://sergeyshk.github.io/enMorph/analysis/), [Inflection](https://sergeyshk.github.io/enMorph/inflection/) and [enmorph command](https://sergeyshk.github.io/enMorph/cli/) pages.

## Development

The project uses [uv](https://docs.astral.sh/uv/) to manage dependencies, [maturin](https://www.maturin.rs/) to build the Rust module and [ruff](https://docs.astral.sh/ruff/) for linting and formatting. Python 3.11 or newer and Rust 1.88 or newer are required.

```bash
git clone https://github.com/SergeyShk/enMorph.git
cd enMorph

make deps        # create the environment, install the dependencies and build the Rust module
make dictionary  # build the dictionary from the snapshot of Wiktionary and the counts of UD English EWT
make test        # run the Python tests, the docstring examples (doctest) and the Rust tests
make lint        # ruff, mypy, stubtest, rustfmt, clippy and rustdoc
```

The full list of commands is `make help`. Before submitting changes, install the hooks that run the linters on commit and the tests on push:

```bash
uv run pre-commit install
```

## Contributing

Bug reports, ideas and pull requests are welcome - the [issues](https://github.com/SergeyShk/enMorph/issues) are open. The workflow and the checks to run before submitting a pull request are in [CONTRIBUTING.md](https://github.com/SergeyShk/enMorph/blob/master/CONTRIBUTING.md).

<details>
<summary><b>Project structure</b></summary>

<br>

*   **crates/enmorph** - the analyzer core in Rust
*   **crates/enmorph-build** - the builder of the dictionary
*   **crates/enmorph-dict-en** - the dictionary as a crate
*   **crates/enmorph-py** - the Python module `enmorph._enmorph` built with PyO3
*   **python/enmorph** - the Python package
*   **scripts** - exporting Wiktionary and the counts of the treebank, the conventions of the dictionary, training the context model and the model of unknown words, the figures of the documentation, checking the installed package before publishing and the comparison with other tools
*   **data** - the table of closed classes after UD English EWT, the weights of the context model and of the model of unknown words, the analyses of sentences that check the context model
*   **docs** - MkDocs documentation
*   **tests** - tests of the Python package

</details>

## Authors

*   Sergey Shkarin (kouki.sergey@gmail.com)

## License

The code is distributed under the [MIT](https://github.com/SergeyShk/enMorph/blob/master/LICENSE.txt) license. The dictionary is built from the English [Wiktionary](https://en.wiktionary.org) and the treebank [UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT), its context model is trained on UD English EWT and on the genres of [UD English GUM](https://github.com/UniversalDependencies/UD_English-GUM) with open texts, and they are distributed under the [CC BY-SA 4.0](https://github.com/SergeyShk/enMorph/blob/master/LICENSE-DICTIONARY.txt) license.

## Citation

If you use **enMorph** in research or software, please cite it with the following BibTeX entry: this helps the project grow and be maintained. The same metadata is in [CITATION.cff](https://github.com/SergeyShk/enMorph/blob/master/CITATION.cff) - GitHub shows it under "Cite this repository". The Concept DOI [10.5281/zenodo.25465590](https://doi.org/10.5281/zenodo.25465590) on Zenodo points to all versions of the library; the DOI of a version is on the page of its release.

```bibtex
@software{enMorph,
  author = {Sergey Shkarin},
  title = {{enMorph, a fast morphological analyzer for English}},
  year = 2026,
  doi = {10.5281/zenodo.25465590},
  url = {https://github.com/SergeyShk/enMorph}
}
```
