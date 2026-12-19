<h1 align="center">enMorph</h1>

<p align="center">
  A fast English morphological analyzer written in Rust with a Python API
</p>

<p align="center">
  <a href="https://github.com/SergeyShk/enMorph/actions/workflows/ci.yml"><img src="https://github.com/SergeyShk/enMorph/actions/workflows/ci.yml/badge.svg" alt="Build"></a>
  <a href="https://github.com/astral-sh/ruff"><img src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json" alt="Ruff"></a>
  <a href="https://github.com/SergeyShk/enMorph/blob/master/LICENSE.txt"><img src="https://img.shields.io/github/license/sergeyshk/enmorph.svg" alt="License"></a>
</p>

---

**enMorph** is a morphological analyzer of English: a Rust core with a Python API. For a word form it will find the analyses in a dictionary - the lemma, the part of speech and the [Universal Dependencies](https://universaldependencies.org/) features - choose among them by the sentence and give the forms of a lexeme by their features: plurals, verb forms and degrees of comparison.

> [!WARNING]
> Work in progress: so far the analyzer finds the analyses of the words of its dictionary and of own words, analyzes punctuation, numbers, abbreviations and names by rules, guesses unknown words, gives the forms of a lexeme by their features and chooses among the analyses by the sentence with a context model, in documents of the anySeg segmenter and in the `enmorph` command; the comparison with other analyzers comes in the next versions. Versions `0.1.0.devN` are published on TestPyPI, and the documentation site appears with the first release.

## Installation

Python 3.11 or newer is required. Pre-release versions are published only on TestPyPI:

```bash
pip install --index-url https://test.pypi.org/simple/ --pre enmorph
```

Wheels are built for Linux (Alpine included), macOS and Windows and for the free-threaded Python 3.14t and 3.15t; on other platforms building from source requires [Rust](https://www.rust-lang.org/tools/install) 1.88 or newer. See the [Installation](https://github.com/SergeyShk/enMorph/blob/master/docs/installation.md) page.

## Usage

```python
from enmorph import Analyzer

morph = Analyzer()
analysis = morph.analyze("Geese")[0]
analysis.lemma, analysis.pos, analysis.feats  # ('goose', 'NOUN', {'Number': 'Plur'})
analysis.inflect(Number="Sing")  # 'goose'
[form.word for form in morph.analyze("happier")[0].forms()]  # ['happy', 'happier', 'happiest']
morph.lemmatize(["The", "children", "went", "home"])  # ['the', 'child', 'go', 'home']
morph.analyze("glorpiest")[0].lemma  # 'glorpy', a guess
Analyzer(words={"doomspend": ("spend", "VERB")}).analyze("doomspent")[0].lemma  # 'doomspend'
[analyses[0].pos for analyses in morph.analyze_sentence(["Please", "book", "a", "room"])]
# ['INTJ', 'VERB', 'DET', 'NOUN']

from anyseg import Segmenter  # pip install anyseg

morph.annotate(Segmenter("en").segment("It's Bush's dog.")).column("lemma")
# ['it', 'be', 'Bush', "'s", 'dog', '.']
```

The `enmorph` command analyzes text from files and the standard input and writes lemmas, CoNLL-U, TSV or JSON Lines:

```bash
echo "The children didn't see it." | enmorph  # the child do not see it .
```

The analyzer, the analyses, the forms of a lexeme and the command are described on the [Analyzer](https://github.com/SergeyShk/enMorph/blob/master/docs/analyzer.md), [Word analysis](https://github.com/SergeyShk/enMorph/blob/master/docs/analysis.md), [Inflection](https://github.com/SergeyShk/enMorph/blob/master/docs/inflection.md) and [enmorph command](https://github.com/SergeyShk/enMorph/blob/master/docs/cli.md) pages.

## Development

The project uses [uv](https://docs.astral.sh/uv/) to manage dependencies, [maturin](https://www.maturin.rs/) to build the Rust module and [ruff](https://docs.astral.sh/ruff/) for linting and formatting. Python 3.11 or newer and Rust 1.88 or newer are required.

```bash
git clone https://github.com/SergeyShk/enMorph.git
cd enMorph

make deps        # create the environment, install the dependencies and build the Rust module
make dictionary  # build the dictionary from the snapshot of Wiktionary and the counts of UD English EWT
make test        # run the Python tests, the docstring examples (doctest) and the Rust tests
make lint        # ruff, mypy, rustfmt and clippy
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
*   **scripts** - exporting Wiktionary and the counts of the treebank, the conventions of the dictionary, training the model of unknown words and checking the installed package before publishing
*   **data** - the table of closed classes after UD English EWT and the model of unknown words
*   **docs** - MkDocs documentation
*   **tests** - tests of the Python package

</details>

## Authors

*   Sergey Shkarin (kouki.sergey@gmail.com)

## License

The code is distributed under the [MIT](https://github.com/SergeyShk/enMorph/blob/master/LICENSE.txt) license. The dictionary is built from the English [Wiktionary](https://en.wiktionary.org) and the treebank [UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT), and is distributed under the [CC BY-SA 4.0](https://github.com/SergeyShk/enMorph/blob/master/LICENSE-DICTIONARY.txt) license.
