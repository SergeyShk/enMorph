# enMorph

**enMorph** is a morphological analyzer of English: a Rust core with a Python API. For a word form it will find the analyses in a dictionary - the lemma, the part of speech and the [Universal Dependencies](https://universaldependencies.org/) features - choose among them by the sentence and give the forms of a lexeme by their features: plurals, verb forms and degrees of comparison.

!!! warning "Work in progress"
    So far the package contains only the scaffolding; the analyzer comes in the next versions. Versions `0.1.0.devN` are published on TestPyPI.

## Installation

Python 3.11 or newer is required. Pre-release versions are published only on TestPyPI:

``` bash
pip install --index-url https://test.pypi.org/simple/ --pre enmorph
```

Prebuilt wheels and building from source are described on the [Installation](installation.md) page.
