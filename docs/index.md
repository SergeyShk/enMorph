# enMorph

**enMorph** is a morphological analyzer of English: a Rust core with a Python API. For a word form it will find the analyses in a dictionary - the lemma, the part of speech and the [Universal Dependencies](https://universaldependencies.org/) features - choose among them by the sentence and give the forms of a lexeme by their features: plurals, verb forms and degrees of comparison.

!!! warning "Work in progress"
    So far the analyzer finds the analyses of the words of its dictionary and of own words, analyzes punctuation, numbers, abbreviations and names by rules, guesses unknown words and gives the forms of a lexeme by their features; the choice by the sentence comes in the next versions. Versions `0.1.0.devN` are published on TestPyPI.

## Installation

Python 3.11 or newer is required. Pre-release versions are published only on TestPyPI:

``` bash
pip install --index-url https://test.pypi.org/simple/ --pre enmorph
```

Prebuilt wheels and building from source are described on the [Installation](installation.md) page.

## Usage

=== "Code"

    ``` python
    from enmorph import Analyzer

    morph = Analyzer()
    analysis = morph.analyze("Geese")[0]
    analysis.lemma, analysis.pos, analysis.feats
    analysis.inflect(Number="Sing")
    morph.lemmatize(["The", "children", "went", "home"])
    ```

=== "Result"

    ```
    ('goose', 'NOUN', {'Number': 'Plur'})
    'goose'
    ['the', 'child', 'go', 'home']
    ```

The [Analyzer](analyzer.md) page describes the analyzer and its dictionary, the [Word analysis](analysis.md) page - the analyses, the [Inflection](inflection.md) page - the forms of a lexeme.
