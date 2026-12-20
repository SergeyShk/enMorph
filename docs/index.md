# enMorph

![enMorph](img/enmorph.svg)

**enMorph** is a morphological analyzer of English: a Rust core with a Python API. For a word form the analyzer finds its analyses in a dictionary built from Wiktionary - the lemma, the part of speech and the [Universal Dependencies](https://universaldependencies.org/) features - orders them by probability, chooses among them by the sentence and builds the forms of the word: plurals, verb forms and degrees of comparison.

!!! warning "Work in progress"
    Versions `0.1.0.devN` are published on TestPyPI; before 1.0 the API may change between versions.

## Features

<div class="grid cards" markdown>

-   :material-magnify:{ .lg .middle } __Analysis__

    ---

    Lemma, UD part of speech and features, probability of the analysis; the analysis of a sentence in context, lists of words, lemmatization and documents of the anySeg segmenter without the GIL; own words by a sample word

    [:octicons-arrow-right-24: Analyzer](analyzer.md)

-   :material-tag-text-outline:{ .lg .middle } __Universal Dependencies__

    ---

    Parts of speech, features and lemmas by the UD guidelines and the EWT conventions, the words of contractions as the segmenter splits them; numbers, signs, abbreviations and names by rules, British and American spellings, unknown words by their ending

    [:octicons-arrow-right-24: Word analysis](analysis.md)

-   :material-format-letter-case:{ .lg .middle } __Inflection__

    ---

    Forms of the lexeme and the form by UD features: plurals, verb forms and degrees of comparison

    [:octicons-arrow-right-24: Inflection](inflection.md)

-   :material-console:{ .lg .middle } __Command line__

    ---

    The `enmorph` command: lemmas, CoNLL-U, TSV or JSON Lines of text, tokens or CoNLL-U files

    [:octicons-arrow-right-24: The enmorph command](cli.md)

-   :material-speedometer:{ .lg .middle } __Comparison__

    ---

    Accuracy, inflection and speed compared with simplemma, spaCy, Stanza and LemmInflect, loading and memory

    [:octicons-arrow-right-24: Comparison](comparison.md)

-   :material-graph-outline:{ .lg .middle } __Models__

    ---

    The context model that chooses the analysis by the sentence and the paradigm model that guesses unknown words

    [:octicons-arrow-right-24: Models](models.md)

-   :material-alert-circle-outline:{ .lg .middle } __Exceptions__

    ---

    Built-in Python exceptions and `FormNotFoundError` for missing forms

    [:octicons-arrow-right-24: Exceptions](exceptions.md)

</div>

## How it works

The dictionary gives every analysis of every word with its frequency, and a small context model chooses the analysis by the neighboring words; an unknown word is guessed by another small model ([Models](models.md)):

![The analyses of the dictionary for «They can fish.» and the choice of the context model](img/pipeline.svg)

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
    [analyses[0].pos for analyses in morph.analyze_sentence(["Please", "book", "a", "room"])]
    ```

=== "Result"

    ```
    ('goose', 'NOUN', {'Number': 'Plur'})
    'goose'
    ['the', 'child', 'go', 'home']
    ['INTJ', 'VERB', 'DET', 'NOUN']
    ```

The command analyzes text from files and the standard input:

``` bash
echo "The children didn't see it." | enmorph
```

```
the child do not see it .
```

??? note "Project structure"

    *   **crates/enmorph** - the Rust core of the analyzer: dictionary format, building, analysis, rules, guessing, inflection and the context model
    *   **crates/enmorph-build** - building the dictionary from the export of Wiktionary and the counts of the treebank
    *   **crates/enmorph-dict-en** - the crate with the dictionary for `enmorph` on crates.io
    *   **crates/enmorph-py** - the Python module `enmorph._enmorph` on PyO3
    *   **python/enmorph** - the Python package
    *   **scripts** - exporting Wiktionary and the counts of the treebank, the conventions of the dictionary, training the context model and the model of unknown words, the figures of the documentation, checking the installed package before publishing and the comparison with other tools
    *   **data** - the table of closed classes after UD English EWT, the weights of the context model and of the model of unknown words, the analyses of sentences that check the context model
    *   **docs** - MkDocs documentation
    *   **tests** - tests of the Python package
