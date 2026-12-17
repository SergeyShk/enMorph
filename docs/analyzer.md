# Analyzer

``` {.python .signature}
Analyzer(path=None, *, verify=False)
```

Morphological analyzer: for a word form it finds all [analyses](analysis.md) in a dictionary built from Wiktionary - the lemma, the part of speech and the [Universal Dependencies](https://universaldependencies.org/) features - and orders them by probability; an analysis gives the forms of its lexeme ([Inflection](inflection.md)). Punctuation, numbers, abbreviations, addresses and names that the dictionary does not have are analyzed by rules. The dictionary is loaded when the analyzer is created.

Exceptions:

- `FileNotFoundError` - the dictionary file does not exist;
- `OSError` - the dictionary file cannot be read: no access, the path points to a directory, a pipe or a device;
- `ValueError` - the file is not an enMorph dictionary, is of another version of the format or is damaged (with `verify=True`, a deliberately crafted file too), the path has a NUL character;
- `TypeError` - a path that is neither a string nor `PathLike`, `verify` that is not `bool`.

=== "Code"

    ``` python
    from enmorph import Analyzer

    morph = Analyzer()
    morph.analyze("children")[0]
    ```

=== "Result"

    ```
    Analysis(word='children', lemma='child', pos='NOUN', feats={'Number': 'Plur'}, prob=0.965857, source='dictionary')
    ```

## Parameters { #parameters }

| Parameter | Type | Default | Description |
| :-------- | :--- | :------ | :---------- |
| `path` | `str` / `PathLike` | `None` | Path to the dictionary file; by default, the dictionary of the package |
| `verify` | `bool` | `False` | Check the whole dictionary, for a file of an untrusted source; takes tens of milliseconds |

The object keeps the absolute dictionary path in `path` of type `Path`, read-only. The dictionary file is mapped into memory, so processes with the same file share its memory. While an analyzer exists, the file must not be overwritten in place, but it can be replaced with a new file; on Windows an open file can be neither replaced nor deleted. A dictionary is trusted data, like code: loading rejects a damaged file but not every deliberately crafted one, which may make the analysis fail. A dictionary of an untrusted source is loaded with `verify=True`: a deliberately crafted file is then rejected with `ValueError`, and pickle keeps the check.

## Methods

<div class="metric-card" markdown>

### Analyses of a word form { #analyze }

`analyze` · `list[Analysis]`
{ .metric-meta }

``` {.python .signature}
analyze(word)
```

Analyses of the word form, the most probable first; the probabilities sum to 1. The dictionary finds a word in any case and as written otherwise: `cafe` is not `café`, while the typographic apostrophe `’` is read as `'`. The case changes the order: `May` is first the month, `US` the country. A token that neither the dictionary nor the rules analyze, such as `qzxw`, has no analyses.

| Parameter | Type | Default | Description |
| :-------- | :--- | :------ | :---------- |
| `word` | `str` | - | Word form |

Exceptions:

- `TypeError` - a word that is not a string.

=== "Code"

    ``` python
    [(a.lemma, a.pos, round(a.prob, 3)) for a in morph.analyze("walks")]
    [(a.lemma, a.pos, a.source) for a in morph.analyze("Qzxw")]
    morph.analyze("qzxw")
    ```

=== "Result"

    ```
    [('walk', 'VERB', 0.79), ('walk', 'NOUN', 0.202), ('Walks', 'PROPN', 0.008)]
    [('Qzxw', 'PROPN', 'rule')]
    []
    ```

</div>

<div class="metric-card" markdown>

### Analyses of a list of word forms { #analyze_many }

`analyze_many` · `list[list[Analysis]]`
{ .metric-meta }

``` {.python .signature}
analyze_many(words)
```

Analyses of every word form, as with [`analyze`](#analyze).

| Parameter | Type | Default | Description |
| :-------- | :--- | :------ | :---------- |
| `words` | `Iterable[str]` | - | Word forms: a list, a tuple, a generator |

Exceptions:

- `TypeError` - a string or bytes instead of a collection of words, a word that is not a string.

=== "Code"

    ``` python
    [len(analyses) for analyses in morph.analyze_many(["the", "geese", "qzxw"])]
    ```

=== "Result"

    ```
    [2, 1, 0]
    ```

</div>

<div class="metric-card" markdown>

### Lemmatization { #lemmatize }

`lemmatize` · `list[str]`
{ .metric-meta }

``` {.python .signature}
lemmatize(words)
```

Lemmas of the most probable analyses of the word forms; a word without analyses comes back in lower case. Equal lemmas are one string object, so the lemmas of a large text take little memory; the method releases the GIL.

| Parameter | Type | Default | Description |
| :-------- | :--- | :------ | :---------- |
| `words` | `Iterable[str]` | - | Word forms: a list, a tuple, a generator |

Exceptions:

- `TypeError` - a string or bytes instead of a collection of words, a word that is not a string.

=== "Code"

    ``` python
    morph.lemmatize(["The", "children", "went", "home", "on", "Sept.", "4th"])
    ```

=== "Result"

    ```
    ['the', 'child', 'go', 'home', 'on', 'September', '4th']
    ```

</div>

<div class="metric-card" markdown>

### Word form in the dictionary { #is_known }

`is_known` · `bool`
{ .metric-meta }

``` {.python .signature}
is_known(word)
```

Whether the dictionary has the word form; as with `analyze`, case does not matter. The rules do not count: `1,000` has analyses, but the dictionary does not have it.

| Parameter | Type | Default | Description |
| :-------- | :--- | :------ | :---------- |
| `word` | `str` | - | Word form |

Exceptions:

- `TypeError` - a word that is not a string.

=== "Code"

    ``` python
    morph.is_known("Geese"), morph.is_known("qzxw"), morph.is_known("1,000")
    ```

=== "Result"

    ```
    (True, False, False)
    ```

</div>

## Dictionary { #dictionary }

The dictionary of the package is built from the English [Wiktionary](https://en.wiktionary.org) of October 2026: 1.06 million word forms of 769 thousand lexemes. Determiners, pronouns, prepositions, conjunctions and auxiliaries come from a table after the treebank [UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT), whose conventions the lemmas and features follow ([Word analysis](analysis.md#ud)). The probabilities of analyses come from the training part of UD English EWT; word forms it does not have get equal shares, but a British or American spelling takes the counts of the other spelling, and for a form of several verbs that the treebank has in other forms the shares follow the frequency of the verbs. The rules take their shares from the training parts of UD English EWT and [UD English GUM](https://github.com/UniversalDependencies/UD_English-GUM). The dictionary is distributed under the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license.

The property `dictionary_info` describes the dictionary of the analyzer: the source and its snapshot with its SHA-256, the license, the release of Universal Dependencies and the treebanks of the probabilities with their licenses, the number of word forms and the checksum of the file. Every access returns a new dict; its type for type checkers is `enmorph.DictionaryInfo`.

=== "Code"

    ``` python
    info = morph.dictionary_info
    info["source"], info["license"], sorted(info["treebanks"])
    ```

=== "Result"

    ```
    ('Wiktionary', 'CC BY-SA 4.0', ['UD_English-EWT'])
    ```

## Threads and processes { #parallel }

One analyzer can be used from several threads. `lemmatize` releases the GIL, so threads speed it up. `analyze_many` creates the analyses as Python objects, so threads speed it up little on any Python, the free-threaded one (3.14t, 3.15t) included: for a large text, `lemmatize` or processes are faster. The analyzer and analyses are pickled, so they work with `multiprocessing` and joblib: processes share the dictionary mapped into memory. A pickled analyzer keeps the absolute path of its dictionary file and loads it again from that file. A pickled analysis keeps the dictionary file of its analyzer for `forms()` and `inflect()`: unpickled analyses share the analyzer of that file in the process, and take the dictionary of the package if the file is gone.

=== "Code"

    ``` python
    from concurrent.futures import ThreadPoolExecutor

    texts = [["the", "children", "played"], ["the", "mice", "ran"]]
    with ThreadPoolExecutor(2) as pool:
        lemmas = list(pool.map(morph.lemmatize, texts))
    lemmas
    ```

=== "Result"

    ```
    [['the', 'child', 'play'], ['the', 'mouse', 'run']]
    ```
