# Analyzer

``` {.python .signature}
Analyzer(path=None, *, verify=False, words=None)
```

Morphological analyzer: for a word form it finds all [analyses](analysis.md) in a dictionary built from Wiktionary - the lemma, the part of speech and the [Universal Dependencies](https://universaldependencies.org/) features - and orders them by probability; an analysis gives the forms of its lexeme ([Inflection](inflection.md)). Punctuation, numbers, abbreviations, addresses and names that the dictionary does not have are analyzed by rules, and an unknown word in lower case or with a lowercase part before a hyphen is [guessed](analysis.md#guess). The dictionary is loaded when the analyzer is created.

Exceptions:

- `FileNotFoundError` - the dictionary file does not exist;
- `OSError` - the dictionary file cannot be read: no access, the path points to a directory, a pipe or a device;
- `ValueError` - the file is not an enMorph dictionary, is of another version of the format or is damaged (with `verify=True`, a deliberately crafted file too), the path has a NUL character, an [own word](#words) does not inflect as its sample;
- `TypeError` - a path that is neither a string nor `PathLike`, `verify` that is not `bool`, `words` that is no mapping of strings to strings or pairs of strings.

=== "Code"

    ``` python
    from enmorph import Analyzer

    morph = Analyzer()
    morph.analyze("children")[0]
    ```

=== "Result"

    ```
    Analysis(word='children', lemma='child', pos='NOUN', feats={'Number': 'Plur'}, prob=0.997486, source='dictionary')
    ```

## Parameters { #parameters }

| Parameter | Type | Default | Description |
| :-------- | :--- | :------ | :---------- |
| `path` | `str` / `PathLike` | `None` | Path to the dictionary file; by default, the dictionary of the package |
| `verify` | `bool` | `False` | Check the whole dictionary, for a file of an untrusted source; takes tens of milliseconds |
| `words` | `Mapping[str, str \| tuple[str, str]]` | `None` | [Own words](#words) and their samples |

The object keeps the absolute dictionary path in `path` of type `Path`, read-only. The dictionary file is mapped into memory, so processes with the same file share its memory, and in one process the analyzers of a file share its dictionary: only the first loads it. The last dictionary stays open without analyzers. An open file must not be overwritten in place, but it can be replaced with a new file, which the next analyzer loads; on Windows it can be neither replaced nor deleted. A dictionary is trusted data, like code: loading rejects a damaged file but not every deliberately crafted one, which may make the analysis fail. A dictionary of an untrusted source is loaded with `verify=True`: a deliberately crafted file is then rejected with `ValueError`, and pickle keeps the check.

## Methods

<div class="metric-card" markdown>

### Analyses of a word form { #analyze }

`analyze` · `list[Analysis]`
{ .metric-meta }

``` {.python .signature}
analyze(word)
```

Analyses of the word form, the most probable first; the probabilities sum to 1. The dictionary finds a word in any case and as written otherwise: `cafe` is not `café`, while the typographic apostrophe `’` is read as `'`. The case changes the order: `apple` is first the fruit, `May` the month, `US` the country. A contraction is given by its words, as the segmenter splits it: `do` and `n't`, not `don't`; a text is analyzed with [`annotate`](#annotate) or the [command](cli.md). A word in lower case or with a lowercase part before a hyphen that the dictionary does not have is [guessed](analysis.md#guess). The list is never empty: a token that nothing analyzes, such as `qzxw` or an empty string, is `X` without features, and its lemma is the token in lower case.

| Parameter | Type | Default | Description |
| :-------- | :--- | :------ | :---------- |
| `word` | `str` | - | Word form |

Exceptions:

- `TypeError` - a word that is not a string.

=== "Code"

    ``` python
    [(a.lemma, a.pos, round(a.prob, 3)) for a in morph.analyze("walks")]
    [(a.lemma, a.pos, a.source) for a in morph.analyze("Qzxw")]
    [(a.lemma, a.pos, a.source) for a in morph.analyze("glorpiest")]
    [(a.lemma, a.pos, a.source) for a in morph.analyze("qzxw")]
    ```

=== "Result"

    ```
    [('walk', 'VERB', 0.92), ('walk', 'NOUN', 0.08), ('Walks', 'PROPN', 0.0)]
    [('Qzxw', 'PROPN', 'rule')]
    [('glorpy', 'ADJ', 'guess'), ('glorpey', 'ADJ', 'guess')]
    [('qzxw', 'X', 'rule')]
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
    [2, 1, 1]
    ```

</div>

<div class="metric-card" markdown>

### Lemmatization { #lemmatize }

`lemmatize` · `list[str]`
{ .metric-meta }

``` {.python .signature}
lemmatize(words)
```

Lemmas of the most probable analyses of the word forms, given as with [`analyze`](#analyze) (`do` and `n't` of `don't`). Equal lemmas are one string object, so the lemmas of a large text take little memory; the method releases the GIL.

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

### Analyses of a sentence { #analyze_sentence }

`analyze_sentence` · `list[list[Analysis]]`
{ .metric-meta }

``` {.python .signature}
analyze_sentence(words)
```

Analyses of the words of a sentence, as with [`analyze`](#analyze), ordered by the context model: by the probability of their part of speech and features in this sentence, so the first analysis of a word is the one that fits the words around it. Analyses that differ only in the lemma (`dog` and `Dog`) share that probability by their probabilities in `analyze` and keep their order, and a [guessed](analysis.md#guess) analysis also weighs by its probability in `analyze`. The analyses that the chosen analyses of the neighbors rule out are left out: `'s` before `been` or `got` and `'d` before a past participle are only `have` (`it's been`, `I'd seen`), and `was` after `I` is of the first person. The words are those of one sentence in order, each analyzed on its own, as the segmenter gives them (`do` and `n't` of `don't`); a capital at the start of the sentence says nothing of the case of the lemma. A sentence longer than 256 words is analyzed by parts. The method releases the GIL.

| Parameter | Type | Default | Description |
| :-------- | :--- | :------ | :---------- |
| `words` | `Iterable[str]` | - | Words of the sentence: a list, a tuple, a generator |

Exceptions:

- `ValueError` - the dictionary has no context model;
- `TypeError` - a string or bytes instead of a collection of words, a word that is not a string.

=== "Code"

    ``` python
    sentence = morph.analyze_sentence(["Please", "book", "a", "room"])
    [(analyses[0].lemma, analyses[0].pos) for analyses in sentence]
    ```

=== "Result"

    ```
    [('please', 'INTJ'), ('book', 'VERB'), ('a', 'DET'), ('room', 'NOUN')]
    ```

</div>

<div class="metric-card" markdown>

### Analysis of a document { #annotate }

`annotate` · `anyseg.Document`
{ .metric-meta }

``` {.python .signature}
annotate(document, *, context=True)
```

Fills the columns `lemma`, `upos` and `feats` of the words of a document of the [anySeg](https://sergeyshk.github.io/anySeg/) segmenter with the analysis of every word that the context model chooses in its sentence, the first of [`analyze_sentence`](#analyze_sentence), and returns the same document; the earlier values of these columns are replaced. With `context=False` the analyses are ordered as [`analyze`](#analyze) orders them. The segmenter splits contractions and possessives into words, as Universal Dependencies does: `don't` is `do` + `n't`, `Bush's` is `Bush` + `'s`. The words of such a token are analyzed by the token: `do` of `don't` is an auxiliary, `'s` after a pronoun is a verb (`it's`, `there's`), after `let` the pronoun `us` and after a noun a possessive, and the word before a verb is a pronoun (`that` of `that's`). A capital at the start of a sentence says nothing of the case of the lemma: `May` there is first the verb `may`. A word that nothing analyzes gets its lower case as the lemma and the part of speech `X`. The method releases the GIL. enMorph does not depend on anySeg: the document is an `anyseg.Document` or an object with the same `column("form")`, `multiword_tokens` (a token has `words`, a word has `index`), `sentences` (a sentence has `words`) and `set_columns`; an object without `sentences` is one sentence.

| Parameter | Type | Default | Description |
| :-------- | :--- | :------ | :---------- |
| `document` | `anyseg.Document` | - | Document of the segmenter (`pip install anyseg`) |
| `context` | `bool` | `True` | Choose the analyses by the context model |

Exceptions:

- `ValueError` - the words of the multiword tokens are not consecutive words of the document in order, or the first words of the sentences are not words of the document in order, or the analysis is in context and the dictionary has no context model;
- `TypeError` - an object that is not a document, a form that is not a string, a token without `words`, a word without `index` or with an index that is not an integer.

=== "Code"

    ``` python
    from anyseg import Segmenter

    document = morph.annotate(Segmenter("en").segment("That's Bush's dog."))
    [(word.form, word.lemma, word.upos) for word in document.words]
    ```

=== "Result"

    ```
    [('That', 'that', 'PRON'), ("'s", 'be', 'AUX'), ('Bush', 'Bush', 'PROPN'), ("'s", "'s", 'PART'), ('dog', 'dog', 'NOUN'), ('.', '.', 'PUNCT')]
    ```

The command [`enmorph`](cli.md) analyzes files and the standard input in the same way.

</div>

<div class="metric-card" markdown>

### Word form in the dictionary { #is_known }

`is_known` · `bool`
{ .metric-meta }

``` {.python .signature}
is_known(word)
```

Whether the dictionary has the word form; as with `analyze`, case does not matter. [Own words](#words) count, the rules and guesses do not: `1,000`, `7th` and `glorpiest` have analyses, but not of the dictionary.

| Parameter | Type | Default | Description |
| :-------- | :--- | :------ | :---------- |
| `word` | `str` | - | Word form |

Exceptions:

- `TypeError` - a word that is not a string.

=== "Code"

    ``` python
    morph.is_known("Geese"), morph.is_known("glorpiest"), morph.is_known("1,000")
    ```

=== "Result"

    ```
    (True, False, False)
    ```

</div>

## Dictionary { #dictionary }

The dictionary of the package is built from the English [Wiktionary](https://en.wiktionary.org) of October 2026: 1.06 million word forms of 769 thousand lexemes. Determiners, pronouns, prepositions, conjunctions and auxiliaries come from a table after the treebank [UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT), whose conventions the lemmas and features follow ([Word analysis](analysis.md#ud)). The probabilities of analyses come from the training part of UD English EWT; word forms it does not have get equal shares, but a British or American spelling takes the counts of the other spelling, for a form of several verbs that the treebank has in other forms the shares follow the frequency of the verbs, and an archaic analysis gives way to the words in use. The rules take their shares from the training parts of UD English EWT and [UD English GUM](https://github.com/UniversalDependencies/UD_English-GUM). A small model of [unknown words](analysis.md#guess) learned from the lowercase words of the dictionary and the unknown words of the training part of UD English EWT. The context model of [`analyze_sentence`](#analyze_sentence) and [`annotate`](#annotate) learned from the training parts of UD English EWT and of the genres of UD English GUM with open texts. The dictionary is distributed under the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license.

The property `dictionary_info` describes the dictionary of the analyzer: the source and its snapshot with its SHA-256, the license, the release of Universal Dependencies and the treebanks of the probabilities with their licenses, for a dictionary with a model of [unknown words](analysis.md#guess) the snapshot and the number of the dictionary words it learned from and the training part of the treebank of its weights with its SHA-256 (`paradigms`), for a dictionary with a context model the release and the treebanks of its training with their licenses (`context`), the number of word forms and the checksum of the file. Every access returns a new dict; its type for type checkers is `enmorph.DictionaryInfo`, of `paradigms` - `enmorph.ParadigmsInfo`, of `context` - `enmorph.ContextInfo`.

=== "Code"

    ``` python
    info = morph.dictionary_info
    info["source"], info["license"], sorted(info["treebanks"])
    ```

=== "Result"

    ```
    ('Wiktionary', 'CC BY-SA 4.0', ['UD_English-EWT'])
    ```

## Own words { #words }

The parameter `words` adds words that the dictionary does not have. Each word comes with its sample: a word of the dictionary in the same form, usually the lemma.

- The word takes the forms of the lexemes of its sample with their features, order and shares, and the stem of the sample is its own: `{"doomspend": ("spend", "VERB")}` gives `doomspends`, `doomspent` and `doomspending`.
- A sample with lexemes of several parts of speech needs the part of speech, a UD tag in capitals, in a pair: `("spend", "VERB")`; the pair may be a list, and several parts of speech are separated by commas: `("round", "ADJ,NOUN")`. An empty part of speech is none.
- The case of the sample chooses among its lexemes: `boomer` is the noun, `Boomer` the noun and the name with a capital. A name keeps the case of its sample: `{"zorkland": "England"}` gives `Zorkland`; a word with a capital keeps its own case, in every case of the form: `{"GitHub": ("London", "PROPN")}` gives `GitHub` for `github` too.
- The word takes the endings of its sample, so the sample is a word of the same part of speech with the same ending: `{"zouse": ("mouse", "NOUN")}` gives `zice`.
- A sample may be an own word given earlier: `{"doomspend": ("spend", "VERB"), "gloomspend": "doomspend"}`.
- The word takes the forms of its sample in use: neither archaic or nonstandard forms nor other spellings of the same features.
- A word of the dictionary given as an own word keeps its analyses, and the new ones join them.
- The analyses of own words are those of words of the dictionary, with `source` equal to `"dictionary"`, and they are [inflected](inflection.md) like their samples.

=== "Code"

    ``` python
    own = Analyzer(words={"doomspend": ("spend", "VERB"), "zouse": ("mouse", "NOUN")})
    [(a.lemma, a.pos) for a in (own.analyze(word)[0] for word in ["doomspent", "zice"])]
    own.analyze("doomspent")[0].inflect(VerbForm="Ger")
    ```

=== "Result"

    ```
    [('doomspend', 'VERB'), ('zouse', 'NOUN')]
    'doomspending'
    ```

A sample that is not in the dictionary, a sample with lexemes of several parts of speech without one, a part of speech that the sample has not (`("spend", "noun")`), a word without the ending of its sample (`"glog"` as `("mouse", "NOUN")`) and a word with a space raise `ValueError`. Twenty thousand own words are added in about a tenth of a second, the analysis is a few percent slower, and a process with such an analyzer grows by about 12 MB. Pickle keeps the own words, and a process that unpickles an analyzer with own words or its analyses many times, as a worker of a pool does, makes the analyzer once and keeps the last two such analyzers until the process ends.

## Threads and processes { #parallel }

One analyzer can be used from several threads. `lemmatize`, `analyze_sentence` and `annotate` release the GIL, so threads speed them up. `analyze_many` creates the analyses as Python objects, so threads speed it up little on any Python, the free-threaded one (3.14t, 3.15t) included: for a large text, `lemmatize` or processes are faster. The analyzer and analyses are pickled, so they work with `multiprocessing` and joblib: processes share the dictionary mapped into memory. A pickled analyzer keeps the absolute path of its dictionary file and its [own words](#words) and loads it again from that file; an analyzer of the dictionary of the package takes the dictionary of the package of the process that unpickles it. A pickled analysis keeps the dictionary file of its analyzer for `forms()` and `inflect()`: unpickled analyses share the analyzer of that file in the process, and take the dictionary of the package if the file is gone.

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
