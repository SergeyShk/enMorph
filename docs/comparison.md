# Comparison

enMorph gives all the analyses of a word, the most probable first, and orders them by the sentence with its context model. In context its first analysis has the right part of speech, features and lemma all together for 93.26 % of the words of EWT and 87.97 % of GENTLE, new to all systems; Stanza is right for 94.37 % and 88.64 %, spaCy `en_core_web_sm` for 73.27 % and 68.85 %. Its lemma in context is right more often than that of every other system on EWT. Without context its first lemma is right more often than that of simplemma on all four sets, and an analysis with the right part of speech and lemma is among its analyses for 96-99 % of words. It analyzes 179 thousand tokens per second in context, 4.8 times faster than spaCy, and 952 thousand without, answers a short text together with loading in 3.1 ms, and every further process with the same dictionary adds 6.0 MB of memory.

## Quality { #quality }

The gold standard is the test parts of the [UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT), [GUM](https://github.com/UniversalDependencies/UD_English-GUM), [PUD](https://github.com/UniversalDependencies/UD_English-PUD) and [GENTLE](https://github.com/UniversalDependencies/UD_English-GENTLE) treebanks from the UD 2.19 release: web texts, texts of many genres, sentences of news and Wikipedia, and eight unusual genres, from dictionary entries and legal texts to poetry and mathematical proofs. Every system gets their words, with `don't` as `do` and `n't`, and enMorph in context gets the tokens of a sentence, a multiword token with its words, as [`annotate`](analyzer.md#annotate) takes a document; punctuation is not counted, and lemmas are compared ignoring case. The treebanks follow different conventions, so systems should be compared on the same set rather than sets against each other.

EWT is the home set of enMorph, which takes its conventions and the frequencies of its analyses from its training part, and of Stanza. The context model of enMorph also learned from the training part of GUM of the genres with open texts, and the default Stanza model from the whole training part of GUM and from the test part of PUD, so Stanza has seen the sentences of PUD. GENTLE is new to all systems. spaCy `en_core_web_sm` is trained on OntoNotes 5 rather than on UD treebanks.

### Lemma { #lemma }

The share of words with the right lemma, %; for enMorph - the lemma of the first analysis, for a word without analyses - the word in lower case, as [`lemmatize`](analyzer.md#lemmatize) gives it, and in context - the lemma of the analysis that [`annotate`](analyzer.md#annotate) chooses:

| System | EWT | GUM | PUD | GENTLE |
| :----- | :-- | :-- | :-- | :----- |
| enMorph | 98.13 | 98.09 | 98.40 | 97.15 |
| enMorph in context | **98.72** | 98.95 | 99.02 | 98.14 |
| simplemma | 97.06 | 97.50 | 97.83 | 97.01 |
| spaCy en_core_web_sm | 96.77 | 97.11 | 97.73 | 96.64 |
| Stanza | 98.47 | **99.32** | **99.35** | **98.38** |

simplemma gives only a lemma, from a dictionary without parts of speech.

### Part of speech and features { #tags }

Taggers and enMorph in context choose the analysis by the sentence; without context the first analysis of enMorph for a word such as `that`, `to` or `book` is the most frequent one. spaCy derives its features from Penn Treebank tags, so they follow other conventions: participles have `Aspect`, `it`, `you` and possessive pronouns have no `Case`, and a verb in the present other than the third person singular has no person and number.

The share of words with the right part of speech, features (the universal features of UD without `Voice`, `Abbr`, `Typo`, `Foreign` and `ExtPos`; the degree of an adverb in the positive, the person and number of an imperative and the number of `you` are not compared, and a gerund counts as a present participle) and all together with the lemma, %; for enMorph - the first analysis, and the oracle - at least one of its analyses has the right part of speech and lemma:

=== "EWT"

    | System | Part of speech | Features | All together | Oracle |
    | :----- | :------------- | :------- | :----------- | :----- |
    | enMorph | 88.45 | 88.97 | 83.28 | 98.61 |
    | enMorph in context | 95.05 | 96.00 | 93.26 | - |
    | spaCy en_core_web_sm | 90.48 | 79.25 | 73.27 | - |
    | Stanza | **96.43** | **97.05** | **94.37** | - |

=== "GUM"

    | System | Part of speech | Features | All together | Oracle |
    | :----- | :------------- | :------- | :----------- | :----- |
    | enMorph | 88.54 | 88.61 | 83.39 | 99.28 |
    | enMorph in context | 96.04 | 95.87 | 94.12 | - |
    | spaCy en_core_web_sm | 92.83 | 79.43 | 75.21 | - |
    | Stanza | **97.63** | **97.27** | **95.92** | - |

=== "PUD"

    | System | Part of speech | Features | All together | Oracle |
    | :----- | :------------- | :------- | :----------- | :----- |
    | enMorph | 89.90 | 90.70 | 85.61 | 99.42 |
    | enMorph in context | 95.49 | 96.16 | 93.84 | - |
    | spaCy en_core_web_sm | 93.40 | 82.36 | 78.01 | - |
    | Stanza | **97.69** | **98.21** | **96.57** | - |

=== "GENTLE"

    | System | Part of speech | Features | All together | Oracle |
    | :----- | :------------- | :------- | :----------- | :----- |
    | enMorph | 83.67 | 87.72 | 78.85 | 96.28 |
    | enMorph in context | 90.39 | 93.34 | 87.97 | - |
    | spaCy en_core_web_sm | 84.87 | 77.70 | 68.85 | - |
    | Stanza | **91.08** | **93.88** | **88.64** | - |

### Inflection { #inflection }

The share of words whose form the system gives for their gold lemma: plural nouns, verb forms other than the base form and degrees of comparison of adjectives and adverbs, %. Every system gets only the lemma and the form to build: enMorph is scored by [`inflect`](inflection.md#inflect) of the lexeme of the lemma with the part of speech of the word (a verb before an auxiliary), in every person for the past and for the present of `be`, LemmInflect by the first form of `getInflection` with the Penn Treebank tag of the form, all of them for the past and the present of `be`, which also guesses the forms of unknown lemmas:

| System | EWT | GUM | PUD | GENTLE |
| :----- | :-- | :-- | :-- | :----- |
| enMorph | 97.93 | **99.46** | 98.45 | **98.27** |
| LemmInflect | **98.68** | 98.14 | **99.47** | 97.40 |

Most misses of enMorph on EWT and PUD and of LemmInflect on GUM are one word that the treebanks lemmatize differently: EWT and PUD give `people` the lemma `people` with `Number=Plur`, while for enMorph `people` with this lemma is a singular noun with the plural `peoples`, and GUM and GENTLE give it the lemma `person`, for which LemmInflect gives `persons`. Without this word enMorph gives the right form for 99.14, 99.45, 99.32 and 98.26 % of the words, LemmInflect for 98.66, 99.43, 99.47 and 97.92 %. Half of the other misses of enMorph are another form than the gold one: British spellings (`travelled`), archaic forms (`hath`) and `proven`, for which it gives `proved`, and a few typos and abbreviations of the treebanks (`commiting`, `km`); the rest are gold forms equal to the lemma (`data`, `quoth`) and lemmas or forms the dictionary lacks, which LemmInflect guesses.

## Speed { #speed }

### Text analysis { #text }

The time to analyze a text together with importing and loading the system in a new process, seconds, both axes on a logarithmic scale:

![Text analysis time with loading by text size](img/speed.svg)

On a short text almost all the time goes to loading: enMorph answers in 3.1 ms and in 4.4 ms in context, simplemma in 0.10 s, spaCy in 0.83 s, Stanza in 2.1 s. On a long text the analysis speed decides, tokens per second without loading, more is better:

| System | Tokens per second |
| :----- | :---------------- |
| simplemma, lemmas only | 2,903,796 |
| enMorph | 952,311 |
| enMorph in context | 179,183 |
| spaCy en_core_web_sm | 37,549 |
| Stanza | 2,663 |

enMorph gives all the analyses of a word, with features and probabilities; its lemmatization alone is 2.3 times slower than simplemma, see [Operations](#operations).

### Operations { #operations }

Thousands of words, analyses or forms per second, more is better:

| Operation | enMorph | simplemma | LemmInflect |
| :-------- | :------ | :-------- | :---------- |
| Analysis of a word form: `analyze` in a loop | 736 | - | - |
| Analysis of a list: `analyze_many` | 910 | - | - |
| Analysis of sentences in context: `analyze_sentence`, tokens | 152 | - | - |
| Lemmatization: `lemmatize`, `lemmatize(word, lang="en")` | 1,261 | 2,953 | - |
| Lemmatization in 4 threads: `lemmatize` | 3,816 | - | - |
| Plural of a noun: `inflect(Number="Plur")`, `getInflection(lemma, "NNS")` | 2,044 | - | 147 |
| Past of a verb: `inflect(Mood="Ind", Tense="Past", VerbForm="Fin")`, `getInflection(lemma, "VBD")` | 405 | - | 131 |
| Forms of a verb: `forms()`, `getAllInflections(lemma, upos="VERB")` | 376 | - | 129 |

simplemma keeps its answers in a cache: with the cache filled by an earlier run over the same words it lemmatizes 6.4 million words per second. `lemmatize` releases the GIL, so threads sharing one analyzer run in parallel.

## Loading and memory { #memory }

| | enMorph | simplemma | spaCy en_core_web_sm | Stanza |
| :- | :------ | :-------- | :------------------- | :----- |
| Import and loading | 3.0 ms | 0.10 s | 0.83 s | 1.8 s |
| Growth of process memory | 13.4 MB | 36 MB | 279 MB | 710 MB |
| Every further process | 6.0 MB | 33 MB | 293 MB | 0.7-1.1 GB |

The dictionary file of enMorph is mapped into memory, so `multiprocessing` or joblib processes and web server workers share it: most of the 13.4 MB of the first process is the dictionary, and every further process adds only its own tables, models and analyses. The context model is read on the first analysis of a sentence: about 1 ms and 2.5 MB more, and a further process that analyzes sentences takes 8.0 MB instead of 6.0 MB; the model of unknown words on the first guessed word: under 1 ms and 0.2 MB more. Simultaneous first calls of an analyzer from several threads build a model once.

## How it was measured { #method }

- Quality, inflection and text analysis - the [`scripts/compare.py`](https://github.com/SergeyShk/enMorph/blob/master/scripts/compare.py) script: `uv run --with-editable . scripts/compare.py target/compare --chart docs/img/speed.svg`. It installs the systems into a separate environment with the versions of all packages pinned in `scripts/compare.py.lock` (enMorph - the build of the repository, or a wheel with `uv run --with dist/enmorph-*.whl`), downloads the treebank test parts and the Stanza model with checksum verification before measuring and analyzes the gold words; enMorph in context annotates a document of the gold tokens, with the words of the multiword tokens and the gold sentences. Inflection - the 2,951, 4,082, 3,418 and 2,078 words of EWT, GUM, PUD and GENTLE of these forms, without the present subjunctive (`that they be`), typos, foreign words, abbreviations, words of multiword tokens, modal verbs and words of other signs than letters and hyphens.
- Versions: Python 3.11, enMorph 0.1.1 (its speed, loading and memory - 0.1.0, which 0.1.1 does not change), simplemma 2.0.0, spaCy 3.8.21 with the en_core_web_sm 3.8.0 model without the parser and NER, Stanza 1.15.1 with the default model on the CPU (torch 2.15.0), LemmInflect 0.2.4. Computer - Apple M3 Pro, macOS 26, with other applications running (load average 3-4), so the speeds are an order of magnitude.
- Text analysis speed - the 25,094 words of the EWT test part with punctuation: tokens per second - the best of two analyses of the whole part after loading, chart points - the best of three runs of importing, loading and analyzing the first 10-25,000 words in a new process. Only the call of the system is measured: enMorph `analyze_many` of all the words and in context `annotate` of the document, simplemma `lemmatize` of each word with an empty cache, spaCy `nlp.pipe` of the sentences, Stanza the whole text; enMorph and simplemma run in one thread, spaCy and Stanza with their default settings.
- Operations - the 21,998 words of the EWT test part without punctuation, for `analyze_sentence` its 2,077 sentences of 24,740 tokens with punctuation, a multiword token as one token; the best of three runs in one thread, except the row with threads; nouns and verbs - the lexemes of the gold lemmas of the 4,012 nouns and 2,604 verbs. Loading and memory - importing, creating the analyzer and the first analysis, the growth of the resident memory of the process (`ps -o rss`), the median of seven runs; a further process - the growth of the memory the process does not share with others (USS), in each of four `multiprocessing` processes that load the system and analyze 200 sentences.
