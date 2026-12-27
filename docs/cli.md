# The enmorph command

``` bash
enmorph [options] [file ...]
```

The command analyzes text from files or the standard input and writes lemmas, parts of speech and [Universal Dependencies](https://universaldependencies.org/) features in one of four formats. It is installed with the package (`pip install enmorph`) and also runs as `python -m enmorph`; without Python, `cargo install enmorph --features cli` installs it. Every word gets the analysis that the context model chooses in its sentence, as [`annotate`](analyzer.md#annotate) gives it: the first word of a sentence and the words of a multiword token are analyzed by their place. The Rust core segments, analyzes and writes in one thread: about 180 thousand tokens per second in context, and with `--no-context` about 1.2 million in lemmas and 950 thousand in CoNLL-U.

``` bash
echo "The children didn't see it." | enmorph
```

```
the child do not see it .
```

## Options { #options }

| Option | Default | Description |
| :----- | :------ | :---------- |
| `-f`, `--format` | `lemmas` | [Output format](#formats): `lemmas`, `conllu`, `tsv`, `jsonl` |
| `-i`, `--input` | `text` | [Input](#input): `text`, `tokens`, `conllu` |
| `--no-context` | | Order the analyses of a word as [`analyze`](analyzer.md#analyze) does, without the context model; a dictionary without the model needs it |
| `-d`, `--dictionary` | the package dictionary | An enMorph dictionary file, checked whole as with [`verify=True`](analyzer.md#parameters) |
| `-w`, `--words` | | A file of [own words](analyzer.md#words): per line a word and its sample separated by a tab, and the part of speech if the sample has lexemes of several (several are separated by commas: `ADJ,NOUN`); the option may repeat |
| `-o`, `--output` | the standard output | The result file; `-` is the standard output |
| `-h`, `--help` | | Show the help |
| `-V`, `--version` | | Show the version |

Files are read one after another; without files and in place of `-` the standard input is read. The input is in UTF-8: a file in another encoding (Latin-1, cp1252, UTF-16) is not analyzed, unless its first character outside ASCII comes after the first 64 KiB: then the text before that line is analyzed up to its last blank line. A single line with invalid bytes is analyzed with U+FFFD in their place. An option value is written separately or attached: `-f conllu`, `-fconllu`, `--format=conllu`. Text is analyzed by paragraphs: a paragraph is analyzed as soon as a blank line or the end of the input closes it, and the result is written whenever the command waits for the next input line, so it can be kept open and fed text paragraph by paragraph. The inputs `tokens` and `conllu` are written by sentences.

A file of own words is in UTF-8; blank lines and lines that start with `#` are skipped, and spaces around a field are ignored:

```
# new words
doomspend	spend	VERB
zqboomer	boomer
```

With it, `enmorph -w words.tsv text.txt` analyzes `doomspent` as a form of `doomspend`, as [`Analyzer(words=...)`](analyzer.md#words) does.

In Windows PowerShell 5.1 the `>` redirection and a pipeline (`Get-Content text.txt | enmorph`) corrupt characters outside ASCII, such as typographic quotes: pass the file as an argument and write the result with the `-o` option (in PowerShell 7 they work too). Text passed with `echo` in cmd comes in the console encoding: run `chcp 65001` first.

## Input { #input }

- `text` - text: a blank line ends a paragraph. Tokens, their words and sentences are found by the segmenter [anySeg](https://sergeyshk.github.io/anySeg/) following the conventions of Universal Dependencies: `don't` is `do` + `n't`, `Bush's` is `Bush` + `'s`, `cannot` is `can` + `not`. A paragraph longer than 256 KiB is analyzed in pieces that end at a sentence boundary, so memory does not grow with the length of the input; the result is the same as for the whole text, except for a sentence longer than 256 KiB, which is cut.
- `tokens` - one token per line, a blank line separates sentences; separators around the token and everything after a tab are ignored, so a table with the token in the first column works too. A token gets its words from the segmenter: `don't` is `do` + `n't`. A sentence without a blank line is closed after 8,192 tokens.
- `conllu` - [CoNLL-U](https://universaldependencies.org/format.html): the LEMMA, UPOS and FEATS columns are filled, while the other columns, comments, multiword tokens and empty nodes stay as they are. An invalid sentence is written as it is in the `conllu` format, and in the others the forms of its words are analyzed (a sentence without words is written empty, so the sentences of the output follow those of the input); its line goes to the error message, and the rest of the file is analyzed.

``` bash
printf '1\tChildren\t_\t_\t_\t_\t2\tnsubj\t_\t_\n2\tplayed\t_\t_\t_\t_\t0\troot\t_\t_\n' | enmorph -i conllu -f conllu
```

```
1	Children	child	NOUN	_	Number=Plur	2	nsubj	_	_
2	played	play	VERB	_	Mood=Ind|Number=Plur|Person=3|Tense=Past|VerbForm=Fin	0	root	_	_
```

## Output formats { #formats }

All formats except `jsonl` give every word its first analysis: the one the context model chooses or, with `--no-context`, the most probable one; `jsonl` writes all analyses of every word in this order. A word that nothing analyzes gets its lower case as the lemma and the part of speech `X`.

### lemmas

The lemmas of the words of a sentence separated by spaces, a line per sentence; for the `text` input paragraphs are separated by a blank line.

### conllu

CoNLL-U as anySeg writes it: multiword tokens with their words, the `sent_id` and `text` comments and, for the `text` input, `newdoc` at the start of a file, `newpar` at the start of a paragraph, `SpaceAfter=No` and `SpacesAfter` in MISC. The result is the same as [`annotate`](analyzer.md#annotate) of the whole text, except for sentences longer than 256 KiB. Analysis gives no syntax tree: from the `text` and `tokens` inputs the HEAD and DEPREL columns are `_`, so a tool that needs a tree, such as the evaluation script of the CoNLL 2018 shared task, reads the result of `-i conllu` on a file that has one.

``` bash
echo "It's Bush's dog." | enmorph -f conllu
```

```
# newdoc
# newpar
# sent_id = 1
# text = It's Bush's dog.
1-2	It's	_	_	_	_	_	_	_	_
1	It	it	PRON	_	Case=Nom|Gender=Neut|Number=Sing|Person=3|PronType=Prs	_	_	_	_
2	's	be	AUX	_	Mood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin	_	_	_	_
3-4	Bush's	_	_	_	_	_	_	_	_
3	Bush	Bush	PROPN	_	Number=Sing	_	_	_	_
4	's	's	PART	_	_	_	_	_	_
5	dog	dog	NOUN	_	Number=Sing	_	_	_	SpaceAfter=No
6	.	.	PUNCT	_	_	_	_	_	_
```

### tsv

The word, lemma, part of speech, features and probability of the analysis separated by tabs, without a header; a blank line separates sentences. The probability is the share of the analysis in the sentence, as [`analyze_sentence`](analyzer.md#analyze_sentence) gives it; for a word of a multiword token it is a share among the analyses that fit the token: `n't` is only the negation, `do` of `don't` only an auxiliary. With `--no-context` it is the share among the analyses of the word, as [`analyze`](analyzer.md#analyze) gives it.

``` bash
echo "They don't know." | enmorph -f tsv
```

```
They	they	PRON	Case=Nom|Number=Plur|Person=3|PronType=Prs	0.9999999999561675
do	do	AUX	Mood=Ind|Number=Plur|Person=3|Tense=Pres|VerbForm=Fin	0.9994443467204632
n't	not	PART	Polarity=Neg	1
know	know	VERB	VerbForm=Inf	0.9999996138734731
.	.	PUNCT	_	1
```

### jsonl

[JSON Lines](https://jsonlines.org/): a sentence per line - the text (except for the `tokens` input) and the words with all their analyses, in the order that `annotate` takes the first of: the word, lemma, part of speech, features, probability and the [source of the analysis](analysis.md#attributes). Below is the line of a sentence formatted for reading.

``` bash
echo "Geese!" | enmorph -f jsonl
```

``` json
{
  "text": "Geese!",
  "words": [
    {"word": "Geese", "analyses": [
      {"word": "geese", "lemma": "goose", "pos": "NOUN", "feats": {"Number": "Plur"},
       "prob": 0.994, "source": "dictionary"},
      {"word": "Geese", "lemma": "Goose", "pos": "PROPN", "feats": {"Number": "Plur"},
       "prob": 0.006, "source": "rule"}
    ]},
    {"word": "!", "analyses": [
      {"word": "!", "lemma": "!", "pos": "PUNCT", "feats": {}, "prob": 1, "source": "rule"}
    ]}
  ]
}
```

## Exit codes { #exit-codes }

| Code | When |
| :--- | :--- |
| 0 | Success, including when the output is closed before the end (`enmorph text.txt \| head`) |
| 1 | An input file is missing, cannot be read or is not in UTF-8, a line is not in UTF-8 (it is analyzed with U+FFFD), an invalid CoNLL-U sentence; the rest is still analyzed |
| 1 | The dictionary cannot be read or is damaged, a file of own words cannot be read or has a wrong line (the message gives the file and the line), the output file cannot be created, the output file or the standard output is an input file, the dictionary or a file of own words; nothing is analyzed |
| 1 | A write error, a closed standard output (the command installed with cargo writes it to /dev/null and ends with 0); the analysis stops |
| 2 | Invalid options |

Error messages go to the standard error.
