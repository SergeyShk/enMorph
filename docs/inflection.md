# Inflection

Every analysis knows its lexeme - the forms of the word with the same lemma and part of speech. `forms()` gives all of them, and `inflect()` gives the form with the given [Universal Dependencies](https://universaldependencies.org/) features. The lexeme follows the [conventions](analysis.md#ud) of the analyses: the auxiliary `be` and the verb `be` are two lexemes, and so are a noun and a verb of the same spelling (`walks`).

## Forms of the lexeme { #forms }

``` {.python .signature}
forms()
```

Returns the forms as analyses like those of `analyze`, with `prob` equal to 1. The lemma goes first, then the paradigm: for a verb or an auxiliary the infinitive, the gerund, the participles and the finite forms by mood, tense, number and person, for a noun or a name by number, for an adjective or an adverb by degree, for a pronoun or a determiner by number, person, gender and case. Variants - other spellings, contractions, misspellings, archaic and nonstandard forms - follow the paradigm; an archaic form that does not begin as the forms in use is a lexeme of its own, with only its own spellings among its forms (`ywalked` of `walk`). An analysis equals its form from `forms()`: the probability takes no part in the comparison. An analysis of a [rule](analysis.md#order) is its only form, a [guessed](analysis.md#guess) word has the forms in use of the table it was guessed by, and an [own word](analyzer.md#words) those of its sample.

=== "Code"

    ``` python
    from enmorph import Analyzer

    morph = Analyzer()
    [form.word for form in morph.analyze("happier")[0].forms()]
    for form in morph.analyze("walks")[0].forms()[:5]:
        print(form.word, form.feats)
    ```

=== "Result"

    ```
    ['happy', 'happier', 'happiest']
    walk {'VerbForm': 'Inf'}
    walking {'VerbForm': 'Ger'}
    walking {'Tense': 'Pres', 'VerbForm': 'Part'}
    walked {'Tense': 'Past', 'VerbForm': 'Part'}
    walked {'Tense': 'Past', 'VerbForm': 'Part', 'Voice': 'Pass'}
    ```

## Form by features { #inflect }

``` {.python .signature}
inflect(**feats)
```

Returns the form with the given features as a string, spelled like the `word` of an analysis: in lower case, or as the token for an analysis of a rule. The features that are not given are kept where possible: `walks` in the past is `walked`, in the first person `walk`. An infinitive or a gerund asked for a tense, a mood, a person or a number gives a finite form, not a participle.

=== "Code"

    ``` python
    walks = morph.analyze("walks")[0]
    walks.inflect(Tense="Past"), walks.inflect(Person="1")
    morph.analyze("be")[0].inflect(Tense="Past", Number="Plur")
    ```

=== "Result"

    ```
    ('walked', 'walk')
    'were'
    ```

Several forms may have the same features. A main form gives a main form and a variant a variant where the lexeme has one, though a variant of a noun, an adjective, a determiner or a pronoun gives a main form closer in spelling than its variants; an archaic or nonstandard form comes only from such a form, so `beautiful` has no comparative, though `forms()` lists `beautifuller`. Of two spellings of the same features the analysis keeps its own: `travelled` gives `travelling`, `traveled` gives `traveling`. Otherwise a form that the treebank has clearly more often goes first, and the order of the table of the word decides the rest.

=== "Code"

    ``` python
    [morph.analyze(word)[0].inflect(VerbForm="Ger") for word in ["travelled", "traveled"]]
    ```

=== "Result"

    ```
    ['travelling', 'traveling']
    ```

A form of a noun, a name, an adjective, a determiner, a pronoun or a numeral without a gender or a number agrees with any: `happy` in the plural stays `happy`, and so does the name `Qzxw` of a rule in the feminine. A noun that has only the plural (`Number=Ptan`) is its own plural: `clothes`, `scissors`.

=== "Code"

    ``` python
    morph.analyze("happy")[0].inflect(Number="Plur"), morph.analyze("Qzxw")[0].inflect(Gender="Fem")
    morph.analyze("clothes")[0].inflect(Number="Plur")
    ```

=== "Result"

    ```
    ('happy', 'Qzxw')
    'clothes'
    ```

## Errors { #errors }

- `FormNotFoundError`, a subclass of `LookupError` - the lexeme has no form with these features: `geese` has no past tense; or the dictionary has no lexeme of the analysis, as one pickled with another version of it;
- `ValueError` - the dictionary has no such feature or value, as in `Number="Plural"`; the message lists the valid ones;
- `TypeError` - a value is not a string.

=== "Code"

    ``` python
    from enmorph import FormNotFoundError

    try:
        morph.analyze("geese")[0].inflect(Tense="Past")
    except FormNotFoundError as error:
        print(error)
    ```

=== "Result"

    ```
    The lexeme of 'geese' has no form Tense=Past
    ```
