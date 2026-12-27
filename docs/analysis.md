# Word analysis

An analysis is an `Analysis` object returned by the `analyze`, `analyze_many` and `analyze_sentence` methods of the [analyzer](analyzer.md): the lemma, the part of speech and the [Universal Dependencies](https://universaldependencies.org/) features, the probability and the source of the analysis. Analyses are immutable; they can be compared (the probability takes no part in the comparison), put into sets and pickled. The methods `forms()` and `inflect()` give the forms of the lexeme of an analysis: see [Inflection](inflection.md).

=== "Code"

    ``` python
    from enmorph import Analyzer

    morph = Analyzer()
    analysis = morph.analyze("Geese")[0]
    analysis.word, analysis.lemma, analysis.pos, analysis.feats, analysis.prob, analysis.source
    ```

=== "Result"

    ```
    ('geese', 'goose', 'NOUN', {'Number': 'Plur'}, 0.858, 'dictionary')
    ```

## Attributes { #attributes }

| Attribute | Type | Description |
| :-------- | :--- | :---------- |
| `word` | `str` | The word form as the dictionary spells it, in lower case; for an analysis of the rules, the token in its original case |
| `lemma` | `str` | The lemma in the case of its entry: `American`, `I`, `NASA` |
| `pos` | `str` | UD part of speech: `NOUN`, `VERB`, `ADJ`, `DET`, `ADP` and so on |
| `feats` | `dict[str, str]` | UD features: `{"Number": "Plur"}`; a new dictionary each time, changing it does not change the analysis |
| `prob` | `float` | Share of the analysis among the analyses of the word; it sums to 1 over all of them |
| `source` | `str` | Where the analysis comes from: `"dictionary"` - the word form is in the dictionary, `"rule"` - a rule by the shape of the token or the [`X`](#guess) of one that nothing analyzes, `"guess"` - a [guessed analysis](#guess) of an unknown word |

## Parts of speech and features { #ud }

Parts of speech, features and lemmas follow the [Universal Dependencies](https://universaldependencies.org/u/pos/) guidelines and, where they are silent, the conventions of the treebank [UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT), so the output can be compared with spaCy, Stanza and other UD tools:

- determiners, pronouns, prepositions, conjunctions and auxiliaries have the lemmas and features of EWT: `me` is `I` with `Case=Acc`, `his` is `PRON` with `Poss=Yes`, `those` is a form of `that`, `n't` is `not`, `'ll` and `wo` are `will`;
- `be`, `have` and `do` have both `AUX` and `VERB` analyses, modal verbs are `AUX` with `VerbForm=Fin`;
- a past participle has two analyses, with `Voice=Pass` and without, and a participle used as an adjective is also an `ADJ` with itself as the lemma (`broken`);
- a finite verb has `Mood`, `Tense`, `Person` and `Number` (`went` is the past of `go` in every person), a proper name has `Number`, and its lemma has a capital letter: `london` and `London` are `London`, `nasa` is `NASA`;
- numbers in digits are `NUM` with `NumForm=Digit` (`1,000` is `1000`), Roman numerals (`XIV`, `iii`) have `NumForm=Roman`, ordinals and decades in digits (`4th`, `1990s`) have `NumForm=Combi`;
- punctuation is `PUNCT` with plain characters in the lemma (`“` is `"`, `…` is `...`), currency and other signs are `SYM`, e-mail and web addresses, hashtags and mentions are `PROPN`;
- abbreviations of months and days are `PROPN` with the full name as the lemma and `Abbr=Yes` (`Sept.` is `September`), `AM` and `p.m.` are `NOUN` with the lemmas `a.m.` and `p.m.`.

If the part of speech of a word depends on context, the word has all of them: `that` is `SCONJ`, `PRON` and `DET`, `to` is `PART` and `ADP`, `walks` is `VERB` and `NOUN`.

## Order of analyses { #order }

Analyses go from the most probable to the least. `prob` is the share of an analysis among the analyses of the word, by how often the training part of UD English EWT has it. For a word the treebank has not seen, the shares are equal and the order is a guess by the ending of the word, the most common features and how common the lemma is: how often the treebank has it in all its forms and how many senses in use Wiktionary gives it (`raises` is first a form of `raise`, not of the rare noun `rais`); a British or American spelling gets the shares of the other spelling instead (`colour` those of `color`), and a form of several verbs that the treebank has seen in other forms gets shares by the frequency and the senses of the verbs, and an archaic analysis that the treebank has not seen gives way to the words in use (`bee` is first the insect, not an old form of `be`). In [`analyze_sentence`](analyzer.md#analyze_sentence) `prob` is the share in the context of the sentence.

The case of the word changes the order: the analyses are weighed by the case of their lemmas, so `apple` is first the fruit and `Apple` the company, `May` is first the month and `US` the country, and a word with a capital or in capitals also gets a proper name with a small share if the dictionary has none (`Department`). A word with a capital or in capitals that the dictionary does not have is first a proper name, as is a lowercase word with a capital inside (`wikiHow`), and a code of letters and digits (`x33907`, `32A`) is a noun or a name. A rule may outweigh the dictionary: the analyses of the dictionary for `Sept.` stay with the probability 0, and an ordinal or a decade in digits (`4th`, `1990s`) has only the analyses of the rules.

=== "Code"

    ``` python
    [(a.lemma, a.pos, round(a.prob, 3)) for a in morph.analyze("better")][:2]
    [(a.lemma, a.pos, round(a.prob, 3)) for a in morph.analyze("May")][:2]
    ```

=== "Result"

    ```
    [('good', 'ADJ', 0.773), ('well', 'ADV', 0.227)]
    [('May', 'PROPN', 0.778), ('may', 'AUX', 0.222)]
    ```

## Unknown words { #guess }

A word that neither the dictionary nor the rules know gets guessed analyses, with `source` equal to `"guess"`, if it is in lower case or its part before a hyphen is:

- a word with a hyphen is analyzed by its last part of an open class or a numeral: `post-lockdowns` is a form of `post-lockdown`; a word whose last part is a participle is first of all an adjective, then a form of a verb: `covid-related` is the adjective `covid-related` and the participle of `covid-relate`, `money-saving` is an adjective too, but after `co`, `de` and `re` it stays a verb (`re-zoomed`);
- a word with a hyphen whose last part is a name is first an adjective, then a name (`anti-American`), and one whose last part is a decade in digits is a noun (`mid-1980s`);
- any other word is analyzed by the forms and inflection of the dictionary words with the same endings, which a model that reads the letters of the word chooses among: it learned from the words of the dictionary how a word of every part of speech and inflection ends, and prefers the features that the unknown words of the treebank have more often: `glorpiest` is the superlative of `glorpy`, `blorfed` the past of `blorf`.

A guessed word has its forms, guessed too: `forms()` and `inflect()` work as for a word of the dictionary, with the forms in use of the table it was guessed by, without archaic or nonstandard forms and other spellings of the same features. `is_known` stays false for it. A word with a capital or in capitals is a name of the rules ([order](#order)).

A token that neither the dictionary, nor the rules, nor a guess analyze is `X` without features, with itself in lower case as the lemma and `source` equal to `"rule"`: `qzxw`, `привет`, a token with a space, an empty string. So every token has an analysis.

=== "Code"

    ``` python
    [(a.lemma, a.pos, round(a.prob, 2)) for a in morph.analyze("covid-related")][:2]
    glorpiest = morph.analyze("glorpiest")[0]
    glorpiest.lemma, glorpiest.pos, glorpiest.source, glorpiest.inflect(Degree="Cmp")
    ```

=== "Result"

    ```
    [('covid-related', 'ADJ', 0.84), ('covid-relate', 'VERB', 0.09)]
    ('glorpy', 'ADJ', 'guess', 'glorpier')
    ```
