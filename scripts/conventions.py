"""
Conventions of the dictionary: the rows of Wiktionary in the terms of UD_English-EWT

Description:
    Closed classes come from a table of the training part of UD_English-EWT
    (`data/closed-classes.tsv`): Wiktionary has no AUX, no division of conjunctions into CCONJ
    and SCONJ, no `PronType` and no forms like `n't` or `ca`. Open classes follow the treebank
    and the guidelines of UD: the forms of `be`, `have` and `do` are also AUX, a modal verb is
    only the AUX of the table, `more`, `most`, `less` and `least` are lemmas of their own,
    quantifiers are adjectives, an ordinal adjective is also an adverb and a noun with a
    capital is also a name. A row is "lemma, part of speech, form in lower case, features in
    CoNLL-U notation"; the rows go with their kinds: `_`, `variant`, `nonstandard` or `old`.
    Misspellings, abbreviations and contractions are variants of the full forms.
"""

from pathlib import Path

Row = tuple[str, str, str, str]

CLOSED_CLASSES = Path(__file__).resolve().parents[1] / "data" / "closed-classes.tsv"
# What the table answers for alone: a word of such a class out of the table with an analysis of
# another class is no such word, as `round` is no determiner
CLOSED = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"}
# Verbs whose forms are also auxiliaries (en/pos/AUX); the modal verbs are in the table
AUXILIARIES = {"be", "do", "have"}
# Comparatives and superlatives that are lemmas of their own, adjectives and adverbs
DEGREES = {"less": "Cmp", "least": "Sup", "more": "Cmp", "most": "Sup"}
# Quantifiers that the treebank has as adjectives (JJ in Penn) and Wiktionary as determiners
QUANTIFIERS = {
    ("enough", "enough", "Pos"),
    ("few", "few", "Pos"),
    ("few", "fewer", "Cmp"),
    ("few", "fewest", "Sup"),
    ("many", "many", "Pos"),
    ("much", "much", "Pos"),
    ("several", "several", "Pos"),
    ("such", "such", "Pos"),
}
MULTIPLICATIVES = {"once", "thrice", "twice"}
# Parts of negative contractions that are no words alone: `ai` of ain't, `ca` of can't, `sha` of
# shan't, `wo` of won't
CLIPPED = {"ai", "ca", "sha", "wo"}
# Adverbs with `Degree=Pos` in the English guidelines of UD (en/feat/Degree)
GRADED_ADVERBS = {
    "badly",
    "close",
    "early",
    "easy",
    "far",
    "fast",
    "hard",
    "high",
    "late",
    "little",
    "long",
    "low",
    "soon",
    "well",
}


def closed_classes(path: Path = CLOSED_CLASSES) -> set[Row]:
    """
    Rows of the table of closed classes

    Arguments:
        path (Path): File of the table

    Returns:
        set[Row]: The rows
    """
    rows = set()
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            lemma, pos, form, feats = line.rstrip("\n").split("\t")
            rows.add((lemma, pos, form, feats))
    return rows


def parse_features(text: str) -> dict[str, str]:
    """
    Features from CoNLL-U notation

    Arguments:
        text (str): Features, `_` for none

    Returns:
        dict[str, str]: The features
    """
    return dict(feat.split("=", 1) for feat in text.split("|")) if text != "_" else {}


def format_features(feats: dict[str, str]) -> str:
    """
    Features in CoNLL-U notation

    Arguments:
        feats (dict[str, str]): The features

    Returns:
        str: The features in their order, `_` for none
    """
    return "|".join(f"{name}={feats[name]}" for name in sorted(feats, key=str.lower)) or "_"


def modals(table: set[Row]) -> set[str]:
    """
    Modal verbs of the table: auxiliaries without tense, each its own lemma (`could`, `ca` of
    `can`)

    Arguments:
        table (set[Row]): Rows of the table of closed classes

    Returns:
        set[str]: The forms and lemmas
    """
    return {
        word
        for lemma, pos, form, feats in table
        if pos == "AUX" and lemma not in AUXILIARIES and "Tense" not in feats
        for word in (lemma, form)
    }


def verbs(rows: dict[Row, str], table: set[Row]) -> dict[Row, str]:
    """
    Verbs in the terms of the treebank: a modal form of another modal verb is no verb (`could`
    of `can`), and the forms of `be`, `have` and `do` are also auxiliaries of the kind of the verb

    Arguments:
        rows (dict[Row, str]): The rows and their kinds
        table (set[Row]): Rows of the table of closed classes

    Returns:
        dict[Row, str]: The rows and their kinds
    """
    modal = modals(table)
    result = {
        row: kind
        for row, kind in rows.items()
        if not (row[1] == "VERB" and row[0] != row[2] and {row[0], row[2]} <= modal)
    }
    for (lemma, pos, form, feats), kind in list(result.items()):
        if pos == "VERB" and lemma in AUXILIARIES:
            result.setdefault((lemma, "AUX", form, feats), kind)
    return result


def degrees(rows: dict[Row, str]) -> dict[Row, str]:
    """
    Comparatives and superlatives of their own, quantifiers and multiplicative numerals

    Description:
        `more`, `most`, `less` and `least` are adjectives and adverbs with themselves as the
        lemma, not forms of `many`, `much` or `little`; `few`, `many`, `much`, `enough`,
        `several` and `such` are also adjectives; an adverb `once`, `twice` or `thrice` is a
        multiplicative numeral

    Arguments:
        rows (dict[Row, str]): The rows and their kinds

    Returns:
        dict[Row, str]: The rows and their kinds
    """
    result = {
        row: kind
        for row, kind in rows.items()
        if not (row[1] in ("ADJ", "ADV") and row[2] in DEGREES)
        and not (row[1] == "ADV" and row[2] in MULTIPLICATIVES)
    }
    for form, degree in DEGREES.items():
        for pos in ("ADJ", "ADV"):
            result[(form, pos, form, f"Degree={degree}")] = "_"
    for lemma, form, degree in QUANTIFIERS:
        result[(lemma, "ADJ", form, f"Degree={degree}")] = "_"
    for form in MULTIPLICATIVES:
        result[(form, "ADV", form, "NumForm=Word|NumType=Mult")] = "_"
    return result


def ordinals(rows: dict[Row, str]) -> dict[Row, str]:
    """
    Ordinal adjectives also as adverbs, as the treebank has `first`, `second` and `third` (`came
    third`)

    Arguments:
        rows (dict[Row, str]): The rows and their kinds

    Returns:
        dict[Row, str]: The rows and their kinds
    """
    result = dict(rows)
    for (lemma, pos, form, feats), kind in rows.items():
        if pos == "ADJ" and "NumType=Ord" in feats:
            adverb = format_features(
                {name: value for name, value in parse_features(feats).items() if name != "Degree"}
            )
            result.setdefault((lemma, "ADV", form, adverb), kind)
    return result


def names(rows: dict[Row, str]) -> dict[Row, str]:
    """
    Nouns with a capital also as names: the treebank has peoples, languages and days as PROPN
    with the singular as the lemma (`Americans` of `American`)

    Arguments:
        rows (dict[Row, str]): The rows and their kinds

    Returns:
        dict[Row, str]: The rows and their kinds
    """
    result = dict(rows)
    for (lemma, pos, form, feats), kind in rows.items():
        if pos == "NOUN" and lemma[:1].isupper():
            result.setdefault((lemma, "PROPN", form, feats), kind)
    return result


def with_table(rows: dict[Row, str], table: set[Row]) -> dict[Row, str]:
    """
    Rows with the table in place of what Wiktionary says of its words

    Description:
        The table replaces the rows of closed classes of its forms and their adverbs and
        interjections if it has them (`however`, `yes`); its verbs and nouns are parts of fused
        words (`got` of `gotta`) and join those of Wiktionary. A form out of the table keeps a
        row of a closed class only if it has nothing else: it may be an old or a rare word

    Arguments:
        rows (dict[Row, str]): Rows of Wiktionary and their kinds
        table (set[Row]): Rows of the table

    Returns:
        dict[Row, str]: The rows and their kinds; the rows of the table are main forms
    """
    answers = {form: set(CLOSED) for _, _, form, _ in table}
    for _, pos, form, _ in table:
        if pos in ("ADV", "INTJ"):
            answers[form].add(pos)
    other = {form for _, pos, form, _ in rows if pos not in CLOSED}
    kept = {
        row: kind
        for row, kind in rows.items()
        if row[1] not in answers.get(row[2], ()) and (row[1] not in CLOSED or row[2] not in other)
    }
    return kept | dict.fromkeys(table, "_")


def shortened(row: Row) -> bool:
    """
    Whether a row is a misspelling, an abbreviation or a contraction of another form

    Arguments:
        row (Row): The row

    Returns:
        bool: Whether it has `Typo=Yes` or `Abbr=Yes` (`m`, `thru`) or is a contraction of a
        verb or a pronoun (`'m`, `'ve`, `'s` of `let's`, `ai`, `ca`, `wo`)
    """
    lemma, pos, form, feats = row
    if {"Typo", "Abbr"} & parse_features(feats).keys():
        return True
    return (
        pos in ("AUX", "PRON", "VERB")
        and form != lemma.lower()
        and not lemma.startswith("'")
        and (form.startswith("'") or form in CLIPPED)
    )


def variants(rows: dict[Row, str]) -> dict[Row, str]:
    """
    Misspellings, abbreviations and contractions as variants of the full forms: `am` goes before
    `m` and `'m` in the table of `be`

    Arguments:
        rows (dict[Row, str]): The rows and their kinds

    Returns:
        dict[Row, str]: The rows and their kinds
    """
    return {
        row: "variant" if kind == "_" and shortened(row) else kind for row, kind in rows.items()
    }


def apply(rows: dict[Row, str], table: set[Row]) -> dict[Row, str]:
    """
    Rows of Wiktionary in the conventions of the dictionary

    Arguments:
        rows (dict[Row, str]): Rows of Wiktionary and their kinds
        table (set[Row]): Rows of the table of closed classes

    Returns:
        dict[Row, str]: The rows and their kinds
    """
    return variants(with_table(names(ordinals(degrees(verbs(rows, table)))), table))
