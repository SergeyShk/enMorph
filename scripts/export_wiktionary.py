"""
Export of the English entries of Wiktionary into the text table for the `enmorph-build` builder

Description:
    The snapshot of the entries of the English edition (`wiktionary_snapshot.py`) lies in a
    dataset on Hugging Face and is checked by SHA-256. Every entry and every form of its table
    become rows "lemma, part of speech, form, features, kind, place" in the terms of Universal
    Dependencies (`conventions.py`); the builder joins the rows of one lemma and part of speech
    into a lexeme. The lemma keeps the case of its entry (`American`, `I`), the form is in lower
    case. The kind is `variant` for a word that spells another one (`sympathise` of
    `sympathize`), a rare form, a misspelling, an abbreviation or a contraction (`'m`) and a
    form that no table gives beside one that a table gives (`gooses` beside `geese`), `old` for
    an archaic, obsolete or dated form or one of a region that is no national standard (`spake`,
    `runneth`, `getten`), `nonstandard` for a colloquial, dialectal, poetic or other nonstandard
    one (`ain't`) and `_` for a main form; the place is the number of the row in the table of its
    lexeme, the headword first, `_` for a row that only another entry gives. The spellings of a
    region link lemmas of one part of speech both ways (`colour` and `color`) in rows "lemma, part
    of speech, lemma" in lower case. The senses in use of every lemma are counted in rows "lemma,
    part of speech, number". Only the standard library is needed.

Example:
    uv run python scripts/export_wiktionary.py target/wiktionary
    uv run python scripts/export_wiktionary.py target/wiktionary --snapshot \
        en-wiktionary-20261030.jsonl.xz
"""

import argparse
import hashlib
import http.client
import json
import lzma
import time
import unicodedata
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import conventions

Entry = dict[str, Any]
SourceRow = tuple[str, str, str, str, str, int | None, str | None]

LICENSE = "CC BY-SA 4.0"
# The dump of en.wiktionary.org extracted by wiktextract on 2026-10-30 (kaikki.org)
SNAPSHOT = (
    "en-wiktionary-20261030.jsonl.xz",
    "https://huggingface.co/datasets/SergeyShk/enmorph-wiktionary/resolve/da8ce1dc600975b3bb742e47da325a59b32b468c/en-wiktionary-20261030.jsonl.xz",
    "4933b3b0b9c0e12946f6b2d231f88d983e0e470060bb325833858813205dd8e2",
)
ATTEMPTS = 4
PAUSE = 5

PARTS_OF_SPEECH = {
    "adj": "ADJ",
    "adv": "ADV",
    "article": "DET",
    "conj": "SCONJ",
    "det": "DET",
    "intj": "INTJ",
    "name": "PROPN",
    "noun": "NOUN",
    "num": "NUM",
    "particle": "INTJ",
    "postp": "ADV",
    "prep": "ADP",
    "pron": "PRON",
    "verb": "VERB",
}
PERSONS = {"first-person": "1", "second-person": "2", "third-person": "3"}
INFINITIVE = "VerbForm=Inf"
IMPERATIVE = "Mood=Imp|VerbForm=Fin"
# Agreement of the finite forms as the treebank gives it: the base form is no third person
# singular, `you` takes the singular
PRESENT = (("Sing", "1"), ("Sing", "2"), ("Plur", "1"), ("Plur", "3"))
PAST = (("Sing", "1"), ("Sing", "2"), ("Sing", "3"), ("Plur", "1"), ("Plur", "3"))
PRESENT_PARTICIPLE = ("Tense=Pres|VerbForm=Part", "VerbForm=Ger")
PAST_PARTICIPLE = ("Tense=Past|VerbForm=Part", "Tense=Past|VerbForm=Part|Voice=Pass")
# Tags of a row of a table or a sense that names a form
INFLECTION = {
    "comparative",
    "first-person",
    "gerund",
    "imperative",
    "indicative",
    "infinitive",
    "participle",
    "past",
    "plural",
    "present",
    "second-person",
    "singular",
    "superlative",
    "third-person",
}
# Tags of a form or a sense of an older language
OBSOLETE = {"archaic", "dated", "obsolete"}
# Tags of a form or a sense of a nonstandard language
NONSTANDARD = {"colloquial", "dialectal", "hypercorrect", "nonstandard", "poetic", "proscribed"}
OLD = OBSOLETE | NONSTANDARD
# Kinds of rows from the best to the worst
KINDS = ["_", "variant", "nonstandard", "old"]
# Tags of a form that another form with the same features usually replaces
RARE = {"rare", "uncommon"}
# Tags of a sense that is hardly in use; a dated or a colloquial one still is (`neurosis`, `gent`)
UNUSED = (OLD | RARE | {"misspelling"}) - {"colloquial", "dated"}
# Numbers of homonyms that wiktextract leaves in a reference (`vide¹`)
HOMONYM_NUMBERS = "¹²³⁴⁵⁶⁷⁸⁹"
# Tags of the region of a spelling: `colour` is Commonwealth, `color` US
REGIONS = {
    "American",
    "Australia",
    "Australian",
    "Britain",
    "British",
    "Canada",
    "Canadian",
    "Commonwealth",
    "England",
    "India",
    "Ireland",
    "New-Zealand",
    "North-America",
    "Oxford-British-English",
    "South-Africa",
    "UK",
    "US",
}
# Tags that a spelling of a region may have besides its region
SPELLING = {
    "also",
    "alt-of",
    "alternative",
    "countable",
    "not-comparable",
    "plural",
    "plural-only",
    "uncountable",
}
SPELLING_PARTS = {"adj", "adv", "intj", "name", "noun", "num", "verb"}
WORD_SIGNS = {".", "-", "'"}
MAX_WORD = 64
# More rows than a table of an entry has: the places of the rows of further etymologies follow
TABLE_ROWS = 10_000
# Archaic forms that the table of `be` gives without tags
ARCHAIC = {("be", "VERB", "art"), ("be", "VERB", "'rt")}
# The word that an old spelling stands for, which its table and the entry of the word take for its past
WRONG = {("proove", "VERB", "prove")}
# Forms that go first in their cells with these features, though the page gives them after a
# rarer homonym of another etymology: `stuck` of `stick` (to adhere), not `sticked` (to furnish
# with sticks), `bore` of `bear` in the past, though `born` in the participle
FIRST = {
    ("bear", "VERB", "bore"): "VerbForm=Fin",
    ("media", "NOUN", "media"): "",
    ("ring", "VERB", "rang"): "",
    ("ring", "VERB", "rung"): "",
    ("spit", "VERB", "spat"): "",
    ("stick", "VERB", "stuck"): "",
}
ORDINAL = "English ordinal numbers"
FRACTIONAL = "English fractional numbers"


def sha256(path: Path) -> str:
    """
    SHA-256 of a file

    Arguments:
        path (Path): The file

    Returns:
        str: The digest in hexadecimal
    """
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, path: Path, digest: str) -> Path:
    """
    Downloading a file with its checksum checked; a network failure, 429 or 5xx is retried

    Arguments:
        url (str): Address of the file
        path (Path): Where to save it
        digest (str): SHA-256 of the file

    Returns:
        Path: Path to the file

    Raises:
        ValueError: If no attempt gave a file with the expected checksum
    """
    if path.exists() and sha256(path) == digest:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for attempt in range(ATTEMPTS):
        time.sleep(PAUSE * attempt)
        try:
            with urllib.request.urlopen(url, timeout=300) as response, path.open("wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
        except urllib.error.HTTPError as err:
            errors.append(f"{err.code}")
            if err.code != 429 and err.code < 500:
                break
            continue
        except (OSError, http.client.HTTPException) as err:
            errors.append(str(err))
            continue
        if sha256(path) == digest:
            return path
        errors.append("checksum mismatch")
    path.unlink(missing_ok=True)
    raise ValueError(f"{url}: {', '.join(errors)}")


def clean(word: str) -> str | None:
    """
    A word as the dictionary keeps it: NFC, in its case

    Arguments:
        word (str): Word of an entry or a table

    Returns:
        str | None: The word, or `None` if it is no single word: tables hold phrases
        (`more free`), references hold comments
    """
    word = unicodedata.normalize("NFC", word)
    valid = (
        len(word) <= MAX_WORD
        and not word.startswith("-")
        and not word.endswith("-")
        and any(char.isalpha() for char in word)
        and all(char.isalnum() or char in WORD_SIGNS for char in word)
    )
    return word if valid else None


def finite(tense: str, cells: Iterable[tuple[str, str]]) -> list[str]:
    """
    Features of finite forms of the indicative

    Arguments:
        tense (str): `Pres` or `Past`
        cells (Iterable[tuple[str, str]]): Numbers and persons

    Returns:
        list[str]: The features in CoNLL-U notation
    """
    return [
        f"Mood=Ind|Number={number}|Person={person}|Tense={tense}|VerbForm=Fin"
        for number, person in cells
    ]


def verb_features(tags: set[str]) -> list[str]:
    """
    Universal Dependencies features of a verb form

    Description:
        A form without person and number stands for all of them: `walked` is the past of every
        person, `walk` the present of all but the third person singular. A present participle
        is also a gerund and a past participle is also passive, as the treebank tells them
        apart by the context. The subjunctive is left to the table of closed classes

    Arguments:
        tags (set[str]): Tags of the form in wiktextract

    Returns:
        list[str]: The features in CoNLL-U notation; none for a form the treebank has not
    """
    if "infinitive" in tags:
        return [INFINITIVE]
    if "subjunctive" in tags:
        return []
    if "imperative" in tags:
        return [IMPERATIVE] if "past" not in tags else []
    if "participle" in tags or "gerund" in tags:
        if "past" in tags:
            return list(PAST_PARTICIPLE)
        return list(PRESENT_PARTICIPLE) if "present" in tags or "gerund" in tags else []
    persons = {person for tag, person in PERSONS.items() if tag in tags}
    numbers = {number for number in ("Sing", "Plur") if number.lower() + "ular" in tags}
    numbers |= {"Plur"} if "plural" in tags else set()
    if "past" in tags:
        cells = PAST
    elif "present" in tags and (persons or numbers):
        cells = (*PRESENT, ("Sing", "3"))
    else:
        return []
    return finite(
        "Past" if "past" in tags else "Pres",
        (
            (number, person)
            for number, person in cells
            if (not persons or person in persons) and (not numbers or number in numbers)
        ),
    )


def features(pos: str, tags: set[str]) -> list[str]:
    """
    Features of a form of a part of speech by the tags of a row of a table or a sense with
    `form_of`

    Arguments:
        pos (str): Part of speech
        tags (set[str]): Tags in wiktextract

    Returns:
        list[str]: The features in CoNLL-U notation; none if the tags name no form of the part
        of speech
    """
    if pos == "VERB":
        return verb_features(tags)
    if pos in ("NOUN", "PROPN"):
        if "plural" in tags:
            return ["Number=Plur"]
        return ["Number=Sing"] if "singular" in tags else []
    if pos in ("ADJ", "ADV"):
        if "comparative" in tags:
            return ["Degree=Cmp"]
        return ["Degree=Sup"] if "superlative" in tags else []
    return []


def lemma_features(pos: str, word: str, tags: set[str], numeral: str | None) -> list[str]:
    """
    Features of a headword as the lemma of a sense

    Arguments:
        pos (str): Part of speech
        word (str): The headword
        tags (set[str]): Tags of the sense
        numeral (str | None): `Ord` for an ordinal number, `Frac` for a fraction

    Returns:
        list[str]: The features in CoNLL-U notation; none for a numeral in digits or a letter,
        which the analyzer reads by its rules. A plural-only noun is a plurale tantum
        (`clothes`)
    """
    combined = "Combi" if any(char.isdigit() for char in word) else "Word"
    # Either tag alone comes from the head of the entry (`money`, plural `monies`)
    plural = {"plural", "plural-normally"} <= tags
    number = "Ptan" if "plural-only" in tags else "Plur" if plural else "Sing"
    if pos == "VERB":
        return [INFINITIVE, IMPERATIVE, *finite("Pres", PRESENT)]
    if pos == "NOUN" and numeral == "Frac":
        return [f"Number={number}|NumForm={combined}|NumType=Frac"]
    if pos in ("NOUN", "PROPN"):
        return [f"Number={number}"]
    if pos == "ADJ" and numeral:
        return [f"Degree=Pos|NumForm={combined}|NumType={numeral}"]
    if pos == "ADJ":
        return ["Degree=Pos"]
    if pos == "ADV" and numeral:
        return [f"NumForm={combined}|NumType={numeral}"]
    if pos == "ADV":
        return ["Degree=Pos" if word in conventions.GRADED_ADVERBS else "_"]
    if pos == "NUM":
        letters = sum(char.isalpha() for char in word)
        return ["NumForm=Word|NumType=Card"] if letters > 1 and word.isalpha() else []
    return ["_"]


def kind_of(tags: set[str], kind: str = "_") -> str:
    """
    Kind of a row by its tags

    Arguments:
        tags (set[str]): Tags of a row of a table or a sense
        kind (str): Kind of the row without such tags

    Returns:
        str: `old` for an older form, `nonstandard` for a nonstandard one, `variant` for a rare
        one, else `kind`
    """
    if tags & OBSOLETE:
        return "old"
    if tags & NONSTANDARD:
        return "nonstandard"
    return "variant" if tags & RARE and kind == "_" else kind


def form_kind(tags: set[str], kind: str = "_") -> str:
    """
    Kind of a form of a table or a sense with `form_of` by its tags

    Arguments:
        tags (set[str]): Tags of the row or the sense
        kind (str): Kind of the form without such tags

    Returns:
        str: The kind of `kind_of`, `old` for a form of a region that is no national standard
        (`getten`, Geordie)
    """
    if any(tag[:1].isupper() and tag not in REGIONS for tag in tags):
        return "old"
    return kind_of(tags, kind)


def is_table_row(tags: set[str]) -> bool:
    """
    Whether a row of the table of an entry is a form of its paradigm

    Arguments:
        tags (set[str]): Tags of the row

    Returns:
        bool: Whether all its tags name a form, a style or a region: an alternative spelling,
        an abbreviation, a humorous or a suppletive form is no row of the paradigm (`able` of
        `can`)
    """
    return bool(tags & INFLECTION) and all(
        tag in INFLECTION or tag in OLD or tag in RARE or tag[:1].isupper() for tag in tags
    )


def is_modal(entry: Entry, modals: set[str]) -> bool:
    """
    Whether an entry of a verb is a modal verb that the table of closed classes has as AUX

    Arguments:
        entry (Entry): Entry of the snapshot
        modals (set[str]): Forms of the modal verbs of the table

    Returns:
        bool: Whether its headword is such a verb with no present participle, or whose first
        sense is that of an auxiliary: the verb `to can` has `canning`, the modal `can` has none
        but an archaic one
    """
    if entry["word"] not in modals:
        return False
    participle = any(
        {"participle", "present"} <= set(tags) and is_table_row(set(tags))
        for _, tags in entry["forms"]
    )
    own = [set(sense["tags"]) for sense in entry["senses"] if not sense["form_of"]]
    return not participle or not own or bool(own[0] & {"auxiliary", "modal"})


def form_of_lemmas(targets: list[str]) -> list[str]:
    """
    Lemmas of a sense with `form_of`

    Arguments:
        targets (list[str]): The words the sense refers to

    Returns:
        list[str]: The lemmas; `better` is the comparative of `good and well`
    """
    return [
        lemma
        for target in targets[:1]
        for name in target.split(" and ")
        if (lemma := clean(name.rstrip(HOMONYM_NUMBERS)))
    ]


def misshapen(pos: str, lemma: str, form: str, feats: str) -> bool:
    """
    Whether the spelling of a verb form contradicts its features: some tables of the snapshot
    shift their tags (`re-reading` as the past of `re-read`)

    Arguments:
        pos (str): Part of speech
        lemma (str): The lemma
        form (str): The form
        feats (str): Features in CoNLL-U notation

    Returns:
        bool: Whether a gerund or a present participle has no part in `-ing` or a past or a
        finite form ends in `-ing`; a lemma in `-ing` (`sing`) may have any form
    """
    if pos != "VERB" or lemma.lower().endswith("ing"):
        return False
    if "VerbForm=Ger" in feats or "Tense=Pres|VerbForm=Part" in feats:
        return not any(part.endswith(("ing", "in", "in'")) for part in form.split("-"))
    return form.endswith("ing") and ("VerbForm=Fin" in feats or "Tense=Past" in feats)


def in_use(kind: str, used: bool) -> str:
    """
    Kind of a headword or a lexeme whose table may give words without tags

    Arguments:
        kind (str): Kind by the senses
        used (bool): Whether the table gives a word without tags

    Returns:
        str: A main form for an older or nonstandard kind if the table has such a word, else
        the kind: archaic senses leave the word of a table without tags in use (`consist`)
    """
    return "_" if used and kind in ("nonstandard", "old") else kind


def entry_rows(
    entry: Entry, modals: set[str], ordinals: set[str], etymology: int
) -> Iterator[SourceRow]:
    """
    Rows of one entry

    Description:
        A sense with `form_of` and the tags of a form gives the word as that form of its lemma
        (`ran` of `run`); a sense with `alt_of` makes the word a lemma that spells another word
        (`sympathise` of `sympathize`), any other sense a lemma of its own. The forms of the
        table belong to an entry with a sense of either kind, of the kind of its senses, though
        archaic senses leave the words of a table without tags in use (`consist`), unless they
        only spell another word (`speake`). A numeral
        with a plural is also a noun (`thousands`), whose singular is the numeral. A modal verb
        is left out (`is_modal`), misspellings and verb forms of shifted tags too (`misshapen`)

    Arguments:
        entry (Entry): Entry of the snapshot
        modals (set[str]): Forms of the modal verbs of the table of closed classes
        ordinals (set[str]): Ordinal numbers in lower case
        etymology (int): Number of the entries of the same word and part of speech before it

    Returns:
        Iterator[SourceRow]: Lemma, part of speech, form, features, kind, place in the table
        and, for a row of the table, its kind by its own tags (`form_kind`)
    """
    word, pos = clean(entry["word"]), PARTS_OF_SPEECH.get(entry["pos"])
    if word is None or pos is None or (pos == "VERB" and is_modal(entry, modals)):
        return
    form, start = word.lower(), etymology * TABLE_ROWS
    ordinal = "Ord" if form in ordinals else None
    forms = [(name, set(tags)) for name, tags in entry["forms"]]
    # A table may repeat a suppletive form without the tag (`able` of `can`)
    suppletive = {name for name, tags in forms if "suppletive" in tags}
    table = [
        (place, inflected.lower(), tags)
        for place, (name, tags) in enumerate(forms, start=start + 1)
        if (inflected := clean(name)) and name not in suppletive and is_table_row(tags)
    ]
    # A verb with a conjugation table has its base form in rows of the table
    conjugated = any("infinitive" in tags for _, tags in forms)
    kinds = set()
    headwords: dict[str, str] = {}
    respelled = True
    for sense in entry["senses"]:
        tags = set(sense["tags"])
        if "misspelling" in tags:
            continue
        cells = features(pos, tags) if sense["form_of"] else []
        if cells:
            for lemma in form_of_lemmas(sense["form_of"]):
                for feats in cells:
                    if not misshapen(pos, lemma, form, feats):
                        yield lemma, pos, form, feats, form_kind(tags), None, None
            continue
        kind = kind_of(tags, "variant" if sense["alt_of"] else "_")
        kinds.add(kind)
        respelled = respelled and bool(sense["alt_of"] and tags & OLD)
        if pos == "VERB" and conjugated:
            continue
        # `third` is an ordinal adjective and a fractional noun
        fraction = FRACTIONAL in sense.get("categories", ()) and (pos == "NOUN" or not ordinal)
        numeral = "Frac" if fraction else ordinal
        for feats in lemma_features(pos, word, tags, numeral):
            headwords[feats] = better(kind, headwords.get(feats, kind))
    if not kinds:
        return
    # An older spelling of another word keeps its table old (`speake` of `speak`)
    used = not respelled and any(form_kind(tags) == "_" for _, _, tags in table)
    for feats, kind in headwords.items():
        yield word, pos, form, feats, in_use(kind, used), start, None
    lexeme = in_use(min(kinds, key=KINDS.index), used)
    if pos == "NUM" and len(form) > 1 and any("plural" in tags for _, _, tags in table):
        yield word, "NOUN", form, "Number=Sing", lexeme, start, None
    for place, inflected, tags in table:
        kind, listed = form_kind(tags, lexeme), form_kind(tags)
        if pos == "NUM" and "plural" in tags:
            yield word, "NOUN", inflected, "Number=Plur", kind, place, listed
        for feats in features(pos, tags):
            if not misshapen(pos, word, inflected, feats):
                yield word, pos, inflected, feats, kind, place, listed


def periphrastic(entry: Entry) -> Iterator[tuple[str, str, str]]:
    """
    Degrees that the table of an entry gives as a phrase (`more excellent`)

    Arguments:
        entry (Entry): Entry of the snapshot

    Returns:
        Iterator[tuple[str, str, str]]: Lemma, part of speech and features of the degrees
    """
    word, pos = clean(entry["word"]), PARTS_OF_SPEECH.get(entry["pos"])
    if word is None or pos not in ("ADJ", "ADV"):
        return
    for name, tags in entry["forms"]:
        if " " in name and is_table_row(set(tags)):
            for feats in features(pos, set(tags)):
                yield word, pos, feats


def first_forms(entry: Entry) -> Iterator[tuple[str, str, str, bool]]:
    """
    Whether the table of an entry gives each degree first as a phrase (`more special`, then
    `specialer`)

    Arguments:
        entry (Entry): Entry of the snapshot

    Returns:
        Iterator[tuple[str, str, str, bool]]: Lemma, part of speech and features of the degrees,
        whether the first form is a phrase
    """
    word, pos = clean(entry["word"]), PARTS_OF_SPEECH.get(entry["pos"])
    if word is None or pos not in ("ADJ", "ADV"):
        return
    seen = set()
    for name, tags in entry["forms"]:
        if is_table_row(set(tags)):
            for feats in features(pos, set(tags)):
                if feats not in seen:
                    seen.add(feats)
                    yield word, pos, feats, " " in name


def old_spellings(entry: Entry) -> Iterator[tuple[str, str, str]]:
    """
    Words that only spell another word in an older or a nonstandard language (`blest` of
    `blessed`)

    Arguments:
        entry (Entry): Entry of the snapshot

    Returns:
        Iterator[tuple[str, str, str]]: The word, its part of speech and the word it spells, in
        lower case; nothing if the entry has a sense of its own
    """
    word, pos = clean(entry["word"]), PARTS_OF_SPEECH.get(entry["pos"])
    own = [sense for sense in entry["senses"] if not sense["form_of"]]
    if word is None or pos is None or not own:
        return
    if all(sense["alt_of"] and set(sense["tags"]) & OLD for sense in own):
        for sense in own:
            for target in sense["alt_of"][:1]:
                if name := clean(target):
                    yield word.lower(), pos, name.lower()


def regional(tags: Iterable[str]) -> bool:
    """
    Whether a form or a sense is another spelling of a region

    Arguments:
        tags (Iterable[str]): Tags of the form or the sense

    Returns:
        bool: Whether it is an alternative form with a region and no tags but those of `SPELLING`
    """
    tags = set(tags)
    return "alternative" in tags and bool(tags & REGIONS) and tags <= SPELLING | REGIONS


def spellings(entries: Iterable[Entry]) -> set[tuple[str, str, str]]:
    """
    Lemmas linked to their spellings of a region

    Description:
        A form of an entry that is another spelling of a region (`color`, US, in the entry of
        `colour`) and a sense of such a spelling with `alt_of` (the verb `centre`, UK, of
        `center`) link the two lemmas both ways

    Arguments:
        entries (Iterable[Entry]): Entries of the snapshot

    Returns:
        set[tuple[str, str, str]]: Lemma, part of speech and the lemma of another spelling, in
        lower case
    """
    links = set()
    for entry in entries:
        word = clean(entry["word"])
        if word is None or entry["pos"] not in SPELLING_PARTS:
            continue
        pos = PARTS_OF_SPEECH[entry["pos"]]
        others = [name for name, tags in entry["forms"] if regional(tags)]
        others += [
            sense["alt_of"][0]
            for sense in entry["senses"]
            if sense["alt_of"] and regional(sense["tags"])
        ]
        for other in filter(None, map(clean, others)):
            if other.lower() != word.lower():
                links |= {(word.lower(), pos, other.lower()), (other.lower(), pos, word.lower())}
    return links


def senses(entries: Iterable[Entry]) -> Counter[tuple[str, str]]:
    """
    How many senses of every lemma are in use

    Arguments:
        entries (Iterable[Entry]): Entries of the snapshot

    Returns:
        Counter[tuple[str, str]]: Lemma and part of speech with the number of its senses, but for
        those that name a form or a spelling of another word, not its abbreviation (`dorm`), and
        those of `UNUSED`
    """
    counts: Counter[tuple[str, str]] = Counter()
    for entry in entries:
        word, pos = clean(entry["word"]), PARTS_OF_SPEECH.get(entry["pos"])
        if word is None or pos is None:
            continue
        used = 0
        for sense in entry["senses"]:
            tags = set(sense["tags"])
            respelled = sense["alt_of"] and "abbreviation" not in tags
            used += not (sense["form_of"] or respelled or UNUSED & tags)
        if used:
            counts[word, pos] += used
    return counts


def snapshot_entries(path: Path) -> Iterator[Entry]:
    """
    Entries of the snapshot

    Arguments:
        path (Path): File of the snapshot

    Returns:
        Iterator[Entry]: The entries
    """
    with lzma.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            yield json.loads(line)


def ordinal_numbers(entries: Iterable[Entry]) -> set[str]:
    """
    Ordinal numbers: words with a sense of an ordinal number in any entry (`first` has it in
    the entry of the noun)

    Arguments:
        entries (Iterable[Entry]): Entries of the snapshot

    Returns:
        set[str]: The words in lower case; letters, which name ordinals too, are left out
    """
    return {
        entry["word"].lower()
        for entry in entries
        if len(entry["word"]) > 1
        and any(ORDINAL in sense.get("categories", ()) for sense in entry["senses"])
    }


def better(kind: str, other: str) -> str:
    """
    The kind of a row that two sources give

    Arguments:
        kind (str): One kind
        other (str): Another kind

    Returns:
        str: A main form for either source, else a variant, else a nonstandard form, else an
        old one
    """
    return min(kind, other, key=KINDS.index)


def unused_degrees(
    kinds: dict[conventions.Row, str], firsts: dict[tuple[str, str, str], set[bool]]
) -> None:
    """
    Synthetic degrees that are no words in use become old

    Description:
        These are the forms of a degree that every table of the lemma gives first as a phrase
        (`specialer` after `more special`), but for those in `-most`; `-lier` and `-liest` of an
        adverb in `-ly` that are no main forms of its adjective (`quicklier`, not `kindlier`); and
        the forms of a degree of a main lemma that has no main form (`dangerest`)

    Arguments:
        kinds (dict[conventions.Row, str]): The rows and their kinds, changed in place
        firsts (dict[tuple[str, str, str], set[bool]]): Lemma, part of speech and degree, whether
            the tables give it first as a phrase (`first_forms`)
    """
    degrees = ("Degree=Cmp", "Degree=Sup")
    cells: dict[tuple[str, str, str], list[conventions.Row]] = {}
    for row in kinds:
        lemma, pos, form, feats = row
        if pos not in ("ADJ", "ADV") or feats not in degrees:
            continue
        cells.setdefault((lemma, pos, feats), []).append(row)
        phrase = firsts.get((lemma, pos, feats)) == {True} and not form.endswith("most")
        lier = (
            pos == "ADV"
            and lemma.endswith("ly")
            and form in (lemma[:-1] + "ier", lemma[:-1] + "iest")
            and kinds.get((lemma, "ADJ", form, feats)) != "_"
        )
        if phrase or lier:
            kinds[row] = "old"
    for (lemma, pos, _), members in cells.items():
        lemmas = ((lemma, pos, lemma.lower(), feats) for feats in ("Degree=Pos", "_"))
        if any(kinds.get(row) == "_" for row in lemmas) and all(
            kinds[row] != "_" for row in members
        ):
            for row in members:
                kinds[row] = "old"


def older_spellings(
    kinds: dict[conventions.Row, str],
    places: dict[conventions.Row, int],
    spelled: dict[tuple[str, str], set[str]],
) -> None:
    """
    A main form of a table that only spells another main form of its cell in an older or a
    nonstandard language becomes old: `blest` beside `blessed`

    Arguments:
        kinds (dict[conventions.Row, str]): The rows and their kinds, changed in place
        places (dict[conventions.Row, int]): The places of the rows of tables
        spelled (dict[tuple[str, str], set[str]]): A word and its part of speech, the words it
            spells (`old_spellings`)
    """
    for row, kind in kinds.items():
        lemma, pos, form, feats = row
        if kind != "_" or row not in places or form == lemma.lower():
            continue
        targets = spelled.get((form, pos), set()) - {form}
        if any(kinds.get((lemma, pos, target, feats)) == "_" for target in targets):
            kinds[row] = "old"


def rows(
    source: Callable[[], Iterable[Entry]], table: set[conventions.Row]
) -> tuple[dict[conventions.Row, str], dict[conventions.Row, int]]:
    """
    Rows of the snapshot with their kinds and their places in the tables of their lexemes

    Description:
        A row takes the best kind of its sources, though a form that the tables of its lexeme
        give only with tags (in any features) is no better than the tables give it, a form of a
        degree that the tables give only as a phrase is old, and so are unused degrees
        (`unused_degrees`) and older spellings of main forms (`older_spellings`)

    Arguments:
        source (Callable[[], Iterable[Entry]]): The entries of a snapshot, read twice
        table (set[conventions.Row]): Rows of the table of closed classes

    Returns:
        tuple[dict[conventions.Row, str], dict[conventions.Row, int]]: Lemma, part of speech,
        form and features in CoNLL-U notation with the kind; the places of the rows of tables
    """
    ordinals = ordinal_numbers(source())
    modals = conventions.modals(table)
    kinds: dict[conventions.Row, str] = {}
    places: dict[conventions.Row, int] = {}
    listed: dict[tuple[str, str, str], str] = {}
    phrases: set[tuple[str, str, str]] = set()
    firsts: dict[tuple[str, str, str], set[bool]] = {}
    spelled: dict[tuple[str, str], set[str]] = {}
    # Entries of one headword go in the order of their etymologies, the main one first
    etymologies: dict[tuple[str, str], int] = {}
    for entry in source():
        headword = (entry["word"], entry["pos"])
        etymology = etymologies.get(headword, 0)
        etymologies[headword] = etymology + 1
        for lemma, pos, form, feats, kind, place, tagged in entry_rows(
            entry, modals, ordinals, etymology
        ):
            # A letter has no forms and is no form: `as` is no plural of `a` in the treebank, `i`
            # of `wheelstanding` is an error of a table
            if min(len(lemma), len(form)) == 1 and form != lemma.lower():
                continue
            row = (lemma, pos, form, feats)
            if row[:3] in WRONG:
                continue
            kinds[row] = better(kind, kinds.get(row, kind))
            if place is not None:
                places[row] = min(place, places.get(row, place))
            if tagged is not None:
                listed[row[:3]] = better(tagged, listed.get(row[:3], tagged))
        phrases.update(periphrastic(entry))
        for lemma, pos, feats, phrase in first_forms(entry):
            firsts.setdefault((lemma, pos, feats), set()).add(phrase)
        for word, pos, target in old_spellings(entry):
            spelled.setdefault((word, pos), set()).add(target)
    phrases -= {(lemma, pos, feats) for lemma, pos, _, feats in places}
    for row, kind in kinds.items():
        # The tables tell the kind of a form better than its own entry: `childer` is archaic and
        # dialectal in the table of `child`, a plural of Ireland in its entry
        if row[2] != row[0].lower() and row[:3] in listed:
            kinds[row] = max(kind, listed[row[:3]], key=KINDS.index)
        # A degree that the tables give only as a phrase has no word: `excellenter` of `excellent`
        if row[:3] in ARCHAIC or (row[0], row[1], row[3]) in phrases:
            kinds[row] = "old"
    unused_degrees(kinds, firsts)
    older_spellings(kinds, places, spelled)
    return kinds, places


def rank(row: conventions.Row, places: dict[conventions.Row, int]) -> str:
    """
    Place of a row of the export in the table of its lexeme

    Arguments:
        row (conventions.Row): The row
        places (dict[conventions.Row, int]): The places of `rows`

    Returns:
        str: The place, `_` for a row that no table of its lexeme has; an auxiliary has the
        place of its verb and a name of a noun the place of the noun, a form of `FIRST` with its
        features the first place
    """
    lemma, pos, form, feats = row
    first = FIRST.get((lemma, pos, form))
    if first is not None and first in feats:
        return "0"
    source = {"AUX": "VERB", "PROPN": "NOUN"}.get(pos, pos)
    place = places.get(row, places.get((lemma, source, form, feats)))
    return "_" if place is None else str(place)


def unlisted(kinds: dict[conventions.Row, str], ranks: dict[conventions.Row, str]) -> None:
    """
    Main forms that no table gives beside those that a table gives become variants: `gooses`
    beside `geese`, `iz` beside `is`

    Arguments:
        kinds (dict[conventions.Row, str]): The rows and their kinds, changed in place
        ranks (dict[conventions.Row, str]): Places of the rows (`rank`)
    """
    listed = {
        (row[0], row[1], row[3])
        for row, kind in kinds.items()
        if kind == "_" and ranks[row] != "_"
    }
    for row, kind in kinds.items():
        if kind == "_" and ranks[row] == "_" and (row[0], row[1], row[3]) in listed:
            kinds[row] = "variant"


def export(output: Path, snapshot: Path | None = None) -> int:
    """
    Writing the table, the spellings of regions, the senses in use and the description of the
    sources

    Arguments:
        output (Path): Directory of the export
        snapshot (Path | None): A copy of the snapshot on disk, checked by its SHA-256 as a
            download; `None` to download it

    Returns:
        int: Number of rows

    Raises:
        ValueError: If the copy is not the snapshot of the export
    """
    name, url, digest = SNAPSHOT
    if snapshot is None:
        path = download(url, output / "raw" / name, digest)
    elif sha256(snapshot) == digest:
        path = snapshot
    else:
        raise ValueError(f"{snapshot}: not the snapshot {name} with SHA-256 {digest}")
    table = conventions.closed_classes()
    kinds, places = rows(lambda: snapshot_entries(path), table)
    kinds = conventions.apply(kinds, table)
    ranks = {row: rank(row, places) for row in kinds}
    unlisted(kinds, ranks)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "lexemes.tsv").open("w", encoding="utf-8", newline="\n") as out:
        out.writelines("\t".join((*row, kinds[row], ranks[row])) + "\n" for row in sorted(kinds))
    with (output / "variants.tsv").open("w", encoding="utf-8", newline="\n") as out:
        out.writelines(
            "\t".join(link) + "\n" for link in sorted(spellings(snapshot_entries(path)))
        )
    with (output / "senses.tsv").open("w", encoding="utf-8", newline="\n") as out:
        out.writelines(
            f"{lemma}\t{pos}\t{count}\n"
            for (lemma, pos), count in sorted(senses(snapshot_entries(path)).items())
        )
    meta = {
        "source": "Wiktionary",
        "snapshot": name,
        "sha256": digest,
        "license": LICENSE,
        "closed_classes": "UD_English-EWT r2.19, training part",
    }
    (output / "meta.json").write_text(json.dumps(meta, sort_keys=True), encoding="utf-8")
    return len(kinds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0])
    parser.add_argument("output", type=Path, help="directory of the export")
    parser.add_argument("--snapshot", type=Path, help="copy of the snapshot on disk")
    args = parser.parse_args()
    print(export(args.output, args.snapshot))
