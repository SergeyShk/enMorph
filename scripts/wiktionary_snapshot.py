"""
Snapshot of the English entries of Wiktionary for building the dictionary of enMorph

Description:
    Reads an extract of the English edition of Wiktionary made by wiktextract (kaikki.org: the
    file kaikki.org-dictionary-English.jsonl.gz) and writes JSON Lines compressed with xz: the
    word and the part of speech of an entry, its forms with tags and the tags and references of
    its senses, with the categories that tell the kind of a numeral. Entries of phrases and
    affixes are left out: the analyzer takes one word at a time. The snapshot goes to a dataset
    on Hugging Face because kaikki.org keeps only the latest extract. The data of Wiktionary is
    under the CC BY-SA 4.0 license.

Example:
    python scripts/wiktionary_snapshot.py kaikki.org-dictionary-English.jsonl.gz \
        en-wiktionary-20261030.jsonl.xz
"""

import argparse
import gzip
import json
import lzma
from pathlib import Path
from typing import Any

Entry = dict[str, Any]

# Rows of the conjugation tables that hold no form
SKIPPED_FORMS = {"table-tags", "inflection-template"}
# Categories of a sense that the tags do not give
CATEGORIES = {
    "English cardinal numbers",
    "English fractional numbers",
    "English ordinal numbers",
}


def targets(sense: Entry, name: str) -> list[str]:
    """
    Words a sense refers to

    Arguments:
        sense (Entry): Sense of an entry
        name (str): `form_of` or `alt_of`

    Returns:
        list[str]: The words
    """
    return [link["word"] for link in sense.get(name, []) if link.get("word")]


def categories(sense: Entry) -> list[str]:
    """
    Categories of a sense that the snapshot keeps

    Arguments:
        sense (Entry): Sense of an entry

    Returns:
        list[str]: The names of the categories, in their order
    """
    names = (
        category if isinstance(category, str) else category.get("name", "")
        for category in sense.get("categories", [])
    )
    return [name for name in names if name in CATEGORIES]


def is_word(word: str) -> bool:
    """
    Whether the headword of an entry is one word

    Arguments:
        word (str): The headword

    Returns:
        bool: No phrase (`a lot`) and no affix (`-ness`, `un-`)
    """
    return bool(word) and not any(char.isspace() for char in word) and word.strip("-") == word


def record(entry: Entry) -> Entry:
    """
    Record of an entry in the snapshot

    Arguments:
        entry (Entry): Entry of the extract

    Returns:
        Entry: The word, the part of speech, the forms with their tags without repeats and the
        senses with their tags, references and categories
    """
    forms: list[list[Any]] = []
    for form in entry.get("forms", []):
        tags = form.get("tags", [])
        pair = [form.get("form", ""), tags]
        if pair[0] and pair[0] != "-" and not SKIPPED_FORMS & set(tags) and pair not in forms:
            forms.append(pair)
    senses = []
    for sense in entry.get("senses", []):
        found = {
            "tags": sense.get("tags", []),
            "form_of": targets(sense, "form_of"),
            "alt_of": targets(sense, "alt_of"),
        }
        if names := categories(sense):
            found["categories"] = names
        senses.append(found)
    return {"word": entry["word"], "pos": entry.get("pos", ""), "forms": forms, "senses": senses}


def snapshot(source: Path, output: Path) -> int:
    """
    Snapshot of the entries

    Arguments:
        source (Path): Extract of wiktextract compressed with gzip
        output (Path): File of the snapshot

    Returns:
        int: Number of entries in the snapshot
    """
    count = 0
    with (
        gzip.open(source, "rt", encoding="utf-8") as lines,
        lzma.open(output, "wt", encoding="utf-8", preset=9) as out,
    ):
        for line in lines:
            entry = json.loads(line)
            if entry.get("lang_code") != "en" or not is_word(entry.get("word", "")):
                continue
            out.write(json.dumps(record(entry), ensure_ascii=False) + "\n")
            count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0])
    parser.add_argument("source", type=Path, help="extract of wiktextract (.jsonl.gz)")
    parser.add_argument("output", type=Path, help="file of the snapshot (.jsonl.xz)")
    args = parser.parse_args()
    print(snapshot(args.source, args.output))
