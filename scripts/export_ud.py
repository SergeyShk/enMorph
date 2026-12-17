"""
Counts of the analyses of word forms in the training part of UD_English-EWT

Description:
    Downloads the training part of UD_English-EWT of a pinned release with its checksum checked
    and writes how many times every word form in lower case has each analysis (`analyses.tsv`)
    and each part of speech (`pos.tsv`). The builder orders analyses by them. A word form has the
    straight apostrophe in place of a typographic one, as the analyzer looks it up, and a lemma
    keeps the case of the treebank, as the dictionary keeps the case of its lemmas (`I`,
    `American`). Downloaded files stay in the directory of the export

Example:
    uv run python scripts/export_ud.py target/ud
"""

import argparse
import json
import unicodedata
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

from conventions import format_features, parse_features
from export_wiktionary import download

RELEASE = "r2.19"
LICENSES = {"UD_English-EWT": "CC BY-SA 4.0"}
# Treebank, commit of the release, file and its SHA-256
SOURCES = {
    "UD_English-EWT": (
        "6b021622f3ab7902730f313fa5955a8b8cdd52b8",
        "en_ewt-ud-train.conllu",
        "fa6b2c9fc048273ee52f9609bcdc5880df366b6b72847e01a353259ea78c2a37",
    ),
}
# Typographic apostrophes of a word, which the analyzer looks up as the straight one
APOSTROPHES = str.maketrans("\u2018\u2019", "''")
# The features of the dictionary: the others describe the text, not the word form. `Typo` stays
# for the forms that are always typos (`nt` of `dont`), as the table of closed classes has them
FEATURES = {
    "Abbr",
    "Case",
    "Definite",
    "Degree",
    "Gender",
    "Mood",
    "NumForm",
    "NumType",
    "Number",
    "Person",
    "Polarity",
    "Poss",
    "PronType",
    "Reflex",
    "Tense",
    "Typo",
    "VerbForm",
    "Voice",
}


def words(path: Path) -> Iterator[tuple[str, str, str, str]]:
    """
    Words of a treebank: multiword tokens, empty nodes and foreign words are left out

    Arguments:
        path (Path): File in CoNLL-U

    Returns:
        Iterator[tuple[str, str, str, str]]: Form, lemma, part of speech, features; the form in
        lower case with the straight apostrophe of a word, as the dictionary keeps it
    """
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            fields = line.split("\t")
            if len(fields) != 10 or not fields[0].isdigit():
                continue
            feats = parse_features(fields[5])
            if "Foreign" in feats:
                continue
            kept = {name: value for name, value in feats.items() if name in FEATURES}
            form = unicodedata.normalize("NFC", fields[1].lower())
            if any(c.isalnum() for c in form):
                form = form.translate(APOSTROPHES)
            lemma = unicodedata.normalize("NFC", fields[2])
            yield form, lemma, fields[3], format_features(kept)


def export(output: Path) -> None:
    """
    Writing the counts and the description of their sources

    Arguments:
        output (Path): Directory of the export
    """
    analyses: Counter[tuple[str, str, str, str]] = Counter()
    parts: Counter[tuple[str, str]] = Counter()
    for treebank, (commit, name, digest) in SOURCES.items():
        url = f"https://raw.githubusercontent.com/UniversalDependencies/{treebank}/{commit}/{name}"
        for form, lemma, pos, feats in words(download(url, output / "raw" / name, digest)):
            parts[form, pos] += 1
            analyses[form, pos, lemma, feats] += 1
    with (output / "analyses.tsv").open("w", encoding="utf-8", newline="\n") as out:
        for key, count in sorted(analyses.items()):
            out.write("\t".join(key) + f"\t{count}\n")
    with (output / "pos.tsv").open("w", encoding="utf-8", newline="\n") as out:
        for (form, pos), count in sorted(parts.items()):
            out.write(f"{form}\t{pos}\t{count}\n")
    sources = {"release": RELEASE, "treebanks": LICENSES}
    (output / "sources.json").write_text(json.dumps(sources, sort_keys=True), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0])
    parser.add_argument("output", type=Path, help="directory of the export")
    export(parser.parse_args().output)
