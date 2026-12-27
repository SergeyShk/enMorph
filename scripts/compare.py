# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "lemminflect==0.2.4",
#     "simplemma==2.0.0",
#     "spacy==3.8.21",
#     "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl",
#     "stanza==1.15.1",
#     # torch 2.16 does not load the Stanza checkpoints saved in the legacy format
#     "torch==2.15.0",
# ]
# ///
"""
Comparison of enMorph with other tools: accuracy on the test parts of UD treebanks, inflection
and speed

Description:
    Downloads the test parts of UD_English-EWT, UD_English-GUM, UD_English-PUD and
    UD_English-GENTLE of a pinned UD release with their checksums checked and the Stanza model of
    pinned commits into the data directory, and analyzes the gold words with every system. enMorph
    analyzes a word without context and is scored by its first analysis and by the best of its
    analyses (oracle); enMorph in context annotates the gold tokens of a sentence (a multiword
    token with its gold words) with its context model; simplemma gives only a lemma; spaCy and
    Stanza tag a sentence and give one analysis per word. Inflection: whether enMorph and
    LemmInflect give the gold form of a plural noun, a verb form other than the base or a degree
    of comparison of EWT, GUM, PUD and GENTLE for its gold lemma. Speed - tokens per second on EWT
    test without loading (the best of two runs) and, for the chart, the whole time with import and
    loading in a new process on texts of different size (the best of three processes).
    Writes Markdown tables, results.json in the data directory (a run of some systems updates only
    their results) and the chart in SVG.
    The versions of the other packages are pinned in compare.py.lock; enMorph is the build of the
    repository (`--with-editable .`) or a wheel (`--with`)

Example:
    uv run --with-editable . scripts/compare.py target/compare --chart docs/img/speed.svg
    uv run --with dist/enmorph-*.whl scripts/compare.py target/compare --systems enmorph simplemma
"""

import argparse
import contextlib
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import unicodedata
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from importlib import metadata
from pathlib import Path
from typing import NamedTuple

# Treebank, file, commit of the UD 2.19 release and SHA-256
DATASETS = {
    "EWT": (
        "UD_English-EWT",
        "en_ewt-ud-test.conllu",
        "6b021622f3ab7902730f313fa5955a8b8cdd52b8",
        "5b5df91ca23677345b941dc58d81617753e0d2d8bee12094e2a25cead3c18973",
    ),
    "GUM": (
        "UD_English-GUM",
        "en_gum-ud-test.conllu",
        "e92f501b037ebd38387d7479b99aa2a0c45b779e",
        "40854b004a1475412c8cdd0ba9536d77e4876467238d8e035718dd33bd29c1e3",
    ),
    "PUD": (
        "UD_English-PUD",
        "en_pud-ud-test.conllu",
        "b476442618b0bd52c973bbc0235205397f765f03",
        "befc5e901b58732f2308b1aac5cdd804d938362ab31c9fe400c61c28e8e155d8",
    ),
    "GENTLE": (
        "UD_English-GENTLE",
        "en_gentle-ud-test.conllu",
        "b479c826f977e5951864b8a380e67904b43f6a67",
        "693064562e52dd4b724301706d0282f619bf0bd7ee9ede2d7ce0cffa9ca91dc8",
    ),
}
# Universal features; of them those the treebanks give by different conventions are not compared
UNIVERSAL = {
    "PronType",
    "NumType",
    "Poss",
    "Reflex",
    "Gender",
    "Animacy",
    "Number",
    "Case",
    "Definite",
    "Degree",
    "VerbForm",
    "Mood",
    "Tense",
    "Aspect",
    "Evident",
    "Polarity",
    "Person",
    "Polite",
}
# Stanza processors: the words are given, the part of speech, features and lemma are needed
STANZA_PROCESSORS = "tokenize,pos,lemma"
# The list of Stanza models and the models at the commits of the measurement: the files of a Stanza
# version are updated in place
STANZA_RESOURCES = (
    "https://raw.githubusercontent.com/stanfordnlp/stanza-resources/"
    "b6bd772ffbd386509d97c79af811672c564d7f84"
)
STANZA_MODELS = (
    "https://huggingface.co/stanfordnlp/stanza-{lang}/resolve/"
    "03960e981a2e7e86151a898a8e675d2026cecc73/models/{filename}"
)
# Text sizes for the speed chart, tokens
SIZES = (10, 100, 1_000, 10_000, 25_000)
# New processes for every point of the chart
CURVE_RUNS = 3
# Inflection: modal verbs have no forms to ask, and a word or lemma of other signs is no task
MODALS = {"can", "could", "will", "would", "shall", "should", "may", "might", "must", "ought"}
LETTERS = re.compile(r"[a-z]+(-[a-z]+)*")
# Features of a slot of inflection (a Penn Treebank tag) and the parts of speech of its lexeme
SLOTS = {
    "NNS": ({"Number": "Plur"}, ("NOUN",)),
    "VBZ": (
        {"Mood": "Ind", "Number": "Sing", "Person": "3", "Tense": "Pres", "VerbForm": "Fin"},
        ("VERB", "AUX"),
    ),
    "VBP": ({"Mood": "Ind", "Tense": "Pres", "VerbForm": "Fin"}, ("VERB", "AUX")),
    "VBD": ({"Mood": "Ind", "Tense": "Past", "VerbForm": "Fin"}, ("VERB", "AUX")),
    "VBN": ({"Tense": "Past", "VerbForm": "Part"}, ("VERB", "AUX")),
    "VBG": ({"Tense": "Pres", "VerbForm": "Part"}, ("VERB", "AUX")),
    "JJR": ({"Degree": "Cmp"}, ("ADJ",)),
    "JJS": ({"Degree": "Sup"}, ("ADJ",)),
    "RBR": ({"Degree": "Cmp"}, ("ADV",)),
    "RBS": ({"Degree": "Sup"}, ("ADV",)),
}
# The past and the present of `be` take a person and a number (`was` and `were`, `am` and `are`)
PERSONS = [{"Number": n, "Person": p} for n in ("Sing", "Plur") for p in ("1", "2", "3")]


@dataclass
class Token:
    word: str
    lemma: str
    pos: str
    feats: dict[str, str]
    # The text of the multiword token of the first of its words; the other words have ""
    surface: str | None = None


# Analysis of a word: lemma, UD part of speech and UD features (simplemma gives only the lemma)
Candidate = tuple[str, str | None, dict[str, str] | None]


def download(url: str, path: Path, digest: str) -> Path:
    """
    Download of a file with its checksum checked

    Arguments:
        url (str): Address of the file
        path (Path): Where to save it
        digest (str): SHA-256 of the file

    Returns:
        Path: Path to the file

    Raises:
        ValueError: If the checksum does not match
    """
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return path
    with urllib.request.urlopen(url, timeout=300) as response:
        data = response.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{url}: the checksum does not match")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def sentences(path: Path) -> list[list[Token]]:
    """
    Sentences of a CoNLL-U file: syntactic words without empty nodes; the words of a multiword
    token keep its text

    Arguments:
        path (Path): File in CoNLL-U

    Returns:
        list[list[Token]]: Sentences
    """
    result: list[list[Token]] = [[]]
    # The text of the multiword token for its next word, "" after the first one
    surface: str | None = None
    end = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            if result[-1]:
                result.append([])
            continue
        cols = line.split("\t")
        if line.startswith("#") or "." in cols[0]:
            continue
        if "-" in cols[0]:
            surface, end = cols[1], int(cols[0].split("-")[1])
            continue
        feats = dict(f.split("=", 1) for f in cols[5].split("|")) if cols[5] != "_" else {}
        result[-1].append(Token(cols[1], cols[2], cols[3], feats, surface))
        if surface is not None:
            surface = "" if int(cols[0]) < end else None
    return [sentence for sentence in result if sentence]


def gold(data: Path) -> dict[str, list[list[Token]]]:
    """
    Test parts of the treebanks, downloaded into the data directory

    Arguments:
        data (Path): Data directory

    Returns:
        dict[str, list[list[Token]]]: Set - sentences
    """
    result = {}
    for dataset, (treebank, name, commit, digest) in DATASETS.items():
        url = f"https://raw.githubusercontent.com/UniversalDependencies/{treebank}/{commit}/{name}"
        result[dataset] = sentences(download(url, data / name, digest))
    return result


def prepare(name: str, data: Path) -> None:
    """
    Models of a system in the data directory, before the measurements

    Arguments:
        name (str): Name of the system
        data (Path): Data directory
    """
    if name == "stanza":
        import stanza

        stanza.download(
            "en",
            model_dir=str(data / "stanza"),
            processors=STANZA_PROCESSORS,
            resources_url=STANZA_RESOURCES,
            model_url=STANZA_MODELS,
            verbose=False,
        )


class Text:
    """Gold sentences and what the systems take of them, made once: the time of a system does not
    include them from its second analysis on"""

    def __init__(self, sentences: list[list[Token]]) -> None:
        self.sentences = sentences

    @cached_property
    def words(self) -> list[list[str]]:
        """The words of every sentence"""
        return [[token.word for token in sentence] for sentence in self.sentences]

    @cached_property
    def flat(self) -> list[str]:
        """All words in a row"""
        return [word for sentence in self.words for word in sentence]

    @cached_property
    def document(self) -> "Document":
        """The sentences as a document of anySeg"""
        return Document(self.sentences)


Analyze = Callable[[Text], object]
Convert = Callable[[Text, object], list[list[list[Candidate]]]]


@dataclass
class Word:
    index: int


@dataclass
class Span:
    text: str
    words: list[Word]


class Document:
    """The gold tokens of sentences as a document of anySeg for `Analyzer.annotate`: the words, the
    multiword tokens with their words and the first word of every sentence"""

    def __init__(self, text: list[list[Token]]) -> None:
        self.forms = [token.word for sentence in text for token in sentence]
        self.multiword_tokens: list[Span] = []
        self.sentences: list[Span] = []
        self.columns: dict[str, list] = {}
        index = 0
        for sentence in text:
            self.sentences.append(Span("", [Word(index)]))
            for token in sentence:
                if token.surface:
                    self.multiword_tokens.append(Span(token.surface, [Word(index)]))
                elif token.surface == "" and self.multiword_tokens:
                    self.multiword_tokens[-1].words.append(Word(index))
                index += 1

    def column(self, name: str, /) -> list[str]:
        return self.forms

    def set_columns(self, **columns: list) -> None:
        self.columns = columns


class System(NamedTuple):
    """Analysis of sentences by a system with its own API and conversion of its answer into
    analyses"""

    analyze: Analyze
    convert: Convert


def enmorph_system(data: Path) -> System:
    """enMorph: all analyses of a word, the most probable first"""
    from enmorph import Analyzer

    morph = Analyzer()

    def convert(text: Text, found: object) -> list[list[list[Candidate]]]:
        analyses = iter(found)
        # Before 0.2.0 a word that nothing analyzes had no analyses
        return [
            [
                [(a.lemma, a.pos, dict(a.feats)) for a in next(analyses)] or [(w.lower(), "", {})]
                for w in s
            ]
            for s in text.words
        ]

    return System(lambda text: morph.analyze_many(text.flat), convert)


def enmorph_context_system(data: Path) -> System:
    """enMorph in context: `annotate` of the gold tokens of the sentences, a multiword token with
    its words"""
    from enmorph import Analyzer

    morph = Analyzer()

    def analyze(text: Text) -> object:
        morph.annotate(text.document)
        return text.document.columns

    def convert(text: Text, columns: object) -> list[list[list[Candidate]]]:
        assert isinstance(columns, dict)
        fields = iter(zip(columns["lemma"], columns["upos"], columns["feats"], strict=True))
        result = []
        for sentence in text.sentences:
            analyses = []
            for _ in sentence:
                lemma, pos, feats = next(fields)
                parts = (feats or "").split("|") if feats else []
                analyses.append([(lemma, pos, dict(part.split("=", 1) for part in parts))])
            result.append(analyses)
        return result

    return System(analyze, convert)


def simplemma_system(data: Path) -> System:
    """simplemma: the lemma of a word; its cache of answers starts empty in every run"""
    import simplemma

    simplemma.lemmatize("house", lang="en")

    def analyze(text: Text) -> object:
        lemmatize = simplemma.Lemmatizer().lemmatize
        return [[lemmatize(word, "en") for word in sentence] for sentence in text.words]

    def convert(text: Text, found: object) -> list[list[list[Candidate]]]:
        return [[[(lemma, None, None)] for lemma in s] for s in found]

    return System(analyze, convert)


def spacy_system(data: Path) -> System:
    """spaCy en_core_web_sm: tagger and lemmatizer on the gold words"""
    import spacy
    from spacy.tokens import Doc

    nlp = spacy.load("en_core_web_sm", exclude=["parser", "ner"])

    def analyze(text: Text) -> object:
        return list(nlp.pipe(Doc(nlp.vocab, words=sentence) for sentence in text.words))

    def convert(text: Text, docs: object) -> list[list[list[Candidate]]]:
        assert isinstance(docs, list)
        return [[[(t.lemma_, t.pos_, t.morph.to_dict())] for t in doc] for doc in docs]

    return System(analyze, convert)


def stanza_system(data: Path) -> System:
    """Stanza: tagger and lemmatizer of the default model on the gold words"""
    import stanza

    nlp = stanza.Pipeline(
        "en",
        dir=str(data / "stanza"),
        processors=STANZA_PROCESSORS,
        tokenize_pretokenized=True,
        download_method=None,
        use_gpu=False,
        verbose=False,
    )

    def feats(word) -> dict[str, str]:
        return dict(f.split("=", 1) for f in (word.feats or "").split("|") if f)

    def convert(text: Text, doc: object) -> list[list[list[Candidate]]]:
        return [[[(w.lemma or "", w.upos, feats(w))] for w in s.words] for s in doc.sentences]

    return System(lambda text: nlp(text.words), convert)


SYSTEMS = {
    "enmorph": enmorph_system,
    "enmorph-context": enmorph_context_system,
    "simplemma": simplemma_system,
    "spacy": spacy_system,
    "stanza": stanza_system,
}
INFLECTION = ("enmorph", "lemminflect")
TITLES = {
    "enmorph": "enMorph",
    "enmorph-context": "enMorph in context",
    "simplemma": "simplemma",
    "spacy": "spaCy en_core_web_sm",
    "stanza": "Stanza",
    "lemminflect": "LemmInflect",
}


def norm(lemma: str) -> str:
    return unicodedata.normalize("NFC", lemma).lower()


def common(pos: str, lemma: str, feats: dict[str, str]) -> frozenset[tuple[str, str]]:
    """
    Universal features without those the treebanks give by different conventions: the degree of
    an adverb, the person and number of an imperative and the number of `you`; a gerund is a
    present participle

    Arguments:
        pos (str): Part of speech
        lemma (str): Lemma
        feats (dict[str, str]): Features

    Returns:
        frozenset[tuple[str, str]]: Features
    """
    kept = {key: value for key, value in feats.items() if key in UNIVERSAL}
    if pos == "ADV" and kept.get("Degree") == "Pos":
        del kept["Degree"]
    if kept.get("Mood") == "Imp":
        kept.pop("Person", None)
        kept.pop("Number", None)
    if pos == "PRON" and norm(lemma) in ("you", "your", "yourself", "yourselves"):
        kept.pop("Number", None)
    if kept.get("VerbForm") == "Ger":
        kept["VerbForm"], kept["Tense"] = "Part", "Pres"
    return frozenset(kept.items())


def check(token: Token, candidate: Candidate) -> dict[str, bool | None]:
    """
    Right answers of the analysis of a word by metrics

    Arguments:
        token (Token): Gold word
        candidate (Candidate): Analysis

    Returns:
        dict[str, bool | None]: Metric - whether it is right; `None` if the system does not give it
    """
    lemma, pos, feats = candidate
    lemma_ok = norm(lemma) == norm(token.lemma)
    if pos is None or feats is None:
        return {"lemma": lemma_ok, "pos": None, "pos+lemma": None, "feats": None, "all": None}
    feats_ok = common(pos, lemma, feats) == common(token.pos, token.lemma, token.feats)
    return {
        "lemma": lemma_ok,
        "pos": pos == token.pos,
        "pos+lemma": lemma_ok and pos == token.pos,
        "feats": feats_ok,
        "all": lemma_ok and pos == token.pos and feats_ok,
    }


def scores(gold: list[list[Token]], found: list[list[list[Candidate]]]) -> dict[str, float | None]:
    """
    Shares of right answers of the first analysis and, for a system with several analyses of a
    word, of the oracle, without punctuation

    Arguments:
        gold (list[list[Token]]): Gold sentences
        found (list[list[list[Candidate]]]): Analyses of the words

    Returns:
        dict[str, float | None]: Metric - share in percent; `None` if the system does not give it
    """
    hits: dict[str, int] = {}
    total = 0
    given: dict[str, bool] = {}
    several = False
    for sentence, analyses in zip(gold, found, strict=True):
        for token, candidates in zip(sentence, analyses, strict=True):
            if token.pos == "PUNCT":
                continue
            total += 1
            for key, ok in check(token, candidates[0]).items():
                given[key] = ok is not None
                hits[key] = hits.get(key, 0) + bool(ok)
            oracle = any(check(token, candidate)["pos+lemma"] for candidate in candidates)
            hits["oracle"] = hits.get("oracle", 0) + oracle
            several |= len(candidates) > 1
    given["oracle"] = given["pos"] and several
    return {key: 100 * value / total if given[key] else None for key, value in hits.items()}


def slot(token: Token) -> str | None:
    """The slot of inflection of a gold word whose form is not its lemma by definition: a plural
    noun, a verb form other than the base (and the indicative present of `be`), a degree of
    comparison"""
    feats = token.feats
    if token.pos == "NOUN":
        return "NNS" if feats.get("Number") == "Plur" else None
    if token.pos in ("VERB", "AUX"):
        form, tense = feats.get("VerbForm"), feats.get("Tense")
        if form == "Fin" and feats.get("Mood") != "Imp":
            if tense == "Past":
                return "VBD"
            # The present subjunctive is the base form: `that she get`, `that they be`
            if tense == "Pres" and feats.get("Mood") != "Sub":
                if feats.get("Person") == "3" and feats.get("Number") == "Sing":
                    return "VBZ"
                return "VBP" if token.lemma.lower() == "be" else None
        if form == "Part":
            return {"Past": "VBN", "Pres": "VBG"}.get(tense or "")
        return "VBG" if form == "Ger" else None
    if token.pos in ("ADJ", "ADV"):
        degree = {"Cmp": "R", "Sup": "S"}.get(feats.get("Degree", ""))
        return ("JJ" if token.pos == "ADJ" else "RB") + degree if degree else None
    return None


def inflection_tasks(text: list[list[Token]]) -> list[tuple[str, str, str]]:
    """
    Inflection tasks: words of a slot of inflection, without typos, foreign words, abbreviations,
    words of multiword tokens, words or lemmas of other signs than letters and hyphens, and modal
    verbs; a degree of comparison equal to its lemma (`more`) is no task

    Arguments:
        text (list[list[Token]]): Gold sentences

    Returns:
        list[tuple[str, str, str]]: Lemma, slot, gold form
    """
    result = []
    for sentence in text:
        for token in sentence:
            if token.surface is not None or {"Typo", "Foreign", "Abbr"} & token.feats.keys():
                continue
            lemma, form = token.lemma.lower(), token.word.lower()
            if not LETTERS.fullmatch(lemma) or not LETTERS.fullmatch(form) or lemma in MODALS:
                continue
            name = slot(token)
            if name is None or (name[:2] in ("JJ", "RB") and form == lemma):
                continue
            result.append((lemma, name, form))
    return result


Inflect = Callable[[str, str], set[str]]


def enmorph_inflector() -> Inflect:
    """enMorph: `inflect` of the analysis of the lemma of the part of speech of the slot (a verb
    before an auxiliary), for every person where the slot does not give one"""
    from enmorph import Analyzer, FormNotFoundError

    morph = Analyzer()

    def inflect(lemma: str, name: str) -> set[str]:
        feats, parts = SLOTS[name]
        found = [a for a in morph.analyze(lemma) if a.source == "dictionary"]
        found = [a for a in found if a.lemma.lower() == lemma]
        for pos in parts:
            lexemes = [a for a in found if a.pos == pos]
            if lexemes:
                lexeme = next((a for a in lexemes if a.lemma == lemma), lexemes[0])
                break
        else:
            return set()
        asks = [feats]
        if name in ("VBP", "VBD"):
            third = {"Number": "Sing", "Person": "3"}
            asks = [feats | p for p in PERSONS if name == "VBD" or p != third]
        result = set()
        for ask in asks:
            with contextlib.suppress(FormNotFoundError):
                result.add(lexeme.inflect(**ask))
        return result

    return inflect


def lemminflect_inflector() -> Inflect:
    """LemmInflect: the first form of the Penn Treebank tag of the slot (all for the past and the
    present of `be`), guessed for an unknown lemma"""
    from lemminflect import getInflection

    def inflect(lemma: str, name: str) -> set[str]:
        forms = getInflection(lemma, name, inflect_oov=True) or ()
        # The other forms are variants (`travelled`, `staves`), which `inflect` does not give
        return set(forms if lemma == "be" and name in ("VBD", "VBP") else forms[:1])

    return inflect


INFLECTORS = {"enmorph": enmorph_inflector, "lemminflect": lemminflect_inflector}


def inflection(name: str, texts: dict[str, list[list[Token]]]) -> dict[str, float]:
    """
    Share of words whose gold form the system gives for the gold lemma and slot

    Arguments:
        name (str): Name of the system
        texts (dict[str, list[list[Token]]]): Set - gold sentences

    Returns:
        dict[str, float]: Set - share in percent
    """
    inflect = INFLECTORS[name]()
    result = {}
    for dataset, text in texts.items():
        tasks = inflection_tasks(text)
        hits = sum(form in {f.lower() for f in inflect(lemma, key)} for lemma, key, form in tasks)
        result[dataset] = 100 * hits / len(tasks)
    return result


def speed_run(name: str, data: Path, size: int) -> None:
    """
    Measurement in a clean process: the time of importing and loading the system, of the first
    analysis of the first `size` tokens of EWT test (0 - of all) and of the best of two analyses

    Arguments:
        name (str): Name of the system
        data (Path): Data directory
        size (int): Number of tokens
    """
    chosen: list[list[Token]] = []
    count = 0
    for sentence in sentences(data / DATASETS["EWT"][1]):
        tokens = sentence[: size - count if size else None]
        chosen.append(tokens)
        count += len(tokens)
        if size and count >= size:
            break
    text = Text(chosen)
    # The input of every system is made before the clock starts
    _ = text.words, text.flat, text.document
    start = time.perf_counter()
    analyze = SYSTEMS[name](data).analyze
    loaded = time.perf_counter()
    analyze(text)
    first = time.perf_counter()
    analyze(text)
    best = min(first - loaded, time.perf_counter() - first)
    result = {
        "tokens": count,
        "load": loaded - start,
        "first": first - loaded,
        "best": best,
    }
    print(json.dumps(result))


def measure(name: str, data: Path, size: int) -> dict[str, float]:
    """
    `speed_run` in a new process

    Arguments:
        name (str): Name of the system
        data (Path): Data directory
        size (int): Number of tokens, 0 - all

    Returns:
        dict[str, float]: Tokens and times in seconds
    """
    run = subprocess.run(
        [sys.executable, __file__, str(data), "--speed-run", name, str(size)],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONWARNINGS": "ignore"},
    )
    return json.loads(run.stdout.strip().splitlines()[-1])


def number(value: float) -> str:
    """Number for the chart: groups of thousands, as many decimals as the first significant digit
    needs"""
    return f"{value:,}" if value >= 1 else f"{value:.{-math.floor(math.log10(value))}f}"


def chart(curves: dict[str, list[tuple[int, float]]], path: Path) -> None:
    """
    Chart in SVG: the time of analyzing a text with loading by the size of the text, both axes
    logarithmic

    Arguments:
        curves (dict[str, list[tuple[int, float]]]): System - points "tokens, seconds"
        path (Path): SVG file
    """
    width, height, left, right, top, bottom = 780, 420, 70, 240, 20, 50
    xs = [x for points in curves.values() for x, _ in points]
    ys = [y for points in curves.values() for _, y in points]
    x_range = (math.log10(min(xs)), math.log10(max(xs)))
    y_range = (math.floor(math.log10(min(ys))), math.ceil(math.log10(max(ys))))
    plot = (width - left - right, height - top - bottom)

    def to_x(value: float) -> float:
        return left + (math.log10(value) - x_range[0]) / (x_range[1] - x_range[0]) * plot[0]

    def to_y(value: float) -> float:
        share = (math.log10(value) - y_range[0]) / (y_range[1] - y_range[0])
        return height - bottom - share * plot[1]

    def marker(shape: str, x: float, y: float, color: str) -> str:
        # Shapes tell the lines apart where colors do not
        if shape == "square":
            return f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" fill="{color}"/>'
        if shape == "triangle":
            points = f"{x:.1f},{y - 5:.1f} {x + 5:.1f},{y + 4:.1f} {x - 5:.1f},{y + 4:.1f}"
            return f'<polygon points="{points}" fill="{color}"/>'
        if shape == "diamond":
            points = f"{x:.1f},{y - 5.5:.1f} {x + 5.5:.1f},{y:.1f} {x:.1f},{y + 5.5:.1f} {x - 5.5:.1f},{y:.1f}"
            return f'<polygon points="{points}" fill="{color}"/>'
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{color}"/>'

    # Color, marker and dashes of a line: enMorph in context is the dashed line of enMorph
    styles = {
        "enmorph": ("#43a047", "circle", ""),
        "enmorph-context": ("#43a047", "circle", ' stroke-dasharray="6 4"'),
        "simplemma": ("#2a78d6", "square", ""),
        "spacy": ("#c2185b", "triangle", ""),
        "stanza": ("#c98500", "diamond", ""),
    }
    style = 'font-family="sans-serif" font-size="13" fill="#888"'
    grid = 'stroke="#888" stroke-opacity="0.3"'
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}">'
    ]
    for power in range(y_range[0], y_range[1] + 1):
        y = to_y(10**power)
        value = number(10**power if power >= 0 else 10.0**power)
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" {grid}/>')
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" {style}>{value}</text>'
        )
    for size in sorted(set(xs)):
        x = to_x(size)
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height - bottom}" {grid}/>')
        y = height - bottom + 18
        parts.append(
            f'<text x="{x:.1f}" y="{y}" text-anchor="middle" {style}>{number(size)}</text>'
        )
    middle = (top + height - bottom) / 2
    parts.append(
        f'<text x="{left + plot[0] / 2}" y="{height - 8}" text-anchor="middle" {style}>tokens</text>'
    )
    parts.append(
        f'<text x="16" y="{middle}" transform="rotate(-90 16 {middle})" '
        f'text-anchor="middle" {style}>seconds</text>'
    )
    for index, (name, points) in enumerate(curves.items()):
        color, shape, dashes = styles[name]
        line = " ".join(f"{to_x(x):.1f},{to_y(y):.1f}" for x, y in points)
        parts.append(
            f'<polyline points="{line}" fill="none" stroke="{color}" stroke-width="2"{dashes}/>'
        )
        parts.extend(marker(shape, to_x(x), to_y(y), color) for x, y in points)
        y = top + 14 + index * 22
        x = width - right + 16
        parts.append(
            f'<line x1="{x}" y1="{y - 4}" x2="{x + 24}" y2="{y - 4}" stroke="{color}" '
            f'stroke-width="2"{dashes}/>'
        )
        parts.append(marker(shape, x + 12, y - 4, color))
        parts.append(f'<text x="{x + 32}" y="{y}" {style}>{TITLES[name]}</text>')
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def cell(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def markdown(header: list[str], rows: list[list[str]]) -> str:
    """Markdown table"""
    lines = [header, [":--"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def evaluate(systems: list[str], data: Path) -> dict:
    """
    Accuracy, inflection and speed of the systems

    Arguments:
        systems (list[str]): Systems
        data (Path): Data directory

    Returns:
        dict: Metrics by sets, inflection, tokens per second and time on texts of different size
    """
    texts = gold(data)
    results: dict = {}
    for name in systems:
        result: dict = {}
        if name in INFLECTORS:
            result["inflection"] = inflection(name, texts)
        if name in SYSTEMS:
            prepare(name, data)
            analyze, convert = SYSTEMS[name](data)
            quality = {}
            for dataset, sentences_of in texts.items():
                text = Text(sentences_of)
                quality[dataset] = scores(sentences_of, convert(text, analyze(text)))
            # Time with loading on texts of different size and speed without loading - in a new
            # process
            curve = []
            for size in SIZES:
                # The best of several processes: a single start of a few milliseconds varies by half
                runs = [measure(name, data, size) for _ in range(CURVE_RUNS)]
                curve.append((runs[0]["tokens"], min(run["load"] + run["first"] for run in runs)))
            full = measure(name, data, 0)
            speed = full["tokens"] / full["best"]
            result |= {"quality": quality, "speed": speed, "curve": curve}
            print(f"{TITLES[name]}: {speed:,.0f} tokens/s", file=sys.stderr)
        results[name] = result
    return results


def report(results: dict) -> None:
    """
    Markdown tables of the results

    Arguments:
        results (dict): Results of the systems
    """
    analyzers = [name for name in SYSTEMS if "quality" in results.get(name, {})]
    print("## Lemma of the first analysis\n")
    rows = [
        [TITLES[name]] + [cell(results[name]["quality"][dataset]["lemma"]) for dataset in DATASETS]
        for name in analyzers
    ]
    print(markdown(["System", *DATASETS], rows))
    keys = [
        ("pos", "part of speech"),
        ("lemma", "lemma"),
        ("pos+lemma", "part of speech and lemma"),
        ("feats", "features"),
        ("all", "all together"),
        ("oracle", "oracle"),
    ]
    print("\n## In detail")
    for dataset in DATASETS:
        rows = [
            [TITLES[name]] + [cell(results[name]["quality"][dataset].get(key)) for key, _ in keys]
            for name in analyzers
        ]
        print(f"\n### {dataset}\n")
        print(markdown(["System"] + [title for _, title in keys], rows))
    inflectors = [name for name in INFLECTION if "inflection" in results.get(name, {})]
    if inflectors:
        rows = [
            [TITLES[name]] + [cell(results[name]["inflection"][dataset]) for dataset in DATASETS]
            for name in inflectors
        ]
        print("\n## Inflection\n")
        print(markdown(["System", *DATASETS], rows))
    print("\n## Speed\n")
    rows = [
        [TITLES[name], f"{results[name]['speed']:,.0f}"]
        + [f"{seconds:.3g}" for _, seconds in results[name]["curve"]]
        for name in analyzers
    ]
    print(markdown(["System", "tokens/s"] + [f"{size:,}" for size in SIZES], rows))


def main() -> None:
    names = list(SYSTEMS) + [name for name in INFLECTORS if name not in SYSTEMS]
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("data", type=Path, help="data directory")
    parser.add_argument("--systems", nargs="+", default=names, choices=names)
    parser.add_argument("--chart", type=Path, help="SVG file of the chart")
    parser.add_argument(
        "--report",
        action="store_true",
        help="tables and chart from results.json without measuring",
    )
    parser.add_argument("--speed-run", nargs=2, metavar=("SYSTEM", "SIZE"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    data: Path = args.data
    if args.speed_run:
        speed_run(args.speed_run[0], data, int(args.speed_run[1]))
        return
    saved = data / "results.json"
    if args.report:
        results = json.loads(saved.read_text(encoding="utf-8"))
    else:
        # A run of some systems updates only their results
        results = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
        results |= evaluate(args.systems, data)
        # Versions of Python and the packages - for the description of the measurement
        packages = ["enmorph", "simplemma", "spacy", "en-core-web-sm", "stanza", "torch"]
        packages += ["lemminflect"]
        used = data / "environment.json"
        environment = json.loads(used.read_text(encoding="utf-8")) if used.exists() else {}
        environment["python"] = sys.version.split()[0]
        for package in packages:
            # enMorph is not in the lock file: a run of other systems has none
            with contextlib.suppress(metadata.PackageNotFoundError):
                environment[package] = metadata.version(package)
        used.write_text(json.dumps(environment, indent=2), encoding="utf-8")
        saved.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    report(results)
    if args.chart:
        curves = {
            name: results[name]["curve"] for name in SYSTEMS if "curve" in results.get(name, {})
        }
        chart(curves, args.chart)


if __name__ == "__main__":
    main()
