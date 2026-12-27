# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "numpy==2.4.6",
#     "torch==2.15.0",
# ]
#
# # The model is trained on the CPU: on Linux torch without CUDA
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
#
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }]
# ///
"""
Training of the context model: the choice of the analysis of a word by its sentence

Description:
    Downloads the training and development parts of UD_English-EWT (CC BY-SA 4.0) and
    UD_English-GUM of a pinned UD release with their checksums checked, analyzes their words with
    the dictionary `--dictionary` as the command `enmorph -i conllu -f jsonl --no-context` does
    (the words of a multiword token by the token, the first word of a sentence by its place) and
    trains a model to choose among the analyses of a word the one of its gold word: in EWT by the
    part of speech, the lemma and all features, or, if no analysis has all of them, the features
    common to the conventions of the treebanks (`common`), and in GUM by the common features. Of
    GUM only the genres with open texts are read (`OPEN_GENRES`); a share of the training
    sentences is also given in lower case (`--lower`), so the model does not take the case for a
    sign of a name where a text has no capitals. The model is a BiLSTM over the features of a word
    (shape, form, endings, tags of its analyses) that scores every analysis by a dot product with
    the vector of the word. The epoch is chosen by the common features on the development part of
    EWT. The weights are quantized to int8 by rows and written to `--output` (`write` describes
    the format); the accuracy of the quantized model is printed, and the analyses of sentences of
    EWT dev in the order of the quantized model with its probabilities are written to `--check`
    for the tests of the analyzer; `--check-only` writes them for the weights of `--output` and
    the dictionary without training, after a change of the dictionary that keeps its tags. Test
    parts are not read. On the CPU a seed gives the same file
    with the same number of threads (`--threads`), platform and build of torch. The versions of the
    packages are pinned in train_context.py.lock; enMorph is the build of the repository
    (`--with-editable .`)

    A dictionary with new parts of speech or features needs a new model: the dictionary to train
    with is built without the context model and with the paradigm model, and then the dictionary
    is built with the new model

Example:
    uv run --with-editable . scripts/train_context.py --data target/context --output data/en-context.bin
"""

import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from torch import nn

from conventions import parse_features
from export_ud import LICENSES, RELEASE, SOURCES
from export_wiktionary import download

try:
    import enmorph
except ImportError:
    raise SystemExit(
        "enMorph of the repository is needed: uv run --with-editable . scripts/train_context.py"
    ) from None

GUM_COMMIT = "e92f501b037ebd38387d7479b99aa2a0c45b779e"
# Treebank: commit of the release and the parts with their SHA-256
TREEBANKS = {
    "UD_English-EWT": (
        SOURCES["UD_English-EWT"][0],
        {
            "en_ewt-ud-train.conllu": SOURCES["UD_English-EWT"][2],
            "en_ewt-ud-dev.conllu": "ebd876f58675824910a380e1c28145739856a0d595fc44851d577d0e7047f356",
        },
    ),
    "UD_English-GUM": (
        GUM_COMMIT,
        {
            "en_gum-ud-train.conllu": "4672bc446b6f516877b023384d2e33952bb012aca052506b197c92ddba67b78e",
            "en_gum-ud-dev.conllu": "ed955aa38fe62d3c2670701ef92dd577608a9a10c5ee452e6990dc3d1fe3c7ce",
        },
    ),
}
# Genres of GUM whose texts are open (CC BY, CC BY-SA 3.0, public domain): the others are not read
OPEN_GENRES = (
    "academic",
    "bio",
    "conversation",
    "court",
    "interview",
    "news",
    "speech",
    "textbook",
    "vlog",
    "voyage",
)
GUM_LICENSE = "CC BY 4.0 annotations, the open genres " + ", ".join(OPEN_GENRES)
# The model sees the first KMAX analyses of a word
KMAX = 32
SUFFIX_MAX = 4
# Features of the dictionary that the model does not read, as `UdTag::model_feats` of the analyzer
LEXICAL = {"Abbr"}
SHAPES = 64
SOURCE = {"dictionary": 0, "rule": 1, "guess": 2}
# Features of UD that the comparison reads; the conventions of the treebanks differ in the
# features of imperatives, `you` and adverbs, which `common` leaves out
UNIVERSAL = {
    "PronType",
    "NumType",
    "Poss",
    "Reflex",
    "Foreign",
    "Abbr",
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
    "Voice",
    "Evident",
    "Polarity",
    "Person",
    "Polite",
}
# Bits of an analysis against the gold word: FULL - the part of speech, the lemma and all
# universal features; COMMON - the same with the features of `common`
UPOS, LEMMA, FULL, COMMON = 1, 2, 4, 8
METRICS = {"pos": UPOS, "lemma": LEMMA, "pos+lemma": UPOS | LEMMA, "full": FULL, "common": COMMON}
INT8 = {"word", "suffix", "tag_in", "tag_out", "input.weight", "query.weight"}
MAGIC = b"ENMCTX\0\0"
FORMAT = 1
# Sentences of EWT dev in the file `--check`: the first ones and the first that start with a sign
CHECK_SENTENCES, CHECK_SIGNED = 20, 5

# Analysis for the model: part of speech, lemma, features, source, probability without context
Candidate = tuple[str, str, dict[str, str], str, float]


@dataclass
class Word:
    form: str
    lemma: str
    upos: str
    feats: dict[str, str]


def sentences(
    path: Path, lower: bool = False
) -> tuple[list[list[Word]], list[str], list[bool], str]:
    """
    Sentences of a CoNLL-U file as their words, with the genre of the document of every sentence
    (the second part of the name of a document of GUM), whether it has a token of several words and
    the file itself, the forms and texts in lower case if `lower`; empty nodes are left out

    Arguments:
        path (Path): File in CoNLL-U
        lower (bool): Forms and texts in lower case

    Returns:
        tuple[list[list[Word]], list[str], list[bool], str]: Sentences, genres, tokens of several
            words and the text of the file
    """
    result, genres, split, words, lines = [], [], [], [], []
    genre, several = "", False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# newdoc id"):
            name = line.split("=", 1)[1].strip()
            genre = name.split("_")[1] if name.count("_") > 1 else ""
        if lower and (line.startswith("# text =") or line[:1].isdigit()):
            cols = line.split("\t")
            if len(cols) == 10:
                cols[1] = cols[1].lower()
                line = "\t".join(cols)
            else:
                line = line.lower()
        lines.append(line)
        if not line.strip():
            if words:
                result.append(words)
                genres.append(genre)
                split.append(several)
            words, several = [], False
            continue
        cols = line.split("\t")
        several |= len(cols) == 10 and "-" in cols[0]
        if len(cols) == 10 and cols[0].isdigit():
            words.append(Word(cols[1], cols[2], cols[3], parse_features(cols[5])))
    if words:
        result.append(words)
        genres.append(genre)
        split.append(several)
    return result, genres, split, "\n".join(lines) + "\n"


def candidates(text: str, dictionary: Path) -> list[list[list[Candidate]]]:
    """
    Analyses of the words of every sentence of CoNLL-U, as the command gives them without the
    context model. The analyzer gives the model none of a word that nothing analyzes: its `X` is
    the only one of the rules but `al.`

    Arguments:
        text (str): CoNLL-U
        dictionary (Path): Dictionary file

    Returns:
        list[list[list[Candidate]]]: The analyses of every word of every sentence
    """
    with tempfile.NamedTemporaryFile("w", suffix=".conllu", encoding="utf-8", delete=False) as f:
        f.write(text)
    try:
        command = [sys.executable, "-m", "enmorph", "-i", "conllu", "-f", "jsonl"]
        command += ["--no-context", "-d", str(dictionary), f.name]
        out = subprocess.run(command, capture_output=True, check=True).stdout
    finally:
        Path(f.name).unlink()
    return [
        [
            [
                (a["pos"], a["lemma"], a["feats"], a["source"], a["prob"])
                for a in word["analyses"][:KMAX]
                if (a["pos"], a["source"]) != ("X", "rule") or a["lemma"] == "al."
            ]
            for word in json.loads(line)["words"]
        ]
        for line in out.decode("utf-8").splitlines()
    ]


def normal(text: str) -> str:
    """Word for the tables of words and endings and a lemma to compare: NFC, lower case"""
    return unicodedata.normalize("NFC", text).lower()


def common(pos: str, lemma: str, feats: dict[str, str]) -> frozenset[tuple[str, str]]:
    """
    Universal features without those the conventions of the treebanks differ in: `Abbr`, `Voice`,
    `Foreign`, the degree of an adverb, the person and number of an imperative and the number of
    `you`; a gerund is a present participle

    Arguments:
        pos (str): Part of speech
        lemma (str): Lemma
        feats (dict[str, str]): Features

    Returns:
        frozenset[tuple[str, str]]: Features
    """
    kept = {
        k: v for k, v in feats.items() if k in UNIVERSAL and k not in ("Abbr", "Voice", "Foreign")
    }
    if pos == "ADV" and kept.get("Degree") == "Pos":
        del kept["Degree"]
    if kept.get("Mood") == "Imp":
        kept.pop("Person", None)
        kept.pop("Number", None)
    if pos == "PRON" and lemma.lower() in ("you", "your", "yourself", "yourselves"):
        kept.pop("Number", None)
    if kept.get("VerbForm") == "Ger":
        kept["VerbForm"], kept["Tense"] = "Part", "Pres"
    return frozenset(kept.items())


def match(pos: str, lemma: str, feats: dict[str, str], gold: Word) -> int:
    """
    Bits of an analysis against a gold word: part of speech, lemma (NFC, lower case), and whether
    the part of speech, the lemma and all universal or the common features are those of the gold

    Arguments:
        pos (str): Part of speech
        lemma (str): Lemma
        feats (dict[str, str]): Features
        gold (Word): Gold word

    Returns:
        int: Bits UPOS, LEMMA, FULL, COMMON
    """
    bits = (UPOS if pos == gold.upos else 0) | (
        LEMMA if normal(lemma) == normal(gold.lemma) else 0
    )
    if bits == UPOS | LEMMA:
        universal = {k: v for k, v in feats.items() if k in UNIVERSAL}
        if universal == {k: v for k, v in gold.feats.items() if k in UNIVERSAL}:
            bits |= FULL
        if common(pos, lemma, feats) == common(gold.upos, gold.lemma, gold.feats):
            bits |= COMMON
    return bits


def kind(word: str) -> int:
    """
    Kind of the letters and digits of a word: no letters or digits, all ASCII digits, some digits,
    lower case, upper case, a capital letter first, mixed

    Arguments:
        word (str): Word

    Returns:
        int: Number of the kind, 0-6
    """
    digits = sum("0" <= ch <= "9" for ch in word)
    letters = [ch for ch in word if ch.isalpha()]
    if not digits and not letters:
        return 0
    if digits == len(word):
        return 1
    if digits:
        return 2
    if not any(ch.isupper() for ch in letters):
        return 3
    if not any(ch.islower() for ch in letters) and len(letters) > 1:
        return 4
    if letters[0].isupper() and not any(ch.isupper() for ch in letters[1:]):
        return 5
    return 6


def shape(word: str, first: bool) -> int:
    """
    Shape of a word: kind (`kind`) x start of the sentence x hyphen x dot

    Arguments:
        word (str): Word
        first (bool): The word starts its sentence (`starts`)

    Returns:
        int: Number of the shape, 0-63
    """
    dot = "." in word and len(word) > 1
    return kind(word) * 8 + 4 * first + 2 * ("-" in word) + dot


def starts(forms: list[str], sent_off: np.ndarray) -> np.ndarray:
    """Words that start their sentences: the first word of a sentence with a letter or a digit"""
    first = np.zeros(len(forms), dtype=bool)
    for start, end in pairwise(sent_off):
        lead = next((i for i in range(start, end) if kind(forms[i])), None)
        if lead is not None:
            first[lead] = True
    return first


def suffixes(word: str) -> list[str]:
    """Keys of the endings of a word (`normal`) of 1-4 characters after a start mark "^": the
    length and the ending"""
    marked = "^" + word
    return [f"{n}{marked[-n:]}" for n in range(1, SUFFIX_MAX + 1)]


def tag_names(pos: str, feats: dict[str, str]) -> tuple[list[str], str]:
    """
    Tags of an analysis for the model: the part of speech, every feature and the full tag

    Arguments:
        pos (str): UD part of speech
        feats (dict[str, str]): UD features

    Returns:
        tuple[list[str], str]: Tags of the part of speech and features; the full tag
    """
    pairs = [f"{name}={value}" for name, value in sorted(feats.items()) if name not in LEXICAL]
    return [f"P={pos}", *(f"F={pair}" for pair in pairs)], f"C={pos}|{'|'.join(pairs)}"


class Part:
    """Words of a part of a treebank, their analyses and how these match the gold words"""

    def __init__(
        self,
        path: Path,
        dictionary: Path,
        gum: bool = False,
        lower: float = 0.0,
    ) -> None:
        """
        Arguments:
            path (Path): File of the part
            dictionary (Path): Dictionary file
            gum (bool): A part of GUM: only the open genres are read, the right analysis is the
                one with the common features
            lower (float): Share of the sentences given in lower case
        """
        sents, genres, split, text = sentences(path)
        found = candidates(text, dictionary)
        if lower:
            low_sents, _, _, low_text = sentences(path, lower=True)
            low_found = candidates(low_text, dictionary)
            # The same sentences every run: the generator is seeded by the size of the part
            pick = np.random.default_rng(len(sents)).random(len(sents)) < lower
            sents = [b if p else a for a, b, p in zip(sents, low_sents, pick, strict=True)]
            found = [b if p else a for a, b, p in zip(found, low_found, pick, strict=True)]
        if gum:
            kept = [k for k, genre in enumerate(genres) if genre in OPEN_GENRES]
            sents, found = [sents[k] for k in kept], [found[k] for k in kept]
            split = [split[k] for k in kept]
        assert len(sents) == len(found), path
        self.golds = [word for sentence in sents for word in sentence]
        self.forms = [word.form for word in self.golds]
        self.candidates: list[list[Candidate]] = [c for sentence in found for c in sentence]
        assert len(self.candidates) == len(self.golds), path
        self.sent_off = np.cumsum([0] + [len(sentence) for sentence in sents])
        # Whether a sentence has a token of several words, which `analyze_sentence` does not take
        self.split = split
        wants = (COMMON, UPOS | LEMMA, UPOS) if gum else (FULL, COMMON, UPOS | LEMMA, UPOS)
        bits, right, off = [], [], [0]
        # A word without analyses keeps its lowercase form as the lemma and X
        self.fallback = np.zeros(len(self.golds), dtype=np.int64)
        for i, (gold, found_bits) in enumerate(zip(self.golds, self.candidates, strict=True)):
            self.fallback[i] = match("X", gold.form.lower(), {}, gold)
            word_bits = [match(pos, lemma, feats, gold) for pos, lemma, feats, *_ in found_bits]
            bits.extend(word_bits)
            want = next((w for w in wants if any(b & w == w for b in word_bits)), None)
            right.extend(want is not None and b & want == want for b in word_bits)
            off.append(len(bits))
        self.bits = np.array(bits, dtype=np.int64)
        self.right = np.array(right, dtype=bool)
        self.off = np.array(off)
        self.evaluated = np.array([gold.upos != "PUNCT" for gold in self.golds])

    def scores(self, chosen: np.ndarray) -> dict[str, float]:
        """
        Accuracy by gold words without punctuation

        Arguments:
            chosen (np.ndarray): Chosen analysis of every word: its row, -1 for none

        Returns:
            dict[str, float]: Metric - percent
        """
        bits = np.where(chosen >= 0, self.bits[np.maximum(chosen, 0)], self.fallback)
        bits = bits[self.evaluated]
        return {
            name: 100 * float(((bits & mask) == mask).mean()) for name, mask in METRICS.items()
        }

    def first(self) -> np.ndarray:
        """Rows of the first analyses of the words, -1 for a word without analyses"""
        return np.where(np.diff(self.off) > 0, self.off[:-1], -1)


class Vocabulary:
    """Tables of words, endings and tags by the training data"""

    def __init__(
        self, parts: list[Part], words: int, suffix_count: int, inventory: list[str]
    ) -> None:
        """
        Arguments:
            parts (list[Part]): Training parts
            words (int): Most frequent words in the table
            suffix_count (int): Most frequent endings in the table
            inventory (list[str]): Tags of parts of speech and features of the dictionary
        """
        self.inventory = inventory
        counts = Counter(normal(form) for part in parts for form in part.forms)
        ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        self.words = [word for word, _ in ranked[:words]]
        suffix_counts: Counter[str] = Counter()
        for word, count in counts.items():
            for key in suffixes(word):
                suffix_counts[key] += count
        ranked = sorted(
            (item for item in suffix_counts.items() if item[1] >= 3),
            key=lambda item: (-item[1], item[0]),
        )
        self.suffixes = [key for key, _ in ranked[:suffix_count]]
        # The full tag is a tag of its own if it is right in training at least 5 times
        full_counts: Counter[str] = Counter()
        tags = set()
        for part in parts:
            right = iter(part.right)
            for found in part.candidates:
                for pos, _, feats, *_ in found:
                    names, full = tag_names(pos, feats)
                    tags.update(names)
                    full_counts[full] += int(next(right))
        self.tags = sorted(tags) + sorted(full for full, n in full_counts.items() if n >= 5)
        self.number()

    @classmethod
    def of_file(cls, strings: dict[str, list[str]]) -> "Vocabulary":
        """The tables of a weight file (`read_weights`)"""
        vocab = cls.__new__(cls)
        vocab.inventory, vocab.words = strings["inventory"], strings["words"]
        vocab.suffixes, vocab.tags = strings["suffixes"], strings["tags"]
        vocab.number()
        return vocab

    def number(self) -> None:
        """Numbers of the words, endings and tags of the tables"""
        self.word_id = {word: i + 2 for i, word in enumerate(self.words)}
        self.suffix_id = {key: i + 2 for i, key in enumerate(self.suffixes)}
        self.tag_id = {tag: i + 1 for i, tag in enumerate(self.tags)}
        # Different tag lists of analyses: the model sums their rows once per step
        self.sets: dict[tuple, int] = {}
        self.set_tags: list[list[int]] = []

    def tag_set(self, pos: str, feats: dict[str, str]) -> int:
        """Number of the list of tags of an analysis in `set_tags`; tags the training data has not
        are left out"""
        key = (pos, tuple(sorted(feats.items())))
        if key not in self.sets:
            names, full = tag_names(pos, feats)
            self.sets[key] = len(self.set_tags)
            self.set_tags.append([self.tag_id[t] for t in [*names, full] if t in self.tag_id])
        return self.sets[key]

    def set_table(self) -> torch.Tensor:
        """Lists of tags as rows padded by the empty tag 0"""
        width = max(len(tags) for tags in self.set_tags)
        return torch.tensor([tags + [0] * (width - len(tags)) for tags in self.set_tags])


def featurize(part: Part, vocab: Vocabulary) -> dict[str, np.ndarray]:
    """Features of the words and analyses of a part: the analyses of word `i` are rows
    `off[i]:off[i + 1]`; `prior` is what the analyzer adds to the score of an analysis
    (`prior`)"""
    first = starts(part.forms, part.sent_off)
    words = [normal(form) for form in part.forms]
    rows = [c for found in part.candidates for c in found]
    return {
        "word": np.array([vocab.word_id.get(w, 1) for w in words]),
        "suffix": np.array([[vocab.suffix_id.get(k, 1) for k in suffixes(w)] for w in words]),
        "shape": np.array([shape(f, s) for f, s in zip(part.forms, first, strict=True)]),
        "off": part.off,
        "set": np.array([vocab.tag_set(c[0], c[2]) for c in rows], dtype=np.int64),
        "source": np.array([SOURCE[c[3]] for c in rows], dtype=np.int64),
        "prior": np.array([prior(c) for c in rows], dtype=np.float32),
        "right": part.right,
        "sent_off": part.sent_off,
    }


def prior(candidate: Candidate) -> float:
    """What the analyzer adds to the score of an analysis: the model reads the tags of a guess,
    not the endings it comes from, and the score of a guess has the logarithm of its probability
    without context"""
    _, _, _, source, prob = candidate
    return math.log(max(prob, sys.float_info.min)) if source == "guess" else 0.0


def merge(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Features of several parts as one: rows of analyses and sentences are shifted"""
    out = {
        key: np.concatenate([f[key] for f in parts])
        for key in ("word", "suffix", "shape", "set", "source", "prior", "right")
    }
    words = np.cumsum([0] + [len(f["word"]) for f in parts])
    rows = np.cumsum([0] + [len(f["set"]) for f in parts])
    out["off"] = np.concatenate(
        [f["off"][:-1] + rows[i] for i, f in enumerate(parts)] + [rows[-1:]]
    )
    out["sent_off"] = np.concatenate(
        [f["sent_off"][:-1] + words[i] for i, f in enumerate(parts)] + [words[-1:]]
    )
    return out


class Model(nn.Module):
    """Scores of the analyses of the words of sentences"""

    def __init__(self, vocab: Vocabulary, args: argparse.Namespace) -> None:
        super().__init__()
        d, dc = args.d, args.dc
        self.register_buffer("sets", vocab.set_table(), persistent=False)
        self.word = nn.Embedding(len(vocab.words) + 2, args.dw, padding_idx=0)
        self.suffix = nn.Embedding(len(vocab.suffixes) + 2, args.ds, padding_idx=0)
        self.shape = nn.Embedding(SHAPES, args.dshape)
        self.tag_in = nn.Embedding(len(vocab.tags) + 1, dc, padding_idx=0)
        self.tag_out = nn.Embedding(len(vocab.tags) + 1, dc, padding_idx=0)
        self.tag_bias = nn.Embedding(len(vocab.tags) + 1, 1, padding_idx=0)
        self.source = nn.Embedding(len(SOURCE), dc)
        self.input = nn.Linear(args.dshape + dc + args.dw + SUFFIX_MAX * args.ds, d)
        self.drop = nn.Dropout(args.dropout)
        self.lstm = nn.LSTM(
            d,
            d // 2,
            num_layers=args.layers,
            bidirectional=True,
            batch_first=True,
            dropout=args.dropout if args.layers > 1 else 0,
        )
        self.norm = nn.LayerNorm(d)
        self.query = nn.Linear(d, dc)

    def forward(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        cmask = x["cmask"]
        tags_in = self.tag_in(self.sets).sum(1)[x["set"]]
        weight = cmask.float()[..., None]
        mean = (tags_in * weight).sum(2) / weight.sum(2).clamp(min=1)
        parts = [
            self.shape(x["shape"]),
            mean,
            self.word(x["word"]),
            self.suffix(x["suffix"]).flatten(2),
        ]
        h = self.drop(torch.relu(self.input(torch.cat(parts, -1))))
        h = h * x["mask"].float()[..., None]
        lengths = x["mask"].sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            h, lengths, batch_first=True, enforce_sorted=False
        )
        out, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=h.shape[1])
        q = self.query(self.norm(self.drop(h)))
        c = self.tag_out(self.sets).sum(1)[x["set"]] + self.source(x["source"])
        bias = self.tag_bias(self.sets).sum(1)[x["set"]][..., 0]
        scores = (q[:, :, None, :] * c).sum(-1) + bias
        return scores.masked_fill(~cmask, -1e9)


def batches(
    f: dict[str, np.ndarray], budget: int, rng: np.random.Generator | None
) -> list[np.ndarray]:
    """Batches of sentences of close length, no more than `budget` words with the padding;
    `rng` gives a random order for training, None - the order by length"""
    lengths = np.diff(f["sent_off"])
    order = (
        np.lexsort((rng.random(len(lengths)), lengths // 4))
        if rng
        else np.argsort(lengths, kind="stable")
    )
    out, current, longest = [], [], 0
    for s in order:
        longest = max(longest, lengths[s])
        if current and longest * (len(current) + 1) > budget:
            out.append(np.array(current))
            current, longest = [], lengths[s]
        current.append(s)
    if current:
        out.append(np.array(current))
    if rng:
        rng.shuffle(out)
    return out


def batch(
    f: dict[str, np.ndarray],
    sents: np.ndarray,
    device: torch.device,
    word_drop: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[dict[str, torch.Tensor], np.ndarray, np.ndarray]:
    """
    Tensors of a batch: words [B, L], analyses [B, L, K]; `word_drop` of the words are replaced by
    the unknown word (training). Also the numbers of the words [B, L] (-1 for padding) and the rows
    of the analyses [B, L, K] (-1 for none)
    """
    so = f["sent_off"]
    lengths = so[sents + 1] - so[sents]
    tok = np.full((len(sents), max(lengths.max(), 1)), -1)
    for b, (s, n) in enumerate(zip(sents, lengths, strict=True)):
        tok[b, :n] = np.arange(so[s], so[s] + n)
    mask = tok >= 0
    t = tok.clip(min=0)
    off = f["off"]
    count = np.where(mask, off[t + 1] - off[t], 0)
    cmask = np.arange(max(count.max(), 1)) < count[..., None]
    rows = np.where(cmask, off[t][..., None] + np.arange(cmask.shape[-1]), -1)
    c = rows.clip(min=0)
    word = f["word"][t]
    if word_drop and rng:
        word = np.where(rng.random(word.shape) < word_drop, 1, word)
    arrays = {
        "mask": mask,
        "word": word,
        "suffix": f["suffix"][t],
        "shape": f["shape"][t],
        "cmask": cmask,
        "set": f["set"][c],
        "source": f["source"][c],
        "prior": f["prior"][c],
        "right": f["right"][c] & cmask,
    }
    tensors = {
        key: torch.from_numpy(np.ascontiguousarray(value)).to(device)
        for key, value in arrays.items()
    }
    return tensors, tok, rows


@torch.no_grad()
def predict(model: Model, f: dict[str, np.ndarray], device: torch.device) -> np.ndarray:
    """Chosen analysis of every word: its row in the features, -1 for a word without analyses"""
    model.eval()
    chosen = np.full(len(f["word"]), -1)
    for sents in batches(f, 4000, None):
        x, tok, rows = batch(f, sents, device)
        best = (model(x) + x["prior"]).argmax(-1).cpu().numpy()
        valid = tok >= 0
        chosen[tok[valid]] = np.take_along_axis(rows, best[..., None], -1)[..., 0][valid]
    return chosen


def evaluate(
    model: Model | None, dev: dict[str, tuple[Part, dict]], device: torch.device
) -> dict[str, dict[str, float]]:
    """Accuracy of the model (None - of the first analyses) on the development parts"""
    result = {}
    for name, (part, f) in dev.items():
        scores = part.scores(predict(model, f, device) if model is not None else part.first())
        result[name] = {key: round(value, 2) for key, value in scores.items()}
    return result


def train(
    model: Model,
    f: dict[str, np.ndarray],
    dev: dict[str, tuple[Part, dict]],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[int, dict[str, dict[str, float]]]:
    """
    Training with the epoch chosen by the common features on the development part of EWT; the
    model keeps the weights of that epoch

    Arguments:
        model (Model): Model
        f (dict[str, np.ndarray]): Features of the training data
        dev (dict[str, tuple[Part, dict]]): Development parts: name - words and features
        args (argparse.Namespace): Parameters
        device (torch.device): Device

    Returns:
        tuple[int, dict[str, dict[str, float]]]: The epoch and its accuracy
    """
    rng = np.random.default_rng(args.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    total = max(1, args.epochs * len(batches(f, args.batch_tokens, rng)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, s / 300) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    )
    best: tuple[float, int, dict] = (-1.0, 0, {})
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        started, loss_sum, steps = time.time(), 0.0, 0
        for sents in batches(f, args.batch_tokens, rng):
            x, *_ = batch(f, sents, device, args.word_drop, rng)
            right = x["right"]
            has = right.any(-1) & (x["cmask"].sum(-1) > 1)
            if not has.any():
                continue
            logp = model(x).log_softmax(-1)
            # Several right analyses: their probabilities add up
            loss = -(logp.masked_fill(~right, -1e9).logsumexp(-1))[has].mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            loss_sum, steps = loss_sum + loss.item(), steps + 1
        scores = evaluate(model, dev, device)
        print(
            f"epoch {epoch}: loss {loss_sum / max(steps, 1):.4f}, {time.time() - started:.0f} s, "
            + report(scores),
            flush=True,
        )
        if scores["EWT"]["common"] > best[0]:
            best = (scores["EWT"]["common"], epoch, scores)
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    return best[1], best[2]


def report(scores: dict[str, dict[str, float]]) -> str:
    """Accuracy on the development parts in one line"""
    return ", ".join(
        f"{name} dev common {s['common']:.2f}, full {s['full']:.2f} (pos+lemma {s['pos+lemma']:.2f})"
        for name, s in scores.items()
    )


def tensors(model: Model, layers: int) -> dict[str, tuple[str, np.ndarray]]:
    """
    Matrices of the weight file in the order of writing, [output, input]

    Arguments:
        model (Model): Model
        layers (int): LSTM layers

    Returns:
        dict[str, tuple[str, np.ndarray]]: Name - parameter of the model ("" for the sum of the two
        LSTM biases) and f32 matrix
    """
    state = {key: value.detach().float().cpu().numpy() for key, value in model.named_parameters()}
    tables = ("word", "suffix", "shape", "tag_in", "tag_out", "tag_bias", "source", "input")
    out = {name: (f"{name}.weight", state[f"{name}.weight"]) for name in tables}
    out["input.weight"] = out.pop("input")
    out["input.bias"] = ("input.bias", state["input.bias"][None])
    for layer in range(layers):
        for direction, suffix in (("forward", ""), ("backward", "_reverse")):
            prefix, tail = f"lstm.{layer}.{direction}", f"_l{layer}{suffix}"
            out[f"{prefix}.ih"] = (f"lstm.weight_ih{tail}", state[f"lstm.weight_ih{tail}"])
            out[f"{prefix}.hh"] = (f"lstm.weight_hh{tail}", state[f"lstm.weight_hh{tail}"])
            bias = state[f"lstm.bias_ih{tail}"] + state[f"lstm.bias_hh{tail}"]
            out[f"{prefix}.bias"] = ("", bias[None])
    for key in ("norm.weight", "norm.bias", "query.weight", "query.bias"):
        out[key] = (key, state[key] if state[key].ndim == 2 else state[key][None])
    return out


def int8(name: str) -> bool:
    """Whether the matrix of the weight file is kept in int8"""
    return name in INT8 or name.endswith((".ih", ".hh"))


def quantize(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 quantization by rows: scale = max |row| / 127, a zero row has scale 0;
    scales of the rows (f32) and int8 values"""
    scale = (np.abs(weight).max(1) / 127).astype(np.float32)
    divisor = np.where(scale > 0, scale, 1)[:, None]
    return scale, np.clip(np.round(weight / divisor), -127, 127).astype(np.int8)


def quantize_model(model: Model, weights: dict[str, tuple[str, np.ndarray]]) -> dict:
    """
    Quantization of the int8 matrices of the weight file; the model gets their values, so its
    accuracy is that of the file

    Arguments:
        model (Model): Model
        weights (dict[str, tuple[str, np.ndarray]]): Matrices (`tensors`)

    Returns:
        dict: Name - f32 matrix or (scales, int8 values)
    """
    out: dict = {}
    with torch.no_grad():
        for name, (key, array) in weights.items():
            if not int8(name):
                out[name] = array
                continue
            scale, q = quantize(array)
            out[name] = (scale, q)
            restored = torch.from_numpy(q.astype(np.float32) * scale[:, None])
            model.get_parameter(key).copy_(restored)
    return out


def write(path: Path, vocab: Vocabulary, weights: dict, config: list[int], sources: dict) -> None:
    """
    Weight file: signature, format, number of entries, then entries "name, kind, data",
    numbers little-endian. A name is u16 length and UTF-8; kind 0 - strings (u32 count, each u32
    length and UTF-8), 1 - f32 matrix (u32 rows, u32 columns, values by rows), 2 - int8 matrix
    (u32 rows, u32 columns, f32 scale of every row, int8 values by rows; a value is int8 x scale of
    its row), 3 - u32 numbers (u32 count, values)

    Arguments:
        path (Path): File
        vocab (Vocabulary): Tables of strings
        weights (dict): Matrices (`quantize_model`)
        config (list[int]): Sizes of the model
        sources (dict): Sources of training, kept as a JSON string
    """

    def entry(name: str, kind: int, body: bytes) -> bytes:
        data = name.encode()
        return struct.pack("<H", len(data)) + data + struct.pack("<B", kind) + body

    def strings(items: list[str]) -> bytes:
        encoded = [item.encode() for item in items]
        return struct.pack("<I", len(encoded)) + b"".join(
            struct.pack("<I", len(item)) + item for item in encoded
        )

    entries = [entry("config", 3, struct.pack(f"<I{len(config)}I", len(config), *config))]
    for name, items in (
        ("sources", [json.dumps(sources, ensure_ascii=False, sort_keys=True)]),
        ("words", vocab.words),
        ("suffixes", vocab.suffixes),
        ("tags", vocab.tags),
        ("inventory", vocab.inventory),
    ):
        entries.append(entry(name, 0, strings(items)))
    for name, value in weights.items():
        if isinstance(value, tuple):
            scale, q = value
            size = struct.pack("<II", *q.shape)
            entries.append(entry(name, 2, size + scale.astype("<f4").tobytes() + q.tobytes()))
        else:
            size = struct.pack("<II", *value.shape)
            entries.append(entry(name, 1, size + value.astype("<f4").tobytes()))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(MAGIC + struct.pack("<II", FORMAT, len(entries)) + b"".join(entries))


def read_weights(path: Path) -> tuple[dict[str, list[str]], dict[str, np.ndarray], list[int]]:
    """
    Contents of a weight file (`write`)

    Arguments:
        path (Path): File

    Returns:
        tuple[dict[str, list[str]], dict[str, np.ndarray], list[int]]: Tables of strings and f32
        matrices by name, int8 ones restored as `quantize_model` gives them to the model; the sizes
        of the model

    Raises:
        ValueError: If the file is no weight file of this format
    """
    data = path.read_bytes()
    if data[: len(MAGIC)] != MAGIC or struct.unpack_from("<I", data, len(MAGIC))[0] != FORMAT:
        raise ValueError(f"{path}: no weight file of format {FORMAT}")
    at = len(MAGIC) + 8

    def take(fmt: str) -> tuple:
        nonlocal at
        values = struct.unpack_from(fmt, data, at)
        at += struct.calcsize(fmt)
        return values

    def array(dtype: str, count: int) -> np.ndarray:
        nonlocal at
        values = np.frombuffer(data, dtype, count, at)
        at += values.nbytes
        return values

    strings, matrices, config = {}, {}, []
    for _ in range(struct.unpack_from("<I", data, len(MAGIC) + 4)[0]):
        (length,) = take("<H")
        name = data[at : at + length].decode()
        at += length
        (kind,) = take("<B")
        if kind == 0:
            strings[name] = [
                array("u1", take("<I")[0]).tobytes().decode() for _ in range(take("<I")[0])
            ]
        elif kind == 3:
            config = list(take(f"<{take('<I')[0]}I"))
        else:
            rows, cols = take("<II")
            if kind == 1:
                matrices[name] = array("<f4", rows * cols).reshape(rows, cols)
            else:
                scale = array("<f4", rows)
                values = array("i1", rows * cols).reshape(rows, cols)
                matrices[name] = values.astype(np.float32) * scale[:, None]
    return strings, matrices, config


def load(model: Model, matrices: dict[str, np.ndarray], layers: int) -> None:
    """
    Weights of a file in the model, as `tensors` takes them out of it; the sum of the two biases of
    an LSTM goes to the first one

    Arguments:
        model (Model): Model of the sizes of the file
        matrices (dict[str, np.ndarray]): Its matrices (`read_weights`)
        layers (int): LSTM layers
    """
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, (key, _) in tensors(model, layers).items():
            value = torch.from_numpy(np.array(matrices[name], dtype=np.float32))
            if not key:
                _, layer, direction, _ = name.split(".")
                key = f"lstm.bias_ih_l{layer}" + ("_reverse" if direction == "backward" else "")
                params[key.replace("_ih", "_hh")].zero_()
            params[key].copy_(value.reshape(params[key].shape))


def write_check(model: Model, part: Part, f: dict[str, np.ndarray], path: Path) -> None:
    """
    Analyses of sentences of a development part in the order of the model with their probabilities,
    a line per analysis: the number of the sentence and of the word, the word, the part of speech,
    the lemma, the features, the source and the probability; a word without analyses is a line of
    its first three fields. The model cannot tell analyses of one source and of the tags it reads
    apart: softmax takes each such group once, and its probability goes to them by their
    probabilities without context, as in the analyzer; a guess is told from the others by its
    probability (`prior`). The sentences are of at most 255 words, which the analyzer gives the
    model whole, every token of one word, as `analyze_sentence` takes them

    Arguments:
        model (Model): Model
        part (Part): Development part
        f (dict[str, np.ndarray]): Its features (`featurize`)
        path (Path): File
    """
    lengths = np.diff(part.sent_off)
    usable = [s for s, n in enumerate(lengths) if n <= 255 and not part.split[s]]
    signed = [s for s in usable if not kind(part.forms[part.sent_off[s]])]
    chosen = np.array(sorted({*usable[:CHECK_SENTENCES], *signed[:CHECK_SIGNED]}))
    model.eval()
    with torch.no_grad():
        x, tok, _ = batch(f, chosen, torch.device("cpu"))
        logits = model.cpu()(x).double().numpy()
    lines = []
    for b, n in enumerate(lengths[chosen]):
        for i in range(n):
            t = tok[b, i]
            found = part.candidates[t]
            if not found:
                lines.append(f"{b}\t{i}\t{part.forms[t]}")
                continue
            # The tags the model reads, as the test of the analyzer compares them
            tags = [
                "|".join(f"{k}={v}" for k, v in sorted(feats.items()) if k not in LEXICAL) or "_"
                for _, _, feats, _, _ in found
            ]
            keys = [
                (pos, tag, source) for (pos, _, _, source, _), tag in zip(found, tags, strict=True)
            ]
            total = Counter[tuple[str, str, str]]()
            for key, (*_, prob) in zip(keys, found, strict=True):
                total[key] += prob
            size = Counter(keys)
            scores = np.array([logits[b, i, k] + prior(c) for k, c in enumerate(found)])
            shares = np.ones(len(found))
            for k, ((*_, source, prob), key) in enumerate(zip(found, keys, strict=True)):
                if source != "guess":
                    shares[k] = prob / total[key] if total[key] > 0 else 1 / size[key]
            probs = np.exp(scores - scores.max()) * shares
            probs /= probs.sum()
            # Equal scores keep the order of the dictionary, as in the analyzer
            for k in sorted(range(len(found)), key=lambda k: -scores[k]):
                pos, lemma, _, source, _ = found[k]
                fields = (b, i, part.forms[t], pos, lemma, tags[k], source)
                lines.append("\t".join(map(str, fields)) + f"\t{probs[k]:.6f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def fetch(data: Path) -> dict[str, tuple[Path, str]]:
    """Training and development parts of the treebanks, downloaded into the data directory: file
    name - path and SHA-256"""
    result = {}
    for treebank, (commit, files) in TREEBANKS.items():
        base = f"https://raw.githubusercontent.com/UniversalDependencies/{treebank}/{commit}"
        for name, digest in files.items():
            result[name] = (download(f"{base}/{name}", data / name, digest), digest)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0])
    parser.add_argument(
        "--dictionary",
        type=Path,
        default=Path("python/enmorph/data/en.dict"),
        help="dictionary whose analyses the model learns to choose",
    )
    parser.add_argument(
        "--data", type=Path, default=Path("target/context"), help="directory of the UD data"
    )
    parser.add_argument(
        "--output", type=Path, default=Path("data/en-context.bin"), help="weight file"
    )
    parser.add_argument(
        "--check",
        type=Path,
        default=Path("data/en-context-check.tsv"),
        help="analyses of sentences of EWT dev by the model, for the tests",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="write the check of the weights of --output with the dictionary, without training",
    )
    parser.add_argument("--d", type=int, default=128, help="size of the word vector")
    parser.add_argument("--layers", type=int, default=1, help="BiLSTM layers")
    parser.add_argument("--dw", type=int, default=32, help="size of a form vector")
    parser.add_argument("--ds", type=int, default=16, help="size of an ending vector")
    parser.add_argument("--dc", type=int, default=32, help="size of a tag vector")
    parser.add_argument("--dshape", type=int, default=16, help="size of a shape vector")
    parser.add_argument("--words", type=int, default=8000, help="words in the table")
    parser.add_argument("--suffixes", type=int, default=4000, help="endings in the table")
    parser.add_argument(
        "--lower", type=float, default=0.05, help="share of sentences in lower case"
    )
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--word-drop", type=float, default=0.1, help="share of words hidden")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--batch-tokens", type=int, default=1000, help="words in a batch")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--device", default="cpu", help="torch device; only the CPU gives the same file each run"
    )
    parser.add_argument(
        "--threads", type=int, default=4, help="threads of torch; others give another file"
    )
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    # Gradients summed by index (index_put_) are in a fixed order only so: a seed gives one file
    if device.type == "cpu":
        torch.use_deterministic_algorithms(True)
    print(f"enMorph {enmorph.__version__}, torch {torch.__version__}, {device}", flush=True)

    started = time.time()
    files = fetch(args.data)
    path = {name: found for name, (found, _) in files.items()}
    if args.check_only:
        strings, matrices, config = read_weights(args.output)
        if config[6:] != [KMAX, SUFFIX_MAX]:
            raise SystemExit(f"{args.output}: the model reads other analyses or endings")
        args.d, args.layers, args.dw, args.ds, args.dc, args.dshape = config[:6]
        vocab = Vocabulary.of_file(strings)
        ewt = Part(path["en_ewt-ud-dev.conllu"], args.dictionary)
        ewt_features = featurize(ewt, vocab)
        model = Model(vocab, args)
        load(model, matrices, args.layers)
        write_check(model, ewt, ewt_features, args.check)
        print(f"{args.check}: {time.time() - started:.0f} s")
        return
    train_parts = [
        Part(path["en_ewt-ud-train.conllu"], args.dictionary, lower=args.lower),
        Part(path["en_gum-ud-train.conllu"], args.dictionary, gum=True, lower=args.lower),
    ]
    dev_parts = {
        "EWT": Part(path["en_ewt-ud-dev.conllu"], args.dictionary),
        "GUM": Part(path["en_gum-ud-dev.conllu"], args.dictionary, gum=True),
    }
    # Every tag of the dictionary and its rules: the builder refuses a dictionary with others
    ud_tags = enmorph.Analyzer(args.dictionary)._ud_tags()
    inventory = sorted(
        {f"P={pos}" for pos, _ in ud_tags}
        | {
            f"F={name}={value}"
            for _, feats in ud_tags
            for name, value in feats
            if name not in LEXICAL
        }
    )
    vocab = Vocabulary(train_parts, args.words, args.suffixes, inventory)
    f = merge([featurize(part, vocab) for part in train_parts])
    dev = {name: (part, featurize(part, vocab)) for name, part in dev_parts.items()}
    print(
        f"data: {len(f['word'])} training words, {len(vocab.words)} words, "
        f"{len(vocab.suffixes)} endings, {len(vocab.tags)} tags, "
        f"{len(vocab.inventory)} tags of the dictionary, {time.time() - started:.0f} s",
        flush=True,
    )

    first_scores = evaluate(None, dev, device)
    print("first analysis: " + report(first_scores), flush=True)
    started = time.time()
    model = Model(vocab, args).to(device)
    epoch, float_scores = train(model, f, dev, args, device)
    print(f"training: {time.time() - started:.0f} s, epoch {epoch}: " + report(float_scores))

    weights = quantize_model(model, tensors(model, args.layers))
    int8_scores = evaluate(model, dev, device)
    print("int8: " + report(int8_scores))
    config = [args.d, args.layers, args.dw, args.ds, args.dc, args.dshape, KMAX, SUFFIX_MAX]
    sources = {
        "release": RELEASE,
        "treebanks": {**LICENSES, "UD_English-GUM": GUM_LICENSE},
        "lower": args.lower,
    }
    write(args.output, vocab, weights, config, sources)
    ewt, ewt_features = dev["EWT"]
    write_check(model, ewt, ewt_features, args.check)
    size = args.output.stat().st_size
    print(f"{args.output}: {size / 1e6:.2f} MB; {args.check}")


if __name__ == "__main__":
    main()
