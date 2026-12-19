"""
Figures of the documentation: how enMorph analyzes a sentence

Description:
    Draws by the real analyses of the dictionary and the models of the package: the pipeline
    "sentence → analyses of the dictionary → choice by the neighboring words" (docs/img/pipeline.svg),
    the context model with the sizes from its file of weights (docs/img/context.svg), the
    probabilities of the analyses of the ambiguous word "book" without context and in two sentences
    (docs/img/choice.svg), the paradigm model with the sizes from its file of weights
    (docs/img/paradigm.svg) and the analyses of an unknown word by the frequency of its ending and
    by the model (docs/img/guess.svg). The probabilities are those the package gives: `analyze`,
    `analyze_sentence`, and for the guess by the ending the shares of the forms of the longest
    ending by their numbers of word forms. Runs in the environment of the project, with enMorph
    built from the repository.

Example:
    uv run python scripts/figures.py
"""

import struct
from pathlib import Path

from enmorph import Analysis, Analyzer

ROOT = Path(__file__).parents[1]
CONTEXT = ROOT / "data" / "en-context.bin"
PARADIGMS = ROOT / "data" / "en-paradigms.bin"
IMG = ROOT / "docs" / "img"
EXAMPLE = ["They", "can", "fish", "."]
WORD = "book"
SENTENCES = (["Please", "book", "a", "room", "."], ["I", "read", "a", "good", "book", "."])
UNKNOWN = "zorbly"
# Without the model the analyses come from this many first forms of the list of the longest ending
MAX_COUNTED = 10
# Rows of a table of analyses: no more, and none below this probability in every column
MAX_ROWS, MIN_SHOWN = 5, 0.005
TIMES = "\N{MULTIPLICATION SIGN}"

FONT = "Roboto, Source Sans Pro, Arial, sans-serif"
# The colors of the logo
DARK, LIGHT, SOFT = "#2e7d32", "#66bb6a", "#e8f5e9"
INK, MUTED = "#212121", "#6b6b6b"

POS = {
    "NOUN": "noun",
    "VERB": "verb",
    "AUX": "auxiliary",
    "ADJ": "adjective",
    "ADV": "adverb",
    "PRON": "pronoun",
    "PROPN": "name",
    "DET": "determiner",
    "ADP": "preposition",
    "SCONJ": "conjunction",
    "INTJ": "interjection",
    "NUM": "numeral",
    "PUNCT": "punctuation",
}
FEATS = {
    ("VerbForm", "Inf"): "infinitive",
    ("Mood", "Imp"): "imperative",
    ("Tense", "Pres"): "present",
    ("Tense", "Past"): "past",
    ("VerbForm", "Part"): "participle",
    ("VerbForm", "Ger"): "gerund",
    ("Number", "Sing"): "singular",
    ("Number", "Plur"): "plural",
}
STEPS = (
    "1. Sentence",
    "2. The dictionary gives every analysis of every word and its frequency",
    "3. The context model chooses the analysis by the neighboring words",
)
CONTEXT_TEXTS = (
    ("shape", "word", "endings 1-{suffix_max}", "analyses of the word"),
    "token vector: {din}",
    "linear layer and ReLU: {d}",
    "BiLSTM {layers} {x} {half}, both directions: {d} per token",
    "normalization and query vector: {dc}",
    "analysis score: query · (tag + source) + bias",
    "softmax over the analyses of the token: P(analysis | sentence)",
    "the first {kmax} analyses of a token · {params} million parameters, int8 by rows",
)
PARADIGM_TEXTS = (
    ("the letters of the word from the end", "{max_chars} {x} {dchar}"),
    ("candidates: forms of the lists of endings 1-5", "up to 30 forms per ending"),
    "LSTM {hidden}",
    (("UD", "tag"), ("lemma", "suffix"), ("form", "suffix"), ("ending", "length")),
    "word vector: {dim}",
    "candidate vector: {dim}",
    "score: word vector · candidate vector + count and share of the form in the list",
    "softmax over the candidates: P(form | word)",
    "the weight of a lexeme goes to its equal forms by their counts",
    "up to 10 analyses with at least 1 % of the probability of the first",
    "{params} million parameters, int8 by rows · {keys} tag features, {suffixes} suffixes",
)
GUESS_TEXTS = (
    "The unknown word «{word}»",
    "by the ending",
    "model",
    (
        "Shares of the analyses with the same lemma and part of speech: by the ending - the forms",
        "of the longest ending by their numbers of word forms, model - the probabilities of analyze",
    ),
)
CHOICE_TEXTS = (
    "Analyses of «book»",
    "no context",
    "Please book a room.",
    "I read a good book.",
    "Probabilities: without context - the frequencies of the dictionary, in a sentence - "
    "the context model",
)


def read_weights(path: Path) -> tuple[list[int], dict[str, int], dict[str, int]]:
    """
    The sizes of a model of enMorph from its file of weights: the numbers of the entry config,
    the numbers of strings of the tables and the numbers of weights of the matrices

    Arguments:
        path (Path): File of weights

    Returns:
        tuple[list[int], dict[str, int], dict[str, int]]: Config, strings and weights by entry
    """
    data = path.read_bytes()
    count = struct.unpack_from("<I", data, 12)[0]
    at, config, strings, weights = 16, [], {}, {}
    for _ in range(count):
        size = struct.unpack_from("<H", data, at)[0]
        name = data[at + 2 : at + 2 + size].decode()
        at += 2 + size
        kind = data[at]
        at += 1
        if kind == 0:
            items = struct.unpack_from("<I", data, at)[0]
            at += 4
            for _ in range(items):
                at += 4 + struct.unpack_from("<I", data, at)[0]
            strings[name] = items
        elif kind in (1, 2):
            rows, cols = struct.unpack_from("<II", data, at)
            at += 8 + (rows * cols * 4 if kind == 1 else rows * 4 + rows * cols)
            weights[name] = rows * cols
        else:
            items = struct.unpack_from("<I", data, at)[0]
            config = list(struct.unpack_from(f"<{items}I", data, at + 4))
            at += 4 + 4 * items
    return config, strings, weights


def width(value: str, size: float) -> float:
    return len(value) * size * 0.56 + 6


def text(
    x: float,
    y: float,
    value: str,
    size: float = 16,
    color: str = INK,
    bold: bool = False,
    anchor: str = "middle",
) -> str:
    weight = ' font-weight="bold"' if bold else ""
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}"{weight} '
        f'text-anchor="{anchor}">{value}</text>'
    )


def arrow(x: float, y: float, size: float = 7, color: str = DARK) -> str:
    return (
        f'<path d="M{x - size:.1f} {y - 1.6 * size:.1f}L{x + size:.1f} {y - 1.6 * size:.1f}'
        f'L{x:.1f} {y:.1f}Z" fill="{color}"/>'
    )


def down(x: float, y1: float, y2: float) -> list[str]:
    return [
        f'<path d="M{x:.1f} {y1:.1f}L{x:.1f} {y2 - 9:.1f}" stroke="{DARK}" stroke-width="2"/>',
        arrow(x, y2, 6),
    ]


def box(
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    fill: str = SOFT,
    color: str = INK,
    size: float = 15,
) -> list[str]:
    return [
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="8" fill="{fill}" '
        f'stroke="{DARK}" stroke-width="1.5"/>',
        text(x + w / 2, y + h / 2 + size * 0.35, label, size, color),
    ]


def save(name: str, w: float, h: float, body: list[str]) -> None:
    """A figure on a white background: it stays readable in the dark theme of the site"""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:.0f} {h:.0f}" width="{w:.0f}" '
        f'height="{h:.0f}" font-family="{FONT}" role="img">\n'
        f'<rect width="{w:.0f}" height="{h:.0f}" rx="12" fill="white"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )
    (IMG / f"{name}.svg").write_text(svg, encoding="utf-8")


def describe(pos: str, feats: dict[str, str]) -> str:
    """The part of speech and the main features of an analysis in plain words: "verb, past" """
    parts = [POS.get(pos, pos)]
    for key in ("VerbForm", "Mood", "Tense", "Number"):
        value = feats.get(key)
        if (key, value) in FEATS and len(parts) < 3:
            parts.append(FEATS[key, value])
    # A finite verb is told by its mood or tense, a past participle by "participle, past"
    if "infinitive" in parts or "imperative" in parts:
        parts = [part for part in parts if part not in ("present", "past")]
    return ", ".join(parts)


def percent(value: float) -> str:
    # An analysis that the package does not give is 0, not "<0.01"
    return "0" if value == 0 else f"{value:.2f}" if value >= 0.005 else "&lt;0.01"


def draw_pipeline(
    words: list[str], dictionary: list[list[Analysis]], chosen: list[Analysis]
) -> None:
    column, top = 210, 3
    xs = [20 + column * k + column / 2 for k in range(len(words))]
    body = [
        text(20, 30, STEPS[0], 15, DARK, True, "start"),
        text(20, 62, " ".join(words[:-1]) + words[-1], 22, INK, False, "start"),
        text(20, 104, STEPS[1], 15, DARK, True, "start"),
    ]
    rows = max(min(len(found), top) for found in dictionary)
    for x, word, found in zip(xs, words, dictionary, strict=True):
        body.append(text(x, 136, word, 19, INK, True))
        for k, analysis in enumerate(found[:top]):
            y = 150 + k * 48
            body.append(
                f'<rect x="{x - column / 2 + 8:.1f}" y="{y}" width="{column - 16}" height="42" '
                f'rx="6" fill="white" stroke="{LIGHT}" stroke-width="1.5"/>'
            )
            body.append(text(x, y + 18, f"{analysis.lemma} · {percent(analysis.prob)}", 15))
            body.append(text(x, y + 35, describe(analysis.pos, analysis.feats), 12, MUTED))
        if len(found) > top:
            body.append(text(x, 150 + top * 48 + 6, f"+ {len(found) - top}", 13, MUTED))
    y0 = 150 + rows * 48 + 40
    body.append(text(20, y0, STEPS[2], 15, DARK, True, "start"))
    for x, word, analysis in zip(xs, words, chosen, strict=True):
        body.append(text(x, y0 + 32, word, 19, INK, True))
        body.append(
            f'<rect x="{x - column / 2 + 8:.1f}" y="{y0 + 46}" width="{column - 16}" height="42" '
            f'rx="6" fill="{DARK}"/>'
        )
        body.append(text(x, y0 + 64, analysis.lemma, 15, "white", True))
        body.append(text(x, y0 + 81, describe(analysis.pos, analysis.feats), 12, "white"))
    save("pipeline", max(40 + column * len(words), width(STEPS[1], 15) + 40), y0 + 110, body)


def draw_context(config: list[int], params: float) -> None:
    d, layers, dw, ds, dc, dshape, kmax, suffix_max = config
    t = CONTEXT_TEXTS
    fmt = {
        "din": dshape + dc + dw + suffix_max * ds,
        "d": d,
        "half": d // 2,
        "layers": layers,
        "dc": dc,
        "kmax": kmax,
        "suffix_max": suffix_max,
        "params": f"{params:.2f}",
        "x": TIMES,
    }
    body = []
    dims = (str(dshape), str(dw), f"{suffix_max} {TIMES} {ds}", str(dc))
    for k, (name, dim) in enumerate(zip(t[0], dims, strict=True)):
        x = 40 + k * 205
        body += box(x, 20, 185, 54, "", "white")
        body += [text(x + 92, 43, name.format(**fmt), 15), text(x + 92, 63, dim, 13, MUTED)]
        body += down(x + 92, 74, 104)
    y = 104
    for k, label in enumerate(t[1:7]):
        dark = k == 2
        fill, color = (DARK, "white") if dark else (SOFT, INK)
        body += box(40, y, 800, 44, label.format(**fmt), fill, color)
        if k < 5:
            body += down(440, y + 44, y + 70)
        y += 70
    body.append(text(440, y + 14, t[7].format(**fmt), 13, MUTED))
    save("context", 880, y + 34, body)


def table(
    name: str,
    title: str,
    heads: tuple[str, ...],
    rows: list[tuple[str, str, list[float]]],
    notes: tuple[str, ...],
) -> None:
    """
    A table of the probabilities of analyses: a row - the lemma and its description, a column - a
    way to analyze; the most probable analysis of a column is framed

    Arguments:
        name (str): Name of the file
        title (str): Title
        heads (tuple[str, ...]): Names of the columns
        rows (list[tuple[str, str, list[float]]]): Lemma, description and the probabilities
        notes (tuple[str, ...]): Lines under the table
    """
    # An SVG in <img> does not see the fonts of the site: the width of a caption is for Arial
    cell = max(150, *(round(width(head, 14)) + 20 for head in heads))
    left = max(200, *(round(width(row[1], 12)) + 40 for row in rows))
    topy = 92
    best = [max(range(len(rows)), key=lambda i: rows[i][2][j]) for j in range(len(heads))]
    body = [text(30, 34, title, 17, DARK, True, "start")]
    for j, head in enumerate(heads):
        body.append(text(left + j * cell + cell / 2, topy - 14, head, 14, INK, True))
    for i, (lemma, description, probs) in enumerate(rows):
        y = topy + i * 52
        body.append(text(left - 14, y + 22, lemma, 16, INK, True, "end"))
        body.append(text(left - 14, y + 40, description, 12, MUTED, False, "end"))
        for j, p in enumerate(probs):
            x = left + j * cell
            body.append(
                f'<rect x="{x + 2}" y="{y + 2}" width="{cell - 4}" height="48" fill="{DARK}" '
                f'fill-opacity="{min(1.0, p) ** 0.6:.3f}"/>'
            )
            color = "white" if p > 0.35 else INK
            body.append(text(x + cell / 2, y + 32, percent(p), 16, color, True))
            if best[j] == i:
                body.append(
                    f'<rect x="{x + 4}" y="{y + 4}" width="{cell - 8}" height="44" fill="none" '
                    f'stroke="{INK}" stroke-width="3" rx="4"/>'
                )
    bottom = topy + len(rows) * 52
    for k, line in enumerate(notes):
        body.append(text(30, bottom + 30 + k * 18, line, 13, MUTED, False, "start"))
    w = max(left + len(heads) * cell + 30, *(width(line, 13) + 40 for line in notes))
    save(name, w, bottom + 32 + 18 * len(notes), body)


def choice_rows(morph: Analyzer) -> list[tuple[str, str, list[float]]]:
    """
    The analyses of the word by lemma and description, in the order without context: their
    probabilities without context and in the sentences, summed over the analyses that differ only
    in the features the description does not name (the persons of a present verb)

    Arguments:
        morph (Analyzer): Analyzer

    Returns:
        list[tuple[str, str, list[float]]]: Lemma, description and the probabilities
    """
    columns = [morph.analyze(WORD)]
    columns += [morph.analyze_sentence(s)[s.index(WORD)] for s in SENTENCES]
    rows: dict[tuple[str, str], list[float]] = {}
    for j, found in enumerate(columns):
        for analysis in found:
            key = (analysis.lemma, describe(analysis.pos, analysis.feats))
            rows.setdefault(key, [0.0] * len(columns))[j] += analysis.prob
    shown = [
        (lemma, name, probs) for (lemma, name), probs in rows.items() if max(probs) >= MIN_SHOWN
    ]
    return shown[:MAX_ROWS]


def guess_rows(morph: Analyzer, word: str) -> list[tuple[str, str, list[float]]]:
    """
    The analyses of an unknown word by lemma and part of speech: the share by the forms of the
    longest ending, each by its number of word forms, and the probability of the package

    Arguments:
        morph (Analyzer): Analyzer
        word (str): Unknown word

    Returns:
        list[tuple[str, str, list[float]]]: Lemma, part of speech and the two probabilities
    """
    candidates = morph._guess_examples(word)
    tags = morph._ud_tags()
    longest = max(candidate[4] for candidate in candidates)
    counted = [c for c in candidates if c[4] == longest][:MAX_COUNTED]
    total = sum(c[5] for c in counted)
    shares: dict[tuple[str, str], list[float]] = {}
    for candidate in counted:
        key = (candidate[0], tags[candidate[1]][0])
        shares.setdefault(key, [0.0, 0.0])[0] += candidate[5] / total
    for analysis in morph.analyze(word):
        assert analysis.source == "guess", analysis
        shares.setdefault((analysis.lemma, analysis.pos), [0.0, 0.0])[1] += analysis.prob
    rows = sorted(
        (item for item in shares.items() if max(item[1]) >= MIN_SHOWN),
        key=lambda item: -max(item[1]),
    )[:MAX_ROWS]
    return [(lemma, POS.get(pos, pos), probs) for (lemma, pos), probs in rows]


def draw_paradigm(config: list[int], strings: dict[str, int], params: float) -> None:
    dim, hidden, dchar, max_chars = config
    t = PARADIGM_TEXTS
    fmt = {
        "dim": dim,
        "hidden": hidden,
        "dchar": dchar,
        "max_chars": max_chars,
        "params": f"{params:.2f}",
        "keys": strings["keys"],
        "suffixes": f"{strings['suffixes']:,}",
        "x": TIMES,
    }
    left, right, half = 40, 460, 380
    body = []
    for x, (name, dim_text) in ((left, t[0]), (right, t[1])):
        body += box(x, 20, half, 54, "", "white")
        body += [
            text(x + half / 2, 43, name.format(**fmt), 15),
            text(x + half / 2, 63, dim_text.format(**fmt), 13, MUTED),
        ]
        body += down(x + half / 2, 74, 104)
    body += box(left, 104, half, 44, t[2].format(**fmt), DARK, "white", 16)
    for k, (first, second) in enumerate(t[3]):
        x = right + k * 96
        body += box(x, 104, 92, 44, "")
        body += [text(x + 46, 122, first, 13), text(x + 46, 139, second, 11)]
        body += down(x + 46, 148, 174)
    body += down(left + half / 2, 148, 174)
    body += box(left, 174, half, 44, t[4].format(**fmt))
    body += box(right, 174, half, 44, t[5].format(**fmt))
    body += down(left + half / 2, 218, 244) + down(right + half / 2, 218, 244)
    y = 244
    for k, label in enumerate(t[6:10]):
        dark = k == 3
        fill, color = (DARK, "white") if dark else (SOFT, INK)
        body += box(left, y, 800, 44, label.format(**fmt), fill, color, 14)
        if k < 3:
            body += down(440, y + 44, y + 70)
        y += 70
    body.append(text(440, y + 14, t[10].format(**fmt), 13, MUTED))
    save("paradigm", 880, y + 34, body)


def main() -> None:
    morph = Analyzer()
    dictionary = [morph.analyze(word) for word in EXAMPLE]
    chosen = [found[0] for found in morph.analyze_sentence(EXAMPLE)]
    context, _, context_weights = read_weights(CONTEXT)
    paradigms, strings, paradigm_weights = read_weights(PARADIGMS)
    draw_pipeline(EXAMPLE, dictionary, chosen)
    draw_context(context, sum(context_weights.values()) / 1e6)
    table("choice", CHOICE_TEXTS[0], CHOICE_TEXTS[1:4], choice_rows(morph), CHOICE_TEXTS[4:])
    draw_paradigm(paradigms, strings, sum(paradigm_weights.values()) / 1e6)
    title = GUESS_TEXTS[0].format(word=UNKNOWN)
    table("guess", title, GUESS_TEXTS[1:3], guess_rows(morph, UNKNOWN), GUESS_TEXTS[3])
    print("docs/img: pipeline, context, choice, paradigm, guess")


if __name__ == "__main__":
    main()
