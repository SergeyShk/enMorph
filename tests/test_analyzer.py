import contextlib
import copy
import errno
import gc
import itertools
import os
import pickle
import threading
import zlib
from pathlib import Path

import pytest

import enmorph
from enmorph import Analysis, Analyzer

ROOT = Path(__file__).parents[1]
UPOS = {
    "ADJ",
    "ADP",
    "ADV",
    "AUX",
    "CCONJ",
    "DET",
    "INTJ",
    "NOUN",
    "NUM",
    "PART",
    "PRON",
    "PROPN",
    "PUNCT",
    "SCONJ",
    "SYM",
    "VERB",
    "X",
}


@pytest.fixture(scope="module")
def morph():
    return Analyzer()


def lemmas(morph, word):
    return sorted({analysis.lemma for analysis in morph.analyze(word)})


def test_analysis_fields(morph):
    analysis = morph.analyze("children")[0]
    assert isinstance(analysis, Analysis)
    assert analysis.word == "children"
    assert analysis.lemma == "child"
    assert analysis.pos == "NOUN"
    assert analysis.feats == {"Number": "Plur"}
    assert analysis.source == "dictionary"


def test_analyses_of_inflected_forms(morph):
    assert lemmas(morph, "geese") == ["goose"]
    assert lemmas(morph, "taller") == ["tall"]
    assert lemmas(morph, "mothers-in-law") == ["mother-in-law"]
    walks = {(a.lemma, a.pos, a.feats.get("Number")) for a in morph.analyze("walks")}
    assert {("walk", "VERB", "Sing"), ("walk", "NOUN", "Plur")} <= walks
    verb = next(a for a in morph.analyze("walks") if a.pos == "VERB")
    assert verb.feats == {
        "Mood": "Ind",
        "Number": "Sing",
        "Person": "3",
        "Tense": "Pres",
        "VerbForm": "Fin",
    }
    assert morph.analyze("happiest")[0].feats == {"Degree": "Sup"}


def test_verb_forms(morph):
    forms = {
        "walk": {"VerbForm": "Inf"},
        "walked": {"Mood": "Ind", "Tense": "Past", "VerbForm": "Fin"},
        "walking": {"Tense": "Pres", "VerbForm": "Part"},
    }
    for word, expected in forms.items():
        analyses = [a for a in morph.analyze(word) if (a.lemma, a.pos) == ("walk", "VERB")]
        assert any(expected.items() <= a.feats.items() for a in analyses), word
    # The past participle as in the treebanks: of the passive and of the perfect apart
    participles = [a.feats for a in morph.analyze("walked") if a.feats.get("VerbForm") == "Part"]
    assert {"Tense": "Past", "VerbForm": "Part", "Voice": "Pass"} in participles
    assert {"Tense": "Past", "VerbForm": "Part"} in participles
    assert {"VerbForm": "Ger"} in [a.feats for a in morph.analyze("walking") if a.pos == "VERB"]


def test_irregular_words(morph):
    for word, lemma in [
        ("went", "go"),
        ("was", "be"),
        ("ran", "run"),
        ("eaten", "eat"),
        ("swum", "swim"),
        ("had", "have"),
        ("mice", "mouse"),
        ("better", "good"),
        ("better", "well"),
        ("him", "he"),
    ]:
        assert lemma in lemmas(morph, word), word


def test_case_does_not_matter(morph):
    for word in ["CHILDREN", "Children", "cHiLdReN"]:
        assert morph.analyze(word) == morph.analyze("children")
    assert morph.analyze("Children")[0].word == "children"


def test_lemma_keeps_the_case_of_its_entry(morph):
    assert morph.analyze("i")[0].lemma == "I"
    assert morph.analyze("me")[0].lemma == "I"
    assert lemmas(morph, "americans") == ["American"]
    assert morph.analyze("nasa")[0].lemma == "NASA"
    assert morph.analyze("london")[0].lemma == "London"


def test_word_is_found_as_written(morph):
    assert lemmas(morph, "café") == ["café"]
    assert "café" not in lemmas(morph, "cafe")
    assert lemmas(morph, "naïve") == ["naïve"]
    assert morph.analyze("Naïve")[0].lemma == "naïve"


def test_typographic_apostrophes(morph):
    # An apostrophe of a word is looked up as the straight one, and the lemma has it
    for word in ["n\u2019t", "\u2019s", "\u2019m", "\u2019re", "don\u2019t", "N\u2018T"]:
        straight = word.replace("\u2019", "'").replace("\u2018", "'")
        assert morph.analyze(word) == morph.analyze(straight), word
        assert morph.is_known(word), word
    assert [(a.word, a.lemma) for a in morph.analyze("n\u2019t")] == [("n't", "not")]
    assert {a.lemma for a in morph.analyze("\u2019s")} == {"'s", "be", "have", "we"}
    # A quotation mark alone is a sign of its own, with the plain sign as its lemma
    quote = morph.analyze("\u2018")[0]
    assert (quote.word, quote.lemma, quote.pos, quote.source) == ("\u2018", "'", "PUNCT", "rule")


def test_hyphens_ligatures_and_invisible_characters(morph):
    # A hyphen of Unicode is the hyphen-minus, a ligature of a PDF its letters
    assert morph.analyze("e\u2010mail") == morph.analyze("e-mail")
    assert morph.analyze("\ufb01le") == morph.analyze("file")
    # A soft hyphen and a zero-width space inside a word are left out
    assert morph.analyze("walk\u00ading") == morph.analyze("walking")
    assert morph.analyze("child\u200bren") == morph.analyze("children")


def test_auxiliaries_are_also_verbs(morph):
    assert [a.pos for a in morph.analyze("is")][:2] == ["AUX", "VERB"]
    assert {a.lemma for a in morph.analyze("is")[:2]} == {"be"}
    assert {"AUX", "VERB"} <= {a.pos for a in morph.analyze("has") if a.lemma == "have"}


def test_pronouns(morph):
    him = morph.analyze("him")[0]
    assert (him.lemma, him.pos) == ("he", "PRON")
    assert him.feats == {
        "Case": "Acc",
        "Gender": "Masc",
        "Number": "Sing",
        "Person": "3",
        "PronType": "Prs",
    }
    assert {a.feats["PronType"] for a in morph.analyze("themselves")} == {"Prs", "Emp"}
    assert {a.feats.get("Reflex") for a in morph.analyze("themselves")} == {"Yes"}


@pytest.mark.parametrize(
    "word, lemma, pos",
    [
        ("the", "the", "DET"),
        ("is", "be", "AUX"),
        ("went", "go", "VERB"),
        ("children", "child", "NOUN"),
        ("better", "good", "ADJ"),
        ("I", "I", "PRON"),
        ("walks", "walk", "VERB"),
        ("him", "he", "PRON"),
        ("n't", "not", "PART"),
        ("analyses", "analysis", "NOUN"),
    ],
)
def test_the_most_probable_analysis_is_first(morph, word, lemma, pos):
    first = morph.analyze(word)[0]
    assert (first.lemma, first.pos) == (lemma, pos)


def test_most_common_features_are_first(morph):
    # The third person of the past is the most common reading of a past form
    assert morph.analyze("went")[0].feats["Person"] == "3"
    assert morph.analyze("going")[0].feats == {"Tense": "Pres", "VerbForm": "Part"}


def test_probabilities(morph):
    for word in ["the", "is", "went", "better", "walks", "a", "that", "run", "colour", "Children"]:
        probs = [a.prob for a in morph.analyze(word)]
        assert probs == sorted(probs, reverse=True), word
        # The shares are stored in millionths, but the sum is 1
        assert sum(probs) == pytest.approx(1, abs=1e-12), word
    assert morph.analyze("geese")[0].prob == 1
    # The treebank has not this word: its analyses are equal and still ordered
    probs = {round(a.prob, 6) for a in morph.analyze("quern")}
    assert len(probs) == 1
    assert morph.analyze("quern")[0].pos == "NOUN"


def test_spellings_of_regions(morph):
    # A spelling the treebank has not seen takes the counts of the other one
    def first(word):
        return [(a.pos, a.feats, round(a.prob, 2)) for a in morph.analyze(word)][:3]

    assert first("colour") == first("color")
    assert first("colour")[0] == ("NOUN", {"Number": "Sing"}, 0.92)


def test_table_of_closed_classes():
    rows = (ROOT / "data" / "closed-classes.tsv").read_text(encoding="utf-8").splitlines()
    assert rows == sorted(set(rows))
    for row in rows:
        lemma, pos, form, feats = row.split("\t")
        assert form == form.lower(), row
        assert lemma in {lemma.lower(), "I"}, row
        assert pos in UPOS, row
        names = [] if feats == "_" else [feat.split("=")[0] for feat in feats.split("|")]
        assert names == sorted(names, key=str.lower), row


@pytest.mark.parametrize("word", ["", " ", "qzxw", "\u00ad", "a b", "Qz xw", "\x00", "\ud83d"])
def test_tokens_without_analyses(morph, word):
    assert morph.analyze(word) == []
    assert not morph.is_known(word)


@pytest.mark.parametrize(
    "token, lemma, pos, feats",
    [
        ("Qzxw", "Qzxw", "PROPN", {"Number": "Sing"}),
        ("O\u2019Qzxw", "O'Qzxw", "PROPN", {"Number": "Sing"}),
        ("Q.Z.", "Q.Z.", "PROPN", {"Number": "Sing"}),
        (",", ",", "PUNCT", {}),
        ("...", "...", "PUNCT", {}),
        ("\u201c", '"', "PUNCT", {}),
        ("\u2026", "...", "PUNCT", {}),
        ("``", '"', "PUNCT", {}),
        ("<", "<", "PUNCT", {}),
        ("$", "$", "SYM", {}),
        ("%", "%", "SYM", {"Number": "Sing"}),
        ("@", "at", "SYM", {"Abbr": "Yes"}),
        (":)", ":)", "SYM", {}),
        (":D", ":D", "SYM", {}),
        ("123", "123", "NUM", {"NumForm": "Digit", "NumType": "Card"}),
        ("1,000", "1000", "NUM", {"NumForm": "Digit", "NumType": "Card"}),
        ("3.14", "3.14", "NUM", {"NumForm": "Digit", "NumType": "Frac"}),
        ("\u201972", "'72", "NUM", {"NumForm": "Digit", "NumType": "Card"}),
        ("XIV", "XIV", "NUM", {"NumForm": "Roman", "NumType": "Card"}),
        ("1990s", "1990s", "NOUN", {"Number": "Ptan", "NumForm": "Combi", "NumType": "Card"}),
        ("80\u2019s", "80s", "NOUN", {"Number": "Ptan", "NumForm": "Combi", "NumType": "Card"}),
        ("john.smith@example.com", "john.smith@example.com", "PROPN", {"Number": "Sing"}),
        ("https://example.com/a", "https://example.com/a", "PROPN", {"Number": "Sing"}),
        ("#tbt", "#tbt", "PROPN", {"Number": "Sing"}),
        ("Report.PDF", "report.pdf", "NOUN", {"Number": "Sing"}),
        ("Thur.", "Thursday", "PROPN", {"Abbr": "Yes", "Number": "Sing"}),
        ("etc.", "etc.", "NOUN", {"Abbr": "Yes", "Number": "Plur"}),
        ("w/", "with", "ADP", {"Abbr": "Yes"}),
    ],
)
def test_rules(morph, token, lemma, pos, feats):
    analyses = morph.analyze(token)
    assert [(a.lemma, a.pos, a.feats, a.prob, a.source) for a in analyses] == [
        (lemma, pos, feats, 1.0, "rule")
    ]
    # The word of an analysis of the rules is the token, with the straight apostrophe
    assert analyses[0].word == token.replace("\u2019", "'")


@pytest.mark.parametrize(
    "token, lemma, pos",
    [
        ("May", "May", "PROPN"),
        ("US", "US", "PROPN"),
        ("II", "II", "NUM"),
        ("Sept.", "September", "PROPN"),
        ("AM", "a.m.", "NOUN"),
        ("4th", "4th", "ADJ"),
        ("'", "'", "PUNCT"),
        ("/", "/", "SYM"),
        ("thx", "thanks", "NOUN"),
        ("etc", "etc.", "NOUN"),
        ("Children", "child", "NOUN"),
    ],
)
def test_rules_weigh_the_analyses_of_the_dictionary(morph, token, lemma, pos):
    analyses = morph.analyze(token)
    assert (analyses[0].lemma, analyses[0].pos) == (lemma, pos)
    probs = [a.prob for a in analyses]
    assert probs == sorted(probs, reverse=True)
    assert sum(probs) == pytest.approx(1, abs=1e-12)
    assert len(analyses) > 1


def test_lemmas_of_am_and_pm(morph):
    tokens = ["a.m.", "A.M.", "a.m", "AM", "p.m.", "P.M.", "PM"]
    assert morph.lemmatize(tokens) == ["a.m."] * 4 + ["p.m."] * 3


def test_shares_of_the_rules(morph):
    def shares(token):
        return [(a.lemma, a.pos, round(a.prob, 3), a.source) for a in morph.analyze(token)]

    assert shares("/") == [("/", "SYM", 0.692, "rule"), ("/", "PUNCT", 0.308, "rule")]
    assert shares("4TH") == [
        ("4th", "ADJ", 0.661, "rule"),
        ("4th", "NOUN", 0.321, "rule"),
        ("4th", "ADV", 0.018, "rule"),
    ]
    assert shares("QZXW") == [("QZXW", "PROPN", 0.646, "rule"), ("QZXW", "NOUN", 0.354, "rule")]
    assert shares("Qzxws") == [("Qzxws", "PROPN", 0.778, "rule"), ("Qzxw", "PROPN", 0.222, "rule")]
    assert shares("'")[0] == ("'", "PUNCT", 0.84, "rule")
    # A rule of share one leaves the analyses of the dictionary with zero
    assert shares("Sept.") == [
        ("September", "PROPN", 1.0, "rule"),
        ("Sept.", "PROPN", 0.0, "dictionary"),
    ]
    # A word with a capital may be a name
    assert shares("Geese") == [
        ("goose", "NOUN", 0.858, "dictionary"),
        ("Goose", "PROPN", 0.142, "rule"),
    ]
    # Lowercase days and months and lowercase am are words
    for token in ["sun", "feb", "am", "pm"]:
        assert "rule" not in {a.source for a in morph.analyze(token)}, token


def test_sources(morph):
    assert {a.source for a in morph.analyze("walks")} == {"dictionary"}
    assert {a.source for a in morph.analyze("Qzxw")} == {"rule"}
    # A word with a capital keeps the analyses of the dictionary and may get a name
    assert {a.source for a in morph.analyze("Geese")} == {"dictionary", "rule"}
    assert not morph.is_known("Qzxw")


def test_is_known(morph):
    assert morph.is_known("Children")
    assert morph.is_known("mothers-in-law")
    assert not morph.is_known("qzxw")


def test_analyze_many(morph):
    result = morph.analyze_many(["geese", "qzxw", "walks"])
    assert [analysis.lemma for analysis in result[0]] == ["goose"]
    assert result[1] == []
    assert result[2] == morph.analyze("walks")
    assert morph.analyze_many([]) == []
    assert [len(analyses) for analyses in morph.analyze_many(iter(["walks"]))] == [
        len(morph.analyze("walks"))
    ]
    assert len(morph.analyze_many(["walks"] * 20_000)) == 20_000


def test_lemmatize(morph):
    # A name of the rules keeps its case, a word without analyses comes back in lower case
    assert morph.lemmatize(["MICE", "Qzxw", "went", "Americans", "1,000", "Qz xw"]) == [
        "mouse",
        "Qzxw",
        "go",
        "American",
        "1000",
        "qz xw",
    ]
    assert morph.lemmatize(iter(["walks"])) == ["walk"]
    assert morph.lemmatize([]) == []
    words = morph.lemmatize(["walks"] * 20_000)
    assert len(words) == 20_000
    # Equal lemmas are one object
    assert words[0] is words[-1]


@pytest.mark.parametrize("words", ["walk", b"walk", bytearray(b"walk"), 7, None])
@pytest.mark.parametrize("method", ["analyze_many", "lemmatize"])
def test_collections_of_words(morph, method, words):
    with pytest.raises(TypeError, match="collection of words"):
        getattr(morph, method)(words)


@pytest.mark.parametrize("method", ["analyze_many", "lemmatize"])
def test_words_must_be_strings(morph, method):
    with pytest.raises(TypeError, match="item 1 is int"):
        getattr(morph, method)(["walk", 7])

    # Words are read in chunks: the number counts from the start of the input
    def words():
        yield from ["walk"] * 10_000
        yield 7

    with pytest.raises(TypeError, match="item 10000 is int"):
        getattr(morph, method)(words())


@pytest.mark.parametrize("method", ["analyze_many", "lemmatize"])
def test_an_ended_input_is_not_asked_again(morph, method):
    class Words:
        calls = 0

        def __iter__(self):
            return self

        def __next__(self):
            self.calls += 1
            if self.calls > 3:
                raise StopIteration
            return "walk"

    words = Words()
    assert len(getattr(morph, method)(words)) == 3
    assert words.calls == 4


def test_analyses_are_not_tracked_by_the_garbage_collector(morph):
    analyses = [
        *morph.analyze("walk"),
        *morph.analyze_many(["cats"])[0],
        pickle.loads(pickle.dumps(morph.analyze("walk")[0])),
    ]
    assert not any(gc.is_tracked(analysis) for analysis in analyses)
    # Nor are the lists of analyze_many, which hold only analyses
    result = morph.analyze_many(["cats", "qzxw"])
    assert gc.is_tracked(result) and not any(gc.is_tracked(analyses) for analyses in result)


@pytest.mark.parametrize("word", [7, None, b"walk", ["walk"]])
@pytest.mark.parametrize("method", ["analyze", "is_known"])
def test_a_word_must_be_a_string(morph, method, word):
    with pytest.raises(TypeError, match="A word must be a string"):
        getattr(morph, method)(word)


def test_surrogates(morph):
    assert morph.analyze("walk\udc80") == []
    # A word without analyses comes back in lower case as it is, with its lone surrogates
    assert morph.lemmatize(["walk\udc80", "WA\udcffLK"]) == ["walk\udc80", "wa\udcfflk"]
    assert morph.analyze_many(["\ud83d"]) == [[]]


def test_analysis_is_immutable(morph):
    analysis = morph.analyze("children")[0]
    with pytest.raises(AttributeError):
        analysis.lemma = "x"
    # The features of an analysis are a copy
    analysis.feats["Number"] = "Sing"
    assert analysis.feats["Number"] == "Plur"


def test_analysis_equality_and_hash(morph):
    first, second = morph.analyze("children")[0], morph.analyze("children")[0]
    assert first == second
    assert hash(first) == hash(second)
    assert first != morph.analyze("child")[0]
    assert first != "children"
    # The source takes part in the comparison
    fields = ("Qzxw", "Qzxw", "PROPN", "Number=Sing", 1.0)
    rule = morph.analyze("Qzxw")[0]
    assert rule == enmorph._enmorph._analysis(*fields, "rule")
    assert rule != enmorph._enmorph._analysis(*fields, "dictionary")
    assert len({first, second}) == 1


def test_analysis_repr(morph):
    assert repr(morph.analyze("geese")[0]) == (
        "Analysis(word='geese', lemma='goose', pos='NOUN', feats={'Number': 'Plur'}, prob=1.0, "
        "source='dictionary')"
    )
    # Six significant digits, so a tiny probability is not zero
    tiny = enmorph._enmorph._analysis("a", "a", "NOUN", "", 1.234567e-7, "dictionary")
    assert "prob=1.23457e-07," in repr(tiny)


@pytest.mark.parametrize("word", ["walks", "Qzxw"])
def test_analysis_pickle_and_copy(morph, word):
    analysis = morph.analyze(word)[0]
    for clone in [
        pickle.loads(pickle.dumps(analysis)),
        copy.copy(analysis),
        copy.deepcopy(analysis),
    ]:
        assert clone == analysis
        assert clone.feats == analysis.feats
        assert clone.prob == analysis.prob
        assert clone.source == analysis.source


def test_analysis_cannot_be_made_with_an_unknown_source():
    with pytest.raises(ValueError, match="Unknown source"):
        enmorph._enmorph._analysis("a", "a", "NOUN", "", 1.0, "other")


def test_analyzer_pickle(morph, tmp_path):
    clone = pickle.loads(pickle.dumps(morph))
    assert clone.path == morph.path
    assert clone.analyze("children") == morph.analyze("children")
    path = tmp_path / "en.dict"
    path.write_bytes(morph.path.read_bytes())
    explicit = pickle.loads(pickle.dumps(Analyzer(path)))
    assert explicit.path == path


def test_analyzer_repr_and_path(morph, tmp_path):
    assert morph.path.name == "en.dict"
    assert repr(morph) == f"Analyzer(path={str(morph.path)!r})"
    path = tmp_path / "en.dict"
    path.write_bytes(morph.path.read_bytes())
    assert Analyzer(str(path)).path == path
    assert Analyzer(path).is_known("children")


def test_dictionary_description(morph):
    info = morph.dictionary_info
    assert set(info) == {
        "source",
        "snapshot",
        "sha256",
        "license",
        "ud_release",
        "treebanks",
        "word_forms",
        "checksum",
    }
    assert info["source"] == "Wiktionary"
    assert info["license"] == "CC BY-SA 4.0"
    assert info["snapshot"].endswith(".jsonl.xz") and len(info["sha256"]) == 64
    assert info["ud_release"] == "r2.19"
    assert info["treebanks"] == {"UD_English-EWT": "CC BY-SA 4.0"}
    assert info["word_forms"] > 1_000_000 and 0 <= info["checksum"] < 2**32
    # A new dictionary every time
    info["source"] = "x"
    assert morph.dictionary_info["source"] == "Wiktionary"


def test_dictionary_description_of_another_builder(morph, tmp_path):
    # The description is the first section of the file, after the header with the checksum
    data = morph.path.read_bytes()
    size = int.from_bytes(data[16:24], "little")
    rest = data[24 + (size + 7) // 8 * 8 :]

    def described(meta: bytes) -> Analyzer:
        body = len(meta).to_bytes(8, "little") + meta + b"\0" * (-len(meta) % 8) + rest
        path = tmp_path / f"{zlib.crc32(meta)}.dict"
        path.write_bytes(data[:12] + zlib.crc32(body).to_bytes(4, "little") + body)
        return Analyzer(path)

    meta = b'{"source": 1, "license": ["a"], "sha256": "x", "counts": {"release": 2, "treebanks": {"a": 1}}}'
    info = described(meta).dictionary_info
    assert set(info) == {"sha256", "word_forms", "checksum"}
    assert set(described(b"not json").dictionary_info) == {"word_forms", "checksum"}
    assert described(b"[]").analyze("geese") == morph.analyze("geese")


def test_dictionary_paths(morph, tmp_path, monkeypatch):
    path = tmp_path / "en.dict"
    path.write_bytes(morph.path.read_bytes())
    monkeypatch.chdir(tmp_path)
    # A relative path is kept absolute, so pickle restores the analyzer from any directory
    relative = Analyzer("en.dict")
    assert relative.path == Path.cwd() / "en.dict"
    monkeypatch.chdir(ROOT)
    assert pickle.loads(pickle.dumps(relative)).path == relative.path
    with pytest.raises(ValueError, match="NUL"):
        Analyzer("en\0.dict")
    if hasattr(os, "mkfifo"):
        os.mkfifo(tmp_path / "pipe")
        with pytest.raises(OSError, match="not a file") as error:
            Analyzer(tmp_path / "pipe")
        assert (error.value.errno, error.value.filename) == (errno.EINVAL, str(tmp_path / "pipe"))


def test_load_errors(morph, tmp_path):
    with pytest.raises(FileNotFoundError) as error:
        Analyzer(tmp_path / "none.dict")
    assert error.value.errno == errno.ENOENT
    assert error.value.filename == str(tmp_path / "none.dict")
    # Opening a directory is `IsADirectoryError` on POSIX and `PermissionError` on Windows
    with pytest.raises((IsADirectoryError, PermissionError), match="is a directory"):
        Analyzer(tmp_path)
    not_dictionary = tmp_path / "text.dict"
    not_dictionary.write_text("not a dictionary, long enough to have a header")
    with pytest.raises(ValueError, match="signature"):
        Analyzer(not_dictionary)
    damaged = tmp_path / "damaged.dict"
    data = bytearray(morph.path.read_bytes())
    data[len(data) // 2] ^= 0x10
    damaged.write_bytes(data)
    with pytest.raises(ValueError, match="checksum"):
        Analyzer(damaged)
    empty = tmp_path / "empty.dict"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="signature"):
        Analyzer(empty)
    with pytest.raises(TypeError):
        Analyzer(7)


def crafted(data: bytes, at: int, flip: int) -> bytes:
    """The dictionary with a byte of its automaton of word forms changed and the checksum anew"""
    # Sections after the header of 16 bytes: a length of 8 bytes, the data, alignment to 8
    start = 16
    for _ in range(8):
        length = int.from_bytes(data[start : start + 8], "little")
        start = (start + 8 + length + 7) // 8 * 8
    length = int.from_bytes(data[start : start + 8], "little")
    damaged = bytearray(data)
    damaged[start + 8 + length - at] ^= flip
    damaged[12:16] = zlib.crc32(bytes(damaged[16:])).to_bytes(4, "little")
    return bytes(damaged)


def test_verify(morph, tmp_path):
    assert Analyzer(verify=True).analyze("geese")[0].lemma == "goose"
    # A crafted automaton with a right checksum loads; verify rejects it
    data, path = morph.path.read_bytes(), tmp_path / "crafted.dict"
    for at, flip in itertools.product(range(22, 80), (0x08, 0x10, 0x40)):
        path.write_bytes(crafted(data, at, flip))
        try:
            Analyzer(path)
        except ValueError:
            continue
        with contextlib.suppress(ValueError):
            Analyzer(path, verify=True)
            continue
        break
    else:
        pytest.fail("no crafted dictionary that loads and fails verify")
    with pytest.raises(ValueError, match="the automaton of word forms is damaged"):
        Analyzer(path, verify=True)
    with pytest.raises(TypeError):
        Analyzer(morph.path, True)
    # Pickle keeps the check: a file replaced by a crafted one is rejected
    good = tmp_path / "good.dict"
    good.write_bytes(data)
    verified = pickle.dumps(Analyzer(good, verify=True))
    unverified = pickle.dumps(Analyzer(good))
    good.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="the automaton of word forms is damaged"):
        pickle.loads(verified)
    assert pickle.loads(unverified).path == good


def test_threads(morph):
    expected = morph.analyze_many(["walks", "children", "qzxw"] * 1000)
    results = []

    def work():
        results.append(morph.analyze_many(["walks", "children", "qzxw"] * 1000))

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(results) == 8
    assert all(result == expected for result in results)


def test_dictionary_covers_common_words(morph):
    words = [
        "the",
        "government",
        "has",
        "said",
        "that",
        "citizens",
        "can",
        "vote",
        "in",
        "the",
        "elections",
        "this",
        "year",
        "because",
        "the",
        "law",
        "does",
        "not",
        "forbid",
        "it",
        "and",
        "nobody",
        "knows",
        "when",
        "all",
        "of",
        "this",
        "will",
        "end",
    ]
    assert [word for word in words if not morph.is_known(word)] == []
