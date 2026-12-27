import contextlib
import copy
import errno
import gc
import itertools
import os
import pickle
import shutil
import subprocess
import sys
import sysconfig
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import enmorph
from enmorph import Analysis, Analyzer, FormNotFoundError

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
    # The case of the word weighs the analyses, but they are the same
    def found(word):
        return sorted((a.lemma, a.pos, sorted(a.feats.items())) for a in morph.analyze(word))

    for word in ["CHILDREN", "Children", "cHiLdReN"]:
        assert found(word) == found("children")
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
        # Lemmas in use go before rare ones
        ("senses", "sense", "NOUN"),
        ("raises", "raise", "VERB"),
        ("crises", "crisis", "NOUN"),
        ("calories", "calorie", "NOUN"),
        ("roads", "road", "NOUN"),
        ("misled", "mislead", "VERB"),
        ("vying", "vie", "VERB"),
        ("drank", "drink", "VERB"),
        ("shorter", "short", "ADJ"),
        ("ashamed", "ashamed", "ADJ"),
        ("unwilling", "unwilling", "ADJ"),
        ("thanksgiving", "thanksgiving", "NOUN"),
        ("vided", "vide", "VERB"),
        ("criteria", "criterion", "NOUN"),
        ("gents", "gent", "NOUN"),
        ("dorm", "dorm", "NOUN"),
        ("CDs", "CD", "NOUN"),
        # but not before the word itself where it is hardly their form
        ("cola", "cola", "NOUN"),
        ("datum", "datum", "NOUN"),
        ("headphone", "headphone", "NOUN"),
        ("utmost", "utmost", "ADJ"),
        ("skied", "ski", "VERB"),
        ("GPS", "GPS", "NOUN"),
        ("sap", "sap", "NOUN"),
        ("summons", "summons", "NOUN"),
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
    colour, color = morph.analyze("colour")[:3], morph.analyze("color")[:3]
    assert [(a.pos, a.feats) for a in colour] == [(a.pos, a.feats) for a in color]
    assert [a.prob for a in colour] == pytest.approx([a.prob for a in color], abs=0.02)
    assert (colour[0].pos, colour[0].feats) == ("NOUN", {"Number": "Sing"})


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
def test_every_token_has_an_analysis(morph, word):
    (analysis,) = morph.analyze(word)
    seen = {"\ud83d": "\ufffd"}.get(word, word)
    assert (analysis.word, analysis.lemma, analysis.pos) == (seen, seen.lower(), "X")
    assert (dict(analysis.feats), analysis.prob, analysis.source) == ({}, 1.0, "rule")
    assert (analysis.forms(), analysis.inflect()) == ([analysis], seen)
    assert pickle.loads(pickle.dumps(analysis)) == analysis
    assert morph.lemmatize([word]) == [seen.lower()]
    assert not morph.is_known(word)


def test_an_analysis_of_a_token_that_nothing_analyzes(morph):
    # The word is without invisible characters and has its marks joined
    analysis = morph.analyze("a\u0301b\u200b c")[0]
    assert (analysis.word, analysis.lemma, analysis.pos) == ("áb c", "áb c", "X")
    sentence = morph.analyze_sentence(["", "the", "qzxw", "house"])
    assert [(a.pos, a.prob) for analyses in sentence[::2] for a in analyses] == [("X", 1.0)] * 2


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
        ("iii", "iii", "NUM", {"NumForm": "Roman", "NumType": "Card"}),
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
    # A capital inside a lowercase word makes a name, letters and digits a code
    assert shares("wikiHow") == [("wikiHow", "PROPN", 1.0, "rule")]
    assert shares("32A") == [("32a", "NOUN", 0.578, "rule"), ("32A", "PROPN", 0.422, "rule")]


def test_the_case_of_a_lowercase_word_weighs_its_lemmas(morph):
    assert morph.analyze("apple")[0].lemma == "apple"
    assert morph.analyze("Apple")[0].lemma == "Apple"
    assert morph.lemmatize(["court", "bill", "president"]) == ["court", "bill", "president"]


def test_an_unseen_old_analysis_gives_way_to_another_word(morph):
    # founded is no old participle of find, bee no old form of be
    assert morph.lemmatize(["founded", "bee"]) == ["found", "bee"]
    assert ("be", "VERB") in {(a.lemma, a.pos) for a in morph.analyze("bee")}
    # An initialism, a name or an older spelling (`laye`) is no word in use
    assert morph.lemmatize(["pled", "dost", "layed"]) == ["plead", "do", "lay"]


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
    # The rules analyze ordinals and decades in digits in place of the dictionary
    for word in ["7th", "1980s"]:
        assert not morph.is_known(word), word
        assert {analysis.source for analysis in morph.analyze(word)} == {"rule"}


def test_analyze_many(morph):
    result = morph.analyze_many(["geese", "qzxw", "walks"])
    assert [analysis.lemma for analysis in result[0]] == ["goose"]
    assert [analysis.pos for analysis in result[1]] == ["X"]
    assert result[2] == morph.analyze("walks")
    assert morph.analyze_many([]) == []
    assert [len(analyses) for analyses in morph.analyze_many(iter(["walks"]))] == [
        len(morph.analyze("walks"))
    ]
    assert len(morph.analyze_many(["walks"] * 20_000)) == 20_000


def test_lemmatize(morph):
    # A name of the rules keeps its case, a word that nothing analyzes is in lower case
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
@pytest.mark.parametrize("method", ["analyze_many", "lemmatize", "analyze_sentence"])
def test_collections_of_words(morph, method, words):
    with pytest.raises(TypeError, match="collection of words"):
        getattr(morph, method)(words)


@pytest.mark.parametrize("method", ["analyze_many", "lemmatize", "analyze_sentence"])
def test_words_must_be_strings(morph, method):
    with pytest.raises(TypeError, match="item 1 is int"):
        getattr(morph, method)(["walk", 7])

    # Words are read in chunks: the number counts from the start of the input
    def words():
        yield from ["walk"] * 10_000
        yield 7

    with pytest.raises(TypeError, match="item 10000 is int"):
        getattr(morph, method)(words())


@pytest.mark.parametrize("method", ["analyze_many", "lemmatize", "analyze_sentence"])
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
        *morph.analyze("geese")[0].forms(),
        pickle.loads(pickle.dumps(morph.analyze("walk")[0])),
    ]
    assert not any(gc.is_tracked(analysis) for analysis in analyses)
    # Nor are the lists of analyze_many and analyze_sentence, which hold only analyses
    for result in morph.analyze_many(["cats", "qzxw"]), morph.analyze_sentence(["cats", "qzxw"]):
        assert gc.is_tracked(result) and not any(gc.is_tracked(analyses) for analyses in result)


@pytest.mark.parametrize("word", [7, None, b"walk", ["walk"]])
@pytest.mark.parametrize("method", ["analyze", "is_known"])
def test_a_word_must_be_a_string(morph, method, word):
    with pytest.raises(TypeError, match="A word must be a string"):
        getattr(morph, method)(word)


def test_surrogates(morph):
    # A lone surrogate is U+FFFD
    assert morph.analyze("walk\udc80") == morph.analyze("walk\ufffd")
    assert morph.lemmatize(["walk\udc80", "WA\udcffLK"]) == ["walk\ufffd", "wa\ufffdlk"]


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


@pytest.mark.parametrize("word", ["walks", "Qzxw", "blorfed", "covid-related"])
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
        assert clone.forms() == analysis.forms()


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
    assert Analyzer(path).__reduce__()[1] == (str(path), False)
    # The dictionary of the package is kept without its path: another environment takes its own
    assert Analyzer().__reduce__()[1] == (None, False)
    assert pickle.loads(pickle.dumps(Analyzer(verify=True))).path == morph.path
    # A pickle with the path of the dictionary of the package loads as before
    assert enmorph._enmorph._analyzer(morph.path).path == morph.path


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
        "context",
        "paradigms",
        "word_forms",
        "checksum",
    }
    assert info["source"] == "Wiktionary"
    assert info["license"] == "CC BY-SA 4.0"
    assert info["snapshot"].endswith(".jsonl.xz") and len(info["sha256"]) == 64
    assert info["ud_release"] == "r2.19"
    assert info["treebanks"] == {"UD_English-EWT": "CC BY-SA 4.0"}
    assert info["word_forms"] > 1_000_000 and 0 <= info["checksum"] < 2**32
    # The paradigm model learned from this snapshot and the training part of EWT
    paradigms = info["paradigms"]
    assert (paradigms["snapshot"], paradigms["sha256"]) == (info["snapshot"], info["sha256"])
    assert list(paradigms["treebanks"]) == ["en_ewt-ud-train.conllu"]
    assert len(paradigms["treebanks"]["en_ewt-ud-train.conllu"]) == 64
    assert 900_000 < paradigms["words"] < info["word_forms"]
    # The context model learned from EWT and the open genres of GUM
    assert info["context"]["ud_release"] == "r2.19"
    assert list(info["context"]["treebanks"]) == ["UD_English-EWT", "UD_English-GUM"]
    assert info["context"]["treebanks"]["UD_English-GUM"].startswith("CC BY 4.0")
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
    # The dictionary has the models: their data are those of the description
    assert set(info) == {"sha256", "context", "paradigms", "word_forms", "checksum"}
    assert info["paradigms"] == info["context"] == {}
    models = {"context", "paradigms", "word_forms", "checksum"}
    assert set(described(b"not json").dictionary_info) == models
    meta = b'{"paradigms": {"snapshot": 1, "sha256": "x", "treebanks": {"a": 1}, "words": true}}'
    assert described(meta).dictionary_info["paradigms"] == {"sha256": "x"}
    meta = b'{"context": {"release": "r", "treebanks": {"a": 1}}}'
    assert described(meta).dictionary_info["context"] == {"ud_release": "r"}
    assert described(b'{"context": []}').dictionary_info["context"] == {}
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


def test_verify_without_messages(morph, tmp_path, capfd):
    # verify rejects a damaged automaton with ValueError, without the message of a panic
    data = morph.path.read_bytes()
    for at, flip in itertools.product(range(22, 30), (0x08, 0x10)):
        path = tmp_path / f"crafted-{at}-{flip}.dict"
        path.write_bytes(crafted(data, at, flip))
        with contextlib.suppress(ValueError):
            Analyzer(path, verify=True)
    assert "panicked" not in capfd.readouterr().err


def test_verify(morph, tmp_path):
    assert Analyzer(verify=True).analyze("geese")[0].lemma == "goose"
    # A crafted automaton with a right checksum loads; verify rejects it
    data = morph.path.read_bytes()
    for at, flip in itertools.product(range(22, 80), (0x08, 0x10, 0x40)):
        path = tmp_path / f"crafted-{at}-{flip}.dict"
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
    # The rejected file is closed: Windows deletes no open file
    damaged = path.read_bytes()
    path.unlink()
    with pytest.raises(TypeError):
        Analyzer(morph.path, True)
    # Pickle keeps the check: a file replaced by a crafted one is rejected
    good = tmp_path / "good.dict"
    good.write_bytes(data)
    verified = pickle.dumps(Analyzer(good, verify=True))
    unverified = pickle.dumps(Analyzer(good))
    # The last dictionary keeps its file open, and Windows writes and deletes no open file
    Analyzer()
    good.write_bytes(damaged)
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


def test_analyzers_share_the_dictionary_of_a_file(morph, tmp_path):
    path = Path(shutil.copy(morph.path, tmp_path))
    analyzer = Analyzer(path)
    # The file no longer opens: the analyzers have the dictionary that the process has loaded
    path.chmod(0)
    assert Analyzer(path).lemmatize(["geese"]) == ["goose"]
    assert Analyzer(tmp_path / ".." / tmp_path.name / path.name, verify=True).is_known("geese")
    own = Analyzer(path, words={"glog": ("blog", "VERB")})
    assert own.lemmatize(["glogged"]) == ["glog"]
    # The last dictionary stays without analyzers until another is taken
    del analyzer, own
    assert Analyzer(path).is_known("geese")
    Analyzer()
    if sys.platform != "win32" and os.geteuid():
        with pytest.raises(PermissionError):
            Analyzer(path)
    path.chmod(0o600)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows replaces no open file")
def test_a_replaced_file_is_loaded_anew(morph, tmp_path):
    path = Path(shutil.copy(morph.path, tmp_path))
    old = Analyzer(path)
    stat = path.stat()
    new = tmp_path / "new.dict"
    new.write_bytes(bytes(stat.st_size))
    os.utime(new, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    new.replace(path)
    with pytest.raises(ValueError, match="signature"):
        Analyzer(path)
    assert old.lemmatize(["geese"]) == ["goose"]


@pytest.mark.skipif(os.name == "nt", reason="Windows writes no open file")
def test_a_file_written_again_is_loaded_anew(morph, tmp_path):
    # The last dictionary stays loaded without analyzers, but the file is not that one any more
    path = Path(shutil.copy(morph.path, tmp_path))
    assert Analyzer(path).is_known("geese")
    path.write_bytes(bytes(path.stat().st_size))
    os.utime(path, (0, 0))
    with pytest.raises(ValueError, match="signature"):
        Analyzer(path)


def test_a_copy_of_an_analyzer_is_the_analyzer(morph):
    assert copy.copy(morph) is morph
    assert copy.deepcopy([morph])[0] is morph


def rounds(least):
    """Numbers of the rounds of a test with forks: `least` of them or, without the GIL, two seconds,
    as only a few forks of a hundred then meet a busy lock"""
    free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    end = time.monotonic() + (2 if free_threaded else 0)
    for number in itertools.count():
        if number >= least and time.monotonic() > end:
            break
        yield number


@pytest.fixture
def short_turns():
    """Threads take turns often, so a fork falls on any place where a thread lets others run"""
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-4)
    yield
    sys.setswitchinterval(interval)


def fork(check):
    """The process of a fork that exits with 0 if `check` returns a true value"""
    if (pid := os.fork()) == 0:
        try:
            os._exit(0 if check() else 1)
        finally:
            os._exit(2)
    return pid


def exit_codes(pids):
    """The exit codes of forked processes, None for a process that hangs"""
    deadline = time.monotonic() + 30
    codes = []
    for pid in pids:
        while (status := os.waitpid(pid, os.WNOHANG))[0] == 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        if status[0] == 0:
            os.kill(pid, 9)
            os.waitpid(pid, 0)
        codes.append(os.waitstatus_to_exitcode(status[1]) if status[0] else None)
    return codes


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_fork_while_building_the_models(morph, tmp_path):
    # A process forked while another thread builds the models of an analyzer builds them itself
    # with that analyzer: a busy cell would leave it waiting for a thread it has not
    path = shutil.copy(morph.path, tmp_path)
    stop = threading.Event()
    ready = threading.Event()
    shared = []

    def build():
        for number in itertools.count():
            if stop.is_set():
                break
            # A file of another time is another file: its models are built anew
            os.utime(path, (number, number))
            analyzer = Analyzer(path)
            shared[:] = [analyzer]
            ready.set()
            analyzer.analyze_sentence(["They", "fish"])
            analyzer.analyze("blorfed")

    def check():
        analyzer = shared[0]
        return (
            len(analyzer.analyze_sentence(["They", "fish"])) == 2
            and analyzer.analyze("blorfed")[0].source == "guess"
        )

    thread = threading.Thread(target=build)
    thread.start()
    ready.wait()
    try:
        for _ in range(20):
            time.sleep(0.013)
            assert exit_codes([fork(check)]) == [0]
    finally:
        stop.set()
        thread.join()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("words", [None, {"glog": ("blog", "VERB")}])
@pytest.mark.parametrize("pickled", [False, True])
def test_fork_while_threads_take_an_analyzer(morph, tmp_path, words, pickled):
    # A process forked while other threads take an analyzer does not wait for their locks
    path = shutil.copy(morph.path, tmp_path)
    analyzer = Analyzer(path, words=words)
    data = pickle.dumps(analyzer)
    stop = threading.Event()

    def take():
        return pickle.loads(data) if pickled else Analyzer(path, words=words)

    def work():
        while not stop.is_set():
            take()

    threads = [threading.Thread(target=work) for _ in range(8)]
    for thread in threads:
        thread.start()
    try:
        for _ in rounds(10):
            assert exit_codes([fork(lambda: take().path == analyzer.path)]) == [0]
    finally:
        stop.set()
        for thread in threads:
            thread.join()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.parametrize("words", [None, {"glog": ("blog", "VERB")}])
@pytest.mark.usefixtures("short_turns")
def test_fork_while_a_thread_pickles_for_the_first_time(morph, tmp_path, words):
    # What pickle keeps in an analyzer and in its dictionary is made once
    path = shutil.copy(morph.path, tmp_path)
    shared = []

    def save(analyzer):
        return pickle.dumps(analyzer.analyze("geese")[0]) + pickle.dumps(analyzer)

    def work():
        analyzer = Analyzer(path, words=words)
        shared[:] = [analyzer]
        return save(analyzer)

    for number in rounds(20):
        # A file of another time is another dictionary
        os.utime(path, (number, number))
        shared.clear()
        thread = threading.Thread(target=work)
        thread.start()
        children = []
        while thread.is_alive():
            children.append(fork(lambda: all(map(save, shared)) and work()))
        assert set(exit_codes(children)) <= {0}


FORK_AT_FIRST_USE = """
import os, pathlib, pickle, sys, threading, time  # pathlib: a first import itself locks
import anyseg, enmorph

data = sys.stdin.buffer.read()
path = os.path.join(os.path.dirname(enmorph.__file__), "data", "en.dict")
# Unpickling makes the first analyzer of the process
analyzer = None if sys.argv[1] == "unpickle" else enmorph.Analyzer(path)
documents = [anyseg.Segmenter("en").segment("The cat sleeps.") for _ in range(51)]

def unpickle():
    assert pickle.loads(data).lemma == "goose"

def annotate():
    analyzer.annotate(documents.pop())

def save():
    assert str(pickle.loads(pickle.dumps(analyzer)).path) == path

work = globals()[sys.argv[1]]
sys.setswitchinterval(1e-6)
thread = threading.Thread(target=work)
thread.start()
children = []
while thread.is_alive() and len(children) < 50:
    pid = os.fork()
    if pid == 0:
        work()
        os._exit(0)
    children.append(pid)
failed = 0
deadline = time.monotonic() + 10
while children and time.monotonic() < deadline:
    for child in children[:]:
        pid, status = os.waitpid(child, os.WNOHANG)
        if pid:
            children.remove(child)
            failed += status != 0
    time.sleep(0.001)
for pid in children:
    os.kill(pid, 9)
sys.exit(f"{len(children)} hang, {failed} fail" if children or failed else 0)
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
@pytest.mark.parametrize("work", ["unpickle", "annotate", "save"])
def test_fork_while_a_thread_works_for_the_first_time(morph, work):
    # What is made once in a process is made in a new process each time
    data = pickle.dumps(morph.analyze("geese")[0])
    command = [sys.executable, "-W", "ignore", "-c", FORK_AT_FIRST_USE, work]
    for _ in range(5):
        subprocess.run(command, input=data, check=True)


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


def first(morph, word, pos):
    return next(a for a in morph.analyze(word) if a.pos == pos)


def test_unknown_words_are_guessed(morph):
    analyses = morph.analyze("blorfed")
    assert {analysis.source for analysis in analyses} == {"guess"}
    assert abs(sum(analysis.prob for analysis in analyses) - 1) < 1e-6
    first = analyses[0]
    assert (first.lemma, first.pos, first.feats["VerbForm"]) == ("blorf", "VERB", "Part")
    assert first.inflect(VerbForm="Ger") == "blorfing"
    assert {form.source for form in first.forms()} == {"guess"}
    assert morph.analyze("blorfs")[0].inflect(Number="Sing") == "blorf"
    assert morph.lemmatize(["glorpiest", "qzxw"]) == ["glorpy", "qzxw"]
    # A verb with many forms of one spelling outweighs a noun of one form
    assert morph.lemmatize(["skarned", "blorfing"]) == ["skarn", "blorf"]
    assert not morph.is_known("blorfed")
    # A capital makes a name
    assert [analysis.source for analysis in morph.analyze("Blorfed")] == ["rule"]


def test_words_with_a_hyphen_are_guessed_by_their_last_part(morph):
    members = morph.analyze("ex-members")[0]
    assert (members.lemma, members.pos, members.feats) == ("ex-member", "NOUN", {"Number": "Plur"})
    assert members.inflect(Number="Sing") == "ex-member"
    # A compound with a participle is an adjective first, with no other forms
    related = morph.analyze("covid-related")
    assert [(analysis.lemma, analysis.pos) for analysis in related[:2]] == [
        ("covid-related", "ADJ"),
        ("covid-relate", "VERB"),
    ]
    assert [form.word for form in related[0].forms()] == ["covid-related"]
    assert related[0].inflect(Degree="Pos") == "covid-related"
    assert morph.analyze("re-blorfed")[0].pos == "VERB"
    # The present participle too
    assert morph.analyze("money-saving")[0].pos == "ADJ"
    # A guessed word takes the forms in use: no other spellings or old forms of its table
    assert "dayz" in [form.word for form in morph.analyze("days")[0].forms()]
    assert [form.word for form in morph.analyze("three-days")[0].forms()] == [
        "three-day",
        "three-days",
    ]
    assert "retacheth" not in [form.word for form in morph.analyze("retach")[0].forms()]
    # A name after the hyphen makes an adjective or a name, a decade a noun
    assert [(analysis.lemma, analysis.pos) for analysis in morph.analyze("anti-American")] == [
        ("anti-American", "ADJ"),
        ("anti-American", "PROPN"),
    ]
    assert [(analysis.lemma, analysis.pos) for analysis in morph.analyze("mid-1980s")] == [
        ("mid-1980s", "NOUN")
    ]
    # A plural with its share among the analyses of the last part: Paris is rarely of pari
    assert morph.analyze("pro-Paris")[0].pos == "ADJ"
    indians = morph.analyze("non-Indians")[0]
    assert (indians.lemma, indians.pos, indians.feats) == (
        "non-Indian",
        "PROPN",
        {"Number": "Plur"},
    )


def without_section(data: bytes, number: int) -> bytes:
    """A dictionary file with its section `number` empty: after the header of 16 bytes every
    section is its length in 8 bytes and its data to a multiple of 8, the checksum is of them all"""
    bounds, at = [], 16
    while at < len(data):
        end = at + 8 + (int.from_bytes(data[at : at + 8], "little") + 7) // 8 * 8
        bounds.append((at, end))
        at = end
    start, end = bounds[number]
    body = data[16:start] + bytes(8) + data[end:]
    return data[:12] + zlib.crc32(body).to_bytes(4, "little") + body


def test_a_dictionary_without_the_paradigm_model_guesses_by_endings(morph, tmp_path):
    # The weights of the paradigm model are the section before the last one
    path = tmp_path / "plain.dict"
    path.write_bytes(without_section(morph.path.read_bytes(), -2))
    plain = Analyzer(path, verify=True)
    assert "paradigms" not in plain.dictionary_info
    assert [(analysis.lemma, analysis.pos) for analysis in plain.analyze("blorfs")] == [
        ("blorf", "NOUN"),
        ("blorf", "VERB"),
    ]
    assert plain.analyze("geese") == morph.analyze("geese")


def test_forms_of_a_lexeme(morph):
    geese = morph.analyze("geese")[0]
    forms = geese.forms()
    assert [(form.word, form.feats) for form in forms][:2] == [
        ("goose", {"Number": "Sing"}),
        ("geese", {"Number": "Plur"}),
    ]
    assert all(form.lemma == "goose" and form.pos == "NOUN" for form in forms)
    assert all(form.prob == 1.0 and form.source == "dictionary" for form in forms)
    # An analysis equals its form: the probability takes no part in the comparison
    assert geese in forms
    assert [form.word for form in first(morph, "good", "ADJ").forms()][:3] == [
        "good",
        "better",
        "best",
    ]
    assert [form.word for form in morph.analyze("I")[0].forms()] == ["i", "me"]
    assert all(form.lemma == "I" for form in morph.analyze("me")[0].forms())


def test_forms_of_a_verb_go_in_the_order_of_the_paradigm(morph):
    forms = first(morph, "walks", "VERB").forms()
    assert [(form.word, form.feats.get("VerbForm")) for form in forms][:5] == [
        ("walk", "Inf"),
        ("walking", "Ger"),
        ("walking", "Part"),
        ("walked", "Part"),
        ("walked", "Part"),
    ]
    main = [form for form in forms if form.word in {"walk", "walks", "walking", "walked"}]
    assert forms[: len(main)] == main
    order = {"Inf": 0, "Ger": 1, "Part": 2, "Fin": 3}
    places = [order[form.feats["VerbForm"]] for form in main]
    assert places == sorted(places)
    assert main[-1].feats == {"Mood": "Imp", "VerbForm": "Fin"}


def test_an_analysis_of_a_rule_is_its_only_form(morph):
    name = morph.analyze("Qzxw")[0]
    assert name.forms() == [name]
    assert name.forms()[0].prob == 1.0
    assert name.inflect(Number="Sing") == "Qzxw"
    # A nominal without a gender agrees with any
    assert name.inflect(Gender="Fem") == "Qzxw"
    with pytest.raises(FormNotFoundError, match="'Qzxw' has no form Number=Plur"):
        name.inflect(Number="Plur")


@pytest.mark.parametrize(
    ("word", "pos", "feats", "form"),
    [
        ("walk", "VERB", {"Tense": "Past"}, "walked"),
        ("walks", "VERB", {"Tense": "Past"}, "walked"),
        ("walks", "NOUN", {"Number": "Sing"}, "walk"),
        ("walk", "VERB", {"VerbForm": "Ger"}, "walking"),
        ("went", "VERB", {"Tense": "Pres"}, "goes"),
        ("went", "VERB", {"VerbForm": "Part", "Tense": "Past"}, "gone"),
        ("geese", "NOUN", {"Number": "Sing"}, "goose"),
        ("children", "NOUN", {"Number": "Sing"}, "child"),
        ("good", "ADJ", {"Degree": "Cmp"}, "better"),
        ("good", "ADJ", {"Degree": "Sup"}, "best"),
        ("I", "PRON", {"Case": "Acc"}, "me"),
        ("him", "PRON", {"Case": "Nom"}, "he"),
        ("are", "AUX", {"Number": "Sing", "Person": "3"}, "is"),
        ("bear", "VERB", {"VerbForm": "Part", "Tense": "Past"}, "born"),
        ("stick", "VERB", {"Tense": "Past"}, "stuck"),
        ("ring", "VERB", {"Tense": "Past"}, "rang"),
        ("ring", "VERB", {"VerbForm": "Part", "Tense": "Past"}, "rung"),
        ("consist", "VERB", {"Tense": "Past"}, "consisted"),
        ("clothes", "NOUN", {"Number": "Plur"}, "clothes"),
        ("bear", "VERB", {"Tense": "Past"}, "bore"),
        ("spit", "VERB", {"Tense": "Past"}, "spat"),
        ("bless", "VERB", {"Tense": "Past"}, "blessed"),
        ("media", "NOUN", {"Number": "Plur"}, "media"),
        ("thousand", "NOUN", {"Number": "Plur"}, "thousands"),
        ("can", "VERB", {"Person": "3"}, "cans"),
    ],
)
def test_inflect(morph, word, pos, feats, form):
    assert first(morph, word, pos).inflect(**feats) == form


def test_inflect_keeps_the_other_features(morph):
    walks = first(morph, "walks", "VERB")
    assert walks.inflect() == "walks"
    assert walks.inflect(Person="1") == "walk"
    be = first(morph, "be", "AUX")
    assert be.inflect(Mood="Ind", Number="Sing", Person="1", Tense="Pres") == "am"
    assert be.inflect(Tense="Past", Number="Plur") == "were"
    assert first(morph, "is", "AUX").inflect(Tense="Past") == "was"
    # Of the forms with the same features the closest in spelling to the analysis
    assert first(morph, "travelled", "VERB").inflect(VerbForm="Ger") == "travelling"
    assert first(morph, "traveled", "VERB").inflect(VerbForm="Ger") == "traveling"
    # A contraction gives a contraction
    assert first(morph, "'m", "AUX").inflect(Person="3") == "'s"


def test_contractions_and_misspellings_are_variants(morph):
    forms = [form.word for form in first(morph, "be", "AUX").forms()]
    full = max(forms.index(word) for word in ["am", "are", "is", "was", "were"])
    assert full < min(forms.index(word) for word in ["m", "'m", "'re", "'s", "ai"])


@pytest.mark.parametrize(
    ("lemma", "form"),
    [
        ("beautiful", "beautifuller"),
        ("excellent", "excellenter"),
        ("important", "importanter"),
        ("special", "specialer"),
        ("dangerous", "dangerouser"),
    ],
)
def test_old_forms_alone_are_no_forms_of_a_word_in_use(morph, lemma, form):
    analysis = first(morph, lemma, "ADJ")
    assert form in [other.word for other in analysis.forms()]
    with pytest.raises(FormNotFoundError, match=rf"'{lemma}' has no form Degree=Cmp$"):
        analysis.inflect(Degree="Cmp")


def test_inflect_errors(morph):
    geese = morph.analyze("geese")[0]
    with pytest.raises(FormNotFoundError, match="'geese' has no form Tense=Past") as error:
        geese.inflect(Tense="Past")
    assert isinstance(error.value, LookupError)
    assert issubclass(enmorph.FormNotFoundError, LookupError)
    with pytest.raises(FormNotFoundError, match=r"'geese' has no form Number=Sing\|Tense=Past$"):
        geese.inflect(Tense="Past", Number="Sing")
    with pytest.raises(
        ValueError, match=r"Unknown value of the feature Number: Dual; .*Plur, Ptan"
    ):
        geese.inflect(Number="Dual")
    with pytest.raises(ValueError, match=r"Unknown UD feature Animacy; the dictionary has Abbr, "):
        geese.inflect(Animacy="Anim")
    with pytest.raises(ValueError, match="Unknown value of the feature Case: Nom,Acc"):
        geese.inflect(Case="Nom,Acc")
    with pytest.raises(TypeError, match="Number must be a string, not int"):
        geese.inflect(Number=1)


def test_an_analysis_of_another_dictionary_has_no_forms():
    lost = enmorph._enmorph._analysis("goosez", "goose", "NOUN", "Number=Plur", 1.0, "dictionary")
    assert lost.forms() == []
    with pytest.raises(FormNotFoundError, match="has no lexeme of 'goosez'"):
        lost.inflect(Number="Sing")
    # Nor has an analysis whose tag the dictionary has not
    other = enmorph._enmorph._analysis("geese", "goose", "NOUN", "Number=Dual", 1.0, "dictionary")
    assert other.forms() == []
    # Without an analyzer the dictionary of the package is taken
    found = enmorph._enmorph._analysis("geese", "goose", "NOUN", "Number=Plur", 1.0, "dictionary")
    assert found.inflect(Number="Sing") == "goose"


def test_pickle_keeps_the_analyzer(morph):
    analyses = morph.analyze("geese") + morph.analyze("walks")
    restored = pickle.loads(pickle.dumps(analyses))
    assert restored == analyses
    assert [form.word for form in restored[0].forms()][:2] == ["goose", "geese"]
    assert restored[1].inflect(Tense="Past") == "walked"
    # Analyses unpickled one by one share the analyzer of the package
    singles = [pickle.loads(pickle.dumps(analysis)) for analysis in analyses]
    assert singles == analyses
    assert singles[0].inflect(Number="Sing") == "goose"
    # The dictionary of the package is kept without its path: another environment takes its own
    assert analyses[0].__reduce__()[1][6].__reduce__()[1] == (None, False)
    assert Analyzer(morph.path, verify=True).analyze("geese")[0].__reduce__()[1][6].__reduce__()[
        1
    ] == (None, False)


def test_pickled_analyses_keep_their_tables(morph):
    analysis = first(morph, "travelled", "VERB")
    forms = analysis.forms()
    assert all(pickle.loads(pickle.dumps(form)).forms() == forms for form in forms)
    # A pickle without the table, or with the table of another dictionary, finds it on first use
    state = analysis.__reduce__()[1]
    fields, other = (*state[:6], morph), state[7] ^ (1 << 32)
    for restored in [fields, (*fields, other)]:
        analysis = enmorph._enmorph._analysis(*restored)
        assert analysis.inflect(VerbForm="Ger") == "travelling"
        assert analysis.forms() == forms
        # ... and pickle keeps it once found
        assert pickle.loads(pickle.dumps(analysis)).__reduce__()[1][7] == state[7]
    # Until then pickle keeps none
    assert enmorph._enmorph._analysis(*fields).__reduce__()[1][7] is None
    rule = morph.analyze("Qzxw")[0]
    assert pickle.loads(pickle.dumps(rule)).inflect(Number="Sing") == "Qzxw"


def test_pickle_takes_the_analyzer_of_a_file(morph, tmp_path):
    path = tmp_path / "en.dict"
    path.write_bytes(morph.path.read_bytes())
    own = Analyzer(path)
    analyses = own.analyze_many(["geese", "walks", "children"] * 100)
    data = pickle.dumps(analyses)
    # A list keeps the analyzer once, and its path as a string
    assert data.count(str(path).encode()) == 1
    assert b"pathlib" not in data
    restored = pickle.loads(data)
    assert restored == analyses
    assert restored[0][0].__reduce__()[1][6].__reduce__()[1] == (str(path), False)
    assert restored[0][0].inflect(Number="Sing") == "goose"
    # Another pickle takes the same analyzer while its analyses live
    again = pickle.loads(pickle.dumps(own.analyze("walks")[0]))
    assert again.__reduce__()[1][6] is restored[0][0].__reduce__()[1][6]
    # A verified analyzer is restored verified
    verified = pickle.loads(pickle.dumps(Analyzer(path, verify=True).analyze("geese")[0]))
    assert verified.__reduce__()[1][6].__reduce__()[1] == (str(path), True)
    # The analyses of a file that is gone come with the dictionary of the package
    gone = tmp_path / "gone.dict"
    gone.write_bytes(morph.path.read_bytes())
    data = pickle.dumps(Analyzer(gone).analyze_many(["geese"]))
    gc.collect()
    Analyzer()
    gone.unlink()
    restored = pickle.loads(data)[0][0]
    assert restored.__reduce__()[1][6].__reduce__()[1] == (None, False)
    assert restored.inflect(Number="Sing") == "goose"
    # And so do those of a file that no longer loads
    damaged = tmp_path / "damaged.dict"
    damaged.write_bytes(morph.path.read_bytes())
    data = pickle.dumps(Analyzer(damaged).analyze_many(["geese"]))
    gc.collect()
    Analyzer()
    damaged.write_bytes(b"not a dictionary, long enough to have a header")
    assert pickle.loads(data)[0][0].inflect(Number="Sing") == "goose"


def test_inflection_from_threads(morph):
    analyses = morph.analyze_many(["walks", "geese", "travelled"] * 100)
    expected = [[form.word for form in words[0].forms()] for words in analyses]

    def work(words):
        return [[form.word for form in analyses[0].forms()] for analyses in words]

    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(work, [analyses] * 8))
        # Analyses made in a thread inflect in another
        made = list(pool.map(morph.analyze, ["geese"] * 8))
    assert all(result == expected for result in results)
    assert {analyses[0].inflect(Number="Sing") for analyses in made} == {"goose"}


def test_analyses_of_many_analyzers_in_a_thread(morph):
    # A thread keeps the handles of a few analyzers: the analyses of more still have their own
    analyzers = [Analyzer() for _ in range(6)]
    analyses = [analyzer.analyze("geese")[0] for analyzer in analyzers]
    assert [analysis.inflect(Number="Sing") for analysis in analyses] == ["goose"] * 6
    del analyzers
    assert analyses[0].forms()[0].word == "goose"


def words_of(analysis):
    return [form.word for form in analysis.forms()]


def test_own_words(morph):
    own = Analyzer(words={"glog": ("blog", "VERB"), "zouse": ("mouse", "NOUN")})
    analysis = own.analyze("glogged")[0]
    assert (analysis.lemma, analysis.pos, analysis.source) == ("glog", "VERB", "dictionary")
    assert analysis.inflect(VerbForm="Ger") == "glogging"
    assert "glogs" in words_of(analysis)
    # The stem of the sample is its own: zouse like mouse is zice
    assert own.lemmatize(["glogs", "the", "zice"]) == ["glog", "the", "zouse"]
    assert own.is_known("GLOGGED")
    # Another analyzer does not have them
    assert morph.analyze("glogged")[0].source == "guess"


def test_own_words_of_a_pair_or_several_parts_of_speech():
    # A pair as a list, as JSON gives it, and two parts of speech of the sample
    own = Analyzer(words={"glog": ["blog", "VERB"], "zcold": ("cold", "ADJ,NOUN")})
    assert own.analyze("glogs")[0].lemma == "glog"
    assert {analysis.pos for analysis in own.analyze("zcold")} == {"ADJ", "NOUN"}
    assert own.analyze("zcolder")[0].feats == {"Degree": "Cmp"}
    # An empty part of speech is none
    own = Analyzer(words={"zqship": ("situationship", "")})
    assert own.analyze("zqships")[0].lemma == "zqship"


def test_the_case_of_a_sample_chooses_its_lexemes():
    # boomer is a noun, Boomer a noun and a name
    own = Analyzer(words={"zqboomer": "boomer"})
    assert [(a.lemma, a.pos) for a in own.analyze("zqboomers")] == [("zqboomer", "NOUN")]
    own = Analyzer(words={"zqboomer": ("Boomer", "PROPN"), "zorkland": "England"})
    assert own.analyze("zqboomer")[0].lemma == "Zqboomer"
    assert own.analyze("zorkland")[0].lemma == "Zorkland"


def test_an_own_word_keeps_its_case():
    # A capital inside the word stays in the lemma, in every case of the form
    own = Analyzer(words={"GitHub": ("London", "PROPN"), "iPhone": ("dog", "NOUN")})
    for word, lemma in [("GitHub", "GitHub"), ("github", "GitHub"), ("IPHONES", "iPhone")]:
        assert own.analyze(word)[0].lemma == lemma, word
    assert {analysis.lemma for analysis in own.analyze("iPhone")[0].forms()} == {"iPhone"}
    # A sample with lexemes in several cases gives one analysis
    openai = Analyzer(words={"OpenAI": ("NASA", "PROPN")}).analyze("OpenAI")
    assert (openai[0].lemma, openai[0].feats) == ("OpenAI", {"Number": "Sing"})
    assert openai[0].prob > 0.99
    # An own word that the dictionary has in its case adds nothing
    ipados = Analyzer(words={"iPadOS": ("London", "PROPN")}).analyze("iPadOS")
    assert [(analysis.lemma, analysis.prob) for analysis in ipados] == [("iPadOS", 1.0)]


def test_own_word_as_a_sample_of_another():
    own = Analyzer(words={"glog": ("blog", "VERB"), "zlog": "glog"})
    assert own.analyze("zlogged")[0].lemma == "zlog"


def test_many_own_words_are_added_at_once():
    # Every second word takes the word before it as its sample
    words, word = {"glog": ("blog", "VERB")}, "glog"
    for number in range(2000):
        sample = word if number % 2 else "glog"
        word = "zq" + "".join(chr(ord("a") + int(digit)) for digit in f"{number:04d}") + "log"
        words[word] = sample
    start = time.perf_counter()
    own = Analyzer(words=words)
    assert time.perf_counter() - start < 3
    assert own.analyze(word + "ged")[0].lemma == word


def test_own_words_take_no_old_forms_and_keep_other_words(morph):
    own = Analyzer(words={"zqlearn": ("learn", "VERB")})
    assert "learneth" in words_of(morph.analyze("learn")[0])
    assert "zqlearneth" not in words_of(own.analyze("zqlearn")[0])
    assert not own.is_known("zqlearneth")
    for word in ("learned", "geese", "travelled"):
        assert own.analyze(word) == morph.analyze(word)
        assert words_of(own.analyze(word)[0]) == words_of(morph.analyze(word)[0])
    # Old forms of another start (ywalked, holp) and abbreviations (wan) are not the sample's
    own = Analyzer(
        words={"zqwalk": ("walk", "VERB"), "zqhelp": ("help", "VERB"), "zqwant": ("want", "VERB")}
    )
    assert own.lemmatize(["zqwalked", "zqhelps"]) == ["zqwalk", "zqhelp"]
    assert set(words_of(own.analyze("zqwant")[0])) == {
        "zqwant",
        "zqwanting",
        "zqwanted",
        "zqwants",
    }


OWN_WORDS_PICKLE = """
import pickle, sys
data = sys.stdin.buffer.read()
own, analyses = pickle.loads(data)
again, _ = pickle.loads(data)
print(own is again, [[form.word for form in analysis.forms()] for analysis in analyses])
"""


def test_pickle_keeps_own_words():
    # An unpickled analysis of an own word has its forms, not those of its sample
    own = Analyzer(words={"zouse": ("mouse", "NOUN"), "glog": ("blog", "VERB")})
    analyses = [own.analyze("zice")[0], own.analyze("glogged")[0]]
    forms = [words_of(analysis) for analysis in analyses]
    assert forms[0] == ["zouse", "zice", "zouses"]
    restored = pickle.loads(pickle.dumps(analyses))
    assert [words_of(analysis) for analysis in restored] == forms
    assert words_of(pickle.loads(pickle.dumps(analyses[1]))) == forms[1]
    assert pickle.loads(pickle.dumps(own)) is own
    # Pickle keeps the words as text, the dictionary of the package without its path
    text = own.__reduce__()[1][2]
    assert text == "zouse\tmouse\tNOUN\nglog\tblog\tVERB\n"
    assert enmorph._enmorph._analyzer(own.path, False, text) is own
    assert analyses[0].__reduce__()[1][6].__reduce__()[1] == (None, False, text)
    # A part of speech is kept without the spaces around it
    pair = Analyzer(words={"zround": ("round", " ADJ, NOUN")})
    assert pair.__reduce__()[1][2] == "zround\tround\tADJ,NOUN\n"
    assert pickle.loads(pickle.dumps(pair)) is pair
    assert pickle.loads(pickle.dumps(pair.analyze("zrounds"))) == pair.analyze("zrounds")
    # A new process makes the analyzer once, for the analyzer and the analyses of every pickle
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", OWN_WORDS_PICKLE],
        input=pickle.dumps((own, analyses)),
        capture_output=True,
        check=True,
        timeout=60,
    )
    assert result.stdout.decode().strip() == f"True {forms}"


def test_pickle_keeps_own_words_of_a_file(morph, tmp_path):
    path = tmp_path / "en.dict"
    path.write_bytes(morph.path.read_bytes())
    own = Analyzer(path, words={"glog": ("blog", "VERB")}, verify=True)
    assert pickle.loads(pickle.dumps(own)) is own
    data = pickle.dumps(own.analyze_many(["glogged"]))
    assert pickle.loads(data)[0][0].__reduce__()[1][6].__reduce__()[1][:2] == (str(path), True)
    # The words of a file that is gone come with the dictionary of the package
    del own
    gc.collect()
    Analyzer()
    path.unlink()
    restored = pickle.loads(data)[0][0]
    assert restored.__reduce__()[1][6].__reduce__()[1][:2] == (None, False)
    assert restored.inflect(VerbForm="Ger") == "glogging"


@pytest.mark.parametrize(
    ("words", "error", "message"),
    [
        ({"glog": "qzxw"}, ValueError, "is not in the dictionary"),
        ({"glog": "blog"}, ValueError, "lexemes of several parts of speech"),
        ({"glog": ("blog", "INTJ")}, ValueError, "has no lexemes of INTJ"),
        ({"glog": ("blog", "VERB,INTJ")}, ValueError, "has no lexemes of INTJ"),
        ({"glog": ("blog", "VERB,")}, ValueError, "have an empty one"),
        ({"glog": ("mouse", "NOUN")}, ValueError, 'needs the ending "ouse"'),
        ({"g log": ("blog", "VERB")}, ValueError, "a space"),
        ({"glog": ("blog", "NOUN", "VERB")}, TypeError, "words must map"),
        ({"glog": 1}, TypeError, "words must map"),
        ({1: "blog"}, TypeError, "words must map"),
        ("glog\tblog\n", TypeError, "words must map"),
        (["glog"], TypeError, "words must map"),
    ],
)
def test_wrong_own_words(words, error, message):
    with pytest.raises(error, match=message):
        Analyzer(words=words)


def test_analyze_sentence(morph):
    sentence = morph.analyze_sentence(["I", "can", "fish"])
    assert [(analyses[0].lemma, analyses[0].pos) for analyses in sentence] == [
        ("I", "PRON"),
        ("can", "AUX"),
        ("fish", "VERB"),
    ]
    # The analyses of analyze in the order of the model, with their shares in the sentence
    for word, analyses in zip(["I", "can", "fish"], sentence, strict=True):
        key = lambda analysis: (analysis.lemma, analysis.pos, sorted(analysis.feats.items()))  # noqa: E731
        assert sorted(map(key, analyses)) == sorted(map(key, morph.analyze(word)))
        assert abs(sum(analysis.prob for analysis in analyses) - 1) < 1e-9
    # Analyses that differ only in the lemma share the probability of their tag by analyze
    dog = morph.analyze_sentence(["dog"])[0]
    alike = [
        analysis
        for analysis in dog
        if (analysis.pos, analysis.feats) == (dog[0].pos, dog[0].feats)
    ]
    assert [analysis.lemma for analysis in alike][:2] == ["dog", "Dog"]
    assert alike[0].prob > 0.9 > 0.1 > alike[1].prob
    assert morph.analyze_sentence(iter(("fish",)))[0][0].pos in {"NOUN", "VERB"}
    assert morph.analyze_sentence([]) == []
    # The first word starts the sentence
    sentence = morph.analyze_sentence(['"', "May", "I", "go", "?"])
    assert (sentence[1][0].lemma, sentence[1][0].pos) == ("may", "AUX")


@pytest.mark.parametrize(
    "sentence, at, lemma",
    [
        ("He came to his senses .", 4, "sense"),
        ("The facts prove it .", 2, "prove"),
        ("He erred twice .", 1, "err"),
        ("Mr Smith left .", 0, "Mr"),
        ("See part iii of the act .", 2, "iii"),
        ("Clause ( e ) applies .", 2, "e"),
        ("Vitamin E is good .", 1, "E"),
    ],
)
def test_lemmas_in_use_in_a_sentence(morph, sentence, at, lemma):
    assert morph.analyze_sentence(sentence.split())[at][0].lemma == lemma


def test_analyze_sentence_by_the_words_around(morph):
    # The same word gets another part of speech in another sentence
    first = lambda words, at: morph.analyze_sentence(words)[at][0].pos  # noqa: E731
    assert first(["I", "like", "fish"], 1) == "VERB"
    assert first(["It", "looks", "like", "rain"], 2) == "ADP"
    assert first(["The", "book", "is", "here"], 1) == "NOUN"
    assert first(["Please", "book", "a", "room"], 1) == "VERB"


def test_analyze_sentence_by_the_neighbors(morph):
    # The analyses that the chosen analyses of the neighbors rule out are left out
    sentence = morph.analyze_sentence(["It", "'s", "been", "a", "while", "."])
    assert {(analysis.lemma, analysis.pos) for analysis in sentence[1]} == {("have", "AUX")}
    assert morph.analyze_sentence(["I", "'d", "seen", "it"])[1][0].lemma == "have"
    assert morph.analyze_sentence(["I", "'d", "see", "it"])[1][0].lemma == "would"
    had = morph.analyze_sentence(["He", "'d", "been", "there", "before", "."])[1]
    assert {analysis.lemma for analysis in had} == {"have"}
    # Also where the model chose the analysis that fits
    for adjective in ["happy", "appalled"]:
        was = morph.analyze_sentence(["I", "was", adjective, "."])[1]
        assert {(analysis.lemma, analysis.feats["Person"]) for analysis in was} == {("be", "1")}
        assert abs(sum(analysis.prob for analysis in was) - 1) < 1e-9


def test_analyze_sentence_in_capitals(morph):
    # The capitals of a sentence all in capitals are not signs of names
    words = ["PLEASE", "LET", "US", "KNOW", "IF", "YOU", "WANT", "TO", "COME", "TO", "THE"]
    words += ["PARTY", "WITH", "US", "."]
    us = morph.analyze_sentence(words)[-2][0]
    assert (us.lemma, us.pos) == ("we", "PRON")
    assert morph.analyze_sentence(["WITH", "US", "."])[1][0].pos == "PROPN"


def test_long_sentence_in_context(morph):
    # A sentence longer than a part of the model: every word has its analyses
    words = ["the", "cat", "sees", "the", "dog", "and"] * 100 + ["runs"]
    sentence = morph.analyze_sentence(words)
    assert len(sentence) == len(words)
    assert [analyses[0].pos for analyses in sentence[:6]] == [
        "DET",
        "NOUN",
        "VERB",
        "DET",
        "NOUN",
        "CCONJ",
    ]
    assert sentence[-1][0].pos == "VERB"


def test_model_as_trained(morph):
    # Sentences of EWT dev with the probabilities of the quantized model of the training: the
    # analyzer computes the input of the model and its layers as the training does. The model does
    # not read `Abbr`
    sentences: dict[int, dict[int, tuple[str, list]]] = {}
    lines = (ROOT / "data" / "en-context-check.tsv").read_text(encoding="utf-8").splitlines()
    for line in lines:
        sentence, word, form, *fields = line.split("\t")
        found = sentences.setdefault(int(sentence), {}).setdefault(int(word), (form, []))[1]
        if fields:
            pos, lemma, feats, source, prob = fields
            found.append(((pos, lemma, feats, source), float(prob)))
    assert len(sentences) >= 20
    for words in sentences.values():
        forms = [form for form, _ in words.values()]
        analyses = morph.analyze_sentence(forms)
        for (form, expected), found in zip(words.values(), analyses, strict=True):
            if not expected:
                # The model does not see the analysis of a word that nothing analyzes
                assert [(a.pos, a.source) for a in found] == [("X", "rule")], form
                continue
            tags = [
                "|".join(f"{k}={v}" for k, v in sorted(a.feats.items()) if k != "Abbr") or "_"
                for a in found
            ]
            given = sorted(
                ((a.pos, a.lemma, tag, a.source), a.prob)
                for a, tag in zip(found, tags, strict=True)
            )
            assert [key for key, _ in given] == [key for key, _ in sorted(expected)], form
            for (_, prob), (_, wanted) in zip(given, sorted(expected), strict=True):
                assert abs(prob - wanted) < 1e-4, form


def test_a_dictionary_without_the_context_model(morph, tmp_path):
    # The weights of the context model are the last section of the file
    path = tmp_path / "plain.dict"
    path.write_bytes(without_section(morph.path.read_bytes(), -1))
    plain = Analyzer(path, verify=True)
    assert "context" not in plain.dictionary_info
    for words in [["I", "can", "fish"], []]:
        with pytest.raises(ValueError, match="no context model"):
            plain.analyze_sentence(words)
    assert plain.analyze("fish") == morph.analyze("fish")


def test_analyze_sentence_from_threads(morph):
    words = ["They", "can", "fish", "here", "."]
    expected = morph.analyze_sentence(words)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: morph.analyze_sentence(words), range(64)))
    assert all(result == expected for result in results)
