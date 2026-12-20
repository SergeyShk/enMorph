import pickle
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import anyseg
import pytest
from anyseg import Segmenter

from enmorph import Analyzer


@pytest.fixture(scope="module")
def morph():
    return Analyzer()


@pytest.fixture(scope="module")
def segmenter():
    return Segmenter("en")


def columns(document):
    return [(word.form, word.lemma, word.upos) for word in document.words]


def test_annotate(morph, segmenter):
    document = segmenter.segment("I don't know, it's Bush's dog.\n\nThey're here.")
    assert morph.annotate(document) is document
    assert columns(document) == [
        ("I", "I", "PRON"),
        ("do", "do", "AUX"),
        ("n't", "not", "PART"),
        ("know", "know", "VERB"),
        (",", ",", "PUNCT"),
        ("it", "it", "PRON"),
        ("'s", "be", "AUX"),
        ("Bush", "Bush", "PROPN"),
        ("'s", "'s", "PART"),
        ("dog", "dog", "NOUN"),
        (".", ".", "PUNCT"),
        ("They", "they", "PRON"),
        ("'re", "be", "AUX"),
        ("here", "here", "ADV"),
        (".", ".", "PUNCT"),
    ]
    feats = document.column("feats")
    assert feats[2] == "Polarity=Neg"
    # A word without features has none
    assert feats[4] is None
    assert "2-3\tdon't\t_" in document.to_conllu()


def test_words_of_a_token(morph, segmenter):
    # The words of a multiword token have the analyses that fit the token
    for text, expected in [
        ("Let's go.", [("Let", "let", "VERB"), ("'s", "we", "PRON")]),
        ("There's time.", [("There", "there", "PRON"), ("'s", "be", "VERB")]),
        ("That's it.", [("That", "that", "PRON"), ("'s", "be", "AUX")]),
        ("Someone's cat.", [("Someone", "someone", "PRON"), ("'s", "'s", "PART")]),
        ("James' cat.", [("James", "James", "PROPN"), ("'", "'s", "PART")]),
        ("Youre late.", [("You", "you", "PRON"), ("re", "be", "AUX")]),
    ]:
        document = morph.annotate(segmenter.segment(text))
        assert columns(document)[:2] == expected, text
    # A perfect after the token: `'s` is `has`
    for text, at in [("There's been a mistake.", 1), ("The weather's been bad.", 2)]:
        document = morph.annotate(segmenter.segment(text))
        assert columns(document)[at] == ("'s", "have", "AUX"), text


def test_start_of_a_sentence(morph, segmenter):
    # A capital at the start of a sentence says nothing of the case of the lemma
    document = morph.annotate(segmenter.segment('"May I go?" Glass breaks.'))
    lemmas = document.column("lemma")
    assert lemmas[1] == "may"
    assert lemmas[lemmas.index("go") + 3] == "glass"
    assert morph.analyze("May")[0].lemma == "May"


def test_unknown_words(morph, segmenter):
    document = morph.annotate(segmenter.segment("qzxw"))
    assert columns(document) == [("qzxw", "qzxw", "X")]
    assert document.column("feats") == [None]


def test_tabs_and_line_breaks_in_tokens(morph):
    document = anyseg.Document.from_tokens("a\tb x\r\ny", [0, 4], [3, 8])
    morph.annotate(document)
    assert document.column("lemma") == ["a b", "x y"]
    assert document.column("upos") == ["X", "X"]
    # The lemma is the form that anySeg writes in CoNLL-U
    assert "\tx y\tx y\t" in document.to_conllu()


def test_replaces_columns(morph, segmenter):
    document = segmenter.segment("Mice.")
    document.set_columns(lemma=["x", "y"], upos=["X", "X"], feats=["A=B", "A=B"])
    morph.annotate(document)
    assert columns(document) == [("Mice", "mouse", "NOUN"), (".", ".", "PUNCT")]
    assert document.column("feats") == ["Number=Plur", None]
    # A document read from CoNLL-U keeps its other columns
    parsed = anyseg.read_conllu("1\tMice\tx\tX\tNNS\t_\t0\troot\t_\tSpaceAfter=No\n\n")[0]
    morph.annotate(parsed)
    assert (
        "1\tMice\tmouse\tNOUN\tNNS\tNumber=Plur\t0\troot\t_\tSpaceAfter=No" in parsed.to_conllu()
    )


def test_empty_and_long_documents(morph, segmenter):
    document = segmenter.segment("")
    morph.annotate(document)
    assert document.column("lemma") == []
    # More words than a chunk without the GIL, with multiword tokens across the chunks
    document = segmenter.segment(" ".join(["I don't see the mice."] * 3000))
    morph.annotate(document)
    lemmas = document.column("lemma")
    assert len(lemmas) == 21_000
    assert lemmas[:7] == ["I", "do", "not", "see", "the", "mouse", "."]
    assert lemmas[-7:] == lemmas[:7]


def test_pickle_and_threads(morph, segmenter):
    text = "It's Bush's dog. They don't know."
    expected = columns(morph.annotate(segmenter.segment(text)))
    restored = pickle.loads(pickle.dumps(morph))
    assert columns(restored.annotate(segmenter.segment(text))) == expected
    with ThreadPoolExecutor(8) as pool:
        results = pool.map(lambda _: columns(morph.annotate(segmenter.segment(text))), range(64))
        assert all(result == expected for result in results)


@dataclass
class Word:
    index: object


@dataclass
class Token:
    words: list


@dataclass
class Document:
    """A document with the interface of anyseg.Document that annotate uses"""

    forms: list
    multiword_tokens: list = field(default_factory=list)
    columns: dict = field(default_factory=dict)

    def column(self, name, /):
        assert name == "form"
        return self.forms

    def set_columns(self, **columns):
        self.columns = columns


@dataclass
class Sentence:
    words: list


@dataclass
class SentencesDocument(Document):
    """A document with sentences"""

    sentences: list = field(default_factory=list)


def test_long_sentence(morph):
    # A sentence longer than a chunk is analyzed whole: a capital inside it is no start
    forms = ["the", "mice", "are", "here"] * 3000
    forms[8192] = "May"
    document = Document(forms)
    morph.annotate(document, context=False)
    first = [morph.analyze(form)[0] for form in forms]
    assert document.columns["upos"] == [analysis.pos for analysis in first]
    assert document.columns["lemma"] == [analysis.lemma for analysis in first]
    assert document.columns["lemma"][8192] == "May"
    # In context as analyze_sentence
    morph.annotate(document)
    first = [analyses[0] for analyses in morph.analyze_sentence(forms)]
    assert document.columns["upos"] == [analysis.pos for analysis in first]
    assert document.columns["lemma"] == [analysis.lemma for analysis in first]


@pytest.mark.parametrize("context", [True, False])
def test_document_sentences(morph, context):
    forms = ["They", "know", "May", "is", "late"]
    document = SentencesDocument(
        forms,
        sentences=[Sentence([Word(i) for i in range(2)]), Sentence([Word(2), Word(3), Word(4)])],
    )
    morph.annotate(document, context=context)
    first, second = Document(forms[:2]), Document(forms[2:])
    morph.annotate(first, context=context)
    morph.annotate(second, context=context)
    assert document.columns == {
        name: first.columns[name] + second.columns[name] for name in first.columns
    }
    # Without sentences the document is one sentence; a sentence without words starts none
    whole = Document(forms)
    morph.annotate(whole, context=context)
    if not context:
        assert document.columns["lemma"][2] == "may"
        assert whole.columns["lemma"][2] == "May"
    document = SentencesDocument(forms, sentences=[Sentence([Word(0)]), Sentence([])])
    morph.annotate(document, context=context)
    assert document.columns == whole.columns
    for sentences in [
        [Sentence([Word(1)]), Sentence([Word(0)])],
        [Sentence([Word(0)]), Sentence([Word(0)])],
        [Sentence([Word(5)])],
        [Sentence([Word(-1)])],
    ]:
        with pytest.raises(ValueError, match="first words of the sentences"):
            morph.annotate(SentencesDocument(forms, sentences=sentences))
    with pytest.raises(TypeError, match="sentence has words, and a word has index: no words"):
        morph.annotate(SentencesDocument(forms, sentences=[Word(0)]))


def test_document_protocol(morph):
    document = Document(["do", "n't", "go"], [Token([Word(0), Word(1)])])
    morph.annotate(document)
    assert document.columns == {
        "lemma": ["do", "not", "go"],
        "upos": ["AUX", "PART", "VERB"],
        "feats": ["Mood=Imp|VerbForm=Fin", "Polarity=Neg", "VerbForm=Inf"],
    }
    # Without context the first analysis of the dictionary
    morph.annotate(document, context=False)
    assert document.columns["feats"][0] == "Mood=Ind|Number=Sing|Person=1|Tense=Pres|VerbForm=Fin"
    # A token without words gives none
    document = Document(["mice"], [Token([])])
    morph.annotate(document)
    assert document.columns["lemma"] == ["mouse"]


@pytest.mark.parametrize(
    "tokens",
    [
        [Token([Word(0), Word(2)])],
        [Token([Word(1), Word(0)])],
        [Token([Word(2), Word(3)])],
        [Token([Word(-1), Word(0)])],
        [Token([Word(0), Word(1)]), Token([Word(1), Word(2)])],
        [Token([Word(1), Word(2)]), Token([Word(0)])],
        [Token([Word(2**70), Word(2**70 + 1)])],
        [Token([Word(-(2**70)), Word(0)])],
    ],
)
def test_multiword_tokens_in_order(morph, tokens):
    document = Document(["do", "n't", "go"], tokens)
    with pytest.raises(ValueError, match="consecutive words of the document in order"):
        morph.annotate(document)
    assert document.columns == {}


def test_document_types(morph):
    with pytest.raises(TypeError, match="item 1 is int"):
        morph.annotate(Document(["go", 1]))
    with pytest.raises(TypeError, match="index of a word must be an integer, not str"):
        morph.annotate(Document(["do", "n't"], [Token([Word("0"), Word(1)])]))
    with pytest.raises(TypeError, match="collection of words"):
        morph.annotate(Document("go"))
    # Not a document, a token or a word
    for document in ["I don't know.", None]:
        with pytest.raises(TypeError, match=r"Expected an anyseg.Document .*, not (str|NoneType)"):
            morph.annotate(document)
    with pytest.raises(TypeError, match="a word has index: no index, not int"):
        morph.annotate(Document(["do", "n't"], [Token([0, 1])]))
    with pytest.raises(TypeError, match="a word has index: no words, not str"):
        morph.annotate(Document(["do", "n't"], ["don't"]))

    # A mistake inside a property of the document is the cause
    class Broken:
        def column(self, name, /):
            return ["go"]

        @property
        def multiword_tokens(self):
            return self.tokens

        def set_columns(self, **columns):
            pass

    with pytest.raises(TypeError, match=r"Expected an anyseg\.Document") as error:
        morph.annotate(Broken())
    assert isinstance(error.value.__cause__, AttributeError)
    assert "tokens" in str(error.value.__cause__)


def test_context(morph, segmenter, tmp_path):
    # The analysis in context chooses by the words around, as analyze_sentence
    text = "Please book a room. The book is here."
    document = morph.annotate(segmenter.segment(text))
    assert document.column("upos")[1] == "VERB"
    assert document.column("upos")[6] == "NOUN"
    words = [word.form for word in document.words]
    sentence = morph.analyze_sentence(words[:5]) + morph.analyze_sentence(words[5:])
    assert document.column("lemma") == [analyses[0].lemma for analyses in sentence]
    plain = morph.annotate(segmenter.segment(text), context=False)
    assert plain.column("upos")[1] == morph.analyze("book")[0].pos
    # A dictionary without the context model: only without context
    data = morph.path.read_bytes()
    at = 16
    while (end := at + 8 + (int.from_bytes(data[at : at + 8], "little") + 7) // 8 * 8) < len(data):
        at = end
    body = data[16:at] + bytes(8)
    path = tmp_path / "plain.dict"
    path.write_bytes(data[:12] + zlib.crc32(body).to_bytes(4, "little") + body)
    without = Analyzer(path)
    with pytest.raises(ValueError, match="annotate with context=False"):
        without.annotate(segmenter.segment(text))
    assert columns(without.annotate(segmenter.segment(text), context=False)) == columns(plain)
