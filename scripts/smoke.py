"""
Check of the installed package before publishing: analysis, lemmas, inflection, unknown and own
words, pickle, the dictionary, the analysis in context and of a document and the enmorph command

Run as `python scripts/smoke.py [version]`; from the `scripts` directory the package is the installed
one, not the sources of the repository.
"""

import pickle
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import enmorph
from enmorph import Analyzer

morph = Analyzer()
analysis = morph.analyze("Geese")[0]
assert (analysis.word, analysis.lemma, analysis.pos) == ("geese", "goose", "NOUN"), analysis
assert analysis.feats == {"Number": "Plur"}, analysis
assert morph.is_known("children")
assert morph.lemmatize(["Went", "qzxw", "Sept."]) == ["go", "qzxw", "September"]
assert pickle.loads(pickle.dumps(analysis)) == analysis
assert pickle.loads(pickle.dumps(analysis)).inflect(Number="Sing") == "goose"
assert pickle.loads(pickle.dumps(morph)).analyze("geese") == morph.analyze("geese")
assert morph.dictionary_info["source"] == "Wiktionary", morph.dictionary_info
# The dictionary has the paradigm model of unknown words
assert morph.dictionary_info["paradigms"]["words"] > 0, morph.dictionary_info
guess = morph.analyze("glorpiest")[0]
assert (guess.lemma, guess.source, guess.inflect(Degree="Cmp")) == ("glorpy", "guess", "glorpier")
own = Analyzer(words={"doomspend": ("spend", "VERB")}).analyze("doomspent")[0]
assert pickle.loads(pickle.dumps(own)).inflect(VerbForm="Ger") == "doomspending"
# The context model chooses by the words around
assert morph.dictionary_info["context"]["ud_release"], morph.dictionary_info
for words, pos in [
    (["Please", "book", "a", "room"], "VERB"),
    (["The", "book", "is", "here"], "NOUN"),
]:
    sentence = morph.analyze_sentence(words)
    assert sentence[1][0].pos == pos, (words, sentence[1])


class Word:
    def __init__(self, index):
        self.index = index


class Token:
    def __init__(self, *indices):
        self.words = [Word(index) for index in indices]


class Document:
    """The interface of anyseg.Document that annotate uses: anySeg is not a dependency"""

    def __init__(self):
        self.multiword_tokens = [Token(0, 1), Token(2, 3)]

    def column(self, name):
        return ["it", "'s", "Bush", "'s", "dog"]

    def set_columns(self, **columns):
        self.columns = columns


document = morph.annotate(Document())
assert document.columns["lemma"] == ["it", "be", "Bush", "'s", "dog"], document.columns
assert "site-packages" in enmorph.__file__, enmorph.__file__
# In Python without the GIL importing the module must not enable the GIL again
if sysconfig.get_config_var("Py_GIL_DISABLED"):
    assert not sys._is_gil_enabled()
# The command: as a module and as the console script next to the interpreter
result = subprocess.run(
    [sys.executable, "-m", "enmorph", "-f", "conllu"],
    input="I don't know\n",
    capture_output=True,
    encoding="utf-8",
    check=True,
)
assert "2\tdo\tdo\tAUX" in result.stdout, result
script = shutil.which("enmorph", path=str(Path(sys.executable).parent))
assert script is not None, Path(sys.executable).parent
result = subprocess.run([script, "-V"], capture_output=True, encoding="utf-8", check=True)
assert result.stdout == f"enmorph {enmorph.__version__}\n", result
if len(sys.argv) > 1:
    assert enmorph.__version__ == sys.argv[1], (enmorph.__version__, sys.argv[1])
print(f"enmorph {enmorph.__version__}: {morph.path}")
