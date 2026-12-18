"""
Check of the installed package before publishing: analysis, lemmas, inflection, unknown and own
words, pickle and the dictionary

Run as `python scripts/smoke.py [version]`; from the `scripts` directory the package is the installed
one, not the sources of the repository.
"""

import pickle
import sys
import sysconfig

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
assert "site-packages" in enmorph.__file__, enmorph.__file__
# In Python without the GIL importing the module must not enable the GIL again
if sysconfig.get_config_var("Py_GIL_DISABLED"):
    assert not sys._is_gil_enabled()
if len(sys.argv) > 1:
    assert enmorph.__version__ == sys.argv[1], (enmorph.__version__, sys.argv[1])
print(f"enmorph {enmorph.__version__}: {morph.path}")
