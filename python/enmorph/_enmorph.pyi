from collections.abc import Iterable, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Literal, Protocol, TypeVar, final

from ._types import DictionaryInfo

__all__ = ["Analysis", "Analyzer", "FormNotFoundError", "__version__"]

__version__: str

class FormNotFoundError(LookupError):
    """The lexeme has no form with the requested features"""

@final
class Analysis:
    """Analysis of a word form"""

    @property
    def word(self) -> str:
        """The word form as the dictionary spells it, in lower case; for a rule, the token in its case"""

    @property
    def lemma(self) -> str:
        """The lemma in the case of its entry"""

    @property
    def pos(self) -> str:
        """The part of speech of Universal Dependencies"""

    @property
    def feats(self) -> dict[str, str]:
        """The Universal Dependencies features"""

    @property
    def prob(self) -> float:
        """Share of the analysis among the analyses of the word"""

    @property
    def source(self) -> Literal["dictionary", "rule", "guess"]:
        """Where the analysis comes from: "dictionary", "rule" or "guess\""""

    def forms(self) -> list[Analysis]:
        """Forms of the lexeme"""

    def inflect(self, **feats: str) -> str:
        """The form with the given features"""

    def __copy__(self) -> Analysis: ...
    def __deepcopy__(self, _memo: object) -> Analysis: ...

def _analysis(
    word: str,
    lemma: str,
    pos: str,
    feats: str,
    prob: float,
    source: str,
    analyzer: Analyzer | None = None,
    entry: int | None = None,
) -> Analysis:
    """Restores an analysis from pickle"""

def _analyzer(
    path: str | PathLike[str] | None, verify: bool = False, words: str | None = None
) -> Analyzer:
    """Restores an analyzer from pickle"""

def _analyses_analyzer(
    path: str | PathLike[str] | None = None, verify: bool = False, words: str | None = None
) -> Analyzer:
    """Restores the analyzer of analyses from pickle"""

def _main(args: list[str]) -> int:
    """The enmorph command with the arguments: its exit code"""

class _Word(Protocol):
    @property
    def index(self) -> int: ...

class _Token(Protocol):
    @property
    def words(self) -> Iterable[_Word]: ...

class _Document(Protocol):
    # An anyseg.Document or an object with the same interface; sentences may be absent
    def column(self, name: Literal["form"], /) -> Iterable[str]: ...
    @property
    def multiword_tokens(self) -> Iterable[_Token]: ...
    def set_columns(
        self,
        *,
        lemma: list[str],
        upos: list[str],
        feats: list[str | None],
    ) -> object: ...

_D = TypeVar("_D", bound=_Document)

@final
class Analyzer:
    """Morphological analyzer of English"""

    def __new__(
        cls,
        path: str | PathLike[str] | None = None,
        *,
        verify: bool = False,
        words: Mapping[str, str | Sequence[str]] | None = None,
    ) -> Analyzer: ...
    @property
    def path(self) -> Path:
        """Path to the dictionary file"""

    @property
    def dictionary_info(self) -> DictionaryInfo:
        """Description of the dictionary"""

    def analyze(self, word: str) -> list[Analysis]:
        """Analyses of a word form"""

    def analyze_many(self, words: Iterable[str]) -> list[list[Analysis]]:
        """Analyses of a list of word forms"""

    def lemmatize(self, words: Iterable[str]) -> list[str]:
        """Lemmas of a list of word forms"""

    def analyze_sentence(self, words: Iterable[str]) -> list[list[Analysis]]:
        """Analyses of the words of a sentence in context"""

    def annotate(self, document: _D, *, context: bool = True) -> _D:
        """Analysis of a document of the anySeg segmenter"""

    def is_known(self, word: str) -> bool:
        """Whether the dictionary has the word form"""

    def __copy__(self) -> Analyzer: ...
    def __deepcopy__(self, _memo: object) -> Analyzer: ...
