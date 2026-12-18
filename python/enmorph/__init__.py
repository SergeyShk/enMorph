# English morphological analyzer (enMorph)
#
# Copyright (C) 2026
# Author: Sergey Shkarin <kouki.sergey@gmail.com>
# URL: <https://github.com/SergeyShk/enMorph>

from ._enmorph import Analysis, Analyzer, FormNotFoundError, __version__

# typing takes longer to import than the package: the types are imported on first use
TYPE_CHECKING = False
if TYPE_CHECKING:
    from ._types import DictionaryInfo as DictionaryInfo, ParadigmsInfo as ParadigmsInfo
else:

    def __getattr__(name: str) -> object:
        if name in ("DictionaryInfo", "ParadigmsInfo"):
            from . import _types

            return getattr(_types, name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__description__ = """Fast English morphological analyzer written in Rust with a Python API.
Requires Python 3.11 or newer"""
__author__ = "Sergey Shkarin"
__author_email__ = "kouki.sergey@gmail.com"

__all__ = [
    "Analysis",
    "Analyzer",
    "DictionaryInfo",
    "FormNotFoundError",
    "ParadigmsInfo",
    "__version__",
]
