"""The examples of every documentation page and of the docstrings of the extension module give the
shown results"""

import ast
import contextlib
import doctest
import io
import re
import textwrap
from pathlib import Path

import pytest

from enmorph import _enmorph

DOCS = Path(__file__).parents[1] / "docs"
PAGES = sorted(DOCS.rglob("*.md"))
EXAMPLES = re.compile(
    r'=== "Code"\n\n    ``` python\n(.*?)    ```\n\n=== "Result"\n\n    ```\n(.*?)    ```', re.S
)


def run(code: str, namespace: dict) -> str:
    """What an example prints: the value of an expression as the interactive interpreter shows it"""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        for node in ast.parse(code).body:
            if isinstance(node, ast.Expr):
                value = eval(compile(ast.Expression(node.value), "<example>", "eval"), namespace)
                if value is not None:
                    print(repr(value))
            else:
                exec(compile(ast.Module([node], []), "<example>", "exec"), namespace)
    return output.getvalue()


@pytest.mark.parametrize("page", PAGES, ids=[str(page.relative_to(DOCS)) for page in PAGES])
def test_examples(page):
    namespace: dict = {}
    for code, result in EXAMPLES.findall(page.read_text(encoding="utf-8")):
        code, result = textwrap.dedent(code), textwrap.dedent(result)
        # Long results are wrapped on the page
        assert re.sub(r"\s+", "", run(code, namespace)) == re.sub(r"\s+", "", result), code


def test_pages_have_examples():
    assert any(EXAMPLES.search(page.read_text(encoding="utf-8")) for page in PAGES)


def docstrings():
    for name in ["Analysis", "Analyzer"]:
        cls = getattr(_enmorph, name)
        yield pytest.param(name, cls.__doc__, id=name)
        for attribute, value in vars(cls).items():
            if not attribute.startswith("_") and value.__doc__:
                yield pytest.param(name, value.__doc__, id=f"{name}.{attribute}")


@pytest.mark.parametrize(("name", "text"), list(docstrings()))
def test_docstring_examples(name, text):
    test = doctest.DocTestParser().get_doctest(text, {}, name, None, 0)
    runner = doctest.DocTestRunner(optionflags=doctest.NORMALIZE_WHITESPACE)
    output = io.StringIO()
    runner.run(test, out=output.write)
    assert runner.summarize(verbose=False).failed == 0, output.getvalue()
