# Contributing

Bug reports, ideas and pull requests are welcome.

## Reporting a bug or proposing an idea

Open an [issue](https://github.com/SergeyShk/enMorph/issues/new/choose) using a template. A bug report needs the word forms or the code that reproduce it, the expected and actual result, and the versions of enMorph, Python and the OS. An idea needs the task you are solving and why the current features are not enough.

## Development environment

The project uses [uv](https://docs.astral.sh/uv/) for dependencies, [maturin](https://www.maturin.rs/) to build the Rust module and [ruff](https://docs.astral.sh/ruff/) for linting and formatting. Python 3.11 or newer and [Rust](https://www.rust-lang.org/tools/install) 1.88 or newer are required.

```bash
git clone https://github.com/SergeyShk/enMorph.git
cd enMorph

make deps                   # create the environment, install all dependencies and build the Rust module
make dictionary             # build the dictionary from the snapshot of Wiktionary and the counts of the treebank
uv run pre-commit install   # hooks: linters on commit, tests on push
```

The Rust module is built when the package is installed into the environment; `uv run` rebuilds it when the files of `crates/` or `Cargo.toml` change. The dictionary `python/enmorph/data/en.dict` is not in git: `make dictionary` downloads the snapshot of the English entries of Wiktionary (a dataset on Hugging Face, checked by SHA-256) and turns it into a table with `scripts/export_wiktionary.py`, takes the counts of analyses from the training part of UD English EWT with `scripts/export_ud.py` (a pinned commit, checked by SHA-256) and builds the file with `crates/enmorph-build`, which adds the weights of the paradigm model of unknown words `data/en-paradigms.bin` and of the context model `data/en-context.bin`. The full list of commands is in `make help`.

The paradigm model, which chooses the analyses of an unknown lowercase word among the forms of the dictionary words with its endings, is trained by `scripts/train_paradigms.py` (`uv run --with-editable . scripts/train_paradigms.py`, a few minutes on the CPU) on the words of the dictionary itself, weighted by how often the lowercase words of the training part of the treebank that the dictionary has not have their tags (`--treebanks`, the files that `scripts/export_ud.py` downloads to `target/ud/raw`): it writes `data/en-paradigms.bin`. A change of the dictionary words, tables or counts needs a new model: the dictionary is built without it (three arguments of `enmorph-build`), the model is trained with that dictionary, and the dictionary is built with the model. A model trained again replaces the one of the repository only when it chooses better on held-out lexemes and on the unknown words of the development parts of the treebanks.

The context model, which orders the analyses of a word by the words of its sentence, is trained by `scripts/train_context.py` (`uv run --with-editable . scripts/train_context.py`, a few minutes on the CPU) on the training parts of UD English EWT and of the genres of UD English GUM with open texts (pinned commits, checked by SHA-256): it writes `data/en-context.bin` and `data/en-context-check.tsv`, the analyses of sentences of EWT dev that a test compares with the analyzer; with `--check-only` it writes only the second file, by the weights of the repository, after a change of the dictionary that keeps its tags. A change of the analyses of the dictionary (new parts of speech or features, other candidates) needs a new model: the builder refuses a dictionary with tags the model was not trained with, so the dictionary is built with the paradigm model and without the context model (`-` in its place), the model is trained with it, and the dictionary is built with both models.

## Checks

Before submitting a pull request, these must pass:

```bash
make lint        # ruff check --fix, ruff format (code and Python in Markdown), mypy, stubtest, cargo fmt, cargo clippy, cargo doc
make test-cov    # pytest with docstring examples (doctest) and the coverage threshold, cargo test
make docs-build  # mkdocs build --strict, if the documentation changed
```

The licenses of the Rust crates built into the module are in `THIRD-PARTY-NOTICES.txt` and go into the wheels; after a change of `Cargo.lock` the file is written again with `uv run python scripts/notices.py`, otherwise `test_third_party_notices` fails.

CI runs the same on Python 3.11-3.15 and the free-threaded 3.14t and 3.15t (Linux) and on Windows and macOS for one Python version, and checks the build on the minimum Rust version 1.88. When raising the minimum Rust version, change it in `rust-version` in `Cargo.toml`, in the `msrv` job of `ci.yml` and on the installation pages of the documentation and in the README.

## What a pull request is expected to contain

- **One topic per pull request.** Unrelated changes go separately.
- **Tests.** New code is covered by tests: Rust code by the tests in `crates/`, the Python API by the tests in `tests/`, Python coverage stays at 90% or higher.
- **Documentation.** A change of the API comes with its page in `docs/`. Examples in docstrings and the documentation show the actual output.
- **Compatibility.** Changes to the Python API, the analyses or the dictionary format come with an explanation in the pull request description: it goes into the release notes. A change of the dictionary format raises its version in `crates/enmorph/src/format.rs`.
- **Style.** Python code is formatted with ruff and its types are checked with mypy; Rust code is formatted with rustfmt and passes clippy without warnings (`make format`, `make lint`). Docstrings are in English in the project format (`Description`, `Arguments`, `Returns`, `Raises`, `Example`). Comments do not repeat what the code says.
- **Commits.** Messages in English, imperative mood: "Add ...", "Fix ...", "Remove ...".

The pull request description answers two questions: what was done and why. If it closes an issue, mention its number.

## Repository layout

- `crates/enmorph/` - the analyzer core in Rust: the dictionary format, the builder (feature `build`) and the analysis; published on crates.io.
- `crates/enmorph-dict-en/` - the crate with the dictionary for `enmorph` (feature `bundled`): the file is not in git, `build.rs` takes `python/enmorph/data/en.dict`, and without it builds an empty dictionary only with `ENMORPH_EMPTY_DICTIONARY=1` from `.cargo/config.toml`; published on crates.io.
- `crates/enmorph-build/` - the builder of the dictionary from the table of the export and the counts of the treebank, not published.
- `crates/enmorph-py/` - the Python module `enmorph._enmorph` built with PyO3, not published separately.
- `python/enmorph/` - the Python package.
- `tests/` - tests of the Python package; `tests/test_docs.py` runs the examples of the documentation and compares its signatures, properties and options with the code.
- `docs/` - MkDocs (Material) documentation, `mkdocs.yml` - its navigation.
- `data/` - the table of closed classes (determiners, pronouns, prepositions, conjunctions, auxiliaries) after UD English EWT, the weights of the paradigm model of unknown words and of the context model, and the analyses of sentences that check the context model.
- `scripts/` - `wiktionary_snapshot.py` makes the snapshot of Wiktionary, `export_wiktionary.py` and `export_ud.py` export it and the counts of the treebank, `conventions.py` holds the conventions of the dictionary, `train_paradigms.py` trains the paradigm model (`data/en-paradigms.bin`), `train_context.py` the context model (`data/en-context.bin`), `figures.py` draws the figures of the documentation (`docs/img`), `compare.py` compares enMorph with other tools for the Comparison page (`uv run --with-editable . scripts/compare.py target/compare --chart docs/img/speed.svg`, the versions of the other packages pinned in `compare.py.lock`), `smoke.py` checks the installed package before publishing, `notices.py` writes the licenses of the crates.
- `.github/workflows/` - CI (`ci.yml`), publishing (`publish.yml`), documentation (`docs.yml`).

The sdist is made of the files tracked by git (`sdist-generator = "git"`), so that `maturin build --locked` works on it with all the members of the workspace in place. It can only be made inside a git checkout: `uv build` and `python -m build` fail on an unpacked source archive, while `pip install` and `maturin build` of the sdist work anywhere.

The version lives in `pyproject.toml` and `Cargo.toml`, changed together with the pin of `enmorph-dict-en` in `crates/enmorph/Cargo.toml`; `tests/test_package.py` checks that they match. Releases are made through GitHub Releases, changes are described in the release notes, there is no separate CHANGELOG file.
