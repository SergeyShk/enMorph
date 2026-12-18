import importlib
import importlib.metadata
import re
import shutil
import subprocess
import sys
import sysconfig
import tomllib
import zipfile
from pathlib import Path

import pytest

import enmorph

ROOT = Path(__file__).parents[1]


def test_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", enmorph.__version__)
    assert enmorph.__version__ != "0.0.0"


def test_metadata():
    assert "morphological analyzer" in enmorph.__description__
    assert "__version__" in enmorph.__all__
    assert enmorph.__all__ == sorted(enmorph.__all__)
    # The type of the description of a dictionary is imported on first use
    assert enmorph.DictionaryInfo.__required_keys__ == {"word_forms", "checksum"}
    assert enmorph.ParadigmsInfo.__required_keys__ == set()
    with pytest.raises(AttributeError, match="has no attribute 'Analyse'"):
        enmorph.Analyse  # noqa: B018


def test_dictionary_licenses_match():
    root, crate = (
        ROOT / "LICENSE-DICTIONARY.txt",
        ROOT / "crates/enmorph-dict-en/LICENSE-DICTIONARY.txt",
    )
    assert root.read_bytes() == crate.read_bytes()


def test_version_matches_metadata():
    # The version comes from the extension module, without slow importlib.metadata on import
    assert enmorph.__version__ == importlib.metadata.version("enmorph")


def test_crate_version():
    with (ROOT / "Cargo.toml").open("rb") as file:
        crate = tomllib.load(file)["workspace"]["package"]["version"]
    with (ROOT / "pyproject.toml").open("rb") as file:
        package = tomllib.load(file)["project"]["version"]
    assert crate == re.sub(r"\.dev(\d+)$", r"-dev.\1", package)
    # The dictionary format changes with the core: enmorph requires the dictionary of its version
    with (ROOT / "crates" / "enmorph" / "Cargo.toml").open("rb") as file:
        dictionary = tomllib.load(file)["dependencies"]["enmorph-dict-en"]["version"]
    assert dictionary == f"={crate}"


def test_extension():
    extension = importlib.import_module("enmorph._enmorph")
    assert Path(extension.__file__).parent == Path(enmorph.__file__).parent


def test_package_data():
    package = Path(enmorph.__file__).parent
    assert (package / "py.typed").is_file()
    assert (package / "data" / "en.dict").is_file()


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv builds the wheel")
def test_wheel_contents(tmp_path):
    subprocess.run(
        [
            "uv",
            "build",
            "--wheel",
            "--python",
            sys.executable,
            "--out-dir",
            str(tmp_path),
            str(ROOT),
        ],
        capture_output=True,
        check=True,
    )
    (wheel,) = tmp_path.glob("*.whl")
    assert ("-abi3-" in wheel.name) != bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    assert {"enmorph/py.typed", "enmorph/data/en.dict"} <= names
    modules = [
        name for name in names if re.fullmatch(r"enmorph/_enmorph(\.[\w-]+)?\.(so|pyd)", name)
    ]
    assert len(modules) == 1
    assert all(name.startswith(("enmorph/", "enmorph-")) for name in names)
    licenses = {name.rsplit("/", 1)[1] for name in names if "/licenses/" in name}
    assert licenses == {"LICENSE.txt", "LICENSE-DICTIONARY.txt", "THIRD-PARTY-NOTICES.txt"}


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo reads the crates")
def test_third_party_notices(tmp_path):
    # The licenses of the crates of the module follow Cargo.lock: after a change run python scripts/notices.py
    path = tmp_path / "notices.txt"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "notices.py"), str(path)],
        capture_output=True,
        check=True,
    )
    expected = (ROOT / "THIRD-PARTY-NOTICES.txt").read_text(encoding="utf-8")
    assert path.read_text(encoding="utf-8") == expected, "python scripts/notices.py"
