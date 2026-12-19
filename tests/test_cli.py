import json
import shutil
import signal
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from anyseg import Segmenter

import enmorph
from enmorph import Analyzer, __main__ as command

TEXT = "I don't know, it's Bush's dog.\n"


def run(*args: str, text: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "enmorph", *args],
        input=text,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )


def test_lemmas():
    result = run(text=TEXT + "\nThe mice ran.\n")
    assert (result.returncode, result.stderr) == (0, "")
    assert result.stdout == "I do not know , it be Bush 's dog .\n\nthe mouse run .\n"


def test_formats(tmp_path):
    path = tmp_path / "text.txt"
    path.write_text(TEXT, encoding="utf-8", newline="")
    tsv = run("--format", "tsv", str(path)).stdout.splitlines()
    assert [line.split("\t")[:3] for line in tsv[1:3]] == [
        ["do", "do", "AUX"],
        ["n't", "not", "PART"],
    ]
    # CoNLL-U is the document of anySeg with the columns of annotate
    document = Analyzer().annotate(Segmenter("en").segment(TEXT))
    assert run("-f", "conllu", str(path)).stdout == document.to_conllu()
    plain = Analyzer().annotate(Segmenter("en").segment(TEXT), context=False)
    assert run("-f", "conllu", "--no-context", str(path)).stdout == plain.to_conllu()
    sentence = json.loads(run("-f", "jsonl", str(path)).stdout)
    assert sentence["text"] == TEXT.strip()
    words = sentence["words"]
    assert [word["word"] for word in words] == [word.form for word in document.words]
    # The analyses of a word of a token are those that fit the token, in the order of annotate
    analyses = words[6]["analyses"]
    assert {analysis["pos"] for analysis in analyses} == {"AUX", "VERB"}
    assert (analyses[0]["lemma"], analyses[0]["pos"]) == ("be", "AUX")
    assert analyses[0]["feats"]["Tense"] == "Pres"
    assert analyses[0]["source"] == "dictionary" and 0 < analyses[0]["prob"] < 1
    assert analyses[0]["prob"] == max(analysis["prob"] for analysis in analyses)
    assert sum(analysis["prob"] for analysis in analyses) == pytest.approx(1)
    assert [word["analyses"][0]["lemma"] for word in words] == document.column("lemma")


def test_command_as_annotate(tmp_path):
    # Paragraphs, a long paragraph without blank lines, contractions: the command reads the text
    # by paragraphs and gives what annotate gives for the whole text
    text = (
        "We'll see. They can't come.\nIt's late.\n\n"
        + "The cat's toy isn't here, and that's fine. " * 8000
        + "\n\nLet's go.\n"
    )
    path = tmp_path / "text.txt"
    path.write_text(text, encoding="utf-8", newline="")
    document = Analyzer().annotate(Segmenter("en").segment(text))
    assert run("-f", "conllu", str(path)).stdout == document.to_conllu()
    lemmas = run(str(path)).stdout.split()
    assert lemmas == document.column("lemma")


def test_tokens_and_conllu_input():
    # A token gets its words from the segmenter
    assert run("-i", "tokens", text="don't\nknow\n\nmice\n").stdout == "do not know\nmouse\n"
    conllu = (
        "# text = Don't\n1-2\tDon't\t_\t_\t_\t_\t_\t_\t_\t_\n"
        "1\tDo\t_\t_\t_\t_\t0\troot\t_\t_\n2\tn't\t_\t_\t_\t_\t1\tadvmod\t_\t_\n"
    )
    lines = run("-i", "conllu", "-f", "conllu", text=conllu).stdout.splitlines()
    assert lines[2].split("\t")[:4] == ["1", "Do", "do", "AUX"]
    columns = lines[3].split("\t")
    assert (columns[:4], columns[6:8]) == (["2", "n't", "not", "PART"], ["1", "advmod"])


def test_version_and_help():
    assert run("--version").stdout == f"enmorph {enmorph.__version__}\n"
    assert run("--help").stdout.startswith("enmorph - morphological analysis of English text")


def test_errors(tmp_path):
    result = run("--format", "xml")
    assert result.returncode == 2
    assert result.stderr == (
        "enmorph: unknown format xml, expected one of: lemmas, conllu, tsv, jsonl\n"
        "Help: enmorph --help\n"
    )
    missing = tmp_path / "missing.txt"
    result = run(str(missing))
    assert result.returncode == 1
    assert result.stderr == f"enmorph: {missing}: no such file\n"
    broken = tmp_path / "broken.dict"
    broken.write_bytes(b"not a dictionary")
    result = run("--dictionary", str(broken), text=TEXT)
    assert result.returncode == 1
    assert result.stderr.startswith(f"enmorph: {broken}: wrong dictionary format")


def test_dictionary_option(tmp_path):
    path = tmp_path / "en.dict"
    shutil.copy(Analyzer().path, path)
    assert run("-d", str(path), text="The mice ran.").stdout == "the mouse run .\n"


def test_words_option(tmp_path):
    words = tmp_path / "words.tsv"
    words.write_text(
        "# own words\ndoomspend\tspend\tVERB\n\nzqboomer\tboomer\nflexy\tcool\tADJ\n",
        encoding="utf-8",
    )
    result = run("-w", str(words), text="Flexy zqboomers doomspent it.")
    assert (result.returncode, result.stderr) == (0, "")
    assert result.stdout == "flexy zqboomer doomspend it .\n"
    words.write_text("doomspend\tspend\n", encoding="utf-8")
    result = run("--words", str(words), text="It.")
    assert result.returncode == 1
    assert 'words.tsv: line 1: the sample "spend" has lexemes of several parts' in result.stderr
    words.write_text("doomspend\n", encoding="utf-8")
    assert "line 1: a word and its sample separated by a tab" in run("-w", str(words)).stderr
    # The output does not overwrite a file of own words
    words.write_text("doomspend\tspend\tVERB\n", encoding="utf-8")
    result = run("-w", str(words), "-o", str(words), text="It.")
    assert result.returncode == 1
    assert words.read_text(encoding="utf-8") == "doomspend\tspend\tVERB\n"


def test_closed_pipe(tmp_path):
    path = tmp_path / "text.txt"
    path.write_text(TEXT * 20_000, encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, "-m", "enmorph", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert process.stdout is not None and process.stderr is not None
    assert process.stdout.readline().decode() == "I do not know , it be Bush 's dog .\n"
    process.stdout.close()
    assert process.wait(timeout=60) == 0
    assert process.stderr.read() == b""


def test_console_script():
    script = shutil.which("enmorph", path=str(Path(sys.executable).parent))
    assert script is not None
    result = subprocess.run([script, "-V"], capture_output=True, encoding="utf-8", check=False)
    assert result.stdout == f"enmorph {enmorph.__version__}\n"


def test_main_in_process(tmp_path, monkeypatch, capfd):
    path = tmp_path / "text.txt"
    path.write_text(TEXT, encoding="utf-8")
    handlers = []
    monkeypatch.setattr(signal, "signal", lambda *args: handlers.append(args))
    monkeypatch.setattr(sys, "argv", ["enmorph", str(path)])
    with pytest.raises(SystemExit) as exit_info:
        command.main()
    assert exit_info.value.code == 0
    assert handlers == [(signal.SIGINT, signal.SIG_DFL)]
    assert capfd.readouterr().out == "I do not know , it be Bush 's dog .\n"
    # An ignored SIGINT stays ignored
    handlers.clear()
    monkeypatch.setattr(signal, "getsignal", lambda _: signal.SIG_IGN)
    with pytest.raises(SystemExit):
        command.main()
    assert handlers == []


@pytest.mark.parametrize(
    ("args", "line", "expected"),
    [
        ((), "Tell me\n\n", (["tell I\n"], ["\n", "tell I\n"])),
        (("-i", "tokens"), "me\n\n", (["I\n"], ["I\n"])),
    ],
)
def test_paragraph_by_paragraph(args, line, expected):
    # The command answers every paragraph without waiting for the end of the input: it can be
    # kept open
    process = subprocess.Popen(
        [sys.executable, "-m", "enmorph", *args],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    )
    assert process.stdin is not None and process.stdout is not None
    stdout = process.stdout
    try:
        # In a text a blank line goes before the second paragraph
        for lines_expected in expected:
            process.stdin.write(line)
            process.stdin.flush()
            lines: list[str] = []

            def read(out: list[str] = lines, count: int = len(lines_expected)) -> None:
                out.extend(stdout.readline() for _ in range(count))

            reader = threading.Thread(target=read)
            reader.start()
            reader.join(timeout=60)
            assert lines == lines_expected
    finally:
        process.stdin.close()
        process.wait(timeout=60)


def test_output_file_and_encoding(tmp_path):
    path, output = tmp_path / "text.txt", tmp_path / "text.conllu"
    path.write_text(TEXT, encoding="utf-8")
    result = run("-f", "conllu", "-o", str(output), str(path))
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    assert output.read_text(encoding="utf-8").splitlines()[3] == f"# text = {TEXT.strip()}"
    # The standard input from the output file: the file is not overwritten
    if sys.platform != "win32":
        with path.open("rb") as stdin:
            result = subprocess.run(
                [sys.executable, "-m", "enmorph", "-o", str(path)],
                stdin=stdin,
                capture_output=True,
                check=False,
            )
        assert result.returncode == 1
        assert path.read_text(encoding="utf-8") == TEXT
    # The standard output appended to an input file or the dictionary: they are not grown
    dictionary = tmp_path / "en.dict"
    shutil.copy(Analyzer().path, dictionary)
    cases = [([str(path)], path), (["-d", str(dictionary), str(path)], dictionary)]
    if sys.platform != "win32":
        # /dev/stdout of a stream open only for writing
        cases.append((["-o", "/dev/stdout", str(path)], path))
    for args, appended in cases:
        with appended.open("ab") as stdout:
            result = subprocess.run(
                [sys.executable, "-m", "enmorph", *args],
                stdout=stdout,
                stderr=subprocess.PIPE,
                timeout=60,
                check=False,
            )
        assert result.returncode == 1
        assert result.stderr.endswith(b"is an input file, the dictionary or a file of own words\n")
    assert path.read_text(encoding="utf-8") == TEXT
    assert dictionary.read_bytes() == Path(Analyzer().path).read_bytes()
    # A file in cp1252 with ASCII at the start (subtitles) is not analyzed, not even in part
    subtitles = tmp_path / "cp1252.srt"
    subtitles.write_bytes("1\n00:00:01,000 --> 00:00:02,000\nThe café song\n".encode("cp1252"))
    result = run(str(subtitles))
    assert (result.returncode, result.stdout) == (1, "")
    assert result.stderr == f"enmorph: {subtitles}: the file is not in UTF-8 (line 3)\n"
