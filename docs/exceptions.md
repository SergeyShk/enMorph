# Exceptions

The library raises built-in Python exceptions and one of its own, `FormNotFoundError`, a subclass of `LookupError`. It is available from `enmorph`.

| Exception | Built-in class | When it is raised |
| :-------- | :------------- | :---------------- |
| `FormNotFoundError` | `LookupError` | The lexeme has no form with the requested features, or the dictionary has no lexeme of the analysis ([`inflect`](inflection.md#inflect)) |
| `ValueError` | - | The feature or the value is not in the dictionary (`inflect`); the file is not an enMorph dictionary or is damaged, with `verify=True` a deliberately crafted file too, the path has a NUL character, an [own word](analyzer.md#words) does not inflect as its sample ([`Analyzer`](analyzer.md)); the dictionary has no context model or its model is damaged ([`analyze_sentence`](analyzer.md#analyze_sentence), `annotate` in context); the words of the multiword tokens or the first words of the sentences are not words of the document in order ([`annotate`](analyzer.md#annotate)) |
| `TypeError` | - | An argument of the wrong type: a word or a feature value that is not a string, a string or bytes instead of a collection of words ([`analyze_many`](analyzer.md#analyze_many), [`analyze_sentence`](analyzer.md#analyze_sentence), [`lemmatize`](analyzer.md#lemmatize)), a dictionary path that is neither a string nor `PathLike`, `verify` that is not `bool`, `words` that is no mapping of strings to strings or pairs of strings (`Analyzer`); an object that is not a document, a form that is not a string, the index of a word that is not an integer (`annotate`) |
| `FileNotFoundError` | `OSError` | The dictionary file does not exist (`Analyzer`) |
| `PermissionError`, `IsADirectoryError` and others | `OSError` | The dictionary file cannot be read or is not a file (`Analyzer`) |

Exception messages are in English.

=== "Code"

    ``` python
    from enmorph import Analyzer, FormNotFoundError

    morph = Analyzer()
    try:
        morph.analyze("must")[0].inflect(Tense="Past")
    except FormNotFoundError as e:
        print(type(e).__name__, isinstance(e, LookupError))
    try:
        morph.analyze("house")[0].inflect(Number="Plural")
    except ValueError as e:
        print(e)
    ```

=== "Result"

    ```
    FormNotFoundError True
    Unknown value of the feature Number: Plural; the dictionary has Plur, Ptan, Sing
    ```
