# enmorph-dict-en

English dictionary for the morphological analyzer [enMorph](https://github.com/SergeyShk/enMorph) in its binary format. The crate is used by `enmorph` through the feature `bundled` (on by default): `enmorph::Dictionary::bundled()`.

## License

The code of the crate is distributed under the MIT license (`LICENSE.txt`). The dictionary is built from the English entries of the English [Wiktionary](https://en.wiktionary.org), by the Wiktionary contributors, and the treebank [UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT), its context model is also trained on the genres of [UD English GUM](https://github.com/UniversalDependencies/UD_English-GUM) with open texts (annotations under CC BY 4.0), and it is distributed under the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license: see `LICENSE-DICTIONARY.txt`.
