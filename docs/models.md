# Models

enMorph finds the analyses of a word in its dictionary and uses two small neural networks: the context model chooses the analysis of a word by its sentence, and the paradigm model guesses the analyses of a word that the dictionary does not have. Both run in the Rust core without other libraries, and their weights are sections of the dictionary file.

## Context model { #context }

A word such as `book` is a noun or a verb, `can` an auxiliary or a noun, `that` a conjunction, a pronoun or a determiner. Without context the dictionary orders the analyses of a word by how often the training part of UD English EWT has them; [`analyze_sentence`](analyzer.md#analyze_sentence), [`annotate`](analyzer.md#annotate) and the [command](cli.md) order them by the sentence:

![The probabilities of the analyses of «book» without context and in two sentences](img/choice.svg)

For every token the model reads its shape (case, digits, the start of the sentence), the word, its endings and the analyses the dictionary gives it; a bidirectional LSTM reads the tokens of the sentence in both directions, and every analysis of a token gets a score by the vector of its token, its tags and its source. The probabilities of the analyses of a token are the softmax of the scores. The model does not read lemmas: analyses that differ only in the lemma (`dog` and `Dog`) count once in the softmax and share the probability of their tags by their probabilities without context. Nor does it read the ending a guessed analysis comes from, so the score of a guess also has the logarithm of its probability from the paradigm model. In a sentence of eight words or more all in capitals the shape of a token is that of its lower case: such capitals say nothing of names.

![The context model: from the features of a token to the probabilities of its analyses](img/context.svg)

The model learned on the training parts of UD English EWT (the part of speech, the lemma and all the features) and of the genres of UD English GUM with open texts (the part of speech, the lemma and the features both treebanks give alike), with one sentence in twenty also in lower case, for texts without capitals; the epoch was chosen on the development part of EWT.

## Paradigm model { #paradigm }

A lowercase word that the dictionary does not have is [guessed](analysis.md#guess) by the words of the dictionary with the same endings: their forms and inflection tables are its candidates. The model reads the letters of the word from its end and scores every candidate by its tag, the suffixes of its lemma and of its form, the length of its ending and how many words of the dictionary have it. It learned from the words of the dictionary itself, each guessed as if the dictionary did not have it, and prefers the features that the words the treebank has and the dictionary has not have more often.

![The paradigm model: from the letters of a word and its candidates to the probabilities of the forms](img/paradigm.svg)

The frequency of an ending alone prefers what most words with it are; the model also reads the rest of the word:

![The analyses of an unknown word by the frequency of its ending and by the model](img/guess.svg)

## License { #license }

The weights of the context model are derived from UD English EWT (CC BY-SA 4.0) and from the annotations of UD English GUM (CC BY 4.0) of the genres whose texts are under CC BY, CC BY-SA 3.0 or in the public domain, and those of the paradigm model from the dictionary (CC BY-SA 4.0) and the tags of its unknown words in the training part of UD English EWT; they are distributed with the dictionary under the [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) license.
