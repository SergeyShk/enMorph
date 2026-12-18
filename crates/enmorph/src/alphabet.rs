//! One-byte spelling of words in the keys of the automaton: the byte of a letter is its number in
//! the alphabet of the dictionary, and the key of a word is the word in lower case

use crate::Error;

/// The longest key in letters: the dictionary has no longer word forms
pub(crate) const MAX_KEY: usize = 64;

/// Letters of the dictionary and their bytes
#[derive(Clone)]
pub(crate) struct Alphabet {
    /// The letter of each byte; `'\0'` for a byte without a letter
    letters: [char; 256],
    ascii: [u8; 128],
    /// Bytes of the other letters in the order of the letters
    other: Vec<(char, u8)>,
}

impl Alphabet {
    /// Alphabet of letters in order: the byte of a letter is its number from one
    pub fn new(letters: &str) -> Result<Self, Error> {
        let mut alphabet = Alphabet {
            letters: ['\0'; 256],
            ascii: [0; 128],
            other: Vec::new(),
        };
        for (index, letter) in letters.chars().enumerate() {
            let code = u8::try_from(index + 1)
                .map_err(|_| Error::Format("more than 255 letters in the alphabet".into()))?;
            if letter == '\0' {
                return Err(Error::Format("U+0000 in the alphabet".into()));
            }
            if letter.is_ascii() && alphabet.ascii[letter as usize] != 0 {
                return Err(Error::Format("a letter of the alphabet repeats".into()));
            }
            alphabet.letters[usize::from(code)] = letter;
            if letter.is_ascii() {
                alphabet.ascii[letter as usize] = code;
            } else {
                alphabet.other.push((letter, code));
            }
        }
        alphabet.other.sort_unstable();
        if alphabet.other.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(Error::Format("a letter of the alphabet repeats".into()));
        }
        Ok(alphabet)
    }

    fn code(&self, letter: char) -> Option<u8> {
        let code = if letter.is_ascii() {
            self.ascii[letter as usize]
        } else {
            match self
                .other
                .binary_search_by(|&(known, _)| known.cmp(&letter))
            {
                Ok(at) => self.other[at].1,
                Err(_) => 0,
            }
        };
        (code != 0).then_some(code)
    }

    /// Key of a word of a text: its letters in lower case; `None` if the dictionary cannot have
    /// such a word form
    pub fn input_key(&self, word: &str) -> Option<Key> {
        let mut key = Key::new();
        for letter in word.chars() {
            if letter.is_ascii() {
                key.push(self.code(letter.to_ascii_lowercase())?)?;
            } else {
                for lower in letter.to_lowercase() {
                    key.push(self.code(lower)?)?;
                }
            }
        }
        Some(key)
    }

    /// Key of a word form as the dictionary spells it: the case does not change
    #[cfg(any(test, feature = "build"))]
    pub fn spelling_key(&self, spelling: &str) -> Option<Key> {
        let mut key = Key::new();
        for letter in spelling.chars() {
            key.push(self.code(letter)?)?;
        }
        Some(key)
    }

    /// Adds the letters of a word that the alphabet has not, in lower case, to its free bytes:
    /// own words may have them. `false` if the bytes are not enough
    pub fn extend(&mut self, word: &str) -> bool {
        for letter in word.chars().flat_map(char::to_lowercase) {
            if self.code(letter).is_some() {
                continue;
            }
            let Some(code) = (1..=u8::MAX).find(|&code| self.letters[usize::from(code)] == '\0')
            else {
                return false;
            };
            self.letters[usize::from(code)] = letter;
            if letter.is_ascii() {
                self.ascii[letter as usize] = code;
            } else {
                let at = (self.other).partition_point(|&(known, _)| known < letter);
                self.other.insert(at, (letter, code));
            }
        }
        true
    }

    /// Spelling of the bytes of a key
    pub fn decode(&self, bytes: &[u8]) -> String {
        bytes
            .iter()
            .map(|&code| self.letters[usize::from(code)])
            .collect()
    }
}

/// Key of the automaton: bytes of the letters
pub(crate) struct Key {
    bytes: [u8; MAX_KEY],
    len: usize,
}

impl Key {
    fn new() -> Self {
        Key {
            bytes: [0; MAX_KEY],
            len: 0,
        }
    }

    fn push(&mut self, byte: u8) -> Option<()> {
        *self.bytes.get_mut(self.len)? = byte;
        self.len += 1;
        Some(())
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alphabet() -> Alphabet {
        Alphabet::new("-.acefhinorsué").unwrap()
    }

    #[test]
    fn keys_of_words() {
        let alphabet = alphabet();
        let key = alphabet.input_key("Houses").unwrap();
        assert_eq!(alphabet.decode(key.bytes()), "houses");
        assert_eq!(alphabet.input_key("HOUSES").unwrap().bytes(), key.bytes());
        let key = alphabet.input_key("CAFÉ").unwrap();
        assert_eq!(alphabet.decode(key.bytes()), "café");
        assert!(
            alphabet.input_key("mouse").is_none(),
            "m is not in the alphabet"
        );
        assert!(alphabet.input_key("house!").is_none());
        assert!(alphabet.input_key(&"a".repeat(MAX_KEY + 1)).is_none());
        assert_eq!(
            alphabet.input_key(&"a".repeat(MAX_KEY)).unwrap().len,
            MAX_KEY
        );
    }

    #[test]
    fn spelling_keys_keep_case() {
        let alphabet = alphabet();
        assert!(alphabet.spelling_key("House").is_none());
        assert!(alphabet.spelling_key("house").is_some());
    }

    #[test]
    fn keys_sort_as_their_words() {
        // The builder adds the keys to the automaton in the order of the words
        let alphabet = alphabet();
        let mut words = ["éa", "house", "-a", "cafe", "café", "ha"];
        let mut keys: Vec<Vec<u8>> = (words.iter())
            .map(|word| alphabet.input_key(word).unwrap().bytes().to_vec())
            .collect();
        words.sort_unstable();
        keys.sort_unstable();
        let decoded: Vec<String> = keys.iter().map(|key| alphabet.decode(key)).collect();
        assert_eq!(decoded, words);
    }

    #[test]
    fn rejects_broken_alphabets() {
        assert!(Alphabet::new("aba").is_err());
        assert!(Alphabet::new("éaé").is_err());
        assert!(Alphabet::new("a\0").is_err());
        let letters: String = ('\u{100}'..).take(256).collect();
        assert!(Alphabet::new(&letters).is_err());
        assert!(Alphabet::new(&letters[..letters.len() - 2]).is_ok());
    }
}
