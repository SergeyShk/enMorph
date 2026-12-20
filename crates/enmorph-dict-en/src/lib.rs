//! English dictionary for the enMorph morphological analyzer: the English entries of the English
//! Wiktionary and the treebank UD English EWT in the format of enMorph, with a context model also
//! trained on the open genres of UD English GUM, licensed under CC BY-SA 4.0
//!
//! The crate `enmorph` loads the dictionary: `enmorph::Dictionary::bundled()`

/// Bytes aligned to 8: so the dictionary is read right from the memory of the program, without a copy
#[repr(C, align(8))]
struct Aligned<T: ?Sized>(T);

static ALIGNED: &Aligned<[u8]> = &Aligned(*include_bytes!(concat!(env!("OUT_DIR"), "/en.dict")));

/// The dictionary file; empty if the crate is built without a dictionary
pub static DICTIONARY: &[u8] = &ALIGNED.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aligned() {
        assert_eq!(DICTIONARY.as_ptr() as usize % 8, 0);
        assert!(DICTIONARY.is_empty() || DICTIONARY.starts_with(b"ENMORPH\0"));
    }
}
