//! English morphological analyzer: the analyses of a word form (lemma, part of speech and
//! Universal Dependencies features), the most probable first, and the forms of their lexemes. Word
//! forms are kept in a finite state automaton, and their analyses are restored through paradigms;
//! rules analyze signs, numbers, abbreviations, addresses and names by the shape of a token and
//! weigh the analyses of a word with a capital
//!
//! ```no_run
//! # #[cfg(feature = "bundled")] {
//! use enmorph::Dictionary;
//!
//! let dictionary = Dictionary::bundled()?;
//! let analyses = dictionary.analyze("mice");
//! assert!(analyses.iter().any(|analysis| analysis.lemma == "mouse"));
//! let singular = dictionary.inflect(&analyses[0], &[("Number", "Sing")]);
//! assert_eq!(singular.map(|form| form.word).as_deref(), Some("mouse"));
//! # }
//! # Ok::<(), enmorph::Error>(())
//! ```
//!
//! Features: `bundled` (on by default) - the dictionary of enMorph from the crate
//! `enmorph-dict-en`, `build` - building dictionaries (`Builder`)
#![cfg_attr(docsrs, feature(doc_cfg))]

mod alphabet;
#[cfg(any(test, feature = "build"))]
mod builder;
mod dictionary;
mod error;
mod format;
mod rules;
mod ud;

#[cfg(feature = "build")]
#[cfg_attr(docsrs, doc(cfg(feature = "build")))]
pub use builder::Builder;
#[doc(hidden)]
pub use dictionary::GuessCandidate;
pub use dictionary::{Analysis, Dictionary, Entry, Sample, Source};
pub use error::Error;
pub use ud::UdTag;

/// Examples of the README of the crate are doc tests
#[cfg(all(doctest, feature = "bundled"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
