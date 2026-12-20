//! English morphological analyzer: the analyses of a word form (lemma, part of speech and
//! Universal Dependencies features), the most probable first, and the forms of their lexemes. Word
//! forms are kept in a finite state automaton, and their analyses are restored through paradigms;
//! rules analyze signs, numbers, abbreviations, addresses and names by the shape of a token and
//! weigh the analyses of a word by the case of their lemmas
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
//! `enmorph-dict-en`, `anyseg` - the analysis of a document of the anySeg segmenter
//! (`Dictionary::annotate`), `cli` - the command `enmorph` (`cargo install enmorph --features
//! cli`), `build` - building dictionaries (`Builder`)
#![cfg_attr(docsrs, feature(doc_cfg))]

mod alphabet;
#[cfg(any(test, feature = "build"))]
mod builder;
#[cfg(feature = "cli")]
#[doc(hidden)]
pub mod cli;
mod dictionary;
mod error;
mod format;
mod rules;
mod ud;

#[cfg(feature = "anyseg")]
#[cfg_attr(docsrs, doc(cfg(feature = "anyseg")))]
pub use anyseg;
#[cfg(feature = "build")]
#[cfg_attr(docsrs, doc(cfg(feature = "build")))]
pub use builder::Builder;
pub use dictionary::{Analysis, Dictionary, Entry, SENTENCE_CHUNK, Sample, Source};
#[doc(hidden)]
pub use dictionary::{Fields, GuessCandidate};
pub use error::Error;
pub use ud::UdTag;

/// Examples of the README of the crate are doc tests
#[cfg(all(doctest, feature = "bundled", feature = "anyseg"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
