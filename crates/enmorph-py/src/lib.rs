//! Python module `enmorph._enmorph`

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::OsString;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::io::ErrorKind;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, TryLockError, Weak};
use std::time::SystemTime;

use pyo3::create_exception;
use pyo3::exceptions::{
    PyAttributeError, PyLookupError, PyOSError, PyOverflowError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyIterator, PyList, PyString, PyTuple,
    PyWeakrefMethods, PyWeakrefReference,
};

/// How many words `analyze_many` and `lemmatize` read and analyze at a time without the GIL: the
/// input is not copied whole, and Ctrl+C is checked between the chunks
const CHUNK: usize = 8192;
/// `errno` of an invalid argument, the same on POSIX and in the C runtime of Windows
const EINVAL: i32 = 22;

/// Dictionaries loaded in the process
static LOADED: Mutex<LoadedFiles> = Mutex::new(LoadedFiles {
    files: Vec::new(),
    last: None,
});
/// The functions that restore an analysis, an analyzer and the analyzer of analyses from pickle
static RESTORE_ANALYSIS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static RESTORE_ANALYZER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static RESTORE_ANALYSES_ANALYZER: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
/// The analyzer of the dictionary of the package that unpickled analyses take: one for the process
static PACKAGE: PyOnceLock<Py<Analyzer>> = PyOnceLock::new();
/// Analyzers of dictionary files that unpickled analyses take, by path; a weak reference lets an
/// analyzer go with its analyses
static FILES: Mutex<BTreeMap<PathBuf, Py<PyWeakrefReference>>> = Mutex::new(BTreeMap::new());
/// Analyzers with own words that pickle saved or restored: the path of the dictionary, the words
/// and a weak reference
static OWN: Mutex<Vec<OwnAnalyzer>> = Mutex::new(Vec::new());
/// Analyzers with own words that unpickling made, kept: a worker of a pool unpickles the analyzer
/// of every task, and adding the words anew takes long
static KEPT: Mutex<VecDeque<Py<Analyzer>>> = Mutex::new(VecDeque::new());
/// How many analyzers with own words unpickling keeps
const KEPT_ANALYZERS: usize = 2;

/// The data of a mutex, taken only by a thread attached to the interpreter: fork waits for attached
/// threads, so no process starts with a lock of a thread it does not have
fn lock<'a, T>(py: Python<'_>, mutex: &'a Mutex<T>) -> MutexGuard<'a, T> {
    loop {
        match mutex.try_lock() {
            Ok(guard) => return guard,
            Err(TryLockError::Poisoned(poisoned)) => return poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => py.detach(std::thread::yield_now),
        }
    }
}

/// The value of a cell, made before the cell is taken: `get_or_init` takes it detached from the
/// interpreter, and a process forked meanwhile would wait for the busy cell forever. PyO3 has such
/// cells in `intern!` and in a path given to Python, so neither is used
fn once<'a, T>(
    py: Python<'_>,
    cell: &'a PyOnceLock<T>,
    make: impl FnOnce() -> PyResult<T>,
) -> PyResult<&'a T> {
    if let Some(known) = cell.get(py) {
        return Ok(known);
    }
    let made = make()?;
    // The value of another thread that was first stays
    let _ = cell.set(py, made);
    Ok(cell.get(py).expect("the cell is set"))
}

/// A dictionary file that analyzers share, with the tables of its tags
struct DictionaryFile {
    dictionary: Arc<enmorph::Dictionary>,
    /// The tag of every number of the dictionary
    tags: Vec<&'static Tag>,
    /// Numbers of the tags, for unpickling
    tag_numbers: HashMap<&'static Tag, u16>,
    /// Values of every feature of the dictionary; a value that lists several (`Acc,Nom`) gives
    /// each of them too
    features: BTreeMap<String, BTreeSet<String>>,
    /// `Dictionary::verify` has passed
    verified: AtomicBool,
}

impl DictionaryFile {
    fn new(py: Python<'_>, dictionary: enmorph::Dictionary) -> Self {
        let tags: Vec<&'static Tag> = dictionary
            .ud_tags()
            .map(|tag| {
                interned(
                    py,
                    Tag {
                        pos: tag.pos().to_owned(),
                        feats: tag.feats_string(),
                    },
                )
            })
            .collect();
        let tag_numbers = (tags.iter().enumerate())
            .filter_map(|(ud, &tag)| Some((tag, u16::try_from(ud).ok()?)))
            .collect();
        let mut features: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
        for tag in dictionary.ud_tags() {
            for (name, value) in tag.feats() {
                let values = features.entry(name.to_owned()).or_default();
                values.insert(value.to_owned());
                values.extend(value.split(',').map(str::to_owned));
            }
        }
        DictionaryFile {
            dictionary: Arc::new(dictionary),
            tags,
            tag_numbers,
            features,
            verified: AtomicBool::new(false),
        }
    }

    /// Verifies the dictionary, once
    fn verify(&self) -> Result<(), enmorph::Error> {
        if !self.verified.load(Ordering::Relaxed) {
            quiet(|| self.dictionary.verify())?;
            self.verified.store(true, Ordering::Relaxed);
        }
        Ok(())
    }
}

/// The dictionaries of the files that analyzers use, and the last one taken: it stays loaded
/// without analyzers, or an analyzer made for one call would load it every time
struct LoadedFiles {
    files: Vec<(FileKey, Weak<DictionaryFile>)>,
    last: Option<Arc<DictionaryFile>>,
}

/// A file as it is now: a file replaced or written again is another one
#[derive(Clone, PartialEq, Eq)]
struct FileKey {
    id: FileId,
    size: u64,
    modified: Option<SystemTime>,
    created: Option<SystemTime>,
}

/// The device and the number of the file: a symbolic link leads to the same file
#[cfg(unix)]
type FileId = (u64, u64);

#[cfg(not(unix))]
type FileId = PathBuf;

impl FileKey {
    fn new(path: &Path) -> Option<Self> {
        let metadata = std::fs::metadata(path).ok()?;
        #[cfg(unix)]
        let id = {
            use std::os::unix::fs::MetadataExt;
            (metadata.dev(), metadata.ino())
        };
        #[cfg(not(unix))]
        let id = std::fs::canonicalize(path).ok()?;
        Some(FileKey {
            id,
            size: metadata.len(),
            modified: metadata.modified().ok(),
            created: metadata.created().ok(),
        })
    }
}

/// The dictionary of the file `key` that the process has; `loaded` becomes it if there is none
fn shared_file(
    py: Python<'_>,
    key: &FileKey,
    loaded: Option<Arc<DictionaryFile>>,
) -> Option<Arc<DictionaryFile>> {
    let mut known = lock(py, &LOADED);
    let found = (known.files.iter())
        .find(|(file, _)| file == key)
        .and_then(|(_, dictionary)| dictionary.upgrade());
    let dictionary = match found {
        Some(dictionary) => dictionary,
        None => {
            let loaded = loaded?;
            (known.files).retain(|(_, dictionary)| dictionary.strong_count() > 0);
            known.files.push((key.clone(), Arc::downgrade(&loaded)));
            loaded
        }
    };
    let previous = known.last.replace(Arc::clone(&dictionary));
    // Another dictionary is let go after the lock: freeing it takes a while
    drop(known);
    drop(previous);
    Some(dictionary)
}

create_exception!(
    enmorph,
    FormNotFoundError,
    PyLookupError,
    "The lexeme has no form with the requested features"
);

/// Part of speech and features of a UD tag as text
#[derive(PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Tag {
    pos: String,
    feats: String,
}

impl Tag {
    fn pairs(&self) -> impl Iterator<Item = (&str, &str)> {
        self.feats
            .split('|')
            .filter_map(|feat| feat.split_once('='))
    }
}

/// Tags of the process, kept to its end: dictionaries have a few hundred, and an analysis refers to
/// its tag without a reference count, which threads without the GIL would contend for
static TAGS: Mutex<BTreeSet<&'static Tag>> = Mutex::new(BTreeSet::new());

/// The tag of the process equal to `tag`
fn interned(py: Python<'_>, tag: Tag) -> &'static Tag {
    let mut tags = lock(py, &TAGS);
    if let Some(&known) = tags.get(&tag) {
        return known;
    }
    let tag: &'static Tag = Box::leak(Box::new(tag));
    tags.insert(tag);
    tag
}

/// The analyzer of the analyses of one thread. Analyses hold their analyzer through the handle of
/// their thread: in Python without the GIL a reference count of a shared object that several
/// threads change slows the analysis several times
struct Handle {
    analyzer: Py<Analyzer>,
}

/// How many handles a thread keeps: a thread uses few analyzers by turns, and a long list would
/// make unpickling thousands of analyses quadratic
const HANDLE_SLOTS: usize = 4;

/// Handles of the analyzers of a thread: the address of the analyzer object and a weak reference,
/// so a handle lives as long as its analyses and does not keep the analyzer longer; a new handle
/// takes the place of a dead one or the next place in turn
struct Handles {
    slots: [(usize, Weak<Handle>); HANDLE_SLOTS],
    next: usize,
}

thread_local! {
    static HANDLES: RefCell<Handles> = const {
        RefCell::new(Handles {
            slots: [const { (0, Weak::new()) }; HANDLE_SLOTS],
            next: 0,
        })
    };
}

/// The form of the table of an analysis in pickle: the checksum of the dictionary in the high 32
/// bits, the table and the form in the low ones, all ones for no table
const NO_ENTRY: u64 = 0xFFFF_FFFF;

fn saved_entry(checksum: u32, entry: Option<enmorph::Entry>) -> u64 {
    let low = entry.map_or(NO_ENTRY, |entry| {
        (u64::from(entry.table) << 16) | u64::from(entry.form)
    });
    (u64::from(checksum) << 32) | low
}

/// Arguments of `_analysis`: the fields of an analysis, the analyzer of its dictionary and the form
/// of its table
type AnalysisState = (
    String,
    String,
    Py<PyString>,
    Py<PyString>,
    f64,
    Py<PyString>,
    Py<SavedAnalyzer>,
    Option<u64>,
);

/// Analysis of a word form
///
/// Description:
///     Analyses are immutable and hashable; they are compared without the probability, so an
///     analysis equals its form from forms(). An analysis keeps its analyzer; pickle keeps its
///     fields and the dictionary file of the analyzer, and unpickling takes the analyzer of that
///     file the process has, or the dictionary of the package if the file is gone
///
/// Attributes:
///     word (str): The word form as the dictionary spells it, in lower case; for an analysis of
///         the rules, the token in its original case
///     lemma (str): The lemma in the case of its entry: "American", "I"
///     pos (str): The part of speech of Universal Dependencies
///     feats (dict[str, str]): The Universal Dependencies features
///     prob (float): Share of the analysis among the analyses of the word, by the counts of
///         treebanks; for a word they did not see equal, unless they saw the word in another
///         spelling or the verbs of the form in other forms. In analyze_sentence, the share in
///         the context of the sentence
///     source (str): Where the analysis comes from: "dictionary", "rule" for a rule by the shape
///         of the token, or "guess" for a guessed word that the dictionary does not have, in lower
///         case or with a lowercase part before a hyphen
///
/// Example:
///     >>> from enmorph import Analyzer
///     >>> analysis = Analyzer().analyze("Mice")[0]
///     >>> analysis.word, analysis.lemma, analysis.pos, analysis.feats
///     ('mice', 'mouse', 'NOUN', {'Number': 'Plur'})
#[pyclass(frozen, module = "enmorph")]
struct Analysis {
    #[pyo3(get)]
    word: String,
    #[pyo3(get)]
    lemma: String,
    #[pyo3(get)]
    prob: f64,
    #[pyo3(get)]
    source: &'static str,
    tag: &'static Tag,
    /// Number of the tag in the dictionary of the analyzer; `None` if it has no such tag
    ud: Option<u16>,
    /// The form of the inflection table; an unpickled analysis finds it on first use
    entry: OnceLock<Option<enmorph::Entry>>,
    /// The analyzer that gave the analysis, through the handle of a thread: its dictionary has the
    /// forms of the lexeme
    handle: Arc<Handle>,
}

impl Analysis {
    /// The analysis as the core has it: the forms of its lexeme come from it. An analysis of a
    /// lexeme that the dictionary does not have (pickled with another one) has none
    fn core(&self) -> Option<enmorph::Analysis> {
        let source = source(self.source)?;
        let ud = self.ud?;
        let entry = *self.entry.get_or_init(|| self.find_entry(ud, source));
        if entry.is_none() && source == enmorph::Source::Dictionary {
            return None;
        }
        Some(enmorph::Analysis::new(
            self.word.clone(),
            self.lemma.clone(),
            ud,
            self.prob,
            source,
            entry,
        ))
    }

    /// The form of the table of an unpickled analysis: the one of the same analysis in the
    /// dictionary of its analyzer
    fn find_entry(&self, ud: u16, source: enmorph::Source) -> Option<enmorph::Entry> {
        if source == enmorph::Source::Rule {
            return None;
        }
        let dictionary = &self.handle.analyzer.get().dictionary;
        (dictionary.analyze(&self.word).into_iter())
            .find(|analysis| {
                analysis.source == source && analysis.ud == ud && analysis.lemma == self.lemma
            })
            .and_then(|analysis| analysis.entry)
    }
}

/// The source of an analysis by its name
fn source(name: &str) -> Option<enmorph::Source> {
    [
        enmorph::Source::Dictionary,
        enmorph::Source::Rule,
        enmorph::Source::Guess,
    ]
    .into_iter()
    .find(|source| source.as_str() == name)
}

#[pymethods]
impl Analysis {
    #[getter]
    fn pos(&self) -> &str {
        &self.tag.pos
    }

    #[getter]
    fn feats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let feats = PyDict::new(py);
        for (name, value) in self.tag.pairs() {
            feats.set_item(name, value)?;
        }
        Ok(feats)
    }

    /// Forms of the lexeme
    ///
    /// Description:
    ///     The lemma, then the forms in the order of the paradigm: for a verb the infinitive, the
    ///     gerund, the participles and the finite forms by mood, tense, number and person, for a
    ///     noun by number, for an adjective by degree; then the variants. The probability of every
    ///     form is 1. An analysis of a rule is its only form
    ///
    /// Returns:
    ///     list[Analysis]: The forms; empty if the dictionary of the analyzer has no lexeme of the
    ///     analysis
    ///
    /// Example:
    ///     >>> from enmorph import Analyzer
    ///     >>> [form.word for form in Analyzer().analyze("happier")[0].forms()]
    ///     ['happy', 'happier', 'happiest']
    fn forms(&self, py: Python<'_>) -> PyResult<Vec<Py<Analysis>>> {
        let Some(core) = self.core() else {
            return Ok(Vec::new());
        };
        let analyzer = self.handle.analyzer.get();
        analyzer.convert(py, &self.handle, analyzer.dictionary.forms(&core))
    }

    /// The form with the given features
    ///
    /// Description:
    ///     Of the forms of the lexeme with the given UD features, the one that keeps most of the
    ///     other features of the analysis: "walks" in the past is "walked". An infinitive or a
    ///     gerund asked for a tense, a mood, a person or a number gives a finite form. An archaic
    ///     or nonstandard form comes only from such a form
    ///
    /// Arguments:
    ///     **feats (str): UD features and their values: Number="Plur", Tense="Past"
    ///
    /// Returns:
    ///     str: The word form as the dictionary spells it, in lower case; for an analysis of the
    ///         rules, the token in its original case
    ///
    /// Raises:
    ///     FormNotFoundError: If the lexeme has no form with these features, or the dictionary has
    ///         no lexeme of the analysis
    ///     ValueError: If the dictionary has no such feature or value
    ///     TypeError: If a value is not a string
    ///
    /// Example:
    ///     >>> from enmorph import Analyzer
    ///     >>> morph = Analyzer()
    ///     >>> morph.analyze("geese")[0].inflect(Number="Sing")
    ///     'goose'
    ///     >>> morph.analyze("walk")[0].inflect(Tense="Past")
    ///     'walked'
    #[pyo3(signature = (**feats))]
    fn inflect(&self, py: Python<'_>, feats: Option<&Bound<'_, PyDict>>) -> PyResult<String> {
        let analyzer = self.handle.analyzer.get();
        let mut requested: Vec<(String, String)> = Vec::new();
        for (name, value) in feats.into_iter().flatten() {
            let name: String = name.extract()?;
            let Ok(value) = value.cast::<PyString>() else {
                return Err(type_error(
                    &format!("The value of the feature {name} must be a string"),
                    &value,
                ));
            };
            // The parts of a value with several are in the order of letters: `Acc,Nom`
            let given = value.to_str()?;
            let mut parts: Vec<&str> = given.split(',').collect();
            parts.sort_unstable();
            let value = parts.join(",");
            let Some(values) = analyzer.file.features.get(&name) else {
                return Err(PyValueError::new_err(format!(
                    "Unknown UD feature {name}; the dictionary has {}",
                    listed(analyzer.file.features.keys())
                )));
            };
            if !values.contains(&value) {
                return Err(PyValueError::new_err(format!(
                    "Unknown value of the feature {name}: {given}; the dictionary has {}",
                    listed(values)
                )));
            }
            requested.push((name, value));
        }
        requested.sort();
        let pairs: Vec<(&str, &str)> = (requested.iter())
            .map(|(name, value)| (name.as_str(), value.as_str()))
            .collect();
        let Some(core) = self.core() else {
            return Err(FormNotFoundError::new_err(format!(
                "The dictionary of the analyzer has no lexeme of {}",
                py_repr(py, &self.word)?
            )));
        };
        if let Some(form) = analyzer.dictionary.inflect(&core, &pairs) {
            return Ok(form.word);
        }
        let feats: Vec<String> = (requested.iter())
            .map(|(name, value)| format!("{name}={value}"))
            .collect();
        Err(FormNotFoundError::new_err(format!(
            "The lexeme of {} has no form {}",
            py_repr(py, &self.word)?,
            feats.join("|")
        )))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Analysis(word={}, lemma={}, pos={}, feats={}, prob={}, source={})",
            py_repr(py, &self.word)?,
            py_repr(py, &self.lemma)?,
            py_repr(py, &self.tag.pos)?,
            self.feats(py)?.repr()?,
            // Six significant digits: a tiny probability is not 0.000000
            PyFloat::new(
                py,
                format!("{:.5e}", self.prob).parse().unwrap_or(self.prob)
            )
            .repr()?,
            py_repr(py, self.source)?
        ))
    }

    /// The type is checked here: PyO3 would make an error of it, and the first one takes a cell (see [`once`])
    fn __eq__(&self, other: &Bound<'_, PyAny>) -> Py<PyAny> {
        let py = other.py();
        let Ok(other) = other.cast::<Self>() else {
            return py.NotImplemented();
        };
        let other = other.get();
        let equal = self.word == other.word
            && self.lemma == other.lemma
            && self.tag == other.tag
            && self.source == other.source;
        PyBool::new(py, equal).to_owned().into_any().unbind()
    }

    fn __hash__(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        (&self.word, &self.lemma, self.tag, self.source).hash(&mut hasher);
        hasher.finish()
    }

    fn __copy__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __deepcopy__<'py>(slf: Bound<'py, Self>, _memo: &Bound<'py, PyAny>) -> Bound<'py, Self> {
        slf
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<(Bound<'py, PyAny>, AnalysisState)> {
        let analyzer = self.handle.analyzer.bind(py);
        let checksum = analyzer.get().dictionary.checksum();
        // Interned strings and the analyzer are one object for all the analyses of a list: pickle
        // writes them once
        Ok((
            restorer(py, &RESTORE_ANALYSIS, "_analysis")?,
            (
                self.word.clone(),
                self.lemma.clone(),
                PyString::intern(py, &self.tag.pos).unbind(),
                PyString::intern(py, &self.tag.feats).unbind(),
                self.prob,
                PyString::intern(py, self.source).unbind(),
                Analyzer::saved_for_analyses(analyzer)?,
                (self.entry.get()).map(|&entry| saved_entry(checksum, entry)),
            ),
        ))
    }
}

/// Restores an analysis from pickle with its analyzer, by default the one of the dictionary of the
/// package. The form of its table is taken from `entry` if that is for the same dictionary,
/// otherwise found on first use
#[pyfunction]
#[pyo3(signature = (word, lemma, pos, feats, prob, source, analyzer=None, entry=None))]
#[allow(clippy::too_many_arguments)]
fn _analysis(
    py: Python<'_>,
    word: String,
    lemma: String,
    pos: String,
    feats: String,
    prob: f64,
    source: &str,
    analyzer: Option<Bound<'_, Analyzer>>,
    entry: Option<u64>,
) -> PyResult<Py<Analysis>> {
    let Some(source) = self::source(source).map(enmorph::Source::as_str) else {
        return Err(PyValueError::new_err(format!(
            "Unknown source of an analysis: {source}"
        )));
    };
    let analyzer = match analyzer {
        Some(analyzer) => analyzer,
        None => package(py)?.into_bound(py),
    };
    let this = analyzer.get();
    let tag = interned(py, Tag { pos, feats });
    let ud = this.file.tag_numbers.get(tag).copied();
    let entry = match entry {
        _ if ud.is_none() => OnceLock::from(None),
        Some(saved) if saved >> 32 == u64::from(this.dictionary.checksum()) => {
            let low = saved & NO_ENTRY;
            OnceLock::from(
                (low != NO_ENTRY).then(|| enmorph::Entry::new((low >> 16) as u16, low as u16)),
            )
        }
        _ => OnceLock::new(),
    };
    untracked(
        py,
        Analysis {
            word,
            lemma,
            prob,
            source,
            tag,
            ud,
            entry,
            handle: Analyzer::handle(&analyzer),
        },
    )
}

/// The analyzer of analyses in pickle: kept once for all the analyses of a list, it restores the
/// analyzer of the dictionary of the package or of the file at `path` with its own words
#[pyclass(frozen, module = "enmorph")]
struct SavedAnalyzer {
    /// A string, as a path of `pathlib` of one system does not unpickle on another
    path: Option<OsString>,
    verify: bool,
    /// The own words of the analyzer as pickle keeps them, one object for all its analyses
    words: Option<Py<PyString>>,
}

#[pymethods]
impl SavedAnalyzer {
    fn __reduce__<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let restore = restorer(py, &RESTORE_ANALYSES_ANALYZER, "_analyses_analyzer")?;
        let (path, verify) = (self.path.clone(), self.verify);
        let state = match &self.words {
            Some(words) => (path, verify, words.clone_ref(py)).into_pyobject(py)?,
            None => (path, verify).into_pyobject(py)?,
        };
        Ok((restore, state))
    }
}

/// Restores the analyzer of analyses from pickle: the analyzer of the file at `path` with the own
/// words `words` that the process has, otherwise a new one; of the dictionary of the package
/// without a path or if the file is gone or no longer loads
#[pyfunction]
#[pyo3(signature = (path=None, verify=false, words=None))]
fn _analyses_analyzer(
    py: Python<'_>,
    path: Option<PathBuf>,
    verify: bool,
    words: Option<&str>,
) -> PyResult<Py<Analyzer>> {
    let words = words
        .map(OwnWordList::from_text)
        .transpose()?
        .unwrap_or_default();
    let restore = |path: Option<PathBuf>| match (path, words.is_empty()) {
        (None, true) => package(py),
        (Some(path), true) => shared(py, path, verify),
        (path, false) => with_own_words(py, path, verify, words.clone()),
    };
    let Some(path) = path else {
        return restore(None);
    };
    match restore(Some(path)) {
        Err(err)
            if err.is_instance_of::<PyOSError>(py) || err.is_instance_of::<PyValueError>(py) =>
        {
            restore(None)
        }
        result => result,
    }
}

/// An analyzer with own words that pickle saved or restored: the path of its dictionary and the
/// words identify it
struct OwnAnalyzer {
    path: PathBuf,
    words: Arc<OwnWordList>,
    analyzer: Py<PyWeakrefReference>,
}

/// The analyzer with own words `words` of the dictionary of the package or of the file at `path`
/// that the process has, otherwise a new one, kept for later unpickling
fn with_own_words(
    py: Python<'_>,
    path: Option<PathBuf>,
    verify: bool,
    words: OwnWordList,
) -> PyResult<Py<Analyzer>> {
    let path = dictionary_path(py, path)?;
    let found = lock(py, &OWN)
        .iter()
        .filter(|own| own.path == path && *own.words == words)
        .filter_map(|own| own.analyzer.bind(py).upgrade())
        .filter_map(|analyzer| analyzer.cast_into::<Analyzer>().ok())
        .find(|analyzer| !verify || analyzer.get().verified);
    if let Some(analyzer) = found {
        return Ok(analyzer.unbind());
    }
    // The analyzer is made without the lock: adding many words lets other threads run
    let analyzer = Bound::new(py, Analyzer::create(py, Some(path), verify, words)?)?;
    Analyzer::words_text(&analyzer)?;
    let mut kept = lock(py, &KEPT);
    let dropped = (kept.len() == KEPT_ANALYZERS)
        .then(|| kept.pop_front())
        .flatten();
    kept.push_back(analyzer.clone().unbind());
    // An analyzer is let go after the lock: freeing it runs code of Python
    drop(kept);
    drop(dropped);
    Ok(analyzer.unbind())
}

/// Own words, their samples and the parts of speech of the samples in the order given: the fields
/// one after another in one string and their ends, NO_POS in the end of a part of speech not given
#[derive(Clone, Default, PartialEq, Eq)]
struct OwnWordList {
    text: String,
    ends: Vec<u32>,
}

/// The bit of the end of a part of speech that is not given
const NO_POS: u32 = 1 << 31;

impl OwnWordList {
    fn push(&mut self, word: &str, sample: &str, pos: Option<&str>) -> PyResult<()> {
        // The parts of speech without spaces around them, as the dictionary reads them
        let pos = pos.map(|pos| match pos.split(',').all(|part| part.trim() == part) {
            true => Cow::Borrowed(pos),
            false => Cow::Owned(pos.split(',').map(str::trim).collect::<Vec<_>>().join(",")),
        });
        for (field, given) in [
            (word, true),
            (sample, true),
            (pos.as_deref().unwrap_or_default(), pos.is_some()),
        ] {
            self.text.push_str(field);
            let end = (u32::try_from(self.text.len()).ok())
                .filter(|&end| end < NO_POS)
                .ok_or_else(|| PyValueError::new_err("the own words are too long"))?;
            self.ends.push(if given { end } else { end | NO_POS });
        }
        Ok(())
    }

    fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// The words as pickle keeps them: a line of each, its word, sample and part of speech, if
    /// given, separated by tabs. No field of the words of an analyzer has a tab or a line break:
    /// the dictionary refuses such a word or sample, and a part of speech is trimmed
    fn text(&self) -> String {
        let mut text = String::with_capacity(self.text.len() + self.ends.len());
        for (word, sample, pos) in self.iter() {
            text.extend([word, "\t", sample]);
            if let Some(pos) = pos {
                text.extend(["\t", pos]);
            }
            text.push('\n');
        }
        text
    }

    /// The words of the text that `text` makes
    fn from_text(text: &str) -> PyResult<Self> {
        let mut own = OwnWordList {
            text: String::with_capacity(text.len()),
            ends: Vec::with_capacity(3 * text.matches('\n').count()),
        };
        for line in text.split_terminator('\n') {
            let mut fields = line.splitn(3, '\t');
            let (Some(word), Some(sample)) = (fields.next(), fields.next()) else {
                return Err(PyValueError::new_err(
                    "the own words of the pickle are damaged",
                ));
            };
            own.push(word, sample, fields.next())?;
        }
        Ok(own)
    }

    /// Own words: the word, the sample and the part of speech of each
    fn iter(&self) -> impl Iterator<Item = (&str, &str, Option<&str>)> {
        let field = |start: u32, end: u32| self.text.get(start as usize..(end & !NO_POS) as usize);
        (self.ends.as_chunks::<3>().0.iter())
            .enumerate()
            .map(move |(at, ends)| {
                let start = if at == 0 {
                    0
                } else {
                    self.ends[3 * at - 1] & !NO_POS
                };
                let (word, sample) = (ends[0], ends[1]);
                (
                    field(start, word).unwrap_or_default(),
                    field(word, sample).unwrap_or_default(),
                    (ends[2] & NO_POS == 0).then(|| field(sample, ends[2]).unwrap_or_default()),
                )
            })
    }
}

/// Own words of a mapping "word - sample or (sample, part of speech)"; the pair is a tuple or a list,
/// as JSON gives it
fn own_words(words: Option<&Bound<'_, PyAny>>) -> PyResult<OwnWordList> {
    let Some(words) = words.filter(|words| !words.is_none()) else {
        return Ok(OwnWordList::default());
    };
    let wrong = || PyTypeError::new_err("words must map strings to strings or pairs of strings");
    let items = words
        .call_method0(PyString::intern(words.py(), "items"))
        .map_err(|_| wrong())?;
    let mut own = OwnWordList::default();
    for item in items.try_iter()? {
        let (word, sample): (Bound<'_, PyAny>, Bound<'_, PyAny>) = item?.extract()?;
        let word: String = word.extract().map_err(|_| wrong())?;
        let (sample, pos) = match sample.extract::<String>() {
            Ok(sample) => (sample, None),
            Err(_) => {
                let pair: Vec<String> = sample.extract().map_err(|_| wrong())?;
                let [sample, pos] = <[String; 2]>::try_from(pair).map_err(|_| wrong())?;
                (sample, Some(pos))
            }
        };
        own.push(&word, &sample, pos.as_deref())?;
    }
    Ok(own)
}

/// The analyzer of the dictionary of the package, shared in the process
fn package(py: Python<'_>) -> PyResult<Py<Analyzer>> {
    let analyzer = once(py, &PACKAGE, || {
        Py::new(py, Analyzer::new(py, None, false, None)?)
    })?;
    Ok(analyzer.clone_ref(py))
}

/// The analyzer of the file at `path` that the process shares, verified with `verify`
fn shared(py: Python<'_>, path: PathBuf, verify: bool) -> PyResult<Py<Analyzer>> {
    let known = lock(py, &FILES)
        .get(&path)
        .and_then(|reference| reference.bind(py).upgrade());
    if let Some(analyzer) = known.and_then(|known| known.cast_into::<Analyzer>().ok())
        && (!verify || analyzer.get().verified)
    {
        return Ok(analyzer.unbind());
    }
    // The dictionary is loaded without the lock: the loading lets other threads run
    let analyzer = Bound::new(py, Analyzer::new(py, Some(path.clone()), verify, None)?)?;
    let reference = PyWeakrefReference::new(&analyzer)?.unbind();
    let mut files = lock(py, &FILES);
    files.retain(|_, known| known.bind(py).upgrade().is_some());
    files.insert(path, reference);
    Ok(analyzer.unbind())
}

/// The absolute path to the dictionary file `path`, by default the dictionary of the package: pickle
/// may restore the analyzer in another working directory
fn dictionary_path(py: Python<'_>, path: Option<PathBuf>) -> PyResult<PathBuf> {
    match path {
        Some(path) => Ok(std::path::absolute(&path).unwrap_or(path)),
        None => default_path(py),
    }
}

/// Morphological analyzer of English
///
/// Description:
///     Finds the analyses of a word form, the most probable first. The dictionary finds a word in
///     any case and as written otherwise: "cafe" is not "café", while the typographic apostrophe
///     is "'". Punctuation, numbers, abbreviations, addresses and names that the dictionary does
///     not have are analyzed by rules, and the case changes the order: "apple" is first the fruit,
///     "May" the month. Other words in lower case or with a lowercase part before a hyphen are
///     guessed. Analyzers of one dictionary file share the dictionary, and the last one stays
///     loaded without analyzers; an analyzer can be used from several threads, and pickle loads it
///     again from the same file, the dictionary of the package from the package where it is loaded
///
/// Arguments:
///     path (str | os.PathLike | None): Path to a dictionary file; by default the dictionary of the
///         package
///     verify (bool): Check the whole dictionary, for a file of a source that is not trusted: a
///         deliberately crafted file with a right checksum may otherwise make the analysis fail
///     words (Mapping[str, str | Sequence[str]] | None): Own words and their samples: a word
///         takes the forms of the lexemes of a word of the dictionary in the same form, usually the
///         lemma, with the part of speech in a pair, a tuple or a list if the sample has lexemes of
///         several (`{"doomspend": ("spend", "VERB")}` gives `doomspent`; several parts of speech
///         are separated by commas: `"ADJ,NOUN"`). A sample may be an own word given earlier. Own
///         words are analyzed and inflected as words of the dictionary; pickle keeps them
///
/// Raises:
///     FileNotFoundError: If there is no dictionary file
///     OSError: If the dictionary file cannot be read or is not a file
///     ValueError: If the file is no dictionary of enMorph or is damaged, the path has a NUL
///         character, or an own word does not inflect as its sample: the sample is not in the
///         dictionary, has lexemes of several parts of speech and none is given, has no lexemes of
///         a given part of speech or another ending, or the word has a space
///     TypeError: If the path is neither a string nor os.PathLike, verify is not a bool, or words
///         is no mapping of strings to strings or pairs of strings
///
/// Example:
///     >>> from enmorph import Analyzer
///     >>> morph = Analyzer()
///     >>> sorted({analysis.lemma for analysis in morph.analyze("geese")})
///     ['goose']
#[pyclass(frozen, weakref, module = "enmorph")]
struct Analyzer {
    /// The dictionary of the file, or its copy with own words: they share the mapped file and the
    /// models
    dictionary: Arc<enmorph::Dictionary>,
    file: Arc<DictionaryFile>,
    path: PathBuf,
    /// The analyzer was asked to verify its dictionary: pickle keeps it
    verified: bool,
    /// Own words of the dictionary
    words: Arc<OwnWordList>,
    /// The own words in pickle, made once
    words_text: PyOnceLock<Py<PyString>>,
    /// The analyzer of its analyses in pickle, made once: one object for all analyses of a list
    saved_for_analyses: PyOnceLock<Py<SavedAnalyzer>>,
}

#[pymethods]
impl Analyzer {
    #[new]
    #[pyo3(signature = (path=None, *, verify=false, words=None))]
    fn new(
        py: Python<'_>,
        path: Option<PathBuf>,
        verify: bool,
        words: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let words = own_words(words)?;
        Analyzer::create(py, path, verify, words)
    }

    /// Path to the dictionary file
    #[getter]
    fn path<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        py.import("pathlib")?
            .call_method1("Path", (self.path.as_os_str(),))
    }

    /// The part of speech and the features of every UD tag of the dictionary and its rules: the
    /// tags of the examples of `scripts/train_paradigms.py`
    fn _ud_tags(&self) -> Vec<(&str, Vec<(&str, &str)>)> {
        (self.dictionary.ud_tags())
            .map(|tag| (tag.pos(), tag.feats().collect()))
            .collect()
    }

    /// Examples of the training of the paradigm model of `scripts/train_paradigms.py`: the
    /// candidates of guessing of a lowercase word of the dictionary as if the dictionary had not
    /// the word - lemma, number of the UD tag, suffixes of the lemma and the form, length of the
    /// ending, number of word forms, share in the list of the ending and whether it is right
    #[allow(clippy::type_complexity)]
    fn _guess_examples(
        &self,
        word: &str,
    ) -> Vec<(String, u16, String, String, usize, u32, f32, bool)> {
        (self.dictionary.guess_examples(word).into_iter())
            .map(|c| {
                let fields = (c.lemma, c.ud, c.lemma_suffix, c.form_suffix, c.length);
                (
                    fields.0, fields.1, fields.2, fields.3, fields.4, c.count, c.share, c.gold,
                )
            })
            .collect()
    }

    /// Description of the dictionary
    ///
    /// Description:
    ///     The source of the dictionary and its snapshot with its SHA-256, the license, the release
    ///     of Universal Dependencies and the treebanks of the counts of analyses with their
    ///     licenses, as far as the dictionary describes them; for a dictionary with a context
    ///     model, the release and the treebanks it learned from; for a dictionary with a paradigm
    ///     model, the snapshot of the dictionary, the treebanks and the number of the words it
    ///     learned from; and always the number of word forms and the checksum of the file
    ///
    /// Returns:
    ///     dict: The keys source, snapshot, sha256, license, ud_release, treebanks, context,
    ///     paradigms, word_forms and checksum; every access returns a new dict
    ///
    /// Example:
    ///     >>> from enmorph import Analyzer
    ///     >>> info = Analyzer().dictionary_info
    ///     >>> info["source"], info["license"], sorted(info["treebanks"])
    ///     ('Wiktionary', 'CC BY-SA 4.0', ['UD_English-EWT'])
    #[getter]
    fn dictionary_info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let info = PyDict::new(py);
        // The description is JSON of the builder; another one has none of these keys
        let meta = py
            .import(PyString::intern(py, "json"))?
            .call_method1(PyString::intern(py, "loads"), (self.dictionary.meta(),));
        // Only values of the types that the description promises are given
        let text = |value: &Bound<'_, PyAny>| value.is_instance_of::<PyString>();
        // The release and the treebanks with their licenses of the counts or of the context model
        let sources = |info: &Bound<'py, PyDict>, from: &Bound<'py, PyAny>| -> PyResult<()> {
            let Ok(from) = from.cast::<PyDict>() else {
                return Ok(());
            };
            if let Some(release) = from.get_item("release")?
                && text(&release)
            {
                info.set_item("ud_release", release)?;
            }
            if let Some(treebanks) = from.get_item("treebanks")?
                && let Ok(treebanks) = treebanks.cast::<PyDict>()
                && (treebanks.iter()).all(|(name, license)| text(&name) && text(&license))
            {
                info.set_item("treebanks", treebanks)?;
            }
            Ok(())
        };
        let context = PyDict::new(py);
        if let Ok(meta) = &meta
            && let Ok(meta) = meta.cast::<PyDict>()
        {
            for key in ["source", "snapshot", "sha256", "license"] {
                if let Some(value) = meta.get_item(key)?
                    && text(&value)
                {
                    info.set_item(key, value)?;
                }
            }
            if let Some(counts) = meta.get_item("counts")? {
                sources(&info, &counts)?;
            }
            if let Some(model) = meta.get_item("context")? {
                sources(&context, &model)?;
            }
        }
        if self.dictionary.has_context() {
            info.set_item("context", context)?;
        }
        // The snapshot of the dictionary and the training parts of the treebanks the paradigm model
        // learned from, and the number of its words
        if self.dictionary.has_paradigm_model() {
            let paradigms = PyDict::new(py);
            if let Ok(meta) = &meta
                && let Ok(meta) = meta.cast::<PyDict>()
                && let Some(model) = meta.get_item("paradigms")?
                && let Ok(model) = model.cast::<PyDict>()
            {
                for key in ["snapshot", "sha256"] {
                    if let Some(value) = model.get_item(key)?
                        && text(&value)
                    {
                        paradigms.set_item(key, value)?;
                    }
                }
                if let Some(treebanks) = model.get_item("treebanks")?
                    && let Ok(treebanks) = treebanks.cast::<PyDict>()
                    && (treebanks.iter()).all(|(name, digest)| text(&name) && text(&digest))
                {
                    paradigms.set_item("treebanks", treebanks)?;
                }
                if let Some(words) = model.get_item("words")?
                    && words.is_exact_instance_of::<PyInt>()
                {
                    paradigms.set_item("words", words)?;
                }
            }
            info.set_item("paradigms", paradigms)?;
        }
        info.set_item("word_forms", self.dictionary.len())?;
        info.set_item("checksum", self.dictionary.checksum())?;
        Ok(info)
    }

    /// Analyses of a word form
    ///
    /// Description:
    ///     A token that the dictionary does not have gets the analyses of the rules; a word in
    ///     lower case or with a lowercase part before a hyphen that they do not fit is guessed: by
    ///     its last part after a hyphen or by the dictionary words with its ending. A contraction
    ///     is given by its words, as anySeg splits it: "do" and "n't", not "don't"
    ///
    /// Arguments:
    ///     word (str): The word form
    ///
    /// Returns:
    ///     list[Analysis]: The analyses, the most probable first; empty for a token that nothing
    ///     analyzes
    ///
    /// Raises:
    ///     TypeError: If the word is not a string
    ///
    /// Example:
    ///     >>> from enmorph import Analyzer
    ///     >>> morph = Analyzer()
    ///     >>> [(analysis.lemma, analysis.pos) for analysis in morph.analyze("walks")]
    ///     [('walk', 'VERB'), ('walk', 'NOUN'), ('Walks', 'PROPN')]
    ///     >>> [(analysis.lemma, analysis.pos) for analysis in morph.analyze("May")][:2]
    ///     [('May', 'PROPN'), ('may', 'AUX')]
    ///     >>> [(analysis.pos, analysis.source) for analysis in morph.analyze("Qzxw")]
    ///     [('PROPN', 'rule')]
    ///     >>> [(analysis.lemma, analysis.source) for analysis in morph.analyze("glorpiest")]
    ///     [('glorpy', 'guess'), ('glorpey', 'guess')]
    ///     >>> morph.analyze("qzxw")
    ///     []
    fn analyze(slf: &Bound<'_, Self>, word: &Bound<'_, PyAny>) -> PyResult<Vec<Py<Analysis>>> {
        let (this, word) = (slf.get(), text(word)?);
        this.convert(
            slf.py(),
            &Analyzer::handle(slf),
            this.dictionary.analyze(&word),
        )
    }

    /// Analyses of a list of word forms
    ///
    /// Description:
    ///     The same as analyze for every word form. The analyses are Python objects, so threads
    ///     speed it up little; lemmatize releases the GIL
    ///
    /// Arguments:
    ///     words (Iterable[str]): The word forms
    ///
    /// Returns:
    ///     list[list[Analysis]]: The analyses of every word form
    ///
    /// Raises:
    ///     TypeError: If a string or bytes are given instead of a collection of words, or a word is
    ///         not a string
    ///
    /// Example:
    ///     >>> from enmorph import Analyzer
    ///     >>> analyses = Analyzer().analyze_many(["geese", "qzxw"])
    ///     >>> [analysis.lemma for analysis in analyses[0]], analyses[1]
    ///     (['goose'], [])
    fn analyze_many<'py>(
        slf: &Bound<'py, Self>,
        words: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let (py, this, handle) = (slf.py(), slf.get(), Analyzer::handle(slf));
        let mut words = Words::new(words)?;
        let result = PyList::empty(py);
        while words.next_chunk()? {
            let analyses = py.detach(|| {
                (words.texts.iter())
                    .map(|word| this.dictionary.analyze(word))
                    .collect::<Vec<_>>()
            });
            for analyses in analyses {
                let list = PyList::new(py, this.convert(py, &handle, analyses)?)?;
                // A list of analyses refers to no tracked object, and a list per word would make
                // the collector go over all of them again and again
                // SAFETY: the pointer is a live list, a type with `Py_TPFLAGS_HAVE_GC`, which may be
                // untracked at any time; its deallocation untracks it again safely
                unsafe { pyo3::ffi::PyObject_GC_UnTrack(list.as_ptr().cast()) };
                result.append(list)?;
            }
            py.check_signals()?;
        }
        Ok(result)
    }

    /// Lemmas of a list of word forms
    ///
    /// Description:
    ///     The lemma of the first analysis; a word without analyses comes back in lower case. The
    ///     words are given as with analyze ("do" and "n't" of "don't"). The analysis goes without
    ///     the GIL
    ///
    /// Arguments:
    ///     words (Iterable[str]): The word forms
    ///
    /// Returns:
    ///     list[str]: The lemmas
    ///
    /// Raises:
    ///     TypeError: If a string or bytes are given instead of a collection of words, or a word is
    ///         not a string
    ///
    /// Example:
    ///     >>> from enmorph import Analyzer
    ///     >>> Analyzer().lemmatize(["MICE", "went", "Qzxw", "qzxw"])
    ///     ['mouse', 'go', 'Qzxw', 'qzxw']
    fn lemmatize<'py>(
        &self,
        py: Python<'py>,
        words: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let mut words = Words::new(words)?;
        // Equal lemmas are one string object: a list of the lemmas of a corpus takes much less memory
        let mut strings: HashMap<String, Py<PyString>> = HashMap::new();
        let result = PyList::empty(py);
        while words.next_chunk()? {
            let lemmas = py.detach(|| {
                (words.texts.iter())
                    .map(|word| {
                        let analysis = self.dictionary.analyze(word).into_iter().next();
                        analysis.map(|analysis| analysis.lemma)
                    })
                    .collect::<Vec<_>>()
            });
            for (number, lemma) in lemmas.into_iter().enumerate() {
                let lemma = match lemma {
                    Some(lemma) => lemma,
                    // A word with lone surrogates comes back with them
                    None => match words.original(number) {
                        Some(word) => {
                            result.append(word.call_method0(PyString::intern(py, "lower"))?)?;
                            continue;
                        }
                        None => words.texts[number].to_lowercase(),
                    },
                };
                let object = match strings.get(&lemma) {
                    Some(object) => object.clone_ref(py),
                    None => {
                        let object = PyString::new(py, &lemma).unbind();
                        strings.insert(lemma, object.clone_ref(py));
                        object
                    }
                };
                result.append(object)?;
            }
            py.check_signals()?;
        }
        Ok(result)
    }

    /// Analyses of the words of a sentence in context
    ///
    /// Description:
    ///     The analyses of analyze ordered by the context model: by the probability of their
    ///     part of speech and features in this sentence, so the first is the one the model chose by
    ///     the words around. Analyses that differ only in the lemma ("dog" and "Dog") share that
    ///     probability by their probabilities in analyze and keep their order, and a guessed
    ///     analysis also weighs by its probability in analyze. The analyses that the chosen
    ///     analyses of the neighbors rule out are left out: "'s" before "been" or "got" and "'d"
    ///     before a past participle are only "have" ("it's been", "I'd seen"), and "was" after "I"
    ///     is of the first person. The words are those of one sentence in order, each analyzed on
    ///     its own ("do" and "n't", as anySeg gives "don't"); the first word with a letter or a
    ///     digit starts the sentence, where a capital says nothing of the case of the lemma ("The",
    ///     "May"). A sentence longer than 256 words is analyzed by parts of about 256. The
    ///     analysis goes without the GIL
    ///
    /// Arguments:
    ///     words (Iterable[str]): The words of the sentence
    ///
    /// Returns:
    ///     list[list[Analysis]]: The analyses of every word
    ///
    /// Raises:
    ///     TypeError: If a string or bytes are given instead of a collection of words, or a word is
    ///         not a string
    ///     ValueError: If the dictionary has no context model
    ///
    /// Example:
    ///     >>> from enmorph import Analyzer
    ///     >>> sentence = Analyzer().analyze_sentence(["I", "can", "fish"])
    ///     >>> [(analyses[0].lemma, analyses[0].pos) for analyses in sentence]
    ///     [('I', 'PRON'), ('can', 'AUX'), ('fish', 'VERB')]
    fn analyze_sentence<'py>(
        slf: &Bound<'py, Self>,
        words: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyList>> {
        let (py, this, handle) = (slf.py(), slf.get(), Analyzer::handle(slf));
        let mut words = Words::new(words)?;
        let mut texts = Vec::new();
        // An iterator of C code runs no Python code that would see Ctrl+C
        while words.next_chunk()? {
            texts.append(&mut words.texts);
            py.check_signals()?;
        }
        drop(words);
        let sentence = (py.detach(|| this.dictionary.analyze_sentence(&texts)))
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let result = PyList::empty(py);
        for analyses in sentence {
            let list = PyList::new(py, this.convert(py, &handle, analyses)?)?;
            // SAFETY: as in analyze_many, a list of analyses refers to no tracked object
            unsafe { pyo3::ffi::PyObject_GC_UnTrack(list.as_ptr().cast()) };
            result.append(list)?;
        }
        Ok(result)
    }

    /// Analysis of a document of the anySeg segmenter
    ///
    /// Description:
    ///     Fills the columns lemma, upos and feats of the words of the document with the analysis
    ///     of every word that the context model chooses in its sentence, the first of
    ///     analyze_sentence, and returns the document; with context=False the analyses are ordered
    ///     as analyze orders them. The first word with a letter or a digit starts its sentence: a
    ///     capital there says nothing of the case of the lemma ("The", "May"). The words of a
    ///     multiword token are analyzed by the token: "do" of "don't" is an auxiliary, "'s" after a
    ///     pronoun is a verb, after "let" the pronoun "us" and after a noun a possessive, and
    ///     "that" of "that's" is a pronoun. A word without analyses gets its lower case as the
    ///     lemma and the part of speech X; the earlier values of the columns are replaced. The
    ///     document is an anyseg.Document or an object with the same column("form"),
    ///     multiword_tokens (a token has words, a word has index), sentences (a sentence has words)
    ///     and set_columns; without sentences the document is one sentence. The analysis goes
    ///     without the GIL
    ///
    /// Arguments:
    ///     document (anyseg.Document): The document
    ///     context (bool): Choose the analyses by the context model; True by default
    ///
    /// Returns:
    ///     anyseg.Document: The same document, filled
    ///
    /// Raises:
    ///     ValueError: If the words of the multiword tokens or the first words of the sentences
    ///         are not words of the document in order, or the analysis is in context and the
    ///         dictionary has no context model
    ///     TypeError: If the object is not a document, a form is not a string, or the index of a
    ///         word is not an integer
    ///
    /// Example:
    ///     >>> from anyseg import Segmenter
    ///     >>> from enmorph import Analyzer
    ///     >>> document = Analyzer().annotate(Segmenter("en").segment("That's Bush's dog."))
    ///     >>> [(word.form, word.lemma, word.upos) for word in document.words]
    ///     [('That', 'that', 'PRON'), ("'s", 'be', 'AUX'), ('Bush', 'Bush', 'PROPN'), ("'s", "'s", 'PART'), ('dog', 'dog', 'NOUN'), ('.', '.', 'PUNCT')]
    #[pyo3(signature = (document, *, context = true))]
    fn annotate<'py>(
        &self,
        py: Python<'py>,
        document: &Bound<'py, PyAny>,
        context: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        if context && !self.dictionary.has_context() {
            return Err(PyValueError::new_err(
                "the dictionary has no context model: annotate with context=False",
            ));
        }
        let column = document_attribute(document, &PyString::intern(py, "column"))?;
        let set_columns = document_attribute(document, &PyString::intern(py, "set_columns"))?;
        let mut words = Words::new(&column.call1(("form",))?)?;
        let mut forms = Vec::new();
        while words.next_chunk()? {
            forms.append(&mut words.texts);
            py.check_signals()?;
        }
        drop(words);
        let multiword = multiword_tokens(document, forms.len())?;
        let starts = sentence_starts(document, forms.len())?;
        // Every token by its words
        let mut tokens: Vec<Range<usize>> = Vec::with_capacity(forms.len());
        let mut multiword = multiword.into_iter().peekable();
        let mut word = 0;
        while word < forms.len() {
            let range = (multiword.next_if(|range| range.start == word)).unwrap_or(word..word + 1);
            word = range.end;
            tokens.push(range);
        }
        // The sentences by tokens: a sentence starts with the token of its first word
        let mut bounds = vec![0];
        let mut next_start = starts
            .into_iter()
            .skip_while(|&start| start == 0)
            .peekable();
        for (number, range) in tokens.iter().enumerate() {
            if next_start.next_if(|&start| start <= range.start).is_some() {
                while next_start.next_if(|&start| start <= range.start).is_some() {}
                bounds.push(number);
            }
        }
        bounds.push(tokens.len());
        bounds.dedup();
        let columns = self.columns(py, &forms, &tokens, &bounds, context)?;
        set_columns.call((), Some(&columns))?;
        Ok(document.clone())
    }

    /// Whether the dictionary has the word form
    ///
    /// Description:
    ///     Whether analyze finds the word form in the dictionary or among the own words, not by the
    ///     rules or a guess; case does not matter
    ///
    /// Arguments:
    ///     word (str): The word form
    ///
    /// Returns:
    ///     bool: Whether the dictionary has it
    ///
    /// Raises:
    ///     TypeError: If the word is not a string
    ///
    /// Example:
    ///     >>> from enmorph import Analyzer
    ///     >>> morph = Analyzer()
    ///     >>> morph.is_known("Mice"), morph.is_known("qzxw")
    ///     (True, False)
    fn is_known(&self, word: &Bound<'_, PyAny>) -> PyResult<bool> {
        Ok(self.dictionary.is_known(&text(word)?))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Analyzer(path={})",
            py_repr(py, &self.path.display().to_string())?
        ))
    }

    fn __copy__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }

    fn __deepcopy__<'py>(slf: Bound<'py, Self>, _memo: &Bound<'py, PyAny>) -> Bound<'py, Self> {
        slf
    }

    /// Pickle keeps the path, the check and the own words: the dictionary is loaded again from the
    /// file. The dictionary of the package is kept without its path: another environment takes its
    /// own
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        let py = slf.py();
        let restore = restorer(py, &RESTORE_ANALYZER, "_analyzer")?;
        let this = slf.get();
        let path = (this.path != default_path(py)?).then(|| this.path.as_os_str());
        let verified = this.verified;
        let state = match this.words.is_empty() {
            true => (path, verified).into_pyobject(py)?,
            false => (path, verified, Analyzer::words_text(slf)?).into_pyobject(py)?,
        };
        Ok((restore, state))
    }
}

/// Restores an analyzer from pickle, of the dictionary of the package without a path; an analyzer
/// with own words that the process has is taken
#[pyfunction]
#[pyo3(signature = (path, verify=false, words=None))]
fn _analyzer(
    py: Python<'_>,
    path: Option<PathBuf>,
    verify: bool,
    words: Option<&str>,
) -> PyResult<Py<Analyzer>> {
    let words = words
        .map(OwnWordList::from_text)
        .transpose()?
        .unwrap_or_default();
    match words.is_empty() {
        true => Py::new(py, Analyzer::new(py, path, verify, None)?),
        false => with_own_words(py, path, verify, words),
    }
}

impl Analyzer {
    /// The columns lemma, upos and feats of the words of a document: `tokens` by their words,
    /// `bounds` - the first token of every sentence and the number of tokens
    fn columns<'py>(
        &self,
        py: Python<'py>,
        forms: &[String],
        tokens: &[Range<usize>],
        bounds: &[usize],
        context: bool,
    ) -> PyResult<Bound<'py, PyDict>> {
        // A part of speech, features and a lemma are one string object for all their words, and
        // the columns are filled by chunks: a large document takes much less memory
        let mut strings: HashMap<&str, Bound<'py, PyString>> = HashMap::new();
        let mut lemma_strings: HashMap<String, Bound<'py, PyString>> = HashMap::new();
        let (lemmas, parts, feats) = (PyList::empty(py), PyList::empty(py), PyList::empty(py));
        let mut fields = Vec::with_capacity(CHUNK);
        let mut sentence = 0;
        while sentence + 1 < bounds.len() {
            // Sentences of about CHUNK words: Ctrl+C is checked between them
            let first = tokens[bounds[sentence]].start;
            let mut last = sentence + 1;
            while last + 1 < bounds.len() && tokens[bounds[last]].start - first < CHUNK {
                last += 1;
            }
            let group = &bounds[sentence..=last];
            sentence = last;
            py.detach(|| {
                let parts: Vec<Vec<&[String]>> = (group.windows(2))
                    .map(|range| {
                        (tokens[range[0]..range[1]].iter())
                            .map(|words| &forms[words.clone()])
                            .collect()
                    })
                    .collect();
                let sentences: Vec<&[&[String]]> = parts.iter().map(Vec::as_slice).collect();
                self.dictionary
                    .sentences_fields(&sentences, context, &mut fields)
            })
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
            for field in fields.drain(..) {
                let mut string = |text| {
                    (strings.entry(text))
                        .or_insert_with(|| PyString::new(py, text))
                        .clone()
                };
                parts.append(string(field.pos))?;
                feats.append(field.feats.map(string))?;
                let lemma = match lemma_strings.get(&field.lemma) {
                    Some(lemma) => lemma.clone(),
                    None => {
                        let lemma = PyString::new(py, &field.lemma);
                        lemma_strings.insert(field.lemma, lemma.clone());
                        lemma
                    }
                };
                lemmas.append(lemma)?;
            }
            py.check_signals()?;
        }
        let columns = PyDict::new(py);
        columns.set_item(PyString::intern(py, "lemma"), lemmas)?;
        columns.set_item(PyString::intern(py, "upos"), parts)?;
        columns.set_item(PyString::intern(py, "feats"), feats)?;
        Ok(columns)
    }

    /// An analyzer of the dictionary of the package or of the file at `path`, with own words
    /// `words` in a copy of it
    fn create(
        py: Python<'_>,
        path: Option<PathBuf>,
        verify: bool,
        words: OwnWordList,
    ) -> PyResult<Self> {
        let path = dictionary_path(py, path)?;
        let file = Analyzer::file(py, &path)?;
        if verify && let Err(err) = py.detach(|| file.verify()) {
            // A rejected file does not stay open: on Windows it could be neither replaced nor deleted
            (lock(py, &LOADED).last).take_if(|last| Arc::ptr_eq(last, &file));
            return Err(load_error(&path, err));
        }
        let mut dictionary = Arc::clone(&file.dictionary);
        if !words.is_empty() {
            let samples = words.iter().map(|(word, sample, pos)| {
                let sample = match pos {
                    Some(pos) => enmorph::Sample::from((sample, pos)),
                    None => enmorph::Sample::from(sample),
                };
                (word, sample)
            });
            // Many words take a while: other threads run meanwhile
            let copy = py
                .detach(|| (*file.dictionary).clone().with_words(samples))
                .map_err(|err| PyValueError::new_err(err.to_string()))?;
            dictionary = Arc::new(copy);
        }
        Ok(Analyzer {
            dictionary,
            file,
            path,
            verified: verify,
            words: Arc::new(words),
            words_text: PyOnceLock::new(),
            saved_for_analyses: PyOnceLock::new(),
        })
    }

    /// The dictionary of the file at `path`, loaded unless the process has it
    fn file(py: Python<'_>, path: &Path) -> PyResult<Arc<DictionaryFile>> {
        if path.as_os_str().as_encoded_bytes().contains(&0) {
            return Err(PyValueError::new_err(
                "The path to the dictionary has a NUL character",
            ));
        }
        // Opening a pipe or a device would wait for its writer
        if std::fs::metadata(path).is_ok_and(|meta| !meta.is_file() && !meta.is_dir()) {
            return Err(PyOSError::new_err((
                EINVAL,
                "The path to the dictionary is not a file",
                path.display().to_string(),
            )));
        }
        let key = FileKey::new(path);
        if let Some(file) = key.as_ref().and_then(|key| shared_file(py, key, None)) {
            return Ok(file);
        }
        let dictionary = py
            .detach(|| enmorph::Dictionary::open(path))
            .map_err(|err| load_error(path, err))?;
        let file = Arc::new(DictionaryFile::new(py, dictionary));
        // Another thread may have loaded it meanwhile
        let shared = key.and_then(|key| shared_file(py, &key, Some(Arc::clone(&file))));
        Ok(shared.unwrap_or(file))
    }

    /// The own words in pickle, made once: the analyzer becomes the one that unpickling of its
    /// words takes in this process
    fn words_text(analyzer: &Bound<'_, Analyzer>) -> PyResult<Py<PyString>> {
        let (py, this) = (analyzer.py(), analyzer.get());
        let text = once(py, &this.words_text, || {
            let text = PyString::new(py, &this.words.text()).unbind();
            let reference = PyWeakrefReference::new(analyzer)?.unbind();
            let mut own = lock(py, &OWN);
            own.retain(|known| known.analyzer.bind(py).upgrade().is_some());
            own.push(OwnAnalyzer {
                path: this.path.clone(),
                words: Arc::clone(&this.words),
                analyzer: reference,
            });
            Ok(text)
        })?;
        Ok(text.clone_ref(py))
    }

    /// The handle of the analyzer for the analyses of this thread: one per analyzer and thread
    /// while its analyses live
    fn handle(slf: &Bound<'_, Self>) -> Arc<Handle> {
        let address = slf.as_ptr() as usize;
        let new = || {
            Arc::new(Handle {
                analyzer: slf.clone().unbind(),
            })
        };
        // A thread that is ending has no handles: the handle is made without keeping it
        HANDLES
            .try_with(|handles| {
                let mut handles = handles.borrow_mut();
                let found = (handles.slots.iter())
                    .filter(|(known, _)| *known == address)
                    .find_map(|(_, handle)| handle.upgrade());
                if let Some(handle) = found {
                    return handle;
                }
                let slot = match (handles.slots.iter())
                    .position(|(_, handle)| handle.strong_count() == 0)
                {
                    Some(slot) => slot,
                    None => {
                        let slot = handles.next;
                        handles.next = (slot + 1) % HANDLE_SLOTS;
                        slot
                    }
                };
                let handle = new();
                handles.slots[slot] = (address, Arc::downgrade(&handle));
                handle
            })
            .unwrap_or_else(|_| new())
    }

    /// The analyzer of its analyses in pickle, made once: the dictionary of the package is kept
    /// without its path, so another environment takes its own
    fn saved_for_analyses(analyzer: &Bound<'_, Analyzer>) -> PyResult<Py<SavedAnalyzer>> {
        let (py, this) = (analyzer.py(), analyzer.get());
        let saved = once(py, &this.saved_for_analyses, || {
            let path = (this.path != default_path(py)?).then(|| this.path.clone().into_os_string());
            let words = match this.words.is_empty() {
                true => None,
                false => Some(Analyzer::words_text(analyzer)?),
            };
            Py::new(
                py,
                SavedAnalyzer {
                    verify: path.is_some() && this.verified,
                    path,
                    words,
                },
            )
        })?;
        Ok(saved.clone_ref(py))
    }

    /// Analyses for Python; `handle` is the handle of this analyzer
    fn convert(
        &self,
        py: Python<'_>,
        handle: &Arc<Handle>,
        analyses: Vec<enmorph::Analysis>,
    ) -> PyResult<Vec<Py<Analysis>>> {
        analyses
            .into_iter()
            .filter_map(|analysis| {
                let &tag = self.file.tags.get(usize::from(analysis.ud))?;
                Some(Analysis {
                    word: analysis.word,
                    lemma: analysis.lemma,
                    prob: analysis.prob,
                    source: analysis.source.as_str(),
                    tag,
                    ud: Some(analysis.ud),
                    entry: OnceLock::from(analysis.entry),
                    handle: Arc::clone(handle),
                })
            })
            .map(|analysis| untracked(py, analysis))
            .collect()
    }
}

/// A function of the module that pickle calls to restore an object, looked up once
fn restorer<'py>(
    py: Python<'py>,
    cell: &'static PyOnceLock<Py<PyAny>>,
    name: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let function = once(py, cell, || {
        Ok(py.import("enmorph._enmorph")?.getattr(name)?.unbind())
    })?;
    Ok(function.bind(py).clone())
}

/// Names or values for a message: in order, separated by commas
fn listed<'a>(items: impl IntoIterator<Item = &'a String>) -> String {
    (items.into_iter())
        .map(String::as_str)
        .collect::<Vec<_>>()
        .join(", ")
}

/// An analysis as a Python object that the garbage collector does not track. An analysis refers
/// only to its analyzer, which refers to no analysis, so it can close no cycle; tracking hundreds
/// of thousands of them takes much of the time of `analyze_many`
fn untracked(py: Python<'_>, analysis: Analysis) -> PyResult<Py<Analysis>> {
    let object = Py::new(py, analysis)?;
    let pointer = object.as_ptr();
    // SAFETY: the pointer is a live object; untracking an object of a type with
    // `Py_TPFLAGS_HAVE_GC` is allowed at any time, and its deallocation untracks it again safely
    unsafe {
        let flags = pyo3::ffi::PyType_GetFlags(pyo3::ffi::Py_TYPE(pointer));
        if flags & pyo3::ffi::Py_TPFLAGS_HAVE_GC != 0 {
            pyo3::ffi::PyObject_GC_UnTrack(pointer.cast());
        }
    }
    Ok(object)
}

thread_local! {
    /// The panic hook of the module prints nothing in this thread
    static QUIET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` without the message of a panic that it catches, as `verify` catches the panic of a
/// damaged automaton: the hook of the module keeps the messages of other threads and code
fn quiet<T>(f: impl FnOnce() -> T) -> T {
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let default = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !QUIET.with(std::cell::Cell::get) {
                default(info);
            }
        }));
    });
    /// Lets the hook print again when `f` ends, by a return or a panic
    struct Loud;
    impl Drop for Loud {
        fn drop(&mut self) {
            QUIET.with(|quiet| quiet.set(false));
        }
    }
    QUIET.with(|quiet| quiet.set(true));
    let _loud = Loud;
    f()
}

/// Version of the crate as PEP 440 writes it: `0.1.0-dev.12` is `0.1.0.dev12`
fn package_version() -> String {
    env!("CARGO_PKG_VERSION").replace("-dev.", ".dev")
}

fn py_repr(py: Python<'_>, value: &str) -> PyResult<String> {
    Ok(PyString::new(py, value).repr()?.to_string())
}

/// An error of reading a file is an OSError with errno and the file name (Python picks the subclass
/// by errno), a wrong format is a ValueError
fn load_error(path: &Path, err: enmorph::Error) -> PyErr {
    let enmorph::Error::Io(err) = err else {
        return PyValueError::new_err(format!("{}: {err}", path.display()));
    };
    let message = match err.kind() {
        ErrorKind::NotFound => "No dictionary file".to_owned(),
        // Windows reports a directory as a lack of access
        ErrorKind::IsADirectory => "The path to the dictionary is a directory".to_owned(),
        ErrorKind::PermissionDenied if path.is_dir() => {
            "The path to the dictionary is a directory".to_owned()
        }
        ErrorKind::PermissionDenied => "No access to the dictionary file".to_owned(),
        _ => err.to_string(),
    };
    let filename = path.display().to_string();
    match err.raw_os_error() {
        #[cfg(windows)]
        Some(code) => PyOSError::new_err((0, message, filename, code)),
        #[cfg(not(windows))]
        Some(errno) => PyOSError::new_err((errno, message, filename)),
        None => PyOSError::new_err(format!("{message}: {filename}")),
    }
}

/// The command `enmorph` with `args`: its exit code. The core parses the arguments, reads the files
/// and writes the result; the default dictionary is the one of the package
#[pyfunction]
fn _main(py: Python<'_>, args: Vec<std::ffi::OsString>) -> PyResult<u8> {
    let path = default_path(py)?;
    let version = package_version();
    Ok(py.detach(|| enmorph::cli::run(args, &version, Some(&path))))
}

fn default_path(py: Python<'_>) -> PyResult<PathBuf> {
    let init: PathBuf = py.import("enmorph")?.getattr("__file__")?.extract()?;
    Ok(init.with_file_name("data").join("en.dict"))
}

/// Words of an iterable, read in chunks: the input is not copied whole
struct Words<'py> {
    /// Fused: an iterator that has ended is not asked again, as `sys.stdin` would wait for more
    iterator: std::iter::Fuse<Bound<'py, PyIterator>>,
    /// Number of the words read
    read: usize,
    /// The words of the chunk
    texts: Vec<String>,
    /// Words of the chunk with lone surrogates, by their numbers in it
    originals: Vec<(usize, Bound<'py, PyString>)>,
}

impl<'py> Words<'py> {
    fn new(words: &Bound<'py, PyAny>) -> PyResult<Self> {
        if words.is_instance_of::<PyString>() {
            return Err(PyTypeError::new_err(
                "Expected a collection of words, not a string: pass a list of words",
            ));
        }
        if words.is_instance_of::<PyBytes>() || words.is_instance_of::<PyByteArray>() {
            return Err(type_error(
                "Expected a collection of words: pass a list of strings",
                words,
            ));
        }
        let iterator = words.try_iter().map_err(|err| {
            if err.is_instance_of::<PyTypeError>(words.py()) {
                type_error("Expected a collection of words", words)
            } else {
                err
            }
        })?;
        Ok(Words {
            iterator: iterator.fuse(),
            read: 0,
            texts: Vec::with_capacity(CHUNK),
            originals: Vec::new(),
        })
    }

    /// Reads the next chunk of words; false at the end
    fn next_chunk(&mut self) -> PyResult<bool> {
        self.texts.clear();
        self.originals.clear();
        for word in self.iterator.by_ref().take(CHUNK) {
            let word = word?;
            if !word.is_instance_of::<PyString>() {
                return Err(PyTypeError::new_err(format!(
                    "Every word must be a string: item {} is {}",
                    self.read,
                    word.get_type().name()?
                )));
            }
            let word = word.cast_into::<PyString>()?;
            let (text, replaced) = lossy(&word)?;
            if replaced {
                self.originals.push((self.texts.len(), word));
            }
            self.texts.push(text);
            self.read += 1;
        }
        Ok(!self.texts.is_empty())
    }

    /// The word of the chunk with lone surrogates as Python has it
    fn original(&self, number: usize) -> Option<&Bound<'py, PyString>> {
        let at = (self.originals)
            .binary_search_by_key(&number, |&(known, _)| known)
            .ok()?;
        Some(&self.originals[at].1)
    }
}

/// A Python string as a Rust string, and whether it changed: a lone surrogate (`surrogateescape`,
/// `os.fsdecode`) is U+FFFD
fn lossy(word: &Bound<'_, PyString>) -> PyResult<(String, bool)> {
    if let Ok(text) = word.to_str() {
        return Ok((text.to_owned(), false));
    }
    let encoded = word.call_method1("encode", ("utf-16-le", "surrogatepass"))?;
    let bytes = encoded.extract::<Vec<u8>>()?;
    let units: Vec<u16> = bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&pair| u16::from_le_bytes(pair))
        .collect();
    Ok((String::from_utf16_lossy(&units), true))
}

/// A word as a Rust string; lone surrogates are replaced with U+FFFD
fn text(word: &Bound<'_, PyAny>) -> PyResult<String> {
    let Ok(word) = word.cast::<PyString>() else {
        return Err(type_error("A word must be a string", word));
    };
    Ok(lossy(word)?.0)
}

/// The first words of the sentences of a document in order, from its `sentences`; without them
/// the document is one sentence
fn sentence_starts(document: &Bound<'_, PyAny>, count: usize) -> PyResult<Vec<usize>> {
    let py = document.py();
    let name = PyString::intern(py, "sentences");
    if !document.hasattr(&name)? {
        return Ok(vec![0]);
    }
    let sentences = document.getattr(name)?;
    let unordered = || {
        PyValueError::new_err(
            "The first words of the sentences must be words of the document in order",
        )
    };
    let mut starts = Vec::new();
    for sentence in sentences.try_iter()? {
        let words = sentence_attribute(&sentence?, &PyString::intern(py, "words"))?;
        // A sentence without words starts nothing
        let Some(word) = words.try_iter()?.next() else {
            continue;
        };
        let index = sentence_attribute(&word?, &PyString::intern(py, "index"))?;
        let index = word_index(&index).ok_or_else(unordered)??;
        if index >= count || starts.last().is_some_and(|&last| index <= last) {
            return Err(unordered());
        }
        starts.push(index);
    }
    Ok(starts)
}

/// The multiword tokens of a document: the words of every token, consecutive words of the
/// `count` words of the document in order
fn multiword_tokens(document: &Bound<'_, PyAny>, count: usize) -> PyResult<Vec<Range<usize>>> {
    let py = document.py();
    let unordered = || {
        PyValueError::new_err(
            "The words of the multiword tokens must be consecutive words of the document in order",
        )
    };
    let (mut tokens, mut next) = (Vec::new(), 0);
    for token in
        document_attribute(document, &PyString::intern(py, "multiword_tokens"))?.try_iter()?
    {
        let token = token?;
        let mut range: Option<Range<usize>> = None;
        for word in token_attribute(&token, &PyString::intern(py, "words"))?.try_iter()? {
            let index = token_attribute(&word?, &PyString::intern(py, "index"))?;
            let index = word_index(&index).ok_or_else(unordered)??;
            range = match range {
                None if index >= next => Some(index..index + 1),
                Some(range) if index == range.end => Some(range.start..index + 1),
                _ => return Err(unordered()),
            };
        }
        // A token without words gives no words
        let Some(range) = range else { continue };
        if range.end > count {
            return Err(unordered());
        }
        next = range.end;
        tokens.push(range);
    }
    Ok(tokens)
}

/// The index of a word: `None` if it is out of the document (negative or past isize), a
/// `TypeError` if it is not an integer
fn word_index(index: &Bound<'_, PyAny>) -> Option<PyResult<usize>> {
    match index.extract::<isize>() {
        Err(err) if err.is_instance_of::<PyOverflowError>(index.py()) => None,
        Err(_) => Some(Err(type_error(
            "The index of a word must be an integer",
            index,
        ))),
        Ok(index) => index.try_into().ok().map(Ok),
    }
}

/// An attribute of a document: an object without it is not a document
fn document_attribute<'py>(
    document: &Bound<'py, PyAny>,
    name: &Bound<'py, PyString>,
) -> PyResult<Bound<'py, PyAny>> {
    document.getattr(name).map_err(|err| {
        attribute_error(
            err,
            "Expected an anyseg.Document or an object with column(), multiword_tokens and set_columns()",
            document,
        )
    })
}

/// An attribute of a multiword token or of its word: `words`, `index`
fn token_attribute<'py>(
    object: &Bound<'py, PyAny>,
    name: &Bound<'py, PyString>,
) -> PyResult<Bound<'py, PyAny>> {
    object.getattr(name).map_err(|err| {
        let message = format!("A multiword token has words, and a word has index: no {name}");
        attribute_error(err, &message, object)
    })
}

/// An attribute of a sentence or of its word: `words`, `index`
fn sentence_attribute<'py>(
    object: &Bound<'py, PyAny>,
    name: &Bound<'py, PyString>,
) -> PyResult<Bound<'py, PyAny>> {
    object.getattr(name).map_err(|err| {
        let message = format!("A sentence has words, and a word has index: no {name}");
        attribute_error(err, &message, object)
    })
}

/// A `TypeError` for an object without an attribute, caused by the `AttributeError`: a mistake
/// inside a property of the object raises it too
fn attribute_error(err: PyErr, message: &str, object: &Bound<'_, PyAny>) -> PyErr {
    let py = object.py();
    if !err.is_instance_of::<PyAttributeError>(py) {
        return err;
    }
    let error = type_error(message, object);
    error.set_cause(py, Some(err));
    error
}

fn type_error(message: &str, value: &Bound<'_, PyAny>) -> PyErr {
    let name = value
        .get_type()
        .name()
        .map_or_else(|_| "?".into(), |name| name.to_string());
    PyTypeError::new_err(format!("{message}, not {name}"))
}

#[pymodule]
fn _enmorph(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Analyzer>()?;
    m.add_class::<Analysis>()?;
    m.add("FormNotFoundError", m.py().get_type::<FormNotFoundError>())?;
    m.add_function(wrap_pyfunction!(_analysis, m)?)?;
    m.add_function(wrap_pyfunction!(_analyzer, m)?)?;
    m.add_function(wrap_pyfunction!(_analyses_analyzer, m)?)?;
    m.add_function(wrap_pyfunction!(_main, m)?)?;
    m.add("__version__", package_version())?;
    m.add(
        "__all__",
        ["Analysis", "Analyzer", "FormNotFoundError", "__version__"],
    )?;
    Ok(())
}
