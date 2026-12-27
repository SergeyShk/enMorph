//! The `enmorph` command: morphological analysis of text from files and the standard input

use std::cell::{Cell, RefCell};
use std::ffi::OsString;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyseg::{ConlluWriter, Document, Segmenter, Span, read_conllu};

use crate::dictionary::{SENTENCE_GROUP, one_line, set_fields};
use crate::{Analysis, Dictionary, Sample};

const HELP: &str = "\
enmorph - morphological analysis of English text: lemmas, parts of speech and Universal
Dependencies features

Usage: enmorph [options] [file ...]

Files are read one after another; without files and in place of \"-\" the standard input is
read, in UTF-8. The result goes to the standard output or to the file of -o. Every word gets
the analysis that the context model chooses in its sentence; the first word of a sentence and
the words of a multiword token (don't, it's) are analyzed by their place.

Options:
  -f, --format FORMAT      output format:
                             lemmas - the lemmas of the words of a sentence on a line, a blank
                             line between paragraphs (default)
                             conllu - CoNLL-U: the lemma, the part of speech and the features
                             of the first analysis of every word
                             tsv - a word, its lemma, part of speech, features and the
                             probability of the analysis, separated by tabs; a blank line after
                             every sentence
                             jsonl - JSON Lines: a sentence per line, all analyses of every
                             word
  -i, --input INPUT        input:
                             text - text: a blank line ends a paragraph, the anySeg segmenter
                             finds the tokens, their words and the sentences (default)
                             tokens - a token per line, a blank line between sentences; a token
                             gets its words from the segmenter (don't is do and n't)
                             conllu - CoNLL-U: LEMMA, UPOS and FEATS are filled
      --no-context         order the analyses of a word by the dictionary, without the context
                           model
  -d, --dictionary FILE    enMorph dictionary file (default: the dictionary of the package)
  -w, --words FILE         own words: per line a word and its sample (a word of the dictionary in
                           the same form) separated by a tab, and the part of speech if the
                           sample has lexemes of several; the option may repeat
  -o, --output FILE        write the result to a file
  -h, --help               show this help and exit
  -V, --version            show the version and exit
";

/// Runs the command with `args` (without the name of the program) and returns the exit code: 0 on
/// success, 1 on an error of reading the dictionary or a file or of writing, 2 on wrong arguments.
/// `version` is printed by `--version`; `dictionary` is the default dictionary, without it the
/// dictionary of the crate `enmorph-dict-en`
pub fn run(args: Vec<OsString>, version: &str, dictionary: Option<&Path>) -> u8 {
    let closed = closed_stdout();
    let mut output = BufWriter::new(io::stdout().lock());
    execute(
        args,
        version,
        dictionary,
        closed,
        true,
        &mut io::stdin().lock(),
        &mut output,
        &mut io::stderr(),
    )
}

/// The standard output is closed (`>&-`): writing to it would fail without an error. A Rust
/// program finds it open on /dev/null, as the runtime opens the closed standard descriptors there;
/// the module of Python finds it closed
#[cfg(unix)]
fn closed_stdout() -> bool {
    use std::os::fd::AsFd;
    // EBADF, the same number on Linux, macOS and the BSDs: a closed descriptor
    io::stdout()
        .as_fd()
        .try_clone_to_owned()
        .is_err_and(|err| err.raw_os_error() == Some(9))
}

#[cfg(not(unix))]
fn closed_stdout() -> bool {
    false
}

/// The size of a read of the input, of the longest piece of a line given at once and of the
/// pieces of tokens and CoNLL-U analyzed at once
#[cfg(not(test))]
const INPUT_BUFFER: usize = 1 << 16;
#[cfg(test)]
const INPUT_BUFFER: usize = 1 << 9;

/// Output format
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Lemmas,
    Conllu,
    Tsv,
    Jsonl,
}

/// Input kind
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Text,
    Tokens,
    Conllu,
}

#[derive(Debug, PartialEq)]
enum Command {
    Help,
    Version,
    Run {
        format: Format,
        input: Input,
        context: bool,
        dictionary: Option<PathBuf>,
        words: Vec<PathBuf>,
        output: Option<PathBuf>,
        files: Vec<OsString>,
    },
}

fn parse(args: Vec<OsString>) -> Result<Command, String> {
    let (mut format, mut input, mut dictionary, mut output) =
        (Format::Lemmas, Input::Text, None, None);
    let (mut words, mut files) = (Vec::new(), Vec::new());
    let (mut options, mut context) = (true, true);
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let bytes = arg.as_encoded_bytes();
        if !options || !bytes.starts_with(b"-") || bytes == b"-" {
            files.push(arg);
            continue;
        }
        // An option with an attached value not in UTF-8 would be taken for a file
        let Some(option) = arg.to_str().map(str::to_owned) else {
            return Err(format!(
                "cannot read the option {}: give its value as a separate argument",
                arg.to_string_lossy()
            ));
        };
        let (name, inline) = match option.split_once('=') {
            Some((name, value)) if option.starts_with("--") => (name, Some(value)),
            _ if !option.starts_with("--") && option.len() > 2 => option
                .split_at_checked(2)
                .map_or((option.as_str(), None), |(name, value)| (name, Some(value))),
            _ => (option.as_str(), None),
        };
        let mut value = || -> Result<OsString, String> {
            match inline {
                Some(value) => Ok(value.into()),
                None => args
                    .next()
                    .ok_or_else(|| format!("option {name} needs a value")),
            }
        };
        match name {
            "--" => options = false,
            "-h" | "--help" if inline.is_none() => return Ok(Command::Help),
            "-V" | "--version" if inline.is_none() => return Ok(Command::Version),
            "-f" | "--format" => {
                format = match value()?.to_str() {
                    Some("lemmas") => Format::Lemmas,
                    Some("conllu") => Format::Conllu,
                    Some("tsv") => Format::Tsv,
                    Some("jsonl") => Format::Jsonl,
                    other => return Err(unknown("format", other, "lemmas, conllu, tsv, jsonl")),
                }
            }
            "-i" | "--input" => {
                input = match value()?.to_str() {
                    Some("text") => Input::Text,
                    Some("tokens") => Input::Tokens,
                    Some("conllu") => Input::Conllu,
                    other => return Err(unknown("input", other, "text, tokens, conllu")),
                }
            }
            "--no-context" if inline.is_none() => context = false,
            "-d" | "--dictionary" => dictionary = Some(PathBuf::from(value()?)),
            "-w" | "--words" => words.push(PathBuf::from(value()?)),
            "-o" | "--output" => {
                output = Some(value()?)
                    .filter(|value| value != "-")
                    .map(PathBuf::from);
            }
            _ => return Err(format!("unknown option {option}")),
        }
    }
    Ok(Command::Run {
        format,
        input,
        context,
        dictionary,
        words,
        output,
        files,
    })
}

fn unknown(what: &str, value: Option<&str>, known: &str) -> String {
    format!(
        "unknown {what} {}, expected one of: {known}",
        value.unwrap_or("?")
    )
}

#[allow(clippy::too_many_arguments)]
fn execute(
    args: Vec<OsString>,
    version: &str,
    default: Option<&Path>,
    closed: bool,
    // `stdin` and `stdout` are the standard streams of the process: they are compared with the
    // files
    standard: bool,
    stdin: &mut dyn Read,
    stdout: &mut dyn Write,
    stderr: &mut dyn Write,
) -> u8 {
    // A message to stderr: if it is closed too, there is no one to tell
    let mut report = |message: String| drop(writeln!(stderr, "enmorph: {message}"));
    let (format, input, context, dictionary, words, output_path, files) = match parse(args) {
        Ok(Command::Run {
            format,
            input,
            context,
            dictionary,
            words,
            output,
            files,
        }) => (format, input, context, dictionary, words, output, files),
        Ok(Command::Help | Command::Version) if closed => {
            report("the standard output is closed".to_owned());
            return 1;
        }
        Ok(Command::Help) => {
            let written = stdout
                .write_all(HELP.as_bytes())
                .and_then(|()| stdout.flush());
            return written.map_or_else(|err| write_error(&err, &mut report), |()| 0);
        }
        Ok(Command::Version) => {
            let written = writeln!(stdout, "enmorph {version}").and_then(|()| stdout.flush());
            return written.map_or_else(|err| write_error(&err, &mut report), |()| 0);
        }
        Err(message) => {
            report(format!("{message}\nHelp: enmorph --help"));
            return 2;
        }
    };
    let dictionary_path = dictionary.as_deref().or(default);
    // A dictionary given by the user may come from anywhere: its automata are checked
    let loaded = load(dictionary_path, dictionary.is_some(), context);
    let dictionary = match loaded.and_then(|dictionary| add_words(dictionary, &words)) {
        Ok(dictionary) => dictionary,
        Err(message) => {
            report(message);
            return 1;
        }
    };
    let files = if files.is_empty() {
        vec![OsString::from("-")]
    } else {
        files
    };
    if closed && output_path.is_none() {
        report("the standard output is closed".to_owned());
        return 1;
    }
    // The output file is created anew and the standard output may be appended to: an input or the
    // dictionary it would overwrite or grow is not read. A device (/dev/null, /dev/stdout in a
    // terminal) is neither
    let sources: Vec<Handle> = (files.iter())
        .filter_map(|file| match file == "-" {
            true => standard.then_some(Handle::Stdin),
            false => Some(Handle::Path(Path::new(file))),
        })
        .chain(dictionary_path.map(Handle::Path))
        .chain(words.iter().map(|path| Handle::Path(path)))
        .collect();
    let target = match &output_path {
        Some(path) => Some(Handle::Path(path)),
        None => standard.then_some(Handle::Stdout),
    };
    if let Some(target) = target
        && metadata(target).is_some_and(|metadata| metadata.is_file())
        && sources.iter().any(|&source| same_file(target, source))
    {
        report(match &output_path {
            Some(path) => format!(
                "{}: the output file is an input file, the dictionary or a file of own words",
                path.display()
            ),
            None => {
                "the standard output is an input file, the dictionary or a file of own words".into()
            }
        });
        return 1;
    }
    let mut file_output;
    let output: &mut dyn Write = match &output_path {
        Some(path) => match File::create(path) {
            Ok(file) => {
                file_output = BufWriter::new(file);
                &mut file_output
            }
            Err(err) => {
                report(format!("{}: {}", path.display(), open_error(path, &err)));
                return 1;
            }
        },
        None => stdout,
    };
    let output = Output {
        writer: RefCell::new(output),
        pending: Cell::new(false),
        error: Cell::new(None),
    };
    let segmenter = Segmenter::new("en").expect("anyseg is built with the feature en");
    let mut writer = Writer {
        dictionary: &dictionary,
        segmenter: &segmenter,
        format,
        input,
        context,
        output: &output,
        conllu: ConlluWriter::new(),
        paragraphs: 0,
        continued: false,
        tokens: Vec::new(),
        sentence_starts: Vec::new(),
        ready: 0,
        lines: String::new(),
        first_line: 0,
        next_line: 0,
        out: String::new(),
        group: Vec::new(),
        group_start: 0,
        report: &mut report,
        name: String::new(),
        wrong: false,
    };
    let mut code = 0;
    for file in files {
        let path = Path::new(&file);
        let name = path.display().to_string();
        writer.name.clone_from(&name);
        let result = if file == "-" {
            writer.process(stdin)
        } else {
            match File::open(path) {
                Ok(mut opened) => writer.process(&mut opened),
                Err(err) => Err(Failure::Open(open_error(path, &err))),
            }
        };
        if std::mem::take(&mut writer.wrong) {
            code = 1;
        }
        let report = &mut writer.report;
        match result {
            Ok(None) => {}
            Ok(Some(line)) => {
                report(format!(
                    "{name}: line {line}: not UTF-8, the wrong bytes are replaced with U+FFFD"
                ));
                code = 1;
            }
            Err(Failure::Open(message)) => {
                report(format!("{name}: {message}"));
                code = 1;
            }
            Err(Failure::Read(err)) => {
                report(format!("{name}: {}", describe(&err)));
                code = 1;
            }
            Err(Failure::Encoding(line)) => {
                report(format!("{name}: the file is not in UTF-8 (line {line})"));
                code = 1;
            }
            Err(Failure::Write(err)) => return write_error(&err, report).max(code),
        }
    }
    match output.flush() {
        Ok(()) => code,
        Err(err) => write_error(&err, &mut writer.report).max(code),
    }
}

/// The exit code after an error of writing: a closed pipe (`enmorph ... | head`) is not an error
fn write_error(err: &io::Error, report: &mut impl FnMut(String)) -> u8 {
    if err.kind() == io::ErrorKind::BrokenPipe {
        return 0;
    }
    report(format!("write error: {err}"));
    1
}

/// The dictionary of the file `path`, verified with `verify`; without a path, the dictionary of the
/// crate `enmorph-dict-en`. For the analysis in `context` its context model is read
fn load(path: Option<&Path>, verify: bool, context: bool) -> Result<Dictionary, String> {
    let name = path.map_or(String::new(), |path| format!("{}: ", path.display()));
    let dictionary = match path {
        Some(path) => Dictionary::open(path)
            .and_then(|dictionary| {
                if verify {
                    // The panic of a damaged automaton is an error of the dictionary: its message
                    // is not printed
                    let hook = std::panic::take_hook();
                    std::panic::set_hook(Box::new(|_| {}));
                    let verified = dictionary.verify();
                    std::panic::set_hook(hook);
                    verified?;
                }
                Ok(dictionary)
            })
            .map_err(|err| match err {
                crate::Error::Io(err) => format!("{}: {}", path.display(), open_error(path, &err)),
                err => format!("{}: {err}", path.display()),
            }),
        #[cfg(feature = "bundled")]
        None => Dictionary::bundled().map_err(|err| err.to_string()),
        #[cfg(not(feature = "bundled"))]
        None => Err("no dictionary: give the dictionary file in --dictionary".into()),
    }?;
    if context && let Err(err) = dictionary.analyze_sentence(&["", ""]) {
        return Err(match err {
            crate::Error::Context(_) => {
                format!("{name}the dictionary has no context model: run with --no-context")
            }
            err => format!("{name}{err}"),
        });
    }
    Ok(dictionary)
}

/// The dictionary with the own words of the files `paths`: per line a word, its sample and, if
/// needed, the part of speech, separated by tabs; blank lines and lines of `#` are skipped
fn add_words(dictionary: Dictionary, paths: &[PathBuf]) -> Result<Dictionary, String> {
    // The lines of all files, then the words in one call: every call builds the lookup anew
    let mut texts = Vec::with_capacity(paths.len());
    for path in paths {
        let name = path.display();
        let bytes =
            std::fs::read(path).map_err(|err| format!("{name}: {}", open_error(path, &err)))?;
        let text = String::from_utf8(bytes).map_err(|err| {
            let valid = &err.as_bytes()[..err.utf8_error().valid_up_to()];
            let line = valid.iter().filter(|&&byte| byte == b'\n').count() + 1;
            format!("{name}: line {line}: not UTF-8")
        })?;
        texts.push((path, text));
    }
    let mut words = Vec::new();
    for (path, text) in &texts {
        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        for (number, line) in text.lines().enumerate() {
            if line.trim().is_empty() || line.trim_start().starts_with('#') {
                continue;
            }
            // Spaces around the fields align the columns; an empty part of speech is none
            let fields: Vec<&str> = line.split('\t').map(str::trim).collect();
            let word = match *fields.as_slice() {
                [word, like] | [word, like, ""] => (word, Sample::from(like)),
                [word, like, pos] => (word, Sample::from((like, pos))),
                _ => {
                    return Err(format!(
                        "{}: line {}: a word and its sample separated by a tab are needed",
                        path.display(),
                        number + 1
                    ));
                }
            };
            words.push((path, number + 1, word));
        }
    }
    // The line of the word being added, for an error
    let at = Cell::new(0);
    let added = dictionary.with_words(words.iter().enumerate().map(|(index, &(_, _, word))| {
        at.set(index);
        word
    }));
    added.map_err(|err| match words.get(at.get()) {
        Some((path, line, _)) => format!("{}: line {line}: {err}", path.display()),
        None => err.to_string(),
    })
}

/// An error of input and output in plain words for the frequent cases
fn describe(err: &io::Error) -> String {
    match err.kind() {
        io::ErrorKind::NotFound => "no such file".into(),
        io::ErrorKind::PermissionDenied => "permission denied".into(),
        io::ErrorKind::IsADirectory => "is a directory".into(),
        _ => err.to_string(),
    }
}

/// The error of opening a file: on Windows a directory fails to open with «permission denied»
fn open_error(path: &Path, err: &io::Error) -> String {
    if path.is_dir() {
        "is a directory".into()
    } else {
        describe(err)
    }
}

/// A file that the command reads or writes
#[derive(Clone, Copy)]
enum Handle<'a> {
    Path(&'a Path),
    Stdin,
    Stdout,
}

/// The metadata of the file of a handle, `None` if it cannot be read
fn metadata(handle: Handle) -> Option<std::fs::Metadata> {
    match handle {
        Handle::Path(path) => opened_metadata(path).ok(),
        Handle::Stdin => descriptor_metadata(&io::stdin()),
        Handle::Stdout => descriptor_metadata(&io::stdout()),
    }
}

/// The metadata of the file that a standard stream refers to: by the descriptor, as /dev/stdin on
/// macOS is a file of devfs, not the redirected file
#[cfg(unix)]
fn descriptor_metadata(stream: &impl std::os::fd::AsFd) -> Option<std::fs::Metadata> {
    let descriptor = stream.as_fd().try_clone_to_owned().ok()?;
    File::from(descriptor).metadata().ok()
}

#[cfg(windows)]
fn descriptor_metadata(stream: &impl std::os::windows::io::AsHandle) -> Option<std::fs::Metadata> {
    let handle = stream.as_handle().try_clone_to_owned().ok()?;
    File::from(handle).metadata().ok()
}

#[cfg(not(any(unix, windows)))]
fn descriptor_metadata<T>(_stream: &T) -> Option<std::fs::Metadata> {
    None
}

/// The metadata of the file a path opens: on macOS /dev/stdin and /dev/fd/N are files of devfs with
/// a device of their own, which stand for the files open in the process. A pipe or a socket is not
/// opened, which could wait
#[cfg(unix)]
fn opened_metadata(path: &Path) -> io::Result<std::fs::Metadata> {
    use std::os::unix::fs::FileTypeExt;
    let metadata = std::fs::metadata(path)?;
    let kind = metadata.file_type();
    if kind.is_fifo() || kind.is_socket() {
        return Ok(metadata);
    }
    // A standard stream open only for writing opens so too
    File::open(path)
        .or_else(|_| File::options().append(true).open(path))
        .and_then(|file| file.metadata())
        .or(Ok(metadata))
}

#[cfg(not(unix))]
fn opened_metadata(path: &Path) -> io::Result<std::fs::Metadata> {
    std::fs::metadata(path)
}

/// Two handles are one file. On Unix the device and the number of the file decide, so that a hard
/// link and a symbolic link are the same file
#[cfg(unix)]
fn same_file(a: Handle, b: Handle) -> bool {
    use std::os::unix::fs::MetadataExt;
    let id = |handle| metadata(handle).map(|metadata| (metadata.dev(), metadata.ino()));
    id(a).is_some_and(|a| Some(a) == id(b))
}

/// Two handles are one file. On Windows a file is its canonical path or, for a hard link and a
/// standard stream, which have no other, its times and size: the index of a file needs an unstable
/// API
#[cfg(windows)]
fn same_file(a: Handle, b: Handle) -> bool {
    use std::os::windows::fs::MetadataExt;
    if let (Handle::Path(a), Handle::Path(b)) = (a, b)
        && let (Ok(a), Ok(b)) = (std::fs::canonicalize(a), std::fs::canonicalize(b))
        && a == b
    {
        return true;
    }
    let stamp = |handle| {
        metadata(handle).map(|metadata| {
            (
                metadata.creation_time(),
                metadata.last_write_time(),
                metadata.file_size(),
            )
        })
    };
    stamp(a).is_some_and(|a| Some(a) == stamp(b))
}

/// Two handles are one file elsewhere: by the canonical path; a standard stream is not known
#[cfg(not(any(unix, windows)))]
fn same_file(a: Handle, b: Handle) -> bool {
    match (a, b) {
        (Handle::Path(a), Handle::Path(b)) => {
            match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
                (Ok(a), Ok(b)) => a == b,
                _ => false,
            }
        }
        _ => false,
    }
}

enum Failure {
    /// The file does not open: the message
    Open(String),
    Read(io::Error),
    /// The file is in another encoding: UTF-16, or wrong bytes before the first line of UTF-8; the
    /// line where it shows
    Encoding(usize),
    Write(io::Error),
}

impl From<io::Error> for Failure {
    fn from(err: io::Error) -> Self {
        Failure::Write(err)
    }
}

/// The output, which the input flushes before a read that may wait
struct Output<'o> {
    writer: RefCell<&'o mut dyn Write>,
    /// There is output after the last flush
    pending: Cell<bool>,
    /// The error of a flush before a read, which ends the reading
    error: Cell<Option<io::Error>>,
}

impl Output<'_> {
    fn write(&self, bytes: &[u8]) -> io::Result<()> {
        self.pending.set(true);
        self.writer.borrow_mut().write_all(bytes)
    }

    fn flush_pending(&self) -> io::Result<()> {
        if self.pending.replace(false) {
            self.writer.borrow_mut().flush()?;
        }
        Ok(())
    }

    fn flush(&self) -> io::Result<()> {
        self.pending.set(false);
        self.writer.borrow_mut().flush()
    }
}

/// The input in UTF-8, by lines: for the stream of the segmenter it is a reader, for tokens and
/// CoNLL-U the lines are taken one by one. Before the first line of UTF-8 with non-ASCII
/// characters, NUL and wrong bytes mean another encoding (cp1252, UTF-16 without BOM) and end the
/// reading; after it the wrong bytes of a damaged line become U+FFFD. Before a read of the input,
/// which may wait, the output is flushed, so that the command can be kept open and fed text
struct Decoder<'a, 'o> {
    reader: &'a mut dyn Read,
    output: &'a Output<'o>,
    /// The bytes read and not yet decoded, from `at`
    raw: Vec<u8>,
    at: usize,
    /// The input ended: in a terminal a read after the end would wait for another Ctrl+D
    end: bool,
    /// The lines decoded for the stream and not yet given, from `given`, and the error after them
    ready: Vec<u8>,
    given: usize,
    error: Option<io::Error>,
    /// The number of the line decoded last, from 1, and whether the next piece starts a line
    number: usize,
    starts: bool,
    utf8: bool,
    /// The first damaged line, and the line in another encoding that ended the reading
    invalid: Option<usize>,
    foreign: Option<usize>,
}

impl<'a, 'o> Decoder<'a, 'o> {
    fn new(reader: &'a mut dyn Read, output: &'a Output<'o>) -> Self {
        Decoder {
            reader,
            output,
            raw: Vec::new(),
            at: 0,
            end: false,
            ready: Vec::new(),
            given: 0,
            error: None,
            number: 0,
            starts: true,
            utf8: false,
            invalid: None,
            foreign: None,
        }
    }

    /// Reads the start of the input, where its encoding shows: ASCII at the start of a file in
    /// another encoding is not written. `false` - the input is empty
    fn start(&mut self) -> io::Result<bool> {
        self.fill()?;
        if let Some(line) = foreign_encoding(&self.raw) {
            return Err(self.foreign_at(line));
        }
        Ok(!self.raw.is_empty())
    }

    fn foreign_at(&mut self, line: usize) -> io::Error {
        self.foreign = Some(line);
        io::Error::new(io::ErrorKind::InvalidData, "not UTF-8")
    }

    /// Reads more of the input, after the output is flushed
    fn fill(&mut self) -> io::Result<()> {
        if let Err(err) = self.output.flush_pending() {
            self.output.error.set(Some(err));
            return Err(io::Error::other("the output failed"));
        }
        self.raw.drain(..self.at);
        self.at = 0;
        let length = self.raw.len();
        self.raw.resize(length + INPUT_BUFFER, 0);
        let read = loop {
            match self.reader.read(&mut self.raw[length..]) {
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                read => break read,
            }
        };
        self.raw.truncate(length + *read.as_ref().unwrap_or(&0));
        self.end = read? == 0;
        Ok(())
    }

    /// The length of the next line with its line break (LF, CR or CRLF) in the bytes read, or of
    /// a piece of a line longer than INPUT_BUFFER, which ends before a character, and whether the
    /// line ends; `None` if more of the input is needed
    fn next_end(&self) -> Option<(usize, bool)> {
        let rest = &self.raw[self.at..];
        let window = &rest[..rest.len().min(INPUT_BUFFER)];
        match window
            .iter()
            .position(|&byte| byte == b'\n' || byte == b'\r')
        {
            Some(at) if rest[at] == b'\r' => match rest.get(at + 1) {
                Some(b'\n') => Some((at + 2, true)),
                Some(_) => Some((at + 1, true)),
                // The line feed of CRLF may come with the next read
                None => self.end.then_some((at + 1, true)),
            },
            Some(at) => Some((at + 1, true)),
            None if rest.len() >= INPUT_BUFFER => {
                let cut = (1..INPUT_BUFFER).rev().find(|&at| rest[at] & 0xC0 != 0x80);
                Some((cut.unwrap_or(INPUT_BUFFER), false))
            }
            None => (self.end && !rest.is_empty()).then_some((rest.len(), true)),
        }
    }

    /// The next line or piece of a line is decoded without a read of the input
    fn complete(&self) -> bool {
        self.end || self.next_end().is_some()
    }

    /// Decodes the next line or piece of a line into `out`: `Some(true)` - the line ended, `None` -
    /// the input did
    fn decode(&mut self, out: &mut Vec<u8>) -> io::Result<Option<bool>> {
        let (length, ended) = loop {
            if let Some(found) = self.next_end() {
                break found;
            }
            if self.end {
                return Ok(None);
            }
            self.fill()?;
        };
        let first = std::mem::replace(&mut self.starts, ended);
        self.number += usize::from(first);
        let line = &self.raw[self.at..self.at + length];
        let valid = std::str::from_utf8(line).is_ok();
        if !self.utf8 && (!valid || line.contains(&0)) {
            return Err(self.foreign_at(self.number));
        }
        if valid {
            self.utf8 |= !line.is_ascii();
            out.extend_from_slice(line);
        } else {
            self.invalid.get_or_insert(self.number);
            out.extend_from_slice(String::from_utf8_lossy(line).as_bytes());
        }
        self.at += length;
        Ok(Some(ended))
    }

    /// The failure of the reading that ended with `err`
    fn failure(&self, err: io::Error) -> Failure {
        match (self.foreign, self.output.error.take()) {
            (Some(line), _) => Failure::Encoding(line),
            (None, Some(err)) => Failure::Write(err),
            (None, None) => Failure::Read(err),
        }
    }
}

/// The lines that are ready, as many as the buffer of the stream takes: the stream segments them
/// before it reads again
impl Read for Decoder<'_, '_> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        if self.given == self.ready.len() {
            if let Some(err) = self.error.take() {
                return Err(err);
            }
            let mut ready = std::mem::take(&mut self.ready);
            ready.clear();
            self.given = 0;
            loop {
                match self.decode(&mut ready) {
                    Ok(Some(_)) if ready.len() < buffer.len() && self.complete() => {}
                    Ok(_) => break,
                    Err(err) if ready.is_empty() => {
                        self.ready = ready;
                        return Err(err);
                    }
                    // The lines before the error go out first
                    Err(err) => {
                        self.error = Some(err);
                        break;
                    }
                }
            }
            self.ready = ready;
        }
        let length = buffer.len().min(self.ready.len() - self.given);
        buffer[..length].copy_from_slice(&self.ready[self.given..self.given + length]);
        self.given += length;
        Ok(length)
    }
}

struct Writer<'a, 'o> {
    dictionary: &'a Dictionary,
    segmenter: &'a Segmenter,
    format: Format,
    input: Input,
    /// The analyses are ordered by the context model
    context: bool,
    output: &'a Output<'o>,
    conllu: ConlluWriter,
    /// The number of paragraphs written: a blank line goes before the next one in the format
    /// `lemmas`
    paragraphs: usize,
    /// The next tokens go on with the paragraph of the tokens of the file written before
    continued: bool,
    /// The tokens not yet written, the first token of every sentence, and the number of the tokens
    /// of the complete sentences among them
    tokens: Vec<String>,
    sentence_starts: Vec<usize>,
    ready: usize,
    /// The lines of CoNLL-U up to the last blank line not yet written, and the number of the first
    lines: String,
    first_line: usize,
    /// The number of the line after the last blank one of CoNLL-U
    next_line: usize,
    /// The output of a sentence, kept between the pieces: a block of its own for each would not be
    /// given back
    out: String,
    /// The analyses of the words of the sentences of a document from the sentence `group_start`
    /// for JSON Lines, `SENTENCE_GROUP` at a time
    group: Vec<Vec<Vec<Analysis>>>,
    group_start: usize,
    /// Messages of the errors and the name of the file read for them; a wrong sentence of CoNLL-U
    /// was found in the file
    report: &'a mut dyn FnMut(String),
    name: String,
    wrong: bool,
}

impl Writer<'_, '_> {
    /// Reads the input and writes the analysis of every complete piece: the paragraphs of a text as
    /// the stream of the segmenter gives them, tokens and CoNLL-U by sentences. Returns the number
    /// of the first line that is not UTF-8, whose wrong bytes become U+FFFD
    fn process(&mut self, reader: &mut dyn Read) -> Result<Option<usize>, Failure> {
        let mut decoder = Decoder::new(reader, self.output);
        match decoder.start() {
            Ok(true) => {}
            Ok(false) => return Ok(None),
            Err(err) => return Err(decoder.failure(err)),
        }
        self.conllu.start_document();
        match self.input {
            Input::Text => self.process_text(&mut decoder)?,
            Input::Tokens | Input::Conllu => self.process_lines(&mut decoder)?,
        }
        Ok(decoder.invalid)
    }

    /// The pieces of a text, segmented as the whole text
    fn process_text(&mut self, decoder: &mut Decoder) -> Result<(), Failure> {
        let segmenter = self.segmenter;
        let mut failed = None;
        for piece in segmenter.stream(&mut *decoder) {
            match piece {
                Ok(piece) => {
                    self.write_sentences(piece.document, piece.continued, piece.cut, None)?;
                }
                Err(err) => failed = Some(err),
            }
        }
        failed.map_or(Ok(()), |err| Err(decoder.failure(err)))
    }

    /// Tokens and CoNLL-U, by whole lines
    fn process_lines(&mut self, decoder: &mut Decoder) -> Result<(), Failure> {
        self.tokens.clear();
        self.sentence_starts.clear();
        self.lines.clear();
        (self.ready, self.continued, self.first_line) = (0, false, 1);
        let mut sentence = false;
        let mut bytes = Vec::new();
        while self.read_line(decoder, &mut bytes)? {
            let number = decoder.number;
            let decoded = String::from_utf8_lossy(&bytes);
            let mut line = decoded.trim_end_matches(['\n', '\r']);
            if number == 1 {
                line = line.strip_prefix('\u{feff}').unwrap_or(line);
            }
            if self.input == Input::Tokens {
                if blank(line) {
                    // The tokens up to a blank line are complete sentences
                    sentence = false;
                    self.ready = self.tokens.len();
                    if self.ready >= INPUT_BUFFER / 8 {
                        self.write_ready()?;
                    }
                    continue;
                }
                // The token is up to a tab: a table with the token in its first column is read too
                let token = line.split('\t').next().unwrap_or_default();
                let token = token.trim_matches(is_separator);
                if token.is_empty() {
                    continue;
                }
                if !std::mem::replace(&mut sentence, true) {
                    self.sentence_starts.push(self.tokens.len());
                }
                self.tokens.push(token.to_owned());
                // A list of words without blank lines is not kept whole as one sentence
                let start = self.sentence_starts.last().copied().unwrap_or_default();
                if self.tokens.len() - start >= INPUT_BUFFER / 8 {
                    sentence = false;
                    self.ready = self.tokens.len();
                    self.write_ready()?;
                }
            } else {
                if self.lines.is_empty() {
                    self.first_line = number;
                }
                self.lines.push_str(line);
                self.lines.push('\n');
                if line.trim().is_empty() {
                    // The lines up to a blank one are complete sentences
                    self.ready = self.lines.len();
                    self.next_line = number + 1;
                    if self.ready >= INPUT_BUFFER {
                        self.write_ready()?;
                    }
                }
            }
        }
        if self.input == Input::Tokens {
            self.ready = self.tokens.len();
        } else {
            if !self.lines.ends_with("\n\n") && !self.lines.is_empty() {
                self.lines.push('\n');
            }
            self.ready = self.lines.len();
        }
        self.write_ready()
    }

    /// The next whole line of the input into `bytes`; `false` at its end. Before a read that may
    /// wait for input the complete pieces go out
    fn read_line(&mut self, decoder: &mut Decoder, bytes: &mut Vec<u8>) -> Result<bool, Failure> {
        bytes.clear();
        loop {
            if !decoder.complete() {
                self.write_ready()?;
            }
            match decoder.decode(bytes) {
                Ok(Some(true)) => return Ok(true),
                Ok(Some(false)) => {}
                Ok(None) => return Ok(!bytes.is_empty()),
                Err(err) => {
                    // What is complete before another encoding goes out, as some of it has
                    self.write_ready()?;
                    return Err(decoder.failure(err));
                }
            }
        }
    }

    /// The complete pieces of tokens and CoNLL-U read so far: the tokens of the complete sentences,
    /// the lines of CoNLL-U up to the last blank one
    fn write_ready(&mut self) -> Result<(), Failure> {
        if self.ready == 0 {
            return Ok(());
        }
        if self.input == Input::Tokens {
            let document = self.tokens_document()?;
            self.write_sentences(document, self.continued, false, None)?;
            // The next tokens of the file go on with its paragraph
            self.continued = true;
        } else {
            let rest = self.lines.split_off(self.ready);
            let ready = std::mem::replace(&mut self.lines, rest);
            let first = std::mem::replace(&mut self.first_line, self.next_line);
            self.ready = 0;
            self.write_conllu(&ready, first)?;
        }
        Ok(())
    }

    /// Complete sentences of CoNLL-U from the line `first` of the file: a wrong sentence is reported
    /// and written by `write_unread`, and the next ones go on
    fn write_conllu(&mut self, mut lines: &str, mut first: usize) -> Result<(), Failure> {
        while !lines.is_empty() {
            let err = match read_conllu(lines) {
                Ok(documents) => {
                    for document in documents {
                        self.write_sentences(document, false, false, None)?;
                    }
                    return Ok(());
                }
                Err(err) => err,
            };
            // The wrong sentence is the lines between the blank ones around the wrong line
            let line = err.line.max(1);
            let (mut start, mut end) = (0, lines.len());
            let mut at = 0;
            for (number, text) in (1..).zip(lines.split_inclusive('\n')) {
                at += text.len();
                if text.trim().is_empty() {
                    if number >= line {
                        end = at;
                        break;
                    }
                    start = at;
                }
            }
            // A sentence before it may be wrong too: a text that does not match the words shows
            // only after all the lines are read
            self.write_conllu(&lines[..start], first)?;
            // An error of the whole sentence is on the blank line after it: name its first line
            let blank = (lines.split_inclusive('\n').nth(line - 1)).is_none_or(|text| text == "\n");
            let line = if blank {
                lines[..start].matches('\n').count() + 1
            } else {
                line
            };
            self.report_wrong(first + line - 1, &err.message);
            self.write_unread(&lines[start..end])?;
            first += lines[..end].matches('\n').count();
            lines = &lines[end..];
        }
        Ok(())
    }

    /// A wrong sentence of CoNLL-U, reported at once: the command may be kept open
    fn report_wrong(&mut self, line: usize, message: &str) {
        (self.report)(format!("{}: line {line}: {message}", self.name));
        self.wrong = true;
    }

    /// A sentence of CoNLL-U that anySeg does not read: as it is in CoNLL-U, else the analysis of
    /// the forms of its word lines; without them an empty sentence, so that the sentences of the
    /// output follow those of the input
    fn write_unread(&mut self, lines: &str) -> Result<(), Failure> {
        if self.format == Format::Conllu {
            return Ok(self.output.write(lines.as_bytes())?);
        }
        let forms: Vec<&str> = (lines.lines())
            .filter_map(|line| {
                let mut fields = line.split('\t');
                let (id, form) = (fields.next()?, fields.next()?);
                (fields.count() == 8 && id.parse::<usize>().is_ok())
                    .then(|| form.trim_matches(is_separator))
            })
            .filter(|form| !form.is_empty())
            .collect();
        // The text of JSON Lines is the comment `text`, as of a sentence anySeg reads
        let text = lines.lines().find_map(|line| {
            let rest = line.strip_prefix('#')?.trim_start().strip_prefix("text")?;
            let value = rest.trim_start().strip_prefix('=')?;
            Some(value.strip_prefix(' ').unwrap_or(value))
        });
        if forms.is_empty() {
            if self.format == Format::Jsonl {
                self.out.push_str("{\"text\": ");
                json_string(&mut self.out, text.unwrap_or_default());
                self.out.push_str(", \"words\": []}");
            }
            self.out.push('\n');
            self.output.write(self.out.as_bytes())?;
            self.out.clear();
            return Ok(());
        }
        let document = document_of_tokens(&forms, &[0])?;
        self.write_sentences(document, false, false, text)
    }

    /// The document of the tokens of the complete sentences, taken from the writer: one paragraph,
    /// the tokens joined by spaces, and the words of a token as the segmenter splits it
    fn tokens_document(&mut self) -> Result<Document, Failure> {
        let rest = self.tokens.split_off(self.ready);
        let tokens = std::mem::replace(&mut self.tokens, rest);
        let split = (self.sentence_starts).partition_point(|&start| start < self.ready);
        let rest = (self.sentence_starts.split_off(split).into_iter())
            .map(|start| start - self.ready)
            .collect();
        let starts = std::mem::replace(&mut self.sentence_starts, rest);
        self.ready = 0;
        let document = document_of_tokens(&tokens, &starts)?;
        let words: Vec<(usize, Vec<String>)> = (tokens.iter().enumerate())
            .filter_map(|(index, token)| {
                let alone = self.segmenter.segment(token);
                (alone.tokens().len() == 1 && alone.word_count() > 1).then(|| {
                    let forms = (0..alone.word_count()).map(|word| alone.form(word).to_owned());
                    (index, forms.collect())
                })
            })
            .collect();
        if words.is_empty() {
            return Ok(document);
        }
        (document.with_words(words)).map_err(|err| Failure::Write(io::Error::other(err)))
    }

    /// The sentences of a document in the format of the output, written sentence by sentence: in
    /// the format `lemmas` a blank line goes between the paragraphs of a text. `continued` - the
    /// first paragraph goes on with the last one written, `cut` - the last sentence goes on in the
    /// next piece; `text` is the text of a sentence in JSON Lines in place of that of the document
    fn write_sentences(
        &mut self,
        mut document: Document,
        continued: bool,
        cut: bool,
        text: Option<&str>,
    ) -> Result<(), Failure> {
        let count = document.sentence_count();
        if count == 0 {
            return Ok(());
        }
        let dictionary = self.dictionary;
        // JSON Lines gives all analyses of the words, not their fields
        let fields = match self.format {
            Format::Jsonl => Vec::new(),
            _ => (dictionary.document_fields(&document, self.context)).map_err(io::Error::other)?,
        };
        self.group.clear();
        if self.format == Format::Conllu {
            set_fields(&mut document, &fields).map_err(io::Error::other)?;
            // CoNLL-U goes back with its comments, multiword token lines and empty nodes
            if self.input == Input::Conllu {
                return Ok(self.output.write(document.to_conllu().as_bytes())?);
            }
        }
        self.out.clear();
        for paragraph in 0..document.paragraph_count() {
            let sentences = document.paragraph(paragraph).sentences;
            if paragraph == 0 && continued {
                self.conllu.continue_paragraph();
            } else {
                if self.format == Format::Lemmas && self.input == Input::Text && self.paragraphs > 0
                {
                    self.out.push('\n');
                }
                self.paragraphs += 1;
            }
            for sentence in sentences {
                match self.format {
                    Format::Lemmas => {
                        for (number, word) in document.sentence(sentence).words.enumerate() {
                            if number > 0 {
                                self.out.push(' ');
                            }
                            self.out.push_str(&fields[word].lemma);
                        }
                        self.out.push('\n');
                    }
                    Format::Tsv => {
                        for word in document.sentence(sentence).words {
                            let analysis = &fields[word];
                            let _ = writeln!(
                                self.out,
                                "{}\t{}\t{}\t{}\t{}",
                                one_line(document.form(word)),
                                analysis.lemma,
                                analysis.pos,
                                analysis.feats.unwrap_or("_"),
                                analysis.prob
                            );
                        }
                        self.out.push('\n');
                    }
                    Format::Jsonl => self.json_sentence(&document, sentence, text)?,
                    Format::Conllu => {
                        if cut && sentence + 1 == count {
                            self.conllu.cut_paragraph();
                        }
                        (self.conllu).write(&document, sentence..sentence + 1, &mut self.out);
                    }
                }
                self.output.write(self.out.as_bytes())?;
                self.out.clear();
            }
        }
        Ok(())
    }

    /// A sentence in JSON Lines: its text (not for tokens, which have none) or `text`, and every
    /// word with all its analyses, in the order of the analysis of a document
    fn json_sentence(
        &mut self,
        document: &Document,
        sentence: usize,
        text: Option<&str>,
    ) -> Result<(), Failure> {
        let dictionary = self.dictionary;
        if !(self.group_start..self.group_start + self.group.len()).contains(&sentence) {
            let end = document.sentence_count().min(sentence + SENTENCE_GROUP);
            self.group = (dictionary.document_analyses(document, sentence..end, self.context))
                .map_err(io::Error::other)?;
            self.group_start = sentence;
        }
        self.out.push('{');
        if self.input != Input::Tokens {
            self.out.push_str("\"text\": ");
            let span = document.sentence(sentence).span;
            json_string(
                &mut self.out,
                text.unwrap_or_else(|| span.slice(document.text())),
            );
            self.out.push_str(", ");
        }
        self.out.push_str("\"words\": [");
        let analyses = &self.group[sentence - self.group_start];
        let words = document.sentence(sentence).words;
        for (number, (word, analyses)) in words.zip(analyses).enumerate() {
            if number > 0 {
                self.out.push_str(", ");
            }
            self.out.push_str("{\"word\": ");
            json_string(&mut self.out, document.form(word));
            self.out.push_str(", \"analyses\": [");
            for (index, analysis) in analyses.iter().enumerate() {
                if index > 0 {
                    self.out.push_str(", ");
                }
                json_analysis(&mut self.out, dictionary, analysis);
            }
            self.out.push_str("]}");
        }
        self.out.push_str("]}\n");
        Ok(())
    }
}

/// An analysis in JSON: the fields of `Analysis` of the Python module
fn json_analysis(out: &mut String, dictionary: &Dictionary, analysis: &Analysis) {
    let tag = dictionary.ud_tag(analysis.ud);
    out.push_str("{\"word\": ");
    json_string(out, &analysis.word);
    out.push_str(", \"lemma\": ");
    json_string(out, &analysis.lemma);
    out.push_str(", \"pos\": ");
    json_string(out, tag.map_or("X", |tag| tag.pos()));
    out.push_str(", \"feats\": {");
    for (number, (name, value)) in tag.into_iter().flat_map(|tag| tag.feats()).enumerate() {
        if number > 0 {
            out.push_str(", ");
        }
        json_string(out, name);
        out.push_str(": ");
        json_string(out, value);
    }
    let _ = write!(
        out,
        "}}, \"prob\": {}, \"source\": \"{}\"}}",
        analysis.prob,
        analysis.source.as_str()
    );
}

/// A document of tokens in one paragraph, joined by spaces, with sentences from the tokens `starts`
fn document_of_tokens(tokens: &[impl AsRef<str>], starts: &[usize]) -> Result<Document, Failure> {
    let mut text = String::new();
    let mut spans = Vec::with_capacity(tokens.len());
    for token in tokens {
        if !text.is_empty() {
            text.push(' ');
        }
        // A line break inside a token would end a paragraph
        let token = one_line(token.as_ref());
        spans.push(Span {
            start: text.len(),
            end: text.len() + token.len(),
        });
        text.push_str(&token);
    }
    // The tokens are not empty and have neither separators at their ends nor line breaks
    Document::from_tokens(text, spans, Some(starts))
        .map_err(|err| Failure::Write(io::Error::other(err)))
}

/// A text of nothing but separators
fn blank(text: &str) -> bool {
    text.chars().all(is_separator)
}

/// A separator between tokens, as anySeg has it: whitespace, control characters, the invisible
/// separators and the format marks
fn is_separator(c: char) -> bool {
    c.is_whitespace()
        || c.is_control()
        || matches!(
            c,
            '\u{200b}'
                | '\u{feff}'
                | '\u{ad}'
                | '\u{200c}'
                | '\u{200d}'
                | '\u{2060}'
                | '\u{200e}'
                | '\u{200f}'
                | '\u{202a}'..='\u{202e}'
                | '\u{2066}'..='\u{2069}'
                | '\u{61c}'
                | '\u{180e}'
        )
}

/// The line at which the start of the input shows another encoding than UTF-8: a byte order mark of
/// UTF-16, NUL or wrong bytes on a line before the first line of UTF-8 with non-ASCII characters
fn foreign_encoding(head: &[u8]) -> Option<usize> {
    if head.starts_with(&[0xFF, 0xFE]) || head.starts_with(&[0xFE, 0xFF]) {
        return Some(1);
    }
    for (index, line) in lines(head).enumerate() {
        if line.contains(&0) {
            return Some(index + 1);
        }
        if line.is_ascii() {
            continue;
        }
        return match std::str::from_utf8(line) {
            // The line is cut by the end of the buffer in the middle of a character: the reading
            // of lines decides
            Err(err) if err.error_len().is_some() => Some(index + 1),
            _ => None,
        };
    }
    None
}

/// The lines of bytes as the command reads them: each ends after LF, CR or CRLF
fn lines(bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    let mut rest = bytes;
    std::iter::from_fn(move || {
        if rest.is_empty() {
            return None;
        }
        let end = match rest.iter().position(|&byte| byte == b'\n' || byte == b'\r') {
            Some(at) if rest[at] == b'\r' && rest.get(at + 1) == Some(&b'\n') => at + 2,
            Some(at) => at + 1,
            None => rest.len(),
        };
        let (line, after) = rest.split_at(end);
        rest = after;
        Some(line)
    })
}

/// A string of JSON
fn json_string(out: &mut String, text: &str) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            // Line breaks of Unicode too: a reader of lines would cut a line of JSON Lines there
            c if u32::from(c) < 0x20 || matches!(c, '\u{85}' | '\u{2028}' | '\u{2029}') => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(all(test, feature = "bundled"))]
mod tests {
    use super::*;
    use std::rc::Rc;

    /// The exit code, the output and the messages of the command on an input
    fn command(args: &[&str], input: &[u8]) -> (u8, String, String) {
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        let code = execute(
            args.iter().map(OsString::from).collect(),
            "1.2.3",
            None,
            false,
            false,
            &mut &input[..],
            &mut stdout,
            &mut stderr,
        );
        (
            code,
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    /// The output of a command that succeeds
    fn output(args: &[&str], input: &str) -> String {
        let (code, out, err) = command(args, input.as_bytes());
        assert_eq!((code, err.as_str()), (0, ""), "{args:?}");
        out
    }

    /// CoNLL-U of a whole text segmented and annotated at once
    fn whole(text: &str) -> String {
        let mut document = Segmenter::new("en").unwrap().segment(text);
        Dictionary::bundled()
            .unwrap()
            .annotate(&mut document)
            .unwrap();
        document.to_conllu()
    }

    /// `whole` without the context model, for texts too long for it in a build for debugging
    fn whole_without_context(text: &str) -> String {
        let mut document = Segmenter::new("en").unwrap().segment(text);
        Dictionary::bundled()
            .unwrap()
            .annotate_without_context(&mut document)
            .unwrap();
        document.to_conllu()
    }

    /// A file of the temporary directory with a name of this process
    fn temporary(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("enmorph-cli-{}-{name}", std::process::id()))
    }

    const TEXT: &str = "Don't tell me the truth, it's Bush's dog.\nAnother sentence\ngoes on \
                        here.\n\n\nI'm going to see them.";

    #[test]
    fn lemmas_by_paragraphs() {
        let lemmas = "do not tell I the truth , it be Bush 's dog .\nanother sentence go on here \
                      .\n\nI be go to see they .\n";
        assert_eq!(output(&[], TEXT), lemmas);
        // CR and CRLF are line breaks as LF
        assert_eq!(output(&[], &TEXT.replace('\n', "\r")), lemmas);
        assert_eq!(output(&[], &TEXT.replace('\n', "\r\n")), lemmas);
        assert_eq!(output(&[], ""), "");
        assert_eq!(output(&[], "\n \n\t\n"), "");
    }

    #[test]
    fn conllu_as_annotate() {
        // Line breaks of every kind, blank lines of separators, a byte order mark, no final line
        // break, multiword tokens
        for text in [
            TEXT,
            "\u{feff}One. Two\r\nthree\r\n \r\nFour\u{2028}five.\n\u{200b}\nSix\u{2029}Seven \
             can't\n\n\n",
        ] {
            assert_eq!(output(&["-f", "conllu"], text), whole(text), "{text:?}");
        }
        // Paragraphs in pieces of the stream
        let text = (0..400)
            .map(|number| format!("Paragraph {number}. Don't\n\n"))
            .collect::<String>();
        assert!(text.len() > 8 * INPUT_BUFFER);
        assert_eq!(output(&["-f", "conllu"], &text), whole(&text));
        // A long text without blank lines in pieces, in one paragraph, and the cut of a sentence
        // longer than a piece
        let sentence = output(&[], "The cat eats the fruit.");
        assert_eq!(sentence, "the cat eat the fruit .\n");
        let text = "The cat eats the fruit. ".repeat(200);
        assert_eq!(output(&["-f", "conllu"], &text), whole(&text));
        assert_eq!(output(&[], &text), sentence.repeat(200));
        let count = 12_000;
        for text in [
            "The cat eats the fruit.\n".repeat(count),
            "The cat eats\nthe fruit.\r".repeat(count),
            "The cat eats the fruit. ".repeat(count),
        ] {
            let conllu = output(&["-f", "conllu", "--no-context"], &text);
            assert_eq!(conllu.matches("# newpar").count(), 1);
            assert_eq!(conllu, whole_without_context(&text));
            assert_eq!(output(&["--no-context"], &text), sentence.repeat(count));
        }
        let long = "cat, ".repeat(60_000);
        let conllu = output(&["-f", "conllu", "--no-context"], &long);
        let words = |conllu: &str| -> Vec<String> {
            (conllu.lines())
                .filter(|line| !line.is_empty() && !line.starts_with('#'))
                .map(|line| {
                    line.split('\t')
                        .skip(1)
                        .take(5)
                        .collect::<Vec<_>>()
                        .join("\t")
                })
                .collect()
        };
        assert!(words(&conllu) == words(&whole_without_context(&long)));
        let documents = read_conllu(&conllu).unwrap();
        assert_eq!(documents.len(), 1);
        assert_eq!(documents[0].text(), long.trim_end());
        // A line without spaces longer than a piece of the input is cut at a character
        let word = "é".repeat(3 * INPUT_BUFFER);
        assert_eq!(output(&["--no-context"], &word).trim_end(), word);
    }

    #[test]
    fn conllu_numbers_sentences_through_files() {
        let path = temporary("second.txt");
        std::fs::write(&path, "Tell me.").unwrap();
        let file = path.to_str().unwrap();
        let conllu = output(&["-f", "conllu", "-", file], TEXT);
        std::fs::remove_file(&path).unwrap();
        let second = whole("Tell me.").replace("# sent_id = 1", "# sent_id = 4");
        assert_eq!(conllu, format!("{}{second}", whole(TEXT)));
    }

    #[test]
    fn formats() {
        let tsv = output(&["-f", "tsv"], "It's mine.");
        assert_eq!(
            (tsv.lines())
                .filter_map(|line| Some(line.rsplit_once('\t')?.0))
                .collect::<Vec<_>>(),
            [
                "It\tit\tPRON\tCase=Nom|Gender=Neut|Number=Sing|Person=3|PronType=Prs",
                "'s\tbe\tAUX\tMood=Ind|Number=Sing|Person=3|Tense=Pres|VerbForm=Fin",
                "mine\tmy\tPRON\tNumber=Sing|Person=1|Poss=Yes|PronType=Prs",
                ".\t.\tPUNCT\t_",
            ]
        );
        assert!(tsv.ends_with("\t1\n\n"), "{tsv}");
        // The probability of a word chosen by its token is its share among the analyses that fit
        let probability = |tsv: &str, line: usize| {
            let line = tsv.lines().nth(line).unwrap();
            line.rsplit_once('\t').unwrap().1.parse::<f64>().unwrap()
        };
        assert!(
            probability(&tsv, 1) > 0.8 && probability(&tsv, 1) < 1.0,
            "{tsv}"
        );
        let plain = output(&["-f", "tsv", "--no-context"], "It's mine.");
        assert!(
            probability(&plain, 1) > 0.8 && probability(&plain, 1) < 1.0,
            "{plain}"
        );
        let jsonl = output(&["-f", "jsonl"], "Don't.\n\nqzxw\n");
        let lines: Vec<&str> = jsonl.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(
            lines[0].starts_with(
                "{\"text\": \"Don't.\", \"words\": [{\"word\": \"Do\", \"analyses\": [{\"word\": \
                 \"do\", \"lemma\": \"do\", \"pos\": \"AUX\", \"feats\": {\"Mood\": \"Imp\", \
                 \"VerbForm\": \"Fin\"}, \"prob\": "
            ),
            "{jsonl}"
        );
        assert!(
            lines[0].ends_with(
                "{\"word\": \".\", \"analyses\": [{\"word\": \".\", \"lemma\": \".\", \"pos\": \
                 \"PUNCT\", \"feats\": {}, \"prob\": 1, \"source\": \"rule\"}]}]}"
            ),
            "{jsonl}"
        );
        // JSON Lines has the analyses of the words in the order of the other formats
        for text in ["That's Bush's dog.", "The May sales rose."] {
            let tsv = output(&["-f", "tsv"], text);
            let jsonl = output(&["-f", "jsonl"], text);
            let firsts: Vec<String> = jsonl
                .split("\"analyses\": [{")
                .skip(1)
                .map(|analysis| {
                    let field = |name: &str| {
                        let start =
                            analysis.find(&format!("\"{name}\": \"")).unwrap() + name.len() + 5;
                        analysis[start..].split('"').next().unwrap().to_owned()
                    };
                    format!("{}\t{}", field("lemma"), field("pos"))
                })
                .collect();
            let expected: Vec<String> = (tsv.lines())
                .filter(|line| !line.is_empty())
                .map(|line| {
                    line.split('\t')
                        .skip(1)
                        .take(2)
                        .collect::<Vec<_>>()
                        .join("\t")
                })
                .collect();
            assert_eq!(firsts, expected, "{text}");
        }
        // A word that nothing analyzes
        assert_eq!(
            lines[1],
            "{\"text\": \"qzxw\", \"words\": [{\"word\": \"qzxw\", \"analyses\": [{\"word\": \"qzxw\", \"lemma\": \"qzxw\", \"pos\": \"X\", \"feats\": {}, \"prob\": 1, \"source\": \"rule\"}]}]}"
        );
        // Tabs and line breaks of a word are spaces in its line of TSV
        let tsv = output(
            &["-f", "tsv", "-i", "conllu"],
            "1\tq\u{2028}z\t_\t_\t_\t_\t_\t_\t_\t_\n",
        );
        assert_eq!(tsv, "q z\tq z\tX\t_\t1\n\n");
    }

    #[test]
    fn tokens() {
        // A token per line up to a tab, separators at its ends dropped; blank lines between
        // sentences. A token gets its words from the segmenter
        let input = "don't\ntell\nme\n \n\n\u{200b}it's\u{200e}\tPRON\n\tX\nfine";
        assert_eq!(
            output(&["-i", "tokens"], input),
            "do not tell I\nit be fine\n"
        );
        let conllu = output(&["-i", "tokens", "-f", "conllu"], input);
        assert!(
            conllu.starts_with(
                "# newdoc\n# newpar\n# sent_id = 1\n# text = don't tell me\n1-2\tdon't\t_\t_\t_\
                 \t_\t_\t_\t_\t_\n1\tdo\tdo\tAUX"
            ),
            "{conllu}"
        );
        assert!(
            conllu.contains(
                "# sent_id = 2\n# text = it's fine\n1-2\tit's\t_\t_\t_\t_\t_\t_\t_\t_\n1\tit\tit\tPRON"
            ),
            "{conllu}"
        );
        // A token the segmenter splits into tokens of its own stays one word
        let conllu = output(&["-i", "tokens", "-f", "conllu"], "U.S.\n's\n");
        assert!(conllu.contains("\n1\tU.S.\t"), "{conllu}");
        let jsonl = output(&["-i", "tokens", "-f", "jsonl"], "don't\n");
        assert!(
            jsonl.starts_with("{\"words\": [{\"word\": \"do\""),
            "{jsonl}"
        );
        // Many sentences go in pieces, in one paragraph of one document; a line break inside a
        // token does not end it
        let many = "tell\nme\nthat\n\n".repeat(INPUT_BUFFER) + "a\u{2029}b\n";
        let conllu = output(&["-i", "tokens", "-f", "conllu"], &many);
        assert_eq!(conllu.matches("# newdoc").count(), 1);
        assert_eq!(conllu.matches("# newpar").count(), 1);
        let last = INPUT_BUFFER + 1;
        assert!(
            conllu.ends_with(&format!(
                "# sent_id = {last}\n# text = a b\n1\ta b\ta b\tX\t_\t_\t_\t_\t_\t_\n\n"
            )),
            "{}",
            &conllu[conllu.len() - 200..]
        );
        let lemmas = output(&["-i", "tokens"], &many);
        assert_eq!(lemmas.lines().count(), last);
        // A list without blank lines is closed in sentences of a fixed number of tokens
        let size = INPUT_BUFFER / 8;
        let list = output(
            &["-i", "tokens", "--no-context"],
            &"sea\n".repeat(2 * size + 1),
        );
        let sentence = vec!["sea"; size].join(" ") + "\n";
        assert_eq!(list, format!("{sentence}{sentence}sea\n"));
    }

    #[test]
    fn conllu_input() {
        let input = "# newdoc id = d1\n# text = Don't go\n1-2\tDon't\t_\t_\t_\t_\t_\t_\t_\t_\n\
                     1\tDo\tx\tX\tVBP\tA=B\t3\taux\t_\t_\n2\tn't\t_\t_\t_\t_\t3\tadvmod\t_\t_\n\
                     3\tgo\t_\t_\t_\t_\t0\troot\t_\tSpaceAfter=No\n";
        let conllu = output(&["-i", "conllu", "-f", "conllu"], input);
        assert_eq!(
            conllu,
            "# newdoc id = d1\n# text = Don't go\n1-2\tDon't\t_\t_\t_\t_\t_\t_\t_\t_\n\
             1\tDo\tdo\tAUX\tVBP\tMood=Imp|VerbForm=Fin\t3\taux\t_\t_\n\
             2\tn't\tnot\tPART\t_\tPolarity=Neg\t3\tadvmod\t_\t_\n\
             3\tgo\tgo\tVERB\t_\tVerbForm=Inf\t0\troot\t_\tSpaceAfter=No\n\n"
        );
        assert_eq!(output(&["-i", "conllu"], input), "do not go\n");
        // A wrong line in a later piece: its number in the file
        let sentence = "1\ttime\t_\t_\t_\t_\t_\t_\t_\t_\n\n";
        let mut many = sentence.repeat(INPUT_BUFFER);
        many.push_str("1\ttime\n");
        let (code, out, err) = command(&["-i", "conllu"], many.as_bytes());
        assert_eq!(code, 1);
        assert_eq!(out, "time\n".repeat(INPUT_BUFFER) + "\n");
        let line = 2 * INPUT_BUFFER + 1;
        assert!(err.contains(&format!("-: line {line}: ")), "{err}");
        // The sentences of the piece before the wrong one are written
        let few = sentence.repeat(2) + "1\ttime\n" + sentence;
        let (code, out, err) = command(&["-i", "conllu"], few.as_bytes());
        assert_eq!((code, out.as_str()), (1, "time\ntime\ntime\n"));
        assert!(err.contains("-: line 5: "), "{err}");
        let wrong_text = format!("{sentence}# text = times\n{sentence}");
        let (code, out, err) = command(&["-i", "conllu"], wrong_text.as_bytes());
        assert_eq!((code, out.as_str()), (1, "time\ntime\n"));
        assert!(err.contains("-: line 3: "), "{err}");
        // A wrong sentence is written as it is in CoNLL-U and empty without word lines in the
        // other formats, and the file goes on
        let wrong = "# sent_id = 2\n1\ttime\n\n";
        let input = format!("{sentence}{wrong}{sentence}{wrong}{sentence}");
        let (code, out, err) = command(&["-i", "conllu"], input.as_bytes());
        assert_eq!((code, out.as_str()), (1, "time\n\ntime\n\ntime\n"));
        let messages = "enmorph: -: line 4: expected 10 tab-separated columns, got 2\n\
                        enmorph: -: line 9: expected 10 tab-separated columns, got 2\n";
        assert_eq!(err, messages);
        // A sentence whose text does not match its words, before a wrong line: both are found
        let mismatch = format!("{sentence}# text = times\n{sentence}{wrong}{sentence}");
        let (code, out, err) = command(&["-i", "conllu"], mismatch.as_bytes());
        assert_eq!((code, out.as_str()), (1, "time\ntime\n\ntime\n"));
        let places: Vec<String> = (err.lines())
            .map(|line| line.splitn(4, ": ").take(3).collect::<Vec<_>>().join(": "))
            .collect();
        assert_eq!(places, ["enmorph: -: line 3", "enmorph: -: line 7"]);
        let analyzed = "1\ttime\ttime\tNOUN\t_\tNumber=Sing\t_\t_\t_\t_\n\n";
        let (code, out, err) = command(&["-i", "conllu", "-f", "conllu"], input.as_bytes());
        assert_eq!(code, 1);
        assert_eq!(out, format!("{analyzed}{wrong}{analyzed}{wrong}{analyzed}"));
        assert_eq!(err, messages);
    }

    #[test]
    fn wrong_conllu_sentence_forms() {
        // In the formats other than CoNLL-U a sentence anySeg does not read gives the analysis of
        // the forms of its word lines, without empty nodes and multiword tokens
        let word = |id: &str, form: &str| format!("{id}\t{form}\t_\t_\t_\t_\t_\t_\t_\t_\n");
        let good = format!("# text = cat\n{}\n", word("1", "cat"));
        let bad = format!(
            "# text = I can't go\n{}{}{}{}{}{}{}\n",
            word("1", "I"),
            word("1.1", "water"),
            word("2-3", "cant"),
            word("2", "ca"),
            word("3", "n't"),
            word("4", "go\u{200e}"),
            word("5", "")
        );
        let input = format!("{good}{bad}{good}");
        let parsed = output(&["-i", "conllu", "-f", "conllu"], &good);
        let (code, out, err) = command(&["-i", "conllu", "-f", "conllu"], input.as_bytes());
        assert_eq!((code, out), (1, format!("{parsed}{bad}{parsed}")));
        assert_eq!(
            err,
            "enmorph: -: line 7: the form \"cant\" does not match the text of the sentence\n"
        );
        let (code, lemmas, _) = command(&["-i", "conllu"], input.as_bytes());
        assert_eq!((code, lemmas.as_str()), (1, "cat\nI can not go\ncat\n"));
        let (_, tsv, _) = command(&["-i", "conllu", "-f", "tsv"], input.as_bytes());
        let good_tsv = output(&["-i", "conllu", "-f", "tsv"], &good);
        assert!(
            tsv.starts_with(&good_tsv) && tsv.ends_with(&good_tsv),
            "{tsv}"
        );
        assert!(tsv.contains("\nca\tcan\tAUX\t"), "{tsv}");
        // The text in JSON Lines is the comment text, as of a sentence anySeg reads
        let (_, jsonl, _) = command(&["-i", "conllu", "-f", "jsonl"], input.as_bytes());
        assert!(
            (jsonl.lines().nth(1))
                .is_some_and(|line| line
                    .starts_with("{\"text\": \"I can't go\", \"words\": [{\"word\": \"I\"")),
            "{jsonl}"
        );
        // A sentence without word lines is empty: the sentences of the output follow the input
        let columns = format!("{good}{}{good}", bad.replace("_\n", "_\t\n"));
        let (code, lemmas, _) = command(&["-i", "conllu"], columns.as_bytes());
        assert_eq!((code, lemmas.as_str()), (1, "cat\n\ncat\n"));
        let (_, tsv, _) = command(&["-i", "conllu", "-f", "tsv"], columns.as_bytes());
        assert_eq!(tsv, format!("{good_tsv}\n{good_tsv}"));
        let (_, jsonl, _) = command(&["-i", "conllu", "-f", "jsonl"], columns.as_bytes());
        assert_eq!(
            jsonl.lines().nth(1),
            Some("{\"text\": \"I can't go\", \"words\": []}")
        );
        let (code, out, err) = command(&["-i", "conllu", "-f", "conllu"], b"# newdoc\n\n");
        assert_eq!((code, out.as_str()), (1, "# newdoc\n\n"));
        assert_eq!(err, "enmorph: -: line 1: a sentence without words\n");
        let head = format!(
            "# text = the cat\n1\tthe\t_\t_\t_\t_\t3\t_\t_\t_\n{}\n",
            word("2", "cat")
        );
        let (code, lemmas, err) = command(&["-i", "conllu"], head.as_bytes());
        assert_eq!((code, lemmas.as_str()), (1, "the cat\n"));
        assert_eq!(
            err,
            "enmorph: -: line 2: the head is 3, but the sentence has 2 words\n"
        );
        // A line of spaces is no blank line to anySeg but a line of a token: the error is on it
        let spaced = good.replace("_\n\n", "_\n  \n");
        let (_, _, err) = command(&["-i", "conllu"], spaced.as_bytes());
        assert_eq!(
            err,
            "enmorph: -: line 3: expected 10 tab-separated columns, got 1\n"
        );
        let (code, out, _) = command(&["-i", "conllu", "-f", "jsonl"], b"# newdoc\n\n");
        assert_eq!(
            (code, out.as_str()),
            (1, "{\"text\": \"\", \"words\": []}\n")
        );
    }

    #[test]
    fn arguments() {
        let (code, out, _) = command(&["--help"], b"");
        assert_eq!((code, out.as_str()), (0, HELP));
        assert_eq!(
            command(&["-V"], b""),
            (0, "enmorph 1.2.3\n".into(), String::new())
        );
        for (args, message) in [
            (
                &["-f", "json"][..],
                "unknown format json, expected one of: lemmas, conllu, tsv, jsonl",
            ),
            (
                &["--input=xml"],
                "unknown input xml, expected one of: text, tokens, conllu",
            ),
            (&["--frmat"], "unknown option --frmat"),
            (&["-o"], "option -o needs a value"),
            (&["--help=yes"], "unknown option --help=yes"),
        ] {
            let (code, out, err) = command(args, b"");
            assert_eq!((code, out.as_str()), (2, ""), "{args:?}");
            assert_eq!(err, format!("enmorph: {message}\nHelp: enmorph --help\n"));
        }
        let parsed = parse(
            [
                "-ftsv",
                "--input=tokens",
                "-d",
                "en.dict",
                "-w",
                "a.tsv",
                "--words=b.tsv",
                "--no-context",
                "-o",
                "-",
                "--",
                "-f",
                "a.txt",
            ]
            .iter()
            .map(OsString::from)
            .collect(),
        );
        assert_eq!(
            parsed,
            Ok(Command::Run {
                format: Format::Tsv,
                input: Input::Tokens,
                context: false,
                dictionary: Some(PathBuf::from("en.dict")),
                words: vec![PathBuf::from("a.tsv"), PathBuf::from("b.tsv")],
                output: None,
                files: vec!["-f".into(), "a.txt".into()],
            })
        );
    }

    #[cfg(unix)]
    #[test]
    fn option_not_in_utf8() {
        use std::os::unix::ffi::OsStringExt;
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        let args = vec![OsString::from_vec(b"--output=\xff.out".to_vec())];
        let code = execute(
            args,
            "",
            None,
            false,
            false,
            &mut &b""[..],
            &mut stdout,
            &mut stderr,
        );
        assert_eq!(code, 2);
        let message = String::from_utf8_lossy(&stderr);
        assert!(
            message.contains("cannot read the option --output="),
            "{message}"
        );
    }

    #[test]
    fn encodings() {
        let (code, out, err) = command(&[], &[0xFF, 0xFE, b'a', 0]);
        assert_eq!((code, out.as_str()), (1, ""));
        assert!(err.contains("not in UTF-8 (line 1)"), "{err}");
        // Latin-1 before any UTF-8: another encoding, nothing is written
        let (code, out, err) = command(&[], b"ok\ncaf\xe9\n");
        assert_eq!((code, out.as_str()), (1, ""));
        assert_eq!(err, "enmorph: -: the file is not in UTF-8 (line 2)\n");
        // Another encoding after the first read: the paragraphs before it are written, in every
        // input
        let mut input = "One.\n\n".repeat(INPUT_BUFFER).into_bytes();
        input.extend(b"caf\xe9\n");
        let line = 2 * INPUT_BUFFER + 1;
        let message = format!("enmorph: -: the file is not in UTF-8 (line {line})\n");
        let (code, out, err) = command(&[], &input);
        assert_eq!(code, 1);
        assert_eq!(
            out,
            "one .\n".repeat(INPUT_BUFFER).replace(".\none", ".\n\none")
        );
        assert_eq!(err, message);
        let mut tokens = "One\n\n".repeat(INPUT_BUFFER).into_bytes();
        tokens.extend(b"caf\xe9\n");
        let (code, out, err) = command(&["-i", "tokens"], &tokens);
        assert_eq!((code, out), (1, "one\n".repeat(INPUT_BUFFER)));
        assert_eq!(err, message);
        // A damaged line after UTF-8: its wrong bytes are U+FFFD, in a long line too
        let mut input = "Café.\n".as_bytes().to_vec();
        input.extend(b"a\xffb\n");
        let (code, out, err) = command(&[], &input);
        assert_eq!((code, out.as_str()), (1, "café .\na \u{fffd} B\n"));
        assert_eq!(
            err,
            "enmorph: -: line 2: not UTF-8, the wrong bytes are replaced with U+FFFD\n"
        );
        let mut input = "Café.\n".as_bytes().to_vec();
        input.extend("é".repeat(INPUT_BUFFER).as_bytes());
        input.extend(b"\xff\n");
        let (code, out, _) = command(&[], &input);
        assert_eq!(code, 1);
        assert!(
            out.ends_with(&format!("{} \u{fffd}\n", "é".repeat(INPUT_BUFFER))),
            "{out}"
        );
    }

    #[test]
    fn files_and_dictionaries() {
        // A file that does not open is reported, and the next files are read
        let (code, out, err) = command(&["/no/such/file", "-"], "Tell me".as_bytes());
        assert_eq!((code, out.as_str()), (1, "tell I\n"));
        assert_eq!(err, "enmorph: /no/such/file: no such file\n");
        let (code, _, err) = command(&["-d", "/no/such.dict"], b"");
        assert_eq!(
            (code, err.as_str()),
            (1, "enmorph: /no/such.dict: no such file\n")
        );
        let broken = temporary("broken.dict");
        std::fs::write(&broken, "not a dictionary").unwrap();
        let (code, _, err) = command(&["-d", broken.to_str().unwrap()], b"");
        assert_eq!(code, 1);
        assert!(err.contains("wrong dictionary format"), "{err}");
        // A damaged automaton with a right checksum: the dictionary of the option is verified
        let clean = enmorph_dict_en::DICTIONARY.to_vec();
        let layout = crate::format::layout(&clean, true).unwrap();
        let damaged = (layout.words.clone())
            .map(|at| {
                let mut damaged = clean.clone();
                damaged[at] ^= 0xFF;
                crate::format::tests::with_checksum(damaged)
            })
            .find(|damaged| {
                Dictionary::from_bytes(damaged).is_ok_and(|dictionary| dictionary.verify().is_err())
            })
            .unwrap();
        std::fs::write(&broken, damaged).unwrap();
        let (code, _, err) = command(&["-d", broken.to_str().unwrap()], b"Tell me");
        assert_eq!(code, 1);
        assert!(
            err.ends_with(
                "broken.dict: wrong dictionary format: the automaton of word forms is damaged\n"
            ),
            "{err}"
        );
        // A dictionary without the context model analyzes only without context
        let plain = temporary("plain.dict");
        std::fs::write(
            &plain,
            crate::dictionary::context_tests::dictionary_bytes(None),
        )
        .unwrap();
        let (code, out, err) = command(&["-d", plain.to_str().unwrap()], b"that came");
        assert_eq!((code, out.as_str()), (1, ""));
        assert!(
            err.ends_with(
                "plain.dict: the dictionary has no context model: run with --no-context\n"
            ),
            "{err}"
        );
        let args = ["-d", plain.to_str().unwrap(), "--no-context"];
        assert_eq!(
            command(&args, b"that came"),
            (0, "that come\n".into(), String::new())
        );
        std::fs::remove_file(&plain).unwrap();
        let dictionary = temporary("en.dict");
        std::fs::write(&dictionary, enmorph_dict_en::DICTIONARY).unwrap();
        // The output file is created anew, but not over an input or the dictionary
        let (input, written) = (temporary("in.txt"), temporary("out.txt"));
        std::fs::write(&input, "Tell me").unwrap();
        let path = |path: &Path| path.to_str().unwrap().to_owned();
        let (code, out, err) = command(&["-o", &path(&written), &path(&input)], b"");
        assert_eq!((code, out.as_str(), err.as_str()), (0, "", ""));
        assert_eq!(std::fs::read_to_string(&written).unwrap(), "tell I\n");
        for args in [
            vec!["-o".to_owned(), path(&input), path(&input)],
            vec![
                "-d".to_owned(),
                path(&dictionary),
                "-o".to_owned(),
                path(&dictionary),
            ],
        ] {
            let args: Vec<&str> = args.iter().map(String::as_str).collect();
            let (code, _, err) = command(&args, b"");
            assert_eq!(code, 1, "{args:?}");
            assert!(
                err.ends_with(
                    "the output file is an input file, the dictionary or a file of own words\n"
                ),
                "{err}"
            );
        }
        #[cfg(unix)]
        {
            let link = temporary("link.txt");
            std::fs::hard_link(&input, &link).unwrap();
            let (code, _, _) = command(&["-o", &path(&link), &path(&input)], b"");
            assert_eq!(code, 1);
            std::fs::remove_file(&link).unwrap();
        }
        assert_eq!(std::fs::read_to_string(&input).unwrap(), "Tell me");
        // A directory, as an input and as the output
        let dir = std::env::temp_dir();
        let (code, _, err) = command(&[&path(&dir)], b"");
        assert_eq!(
            (code, err),
            (1, format!("enmorph: {}: is a directory\n", dir.display()))
        );
        let (code, _, err) = command(&["-o", &path(&dir)], b"");
        assert_eq!(
            (code, err),
            (1, format!("enmorph: {}: is a directory\n", dir.display()))
        );
        for file in [broken, dictionary, input, written] {
            std::fs::remove_file(file).unwrap();
        }
    }

    #[test]
    fn own_words() {
        let words = temporary("words.tsv");
        std::fs::write(&words, "\u{feff}# own words\n\ndoomspend\tspend\tVERB\n").unwrap();
        let file = words.to_str().unwrap().to_owned();
        assert_eq!(
            output(&["-w", &file], "They doomspent it."),
            "they doomspend it .\n"
        );
        std::fs::write(&words, "doomspend\tspend\nqzxw\n").unwrap();
        let (code, _, err) = command(&["-w", &file], b"");
        assert_eq!(code, 1);
        assert!(
            err.ends_with(":2: a word and its sample separated by a tab are needed\n")
                || err.contains(": line 2: a word and its sample separated by a tab are needed"),
            "{err}"
        );
        std::fs::write(&words, "doomspend\tqzxwv\n").unwrap();
        let (code, _, err) = command(&["-w", &file], b"");
        assert_eq!(code, 1);
        assert!(err.contains(": line 1: "), "{err}");
        std::fs::write(&words, b"caf\xe9\tcat\n").unwrap();
        let (code, _, err) = command(&["-w", &file], b"");
        assert_eq!(
            (code, err.ends_with(": line 1: not UTF-8\n")),
            (1, true),
            "{err}"
        );
        std::fs::remove_file(&words).unwrap();
    }

    /// An output that counts flushes and may fail on them
    struct Counted {
        data: Vec<u8>,
        flushes: usize,
        failing: bool,
    }

    impl Write for Counted {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            self.data.extend_from_slice(data);
            Ok(data.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flushes += 1;
            if self.failing {
                return Err(io::Error::other("disk full"));
            }
            Ok(())
        }
    }

    fn run_with(args: &[&str], input: &mut dyn Read, output: &mut dyn Write) -> (u8, String) {
        let mut stderr = Vec::new();
        let code = execute(
            args.iter().map(OsString::from).collect(),
            "",
            None,
            false,
            false,
            input,
            output,
            &mut stderr,
        );
        (code, String::from_utf8(stderr).unwrap())
    }

    /// An input in pieces, one a read
    struct Pieces(Vec<&'static [u8]>);

    impl Read for Pieces {
        fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
            let Some(piece) = self.0.pop() else {
                return Ok(0);
            };
            buffer[..piece.len()].copy_from_slice(piece);
            Ok(piece.len())
        }
    }

    #[test]
    fn flushes() {
        let mut output = Counted {
            data: Vec::new(),
            flushes: 0,
            failing: false,
        };
        // Before a read that may wait for input, and at the end
        for args in [&[][..], &["-i", "tokens"], &["-i", "conllu"]] {
            output.data.clear();
            output.flushes = 0;
            let mut input = Pieces(vec![
                b"1\tme\t_\t_\t_\t_\t_\t_\t_\t_\n\n",
                b"1\tme\t_\t_\t_\t_\t_\t_\t_\t_\n\n",
            ]);
            assert_eq!(run_with(args, &mut input, &mut output).0, 0, "{args:?}");
            assert_eq!(output.flushes, 3, "{args:?}");
        }
        output.data.clear();
        let mut input = Pieces(vec![b"Tell me\n\n", b"Tell me\n\n"]);
        assert_eq!(run_with(&[], &mut input, &mut output).0, 0);
        assert_eq!(output.data, "tell I\n\ntell I\n".as_bytes());
        // A failed flush is an error, before a read and at the end
        output.failing = true;
        let mut input = Pieces(vec![b"Tell me\n\n", b"Tell me\n\n"]);
        assert_eq!(
            run_with(&[], &mut input, &mut output),
            (1, "enmorph: write error: disk full\n".into())
        );
        assert_eq!(
            run_with(&[], &mut "Tell me".as_bytes(), &mut output),
            (1, "enmorph: write error: disk full\n".into())
        );
    }

    #[test]
    fn output_before_a_read() {
        // The command may be kept open on a stream: what is complete is written before the next
        // read, a wrong sentence is reported
        struct Shared(Rc<RefCell<Vec<u8>>>);
        impl Write for Shared {
            fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                self.0.borrow_mut().extend_from_slice(data);
                Ok(data.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        /// The pieces of the input and the output seen at the read of the last one
        struct Stream(Vec<&'static [u8]>, Rc<RefCell<Vec<u8>>>, Vec<u8>);
        impl Read for Stream {
            fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
                if self.0.len() == 1 {
                    self.2.clone_from(&self.1.borrow());
                }
                let piece = self.0.pop().unwrap_or_default();
                buffer[..piece.len()].copy_from_slice(piece);
                Ok(piece.len())
            }
        }
        for (args, first, seen) in [
            (&[][..], &b"Tell me.\n\n"[..], &b"tell I .\n"[..]),
            (&["-i", "tokens"], b"tell\nme\n\n", b"tell I\n"),
            (
                &["-f", "conllu", "-i", "conllu"],
                b"1\tme\t_\t_\t_\t_\t_\t_\t_\t_\n\n",
                b"1\tme\tI\tPRON",
            ),
        ] {
            let written = Rc::new(RefCell::new(Vec::new()));
            let mut stream = Stream(vec![first, first], Rc::clone(&written), Vec::new());
            let (code, _) = run_with(args, &mut stream, &mut Shared(Rc::clone(&written)));
            assert_eq!(code, 0);
            assert!(
                stream.2.starts_with(seen),
                "{args:?}: {:?}",
                String::from_utf8_lossy(&stream.2)
            );
        }
        let errors = Rc::new(RefCell::new(Vec::new()));
        let mut stream = Stream(
            vec![b"1\tsea\n\n", b"1\tsea\n\n"],
            Rc::clone(&errors),
            Vec::new(),
        );
        let code = execute(
            ["-i", "conllu"].map(OsString::from).to_vec(),
            "",
            None,
            false,
            false,
            &mut stream,
            &mut Vec::new(),
            &mut Shared(Rc::clone(&errors)),
        );
        assert_eq!(code, 1);
        assert!(!stream.2.is_empty());
        assert_eq!(String::from_utf8_lossy(&errors.borrow()).lines().count(), 2);
    }

    #[test]
    fn end_of_input_read_once() {
        // In a terminal every read after the end would wait for another Ctrl+D
        struct Terminal(Vec<&'static [u8]>);
        impl Read for Terminal {
            fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
                let piece = self.0.pop().expect("a read after the end of the input");
                buffer[..piece.len()].copy_from_slice(piece);
                Ok(piece.len())
            }
        }
        for (args, line) in [
            (&[][..], &b"Tell me\r"[..]),
            (&["-i", "tokens"], b"me\r"),
            (&["-i", "conllu"], b"1\tme\t_\t_\t_\t_\t_\t_\t_\t_\r"),
        ] {
            for input in [line, b""] {
                let mut terminal = Terminal(vec![b"", input]);
                assert_eq!(
                    run_with(args, &mut terminal, &mut Vec::new()).0,
                    0,
                    "{args:?}"
                );
            }
        }
    }

    #[test]
    fn closed_outputs() {
        // A closed pipe is no error, a closed standard output is
        struct Closed;
        impl Write for Closed {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> io::Result<()> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
        }
        let (code, err) = run_with(
            &["--no-context"],
            &mut "Tell me\n".repeat(100_000).as_bytes(),
            &mut Closed,
        );
        assert_eq!((code, err.as_str()), (0, ""));
        for args in [vec![], vec![OsString::from("--help")]] {
            let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
            let code = execute(
                args,
                "",
                None,
                true,
                false,
                &mut &b"Tell me"[..],
                &mut stdout,
                &mut stderr,
            );
            assert_eq!(code, 1);
            assert_eq!(stderr, b"enmorph: the standard output is closed\n");
        }
    }

    #[test]
    fn escapes_json() {
        let mut out = String::new();
        json_string(&mut out, "a\"b\\c\n\t\r\u{1}é\u{85}\u{2028}\u{2029}");
        assert_eq!(out, "\"a\\\"b\\\\c\\n\\t\\r\\u0001é\\u0085\\u2028\\u2029\"");
    }
}
