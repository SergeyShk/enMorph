//! The `enmorph` command: morphological analysis of text from files and the standard input

use std::process::ExitCode;

fn main() -> ExitCode {
    let args = std::env::args_os().skip(1).collect();
    ExitCode::from(enmorph::cli::run(args, env!("CARGO_PKG_VERSION"), None))
}
