# Installation

Python 3.11 or newer is required:

``` bash
pip install enmorph
```

The package also installs the [`enmorph` command](cli.md).

## Prebuilt wheels

PyPI hosts wheels for Linux (x86_64 and aarch64, manylinux and musllinux), macOS (Intel and Apple Silicon) and Windows (x64 and arm64). One wheel serves every Python version starting with 3.11, and the free-threaded Python 3.14t and 3.15t have wheels of their own; Rust is not needed to install them. The free-threaded Python 3.13 is not supported: free-threaded builds start with 3.14.

Pre-release versions `X.Y.Z.devN` are published only on TestPyPI:

``` bash
pip install --index-url https://test.pypi.org/simple/ --pre enmorph
```

## Building from source

On other platforms, on PyPy and on free-threaded builds newer than 3.15 pip builds the package from source, which requires [Rust](https://www.rust-lang.org/tools/install) 1.88 or newer:

``` bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
pip install enmorph
```

The development environment is described in [CONTRIBUTING.md](https://github.com/SergeyShk/enMorph/blob/master/CONTRIBUTING.md).

## Rust { #rust }

The analyzer core is published on crates.io as the [`enmorph`](https://crates.io/crates/enmorph) crate and the dictionary as the [`enmorph-dict-en`](https://crates.io/crates/enmorph-dict-en) crate: it is enabled by default through the feature `bundled` and loaded with `Dictionary::bundled()`. The API documentation is on [docs.rs](https://docs.rs/enmorph).

``` bash
cargo add enmorph
```

The feature `anyseg` adds `Dictionary::annotate` for documents of the segmenter [anySeg](https://sergeyshk.github.io/anySeg/), and the feature `cli` adds the [`enmorph` command](cli.md), which installs without Python:

``` bash
cargo install enmorph --features cli
```
