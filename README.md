# wsi_data

WSI data loading library.

## Requirements

- **Python**: `>=3.11`
- **Git**: Must be available on `PATH` during installation to fetch pinned Git dependencies.
- **Native OpenSlide library** (separate from Python bindings):
  - `openslide-python` is declared in this package's Python dependencies, but it provides only the Python bindings and requires the native OpenSlide C library (`libopenslide`) at runtime.
  - Install native OpenSlide as a system prerequisite (for example, `apt-get install libopenslide0` on Debian/Ubuntu or `brew install openslide` on macOS), **or** install the optional `openslide-bin` wheel separately (`python3 -m pip install openslide-bin`) on supported platforms.

## Installation

Install into a clean Python `>=3.11` environment with Git available using a normal (non-editable) `pip` install:

```bash
python3 -m pip install .
```

You can also invoke `./install.sh`, which is a thin wrapper around `python3 -m pip install`.

To build a PEP 517 wheel:

```bash
python3 -m pip wheel --no-deps .
```

### Pinned Git Dependencies

The package declares the following immutable Git revisions directly in `pyproject.toml`:

- `he_preprocessing`: `git+https://github.com/tsikup/he_preprocessing.git@8421883bca48e3de92f2a553264a405b0adf60a7` (`master`, version `1.0.0`, not published on PyPI)
- `wholeslidedata`: `git+https://github.com/DIAGNijmegen/pathology-whole-slide-data.git@94a1959da4ff5f983b9598eddbcb1f75dfd64b2d` (`main`, version `0.1.0`, newer than PyPI)

## Optional Extras and Legacy Modules

- **Graphs extra (legacy, optional)**: Not installed by default. To request the legacy graph dependencies:
  ```bash
  python3 -m pip install '.[graphs]'
  ```
- **Stain augmentation (legacy, excluded)**: The default install does not provide `stainlib`.
- **Legacy submodule imports**: The pinned `he_preprocessing` no longer provides the legacy import paths used by the slide modules. A successful package install and top-level import do not establish slide or augmentation workflow compatibility.

## S01 verification

`requirements-verification.txt` pins the macOS ARM64 CPython 3.11 verification environment, including the optional native OpenSlide wheel. It is not a cross-platform lock or a requirement for normal installation. See `S01-verification.md` for the commands, results, and legacy blockers.
