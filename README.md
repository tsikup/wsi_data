# wsi_data

WSI data loading library.

## Requirements

- **Python**: `>=3.11`
- **Git**: Must be available on `PATH` during installation to fetch pinned Git dependencies.
- **Native OpenSlide library** (separate from Python bindings):
  - `openslide-python` is declared in this package's Python dependencies, but it provides only the Python bindings and requires the native OpenSlide C library (`libopenslide`) at runtime.
  - Install native OpenSlide as a system prerequisite (for example, `apt-get install libopenslide0` on Debian/Ubuntu or `brew install openslide` on macOS), **or** install this package with its optional `openslide-bin` extra (`python3 -m pip install ".[openslide-bin]"`), which adds a prebuilt library on supported platforms.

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

- **Removed modules**: Graphs, stain normalization (`normalization.py`), `FakeDataset`, HED/stain augmentation and the weak-shuffling loader were removed in the rewrite.
- **he_preprocessing v2**: Tissue filtering and `normalized` or `masked` blur need tiles of at least 21x21 pixels. `filters2apply` must contain all 15 settings of `he_preprocessing.pipeline.config.FilterConfig`, even for disabled filters; `stain_normalizer` and `stain_norm_reference` are optional, and unknown keys are rejected. Stain normalization needs a fitted he_preprocessing v2 normalizer, its `.npz` file, or reference CSVs in `stain_norm_reference`; old `.pickle` files are rejected. `stain_norm_mask` has the same 21x21 limit.

## S01 verification

`requirements-verification.txt` pins the macOS ARM64 CPython 3.11 verification environment, including the optional native OpenSlide wheel. It is not a cross-platform lock or a requirement for normal installation. See `S01-verification.md` for the commands, results, and legacy blockers.
