# S01 verification — package setup only

Base: `dce1be6e7d3ec8ca2af3475e6b436672ce8cc400`. Card: `wsi-data:t_d861db26`.
Environment: macOS 26.7.3 (25G342), ARM64, CPython 3.11.15, pip 26.3.1.
The clean venv started with only pip and setuptools. Exact installed versions are
in `requirements-verification.txt` plus `wsi_data==0.1.0`. Build isolation used
`requirements-build-verification.txt` (including setuptools 84.2.1 and hatchling
1.33.0); installed runtime setuptools was 79.0.1.

## Reproduction

Use a new empty directory outside all checkouts for `OUT`. `WT` is the absolute
S01 package checkout path. Start with CPython 3.11.15 and Git on `PATH`. The
runtime constraints and native binary pin are local to this verification, not
an ARM HPC portability claim. The two immutable Git URLs are runtime requirements
in `pyproject.toml` and the wheel metadata; the constraints also pin their versions.

```sh
export TMPDIR="$OUT" PIP_CONFIG_FILE=/dev/null
cd "$OUT"
python3.11 -I -m venv "$OUT/verified"
PY="$OUT/verified/bin/python"
"$PY" -IB -m pip --isolated install pip==26.3.1 setuptools==79.0.1
BUILD="$WT/requirements-build-verification.txt"
"$PY" -IB -m pip --isolated --no-cache-dir wheel --no-deps \
  --build-constraint "$BUILD" --wheel-dir "$OUT/verified-dist" "$WT"
WHEEL="$OUT/verified-dist/wsi_data-0.1.0-py3-none-any.whl"
"$PY" -IB -m pip --isolated --no-cache-dir install --build-constraint "$BUILD" \
  --constraint "$WT/requirements-verification.txt" --report "$OUT/verified-install.json" \
  "${WHEEL}[openslide-bin]"
"$PY" -IB -m pip --isolated check
"$PY" -IB "$WT/tests/check_s01_install.py" "$WT" "$WHEEL"
"$PY" -IB "$WT/tests/check_s01_install.py" native
"$PY" -IB -m pip --isolated list --format=json
```

Negative floor check (expected nonzero with `3.10.0 not in '>=3.11'`; this does
not execute Python 3.10 or touch B6):

```sh
"$PY" -IB -m pip --isolated install --dry-run --ignore-installed \
  --python-version 3.10 --no-deps "$WHEEL"
```

## Results

- Frozen baseline wheel: all 19 package files present, but no `Requires-Python`;
  the floor assertion failed as expected before the change.
- S01 wheel: built in 2.7 s, installed in 51.2 s, no skips. `pip check` reported
  `No broken requirements found`. Installed versions matched all constraints.
- Wheel `wsi_data-0.1.0-py3-none-any.whl`, SHA-256
  `1e7ab4fd8b3c27cd00ae5f6eeca0f96b9e4c197524a94c601a94ce29e3fb73fc`.
  The 19 tracked package paths and contents matched, with `Requires-Python: >=3.11`;
  pip rejected the Python 3.10 target. Fresh isolated import outside the checkout
  resolved to `verified/lib/python3.11/site-packages/wsi_data/__init__.py`.
  Installed direct URL metadata matched the origin and SHA-256 of the wheel.
- PEP 610 identified `he_preprocessing` 1.0.0 at
  `8421883bca48e3de92f2a553264a405b0adf60a7` and `wholeslidedata` 0.1.0 at
  `94a1959da4ff5f983b9598eddbcb1f75dfd64b2d`.
- OpenSlide loaded and returned its version directly from
  `openslide_bin/libopenslide.1.dylib`: C library 4.0.1, binary wheel 4.0.1.2,
  Python bindings 1.4.7. No slide opened.
- `bash -n install.sh` and `git diff --check HEAD` passed; `wsi_data/` is unchanged.
  No dataset execution, graph-extra installation, slide decoding or HPC validation.

Local run artifacts: `~/.hermes/cache/scratch/wsi-s01.D36z1cvd/` contains the
wheel (`verified-dist/`), build/install logs and report (`verified-build.log`,
`verified-install.log`, `verified-install.json`), exact installed versions
(`verified-versions.json`), smoke output (`verified-checks.log`), the negative
floor log (`python310-floor.log`) and import diagnostics (`verified-legacy-imports.log`).

## Legacy import diagnostics (not packaging gate failures)

Probed each module in a fresh `python -IB` process outside the checkout, without
adapters or inputs. HDF5/fake datasets, normalization, sampler modules, slide
callbacks, and the upstream OpenSlide backend imported; this is not behavior
validation.

- `wsi_data.wholeslidedata.wholeslideimage` (and transitively `.dataset`,
  `.files`, `.samplers`, `.utils` and `wsi_data.datasets.wsi_datasets`) fails on
  `he_preprocessing.utils`. The pin provides `he_preprocessing.tissue` and
  `he_preprocessing.pipeline.filters` (both imported), not the legacy paths.
  The old `get_slide_tissue_mask` reference was left untouched, not called.
- `wsi_data.augmentations` fails first on `stainlib`, not in the default install.
- `wsi_data.graphs` fails on `histocartography` in the default install. The legacy
  extra is retained but its installability and runtime were not verified.
- `wsi_data.utils` imports `DistributedWeakShufflingBatchSampler` from the
  package `wsi_data.samplers`, whose initializer does not export it in the
  frozen source. No export or workaround was added.

S06 (2026-12-20) moved the package to `src/wsi_data`; paths above that name
`wsi_data/` in the checkout refer to the pre-S06 layout.

S09 (2026-12-23) added the optional `openslide-bin` extra. The install command
above now uses `"${WHEEL}[openslide-bin]"` instead of naming `openslide-bin`
separately; keep the braces, because zsh reads `$WHEEL[...]` as a subscript.
`check_s01_install.py` also checks that the wheel declares the extra and does
not require `openslide-bin` without it.
