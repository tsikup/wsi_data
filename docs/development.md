# Development

## Tests

```bash
python -m pip install ".[openslide-bin,test]"
python -m pytest tests
```

The tests make their own small images; no slides are needed. Some tests compare with results of the old version. They
need reference files that are not in the repository, and are skipped without them.

GitHub runs the tests on Linux for every pull request, with Python 3.11 and 3.12 (`.github/workflows/tests.yml`).
There they run on the installed package, not on the source folder.

## Dependencies

- `pyproject.toml` gives the oldest and newest versions that are allowed. The tests were run with both ends. After
  changing a limit, run them again with the oldest versions: `uv pip install --resolution lowest-direct ".[openslide-bin,test]"`. With the reference files,
  three comparison tests fail there, only because older packages word a message or name a type differently.
- `he_preprocessing` and `wholeslidedata` are installed from fixed Git commits. `he_preprocessing` is not on PyPI, and
  the version of `wholeslidedata` there is older.
- `requirements-verification.txt` has the exact versions of one tested environment (macOS on ARM, Python 3.11). Use it
  with `pip install -c requirements-verification.txt .` to repeat that environment. It is not needed for a normal
  installation.

## Comparing with the old version

`tools/compare_versions.py` reads the same slides with the old and the new version and prints numbers only. Its `--help`
explains how to use it.

GitHub does not run the tests of this script, because they need much memory. After changing the script, run them
yourself: `python -m pytest tests/test_compare_versions.py`.

## The website

<https://tsikup.github.io/wsi_data/> is made from `README.md`, the pages in `docs/` and the descriptions in the code.
GitHub builds it for every pull request, and publishes it after every change to `master` (`.github/workflows/docs.yml`).
This needs *Settings > Pages > Source: GitHub Actions*, set once. A new module needs a line in one of the pages in
`docs/api/`; a test checks this. To see the website on your computer:

```bash
python -m pip install -r docs/requirements.txt
python -m mkdocs serve
```

## The copy in the organization

`foukakis-lab/wsi_data` is a copy of `tsikup/wsi_data`. Changes are made in the original only. After a merge or a new
version, update the copy, without force (use the new tag):

```bash
git remote add lab https://github.com/foukakis-lab/wsi_data.git   # once
git fetch origin --tags
git push lab origin/master:refs/heads/master origin/legacy-wsi:refs/heads/legacy-wsi v1.0.0
```

If the push is rejected, someone has committed to the copy. Look at it first, and do not use `--force`.
