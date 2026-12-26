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

## The wiki

The [wiki](https://github.com/tsikup/wsi_data/wiki) is the API reference. `tools/make_wiki.py` makes its pages from the
descriptions in the code and the examples in `docs/examples/`. GitHub does this after every change to `master`
(`.github/workflows/wiki.yml`). Changes made in the wiki by hand are lost, so change the code instead.

The first page must be created once by hand, in the *Wiki* tab on GitHub. Any text will do. Before that, the wiki does
not exist for Git, and the workflow fails.

- A new module needs a line in `GROUPS` in `tools/make_wiki.py`.
- An example is a file in `docs/examples/` with the name of the class or function. The comment after a `print` is what
  it must print.

The tests check that everything public is described, that the links work and that the examples run. To see the pages on
your computer:

```bash
python tools/make_wiki.py wiki_pages
```

## The copy in the organization

`foukakis-lab/wsi_data` is a copy of `tsikup/wsi_data`. Changes are made in the original only. After a merge or a new
version, update the copy, without force (use the new tag):

```bash
git remote add lab https://github.com/foukakis-lab/wsi_data.git   # once
git fetch origin --tags
git push lab origin/master:refs/heads/master origin/legacy-wsi:refs/heads/legacy-wsi v1.0.1
```

If the push is rejected, someone has committed to the copy. Look at it first, and do not use `--force`.
