import hashlib
import io
import json
import os
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import numpy as np
from parity.compare import compare_case
from parity.references import (
    CASE_BUNDLES,
    MANIFEST_SHA256,
    RAW_PROBES,
    REFERENCE_IDS,
    TRIALS,
    InvalidReferences,
    _load_references,
    load_references,
    main_checkout,
)


def encode(value, arrays):
    if value is None:
        return {"t": "none"}
    if isinstance(value, np.ndarray):
        key = f"a{len(arrays)}"
        arrays[key] = value
        return {"t": "ndarray", "k": key}
    if isinstance(value, (list, tuple)):
        return {"t": type(value).__name__, "v": [encode(item, arrays) for item in value]}
    if isinstance(value, dict):
        return {"t": "dict", "v": {key: encode(item, arrays) for key, item in value.items()}}
    return {"t": type(value).__name__, "v": repr(value) if isinstance(value, float) else value}


def make_probe(name, bundle):
    output = {
        "id": name,
        "bundle": bundle,
        "nested": [(1, 2.5, None), {"nan": float("nan"), "flag": False}],
        "array": np.array([[1.5, np.nan]], dtype=np.float32),
    }
    trial = {"status": "ok", "output": output, "exception": None, "mutations": {}, "inplace_mutations": {}}
    return {"trials": dict.fromkeys(TRIALS, trial)}


def write_manifest(bundle, entries):
    data = "".join(json.dumps(entry) + "\n" for entry in entries).encode()
    (bundle / "manifest.jsonl").write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def write_root(root):
    """Write four synthetic bundles; each holds every case, tagged with its bundle."""
    pins = {}
    for name in MANIFEST_SHA256:
        bundle = root / name
        entries = []
        for folder, ids in (("cases", CASE_BUNDLES), ("raw_probes", RAW_PROBES)):
            (bundle / folder).mkdir(parents=True)
            for reference in ids:
                arrays, buffer = {}, io.BytesIO()
                encoded = json.dumps(encode(make_probe(reference, name), arrays)).encode()
                np.savez(buffer, **arrays)
                for suffix, data in (("json", encoded), ("npz", buffer.getvalue())):
                    path = f"{folder}/{reference}.{suffix}"
                    (bundle / path).write_bytes(data)
                    digest = hashlib.sha256(data).hexdigest()
                    entries.append({"path": path, "bytes": len(data), "sha256": digest})
        pins[name] = write_manifest(bundle, entries)
    return pins


class TestSyntheticReferences(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.root = self.directory / "b5-references"
        self.pins = write_root(self.root)
        self.name = "wsi-b5-t_77e3cea4-initial"
        self.bundle = self.root / self.name

    def assertInvalid(self, message, root=None):
        with self.assertRaisesRegex(InvalidReferences, message):
            try:
                _load_references(root or self.root, self.pins)
            except unittest.SkipTest as skip:  # Would otherwise skip this test instead of failing it.
                self.fail(f"Skipped instead of failing: {skip}")

    def rewrite_manifest(self, change):
        """Change the manifest entries and pin the result, to reach the checks behind the pin."""
        lines = (self.bundle / "manifest.jsonl").read_text().splitlines()
        entries = [json.loads(line) for line in lines]
        change(entries)
        self.pins[self.name] = write_manifest(self.bundle, entries)

    def test_loads_effective_captures_losslessly(self):
        references = _load_references(self.root, self.pins)
        self.assertEqual(set(references), REFERENCE_IDS)
        corrected = {"C-WSD-01", "C-WSD-03", "C-WSD-07", "C-WSI-01"}
        for name, probe in references.items():
            suffix = (
                "wsd06" if name == "C-WSD-06"
                else "supplement" if name == "C-WSD-08"
                else "corrected" if name in corrected
                else "initial"
            )
            expected = make_probe(name, f"wsi-b5-t_77e3cea4-{suffix}")
            if name == "C-WSD-07":  # Synthetic output has no associations; check the source only.
                self.assertEqual(probe["trials"]["seed1"]["output"]["bundle"], f"wsi-b5-t_77e3cea4-{suffix}")
                continue
            for trial in TRIALS:
                compare_case(name, trial, expected["trials"][trial], probe["trials"][trial], approved=()).check()

    def test_absent_root_skips_with_its_path(self):
        absent = self.directory / ".legacy" / "b5-references"
        with self.assertRaises(unittest.SkipTest) as caught:
            _load_references(absent, self.pins)
        self.assertEqual(str(caught.exception), f"B5 references are absent: {absent}")

    def test_inaccessible_root_fails_instead_of_skipping(self):
        with mock.patch.object(Path, "lstat", side_effect=PermissionError(13, "Permission denied")):
            self.assertInvalid("Cannot access .*Permission denied")
        blocker = self.directory / "file"
        blocker.write_text("")
        self.assertInvalid("Cannot access", blocker / "b5-references")

    def test_broken_parent_symlink_fails_instead_of_skipping(self):
        parent = self.directory / ".legacy"
        parent.symlink_to(self.directory / "unmounted")
        self.assertInvalid("Broken symlink", parent / "b5-references")
        self.assertInvalid("Broken symlink", parent / "nested" / "b5-references")
        (self.directory / "unmounted").mkdir()  # The link now works, so the root is plainly absent.
        with self.assertRaises(unittest.SkipTest):
            _load_references(parent / "b5-references", self.pins)

    def test_root_that_is_not_a_directory_fails(self):
        real = self.root.rename(self.directory / "real")
        for target in (real, self.directory / "nowhere"):
            self.root.symlink_to(target)
            self.assertInvalid("Not a plain directory")
            self.root.unlink()
        self.root.write_text("file")
        self.assertInvalid("Not a plain directory")

    def test_missing_and_extra_root_entries_fail(self):
        (self.root / ".stray").mkdir()
        self.assertInvalid(r"extra=\['\.stray'\]")
        (self.root / ".stray").rmdir()
        self.bundle.rename(self.directory / "moved")
        self.assertInvalid(f"missing=\\['{self.name}'\\]")
        (self.root / self.name).symlink_to(self.directory / "moved")
        self.assertInvalid("linked bundle manifest")

    def test_empty_root_fails(self):
        empty = self.directory / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(InvalidReferences, "missing="):
            _load_references(empty, self.pins)

    def test_tampered_manifest_fails(self):
        with (self.bundle / "manifest.jsonl").open("a") as handle:
            handle.write("\n")
        self.assertInvalid("Manifest SHA256 mismatch")
        (self.bundle / "manifest.jsonl").unlink()
        self.assertInvalid("Missing or linked bundle manifest")

    def test_tampered_file_fails(self):
        path = self.bundle / "cases" / "C-H5-01.npz"
        data = path.read_bytes()
        for tampered in (data[:-1] + bytes([data[-1] ^ 1]), data + b"x"):
            path.write_bytes(tampered)
            self.assertInvalid("Size or SHA256 mismatch.*C-H5-01.npz")

    def test_superseded_file_is_verified_too(self):
        (self.bundle / "cases" / "C-WSD-06.json").write_text("{}")
        self.assertInvalid("Size or SHA256 mismatch.*C-WSD-06.json")

    def test_wrong_recorded_size_fails(self):
        self.rewrite_manifest(lambda entries: entries[0].update(bytes=entries[0]["bytes"] + 1))
        self.assertInvalid("Size or SHA256 mismatch")

    def test_missing_unlisted_and_linked_files_fail(self):
        extra = self.bundle / "cases" / "extra.json"
        extra.write_text("{}")
        self.assertInvalid(r"unlisted=\['cases/extra.json'\]")
        extra.unlink()
        path = self.bundle / "cases" / "C-H5-01.json"
        moved = path.rename(self.directory / "C-H5-01.json")
        self.assertInvalid(r"missing=\['cases/C-H5-01.json'\]")
        path.symlink_to(moved)
        self.assertInvalid("Symlink in reference bundle")

    def test_duplicate_and_escaping_manifest_paths_fail(self):
        self.rewrite_manifest(lambda entries: entries.append(entries[0]))
        self.assertInvalid("Duplicate path")
        self.rewrite_manifest(lambda entries: entries.pop())
        for path in ("../outside.json", "/outside.json", "cases/../cases/C-H5-01.json", "./x.json"):
            with self.subTest(path=path):
                self.rewrite_manifest(lambda entries, path=path: entries[0].update(path=path))
                self.assertInvalid("Unsafe path")

    def test_pickled_array_is_not_loaded(self):
        path = self.bundle / "cases" / "C-H5-01.npz"
        np.savez(path, a0=np.array([{}], dtype=object), allow_pickle=True)
        data = path.read_bytes()

        def repin(entries):
            for entry in entries:
                if entry["path"] == "cases/C-H5-01.npz":
                    entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())

        self.rewrite_manifest(repin)
        with self.assertRaisesRegex(ValueError, "allow_pickle=False"):
            _load_references(self.root, self.pins)


class TestMainCheckout(unittest.TestCase):
    def test_resolves_from_main_checkout_and_linked_worktree(self):
        with TemporaryDirectory() as directory:
            main = Path(directory).resolve() / "main"
            linked = main / ".worktrees" / "step"
            identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false"]
            env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
            for command in (
                ["init", "-q", str(main)],
                ["-C", str(main), *identity, "commit", "-q", "--no-verify", "--allow-empty", "-m", "base"],
                ["-C", str(main), "worktree", "add", "-q", "--detach", str(linked)],
            ):
                subprocess.run(["git", *command], check=True, capture_output=True, env=env)
            for checkout in (main, linked):
                nested = checkout / "tests" / "parity"
                nested.mkdir(parents=True)
                self.assertEqual(main_checkout(nested), main)
            with mock.patch.dict(os.environ, {"GIT_DIR": "/nonexistent"}):
                self.assertEqual(main_checkout(linked), main)


class TestLocalReferences(unittest.TestCase):
    def test_real_references_verify_load_and_match_themselves(self):
        references = load_references()
        self.assertEqual(set(references), REFERENCE_IDS)
        self.assertEqual((len(CASE_BUNDLES), len(RAW_PROBES)), (28, 3))
        for name, probe in references.items():
            trials = probe["trials"]
            for trial in TRIALS:
                result = compare_case(name, trial, trials[trial], trials[trial], approved=())
                result.check()
                self.assertEqual(result.raw, ())
            # The capture stored its own B3 diffs; the ported comparison must reproduce them.
            for trial, stored in (("seed0_b", "repeat_mismatches"), ("seed1", "seed_mismatches")):
                with self.subTest(name=name, trial=trial):
                    result = compare_case(name, trial, trials["seed0_a"], trials[trial], approved=())
                    self.assertEqual([str(item) for item in result.raw], probe[stored])
                    if name == "C-WSD-07":
                        result.check()


if __name__ == "__main__":
    unittest.main()
