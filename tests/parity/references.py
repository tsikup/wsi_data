"""Verified, read-only access to the B5 reference bundles.

The references are local synthetic captures at ``<main checkout>/.legacy/b5-references``.
An absent root skips the calling test. Anything else that is wrong with it fails.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import subprocess
import unittest
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

TRIALS = ("seed0_a", "seed0_b", "seed1")

_INITIAL = "wsi-b5-t_77e3cea4-initial"
_SUPPLEMENT = "wsi-b5-t_77e3cea4-supplement"
_CORRECTED = "wsi-b5-t_77e3cea4-corrected"
_WSD06 = "wsi-b5-t_77e3cea4-wsd06"

# Manifest SHA256s recorded in B5.md, section 3.
MANIFEST_SHA256 = {
    _INITIAL: "4b9516cd239bdc7666420374613ae6e47835809fc13a618a99cd5e3d96b1fbcc",
    _SUPPLEMENT: "46a8e42d9e3459cb2c7b98c937670b216621d7a1d67a6568ab9f04073e33ed50",
    _CORRECTED: "17853b3ac1dad64b5588cb47c69a01ba04ce15c5e8a0ab33e7a27436c8506e3b",
    _WSD06: "2b43c4ca622b8bf577462d61366d7f3f91af7f984b45a62e0eb3f859724dbe54",
}

# The bundle holding the effective capture of each case; later captures supersede earlier ones.
CASE_BUNDLES = {
    **dict.fromkeys(
        (
            "C-UTIL-01", "C-UTIL-02", "C-UTIL-03", "C-NORM-01", "C-NORM-02",
            "C-AUG-01", "C-AUG-02", "C-AUG-03", "C-AUG-04",
            "C-SAMP-01", "C-SAMP-02", "C-SAMP-03", "C-SAMP-04", "C-FAKE-01",
            "C-H5-01", "C-H5-02", "C-H5-03", "C-H5-04", "C-H5-05",
            "C-WSD-02", "C-WSD-04", "C-WSD-05",
        ),
        _INITIAL,
    ),
    "C-WSD-08": _SUPPLEMENT,
    **dict.fromkeys(("C-WSD-01", "C-WSD-03", "C-WSD-07", "C-WSI-01"), _CORRECTED),
    "C-WSD-06": _WSD06,
}
RAW_PROBES = ("RAW-UTILS", "RAW-AUGMENTATIONS", "RAW-WSI-DATASETS")
REFERENCE_IDS = frozenset((*CASE_BUNDLES, *RAW_PROBES))


class InvalidReferences(RuntimeError):
    """The reference root exists but is not the pinned capture."""


def main_checkout(start: Path = Path(__file__).parent) -> Path:
    """Return the main checkout that owns ``start``, also from a linked worktree."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    common_dir = Path(
        subprocess.run(
            ["git", "-C", str(start), "rev-parse", "--path-format=absolute", "--git-common-dir"],
            check=True, capture_output=True, text=True, env=env,
        ).stdout.rstrip("\n")
    )
    if common_dir.name != ".git":
        raise RuntimeError(f"Cannot locate the main checkout from Git directory {common_dir}")
    return common_dir.parent


def load_references() -> dict[str, dict[str, Any]]:
    """Verify all bundles and return the 28 effective cases and 3 raw probes by id."""
    return _load_references(main_checkout() / ".legacy" / "b5-references", MANIFEST_SHA256)


def _load_references(root: Path, manifests: Mapping[str, str]) -> dict[str, dict[str, Any]]:
    try:
        mode = root.lstat().st_mode
    except FileNotFoundError:
        for parent in root.parents:
            if parent.is_symlink() and not parent.exists():
                raise InvalidReferences(f"Broken symlink: {parent}") from None
        raise unittest.SkipTest(f"B5 references are absent: {root}") from None
    except OSError as error:
        raise InvalidReferences(f"Cannot access {root}: {error}") from error
    if not stat.S_ISDIR(mode):  # Also rejects a symlink to a directory.
        raise InvalidReferences(f"Not a plain directory: {root}")
    found = {entry.name for entry in root.iterdir()}
    if found != set(manifests):
        raise InvalidReferences(
            f"Unexpected bundles in {root}: missing={sorted(set(manifests) - found)}, "
            f"extra={sorted(found - set(manifests))}"
        )
    bundles = {name: _read_bundle(root / name, digest) for name, digest in manifests.items()}
    references = {
        case: _load_probe(bundles[bundle], f"cases/{case}") for case, bundle in CASE_BUNDLES.items()
    }
    references.update({raw: _load_probe(bundles[_INITIAL], f"raw_probes/{raw}") for raw in RAW_PROBES})
    return references


def _read_bundle(bundle: Path, manifest_sha256: str) -> dict[str, bytes]:
    """Return the verified contents of every file listed in the pinned manifest."""
    manifest = bundle / "manifest.jsonl"
    if bundle.is_symlink() or manifest.is_symlink() or not manifest.is_file():
        raise InvalidReferences(f"Missing or linked bundle manifest: {manifest}")
    manifest_bytes = manifest.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != manifest_sha256:
        raise InvalidReferences(f"Manifest SHA256 mismatch: {manifest}")

    listed: dict[str, dict[str, Any]] = {}
    for line in manifest_bytes.decode("utf-8").splitlines():
        entry = json.loads(line)
        relative = PurePosixPath(entry["path"])
        if relative.is_absolute() or ".." in relative.parts or str(relative) != entry["path"]:
            raise InvalidReferences(f"Unsafe path in {manifest}: {entry['path']!r}")
        if entry["path"] in listed:
            raise InvalidReferences(f"Duplicate path in {manifest}: {entry['path']!r}")
        listed[entry["path"]] = entry

    present = set()
    for path in bundle.rglob("*"):
        if path.is_symlink():
            raise InvalidReferences(f"Symlink in reference bundle: {path}")
        if not path.is_dir() and path != manifest:
            present.add(path.relative_to(bundle).as_posix())
    if present != set(listed):
        raise InvalidReferences(
            f"File set mismatch in {bundle}: missing={sorted(set(listed) - present)}, "
            f"unlisted={sorted(present - set(listed))}"
        )

    contents = {}
    for name, entry in listed.items():
        data = (bundle / name).read_bytes()
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise InvalidReferences(f"Size or SHA256 mismatch: {bundle / name}")
        contents[name] = data
    return contents


def _load_probe(contents: Mapping[str, bytes], name: str) -> dict[str, Any]:
    if f"{name}.json" not in contents or f"{name}.npz" not in contents:
        raise InvalidReferences(f"Bundle does not contain {name}")
    with np.load(io.BytesIO(contents[f"{name}.npz"]), allow_pickle=False) as arrays:
        return _decode(json.loads(contents[f"{name}.json"]), arrays)


def _decode(node: dict[str, Any], arrays: Mapping[str, np.ndarray]) -> Any:
    tag = node["t"]
    if tag == "none":
        return None
    if tag in ("bool", "int", "str"):
        return node["v"]
    if tag == "float":
        return float(node["v"])
    if tag == "ndarray":
        return arrays[node["k"]]
    if tag == "list":
        return [_decode(item, arrays) for item in node["v"]]
    if tag == "tuple":
        return tuple(_decode(item, arrays) for item in node["v"])
    if tag == "dict":
        return {key: _decode(item, arrays) for key, item in node["v"].items()}
    raise InvalidReferences(f"Unknown encoded tag: {tag!r}")
