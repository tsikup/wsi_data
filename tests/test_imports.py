"""Every package module imports on its own, in a fresh process."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
import unittest

import wsi_data

PACKAGE = Path(wsi_data.__file__).resolve().parent
# Modules that S10b still has to move to the he_preprocessing v2 import paths.
MISSING_MODULE = {
    "wsi_data.augmentations": "he_preprocessing.utils",
    "wsi_data.datasets.wsi_datasets": "he_preprocessing.filter",
}
SCRIPT = """
import importlib, sys
sys.path.insert(0, sys.argv[1])
try:
    importlib.import_module(sys.argv[2])
except ModuleNotFoundError as error:
    sys.exit(f"missing: {error.name}")
"""


def module_names() -> list[str]:
    names = []
    for path in sorted(PACKAGE.rglob("*.py")):
        parts = path.relative_to(PACKAGE.parent).with_suffix("").parts
        names.append(".".join(parts[:-1] if parts[-1] == "__init__" else parts))
    return names


def import_error(name: str) -> str:
    command = [sys.executable, "-B", "-W", "ignore", "-c", SCRIPT, str(PACKAGE.parent), name]
    result = subprocess.run(command, capture_output=True, text=True)
    return result.stderr.strip() if result.returncode else ""


class TestImports(unittest.TestCase):
    def test_modules_import(self) -> None:
        names = module_names()
        self.assertTrue(MISSING_MODULE.keys() <= set(names))
        with ThreadPoolExecutor(4) as pool:
            errors = dict(zip(names, pool.map(import_error, names)))
        for name in names:
            missing = MISSING_MODULE.get(name)
            with self.subTest(module=name):
                self.assertEqual(errors[name], f"missing: {missing}" if missing else "")


if __name__ == "__main__":
    unittest.main()
