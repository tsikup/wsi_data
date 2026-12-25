"""Every third-party import in the package is a declared runtime dependency."""
import ast
from pathlib import Path
import re
import sys
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]
# Import names that differ from their distribution name.
DISTRIBUTIONS = {"cv2": "opencv-python-headless", "PIL": "pillow"}


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def declared_dependencies() -> set[str]:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    return {
        normalize(re.match(r"[A-Za-z0-9._-]+", requirement).group())
        for requirement in project["dependencies"]
    }


def undeclared_imports(source: str, declared: set[str]) -> set[str]:
    """Top-level modules imported anywhere in ``source`` but not declared."""
    modules = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules.add(node.module.split(".")[0])
    modules -= sys.stdlib_module_names | {"wsi_data"}
    return {m for m in modules if normalize(DISTRIBUTIONS.get(m, m)) not in declared}


class TestDeclaredDependencies(unittest.TestCase):
    def test_package_imports_are_declared(self) -> None:
        declared = declared_dependencies()
        files = sorted((ROOT / "src" / "wsi_data").rglob("*.py"))
        self.assertTrue(files)
        for path in files:
            with self.subTest(path=str(path.relative_to(ROOT))):
                self.assertEqual(undeclared_imports(path.read_text(), declared), set())

    def test_undeclared_imports_are_found(self) -> None:
        source = (
            "import os, numpy.linalg\n"
            "from . import sibling\n"
            "from wsi_data.utils import to_tuple\n"
            "from PIL import Image\n"
            "import cv2\n"
            "def lazy():\n"
            "    from scipy.ndimage import label\n"  # installed, but only transitively
        )
        self.assertEqual(undeclared_imports(source, declared_dependencies()), {"scipy"})


if __name__ == "__main__":
    unittest.main()
