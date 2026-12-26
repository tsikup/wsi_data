"""The examples in the documents run on a synthetic slide, and the wiki describes everything that is public."""
import ast
import contextlib
import importlib
import importlib.util
import inspect
import io
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from shapely import geometry
import tifffile
import torch

from wsi_data.tissue_segmentation.unet import UNet

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]


def write_case(folder: Path) -> None:
    """A slide of 2048 x 2048 pixels at 0.25 µm, its outlines, and random weights."""
    (folder / "slides").mkdir()
    (folder / "annotations").mkdir()
    pixels = np.random.default_rng(0).integers(100, 200, (2048, 2048, 3), np.uint8)
    tifffile.imwrite(
        folder / "slides/case1.tif", pixels, tile=(256, 256), photometric="rgb",
        resolution=(40000, 40000), resolutionunit="CENTIMETER",
    )
    shapes = {"healthy": geometry.box(200, 200, 1224, 1224), "tumor": geometry.box(1000, 200, 1800, 1000)}
    features = [
        {
            "type": "Feature",
            "geometry": geometry.mapping(shape),
            "properties": {"classification": {"name": name}},
        }
        for name, shape in shapes.items()
    ]
    (folder / "annotations/case1.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    torch.manual_seed(0)
    torch.save(UNet().state_dict(), folder / "tissue_segmentation.pth")


class TestReadme(unittest.TestCase):
    def test_examples_run_in_order(self) -> None:
        examples = re.findall(r"```python\n(.*?)```", DOCUMENTS[0].read_text(), re.DOTALL)
        self.assertEqual(len(examples), 6)
        found = {}
        with TemporaryDirectory() as folder, contextlib.chdir(folder), contextlib.redirect_stdout(io.StringIO()):
            write_case(Path(folder))
            values = {}
            for number, example in enumerate(examples):
                exec(compile(example, f"README example {number + 1}", "exec"), values)
                found[number] = dict(values)
            tiles = found[3]["tiles"]
            stored = [tuple(np.unique(np.asarray(tiles[i][1])).tolist()) for i in range(len(tiles))]
            tiles.h5_dataset.close()
            image, mask = found[4]["tiles"][0]
            found[4]["tiles"].h5_dataset.close()
        self.assertEqual(found[0]["tile"].shape, (256, 256, 3))
        self.assertAlmostEqual(found[0]["slide"].spacings[0], 0.25)
        self.assertEqual(found[2]["image"].shape, (256, 256, 3))
        self.assertEqual(found[2]["mask"].shape, (256, 256))
        self.assertEqual(set().union(*stored), {0, 1, 2})
        self.assertEqual(tuple(found[3]["image"].shape), (3, 256, 256))
        self.assertLessEqual(float(found[3]["image"].max()), 1)
        self.assertEqual(tuple(image.shape), (3, 256, 256))
        self.assertEqual(np.asarray(mask).squeeze().shape, (256, 256))
        self.assertEqual(found[5]["mask"].shape, (64, 64))
        self.assertEqual((found[5]["x_scale"], found[5]["y_scale"]), (32, 32))

    def test_links_between_documents(self) -> None:
        links = 0
        for document in DOCUMENTS:
            for target, anchor in re.findall(r"\]\((?!https?:)([^)#]*)#?([^)]*)\)", document.read_text()):
                links += 1
                with self.subTest(document=document.name, target=target, anchor=anchor):
                    file = document.parent / target if target else document
                    self.assertTrue(file.is_file())
                    if anchor:
                        headings = re.findall(r"^#+ (.+)$", file.read_text(), re.MULTILINE)
                        anchors = {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}
                        self.assertIn(anchor, anchors)
        self.assertGreater(links, 5)


class TestWiki(unittest.TestCase):
    """The pages of tools/make_wiki.py, compared with the code itself."""

    @classmethod
    def setUpClass(cls) -> None:
        script = ROOT / "tools/make_wiki.py"
        spec = importlib.util.spec_from_file_location("make_wiki", script)
        cls.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.tool)
        with TemporaryDirectory() as folder:
            subprocess.run([sys.executable, str(script), folder], check=True)
            cls.pages = {page.stem: page.read_text(encoding="utf-8") for page in Path(folder).iterdir()}
        cls.modules = {path: ast.parse(path.read_text(encoding="utf-8")) for path in (ROOT / "src").rglob("*.py")}

    def public(self):
        """Every public class and function in the code, with its page and the imported object."""
        for path, tree in self.modules.items():
            module = "-".join(path.relative_to(ROOT / "src/wsi_data").with_suffix("").parts)
            for node in tree.body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and not node.name.startswith("_"):
                    page = node.name if isinstance(node, ast.ClassDef) else f"Functions-{module}"
                    code = importlib.import_module(f"wsi_data.{module.replace('-', '.')}")
                    yield node, page, getattr(code, node.name)

    @staticmethod
    def sections(page):
        """The text below each heading, by heading, without the code blocks."""
        parts = re.split(r"^#+ (.+)$", re.sub(r"^```.*?^```$", "", page, flags=re.M | re.S), flags=re.M)
        return {heading.strip("`"): text for heading, text in zip(parts[1::2], parts[2::2])}

    def check_arguments(self, function, text, bound=False) -> None:
        """The table has the arguments that Python itself gives, in the same order, with the same defaults."""
        expected = []
        for argument in list(inspect.signature(function).parameters.values())[bound:]:
            stars = {argument.VAR_POSITIONAL: "*", argument.VAR_KEYWORD: "**"}.get(argument.kind, "")
            default = "" if stars else "required" if argument.default is argument.empty else f"`{argument.default!r}`"
            expected.append((f"`{stars}{argument.name}`", default))
        rows = [re.split(r" *(?<!\\)\| *", row)[1:-1] for row in re.findall(r"^\| `.*\|$", text, re.M)]
        self.assertEqual([(row[0], row[2]) for row in rows], expected)
        for row in rows:
            self.assertTrue(row[3], row[0])

    def test_every_class_function_and_method_is_described(self) -> None:
        special = {"__getitem__": "dataset[i]", "__len__": "len({})", "__call__": "callback(annotations)",
                   "__next__": "next({})"}
        described = 0
        for node, page, item in self.public():
            with self.subTest(name=node.name):
                self.assertIn(f"[`{node.name}`]({page}", self.pages["Home"])
                self.assertIn(f"[`{node.name}`]({page}", self.pages["_Sidebar"])
                self.assertTrue(ast.get_docstring(node))
                sections = self.sections(self.pages[page])
                if isinstance(node, ast.FunctionDef):
                    self.check_arguments(item, sections[node.name])
                    continue
                if "__init__" in vars(item):
                    self.check_arguments(item.__init__, sections["Constructor"], bound=True)
                for method in node.body:
                    if not isinstance(method, ast.FunctionDef):
                        continue
                    name = method.name
                    if name in special or not name.startswith("_"):
                        with self.subTest(method=name):
                            thing = "sampler" if "Sampler" in node.name else "dataset"
                            heading = special.get(name, name).format(thing)
                            self.assertTrue(ast.get_docstring(method))
                            self.assertIn(heading, sections)
                            self.assertIn(f"| [`{heading}`](#", sections["Methods and properties"])
                            member = inspect.getattr_static(item, name)
                            if isinstance(member, property):
                                member = member.fset or member.fget
                            self.check_arguments(getattr(member, "__func__", member), sections[heading],
                                                 bound=not isinstance(member, staticmethod))
                            described += 1
        self.assertGreater(described, 50)

    def test_an_argument_named_cls_is_shown_for_a_function(self) -> None:
        section = self.sections(self.pages["Functions-wholeslidedata-utils"])["factory_sources_from_paths"]
        self.assertRegex(section, r"(?m)^\| `cls` \| `Union\[str, type\]` \| required \| file class to create")

    def test_constructors_from_another_package(self) -> None:
        names = set()
        for node, page, item in self.public():
            if isinstance(item, type) and "comes from `wholeslidedata." in self.pages[page]:
                names.add(page)
                rows = re.findall(r"^\| `(\w+)` \| \S", self.sections(self.pages[page])["Constructor"], re.M)
                expected = [name for name in inspect.signature(item).parameters if name != "kwargs"]
                self.assertEqual(rows, expected, page)
        self.assertEqual(names, {"QuPathAnnotationParser", "MultiResWholeSlideImageFile", "MyWholeSlideImageFile",
                                 "AnnotationMaskSampler"})

    def test_no_description_is_missing_in_a_table(self) -> None:
        for name, page in self.pages.items():
            self.assertEqual(re.findall(r"^\|.*\|  \|$", page, re.M), [], name)

    def test_inherited_methods_have_a_link(self) -> None:
        for name in ("ImageOnlyDatasetHDF5", "SegmentationDatasetHDF5", "ClassificationDatasetHDF5"):
            for link in ("[`dataset[i]`](DatasetHDF5#dataseti)", "[`get_item`](DatasetHDF5#get_item)"):
                self.assertIn(link, self.pages[name])
        # This class takes `sample` from another package, not from its base class.
        self.assertNotIn("(MultiResSampleSampler#sample)", self.pages["SingleResSampleSampler"])

    def test_page_names_differ_without_capitals(self) -> None:
        self.assertEqual(len({name.lower() for name in self.pages}), len(self.pages))

    def test_links_and_anchors(self) -> None:
        anchors = {}
        for name, page in self.pages.items():
            page = re.sub(r"^```.*?^```$", "", page, flags=re.M | re.S)
            headings = [re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-")
                        for heading in re.findall(r"^#+ (.+)$", page, re.M)]
            self.assertEqual(len(headings), len(set(headings)), name)
            anchors[name] = {"", *headings}
        links = 0
        for name, page in self.pages.items():
            for target, anchor in re.findall(r"\]\((?!https?:)([^)#]*)#?([^)]*)\)", page):
                links += 1
                with self.subTest(page=name, target=target, anchor=anchor):
                    self.assertIn(anchor, anchors[target or name])
            for file in re.findall(r"https://github.com/tsikup/wsi_data/blob/master/([^)#]*)", page):
                self.assertTrue((ROOT / file).is_file(), file)
        self.assertGreater(links, 200)

    def test_special_characters(self) -> None:
        package = self.tool.Package(ROOT)
        self.assertEqual(package.prose("a <b> *c* `<d>`\nand UNet"), r"a &lt;b&gt; \*c\* `<d>` and [UNet](UNet)")
        self.assertEqual(self.tool.table(["A"], [["`x | y`\nz"]]).splitlines()[-1], r"| `x \| y` z |")

    def test_examples_run_and_print_what_they_say(self) -> None:
        examples = {path.stem: path.read_text(encoding="utf-8") for path in (ROOT / "docs/examples").glob("*.py")}
        all_pages = "\n".join(self.pages.values())
        for name, example in examples.items():
            self.assertIn(example.strip(), all_pages, name)
        for path, tree in self.modules.items():  # also the examples in the docstrings
            for node in ast.walk(tree):
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    module = ".".join(path.relative_to(ROOT / "src").with_suffix("").parts)
                    for code in re.findall(r"```python\n(.*?)```", ast.get_docstring(node) or "", re.S):
                        examples[f"{node.name}, in its docstring"] = f"from {module} import *\n{code}"
        self.assertEqual(len(examples), 17)
        for name, example in examples.items():
            with self.subTest(example=name), TemporaryDirectory() as folder, contextlib.chdir(folder):
                write_case(Path(folder))
                printed = io.StringIO()
                values = {}
                with contextlib.redirect_stdout(printed):
                    exec(compile(example, name, "exec"), values)
                # A line in a loop prints more than once.
                expected = re.findall(r"^ *print\(.*\)  # (.*)$", example, re.M)
                self.assertEqual(list(dict.fromkeys(printed.getvalue().splitlines())), expected)
                for value in values.values():
                    if getattr(value, "h5_dataset", None):
                        value.h5_dataset.close()


if __name__ == "__main__":
    unittest.main()
