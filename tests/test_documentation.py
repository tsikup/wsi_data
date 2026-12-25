"""The examples in README.md run in order on a synthetic slide, and links between the documents work."""
import ast
import contextlib
import io
import json
from pathlib import Path
import re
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


class TestWebsite(unittest.TestCase):
    def test_every_public_module_has_a_place(self) -> None:
        pages = "\n".join(page.read_text() for page in (ROOT / "docs/api").glob("*.md"))
        shown = re.findall(r"^::: (\S+)$", pages, re.M)
        public = []
        for path in (ROOT / "src").rglob("*.py"):
            names = [node.name for node in ast.parse(path.read_text()).body
                     if isinstance(node, (ast.ClassDef, ast.FunctionDef))]
            if any(not name.startswith("_") for name in names):
                public.append(".".join(path.relative_to(ROOT / "src").with_suffix("").parts))
        self.assertEqual(sorted(shown), sorted(public))


if __name__ == "__main__":
    unittest.main()
