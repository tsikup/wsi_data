"""Random draws of get_augmentor pipelines in the main process, in copies and in DataLoader workers."""
import copy
import itertools
import pickle
import random
import unittest
import warnings

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from wsi_data.augmentations import _RandomCompose, get_augmentor

IMAGE = np.random.default_rng(0).integers(60, 200, (8, 8, 3), dtype=np.uint8)
LENGTH = 16


def setUpModule() -> None:
    # On macOS, OpenCV's threads crash in forked processes, with or without this package.
    unittest.addModuleCleanup(cv2.setNumThreads, cv2.getNumThreads())
    cv2.setNumThreads(0)
    unittest.addModuleCleanup(random.setstate, random.getstate())
    unittest.addModuleCleanup(torch.set_rng_state, torch.get_rng_state())


def pipeline(**settings) -> A.Compose:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # alpha_affine, see S18
        return get_augmentor(patch_size=8, **settings)


def draws(transform, count: int = 20) -> list:
    return [transform(image=IMAGE)["image"].tobytes() for _ in range(count)]


def equal(first: list, second: list) -> int:
    return sum(a == b for a, b in zip(first, second, strict=True))


class Tiles(Dataset):
    """Every item is the same tile, once through each pipeline."""

    def __init__(self, *pipelines) -> None:
        self.pipelines = pipelines

    def __len__(self) -> int:
        return LENGTH

    def __getitem__(self, i):
        # Bytes, because workers that send tensors take 5 s each to stop on macOS.
        return [t(image=IMAGE)["image"].tobytes() for t in self.pipelines]


def epochs(dataset, seed: int, method: str | None, persistent: bool = False, count: int = 2) -> list:
    """Per epoch, one list of results for each pipeline."""
    random.seed(seed)
    torch.manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=None,
        collate_fn=list,
        num_workers=2 if method else 0,
        multiprocessing_context=method,
        persistent_workers=persistent,
    )
    result = []
    for _ in range(count):
        result.append([list(results) for results in zip(*loader, strict=True)])
    return result


class TestWorkers(unittest.TestCase):
    def test_workers_epochs_and_seeds(self) -> None:
        for method, persistent in itertools.product(("fork", "spawn", "forkserver"), (False, True)):
            with self.subTest(method=method, persistent=persistent):
                used = pipeline()
                draws(used)  # a pipeline already used in the main process
                dataset = Tiles(used, pipeline())
                run = epochs(dataset, 1, method, persistent)
                self.assertEqual(run, epochs(dataset, 1, method, persistent))
                other_seed = epochs(dataset, 2, method, persistent, count=1)[0]
                # Items alternate between the two workers. A few equal results are chance (untouched tiles).
                self.assertLess(equal(*run[0]), 6)
                for k in range(2):
                    self.assertLess(equal(run[0][k][::2], run[0][k][1::2]), 4)
                    self.assertLess(equal(run[0][k], run[1][k]), 6)
                    self.assertLess(equal(run[0][k], other_seed[k]), 6)

    def test_no_workers(self) -> None:
        run = epochs(Tiles(pipeline()), 1, None)
        self.assertLess(equal(run[0][0], run[1][0]), 6)
        self.assertEqual(run, epochs(Tiles(pipeline()), 1, None))

    def test_one_pipeline_in_two_datasets(self) -> None:
        shared = pipeline()
        joined = torch.utils.data.ConcatDataset([Tiles(shared), Tiles(shared)])
        items = epochs(joined, 1, "fork", count=1)[0][0]
        self.assertLess(equal(items[:LENGTH], items[LENGTH:]), 6)


class TestOneProcess(unittest.TestCase):
    def test_copies_start_fresh_and_leave_the_original_alone(self) -> None:
        for name, duplicate in (("deepcopy", copy.deepcopy), ("pickle", lambda t: pickle.loads(pickle.dumps(t)))):
            with self.subTest(name):
                results = []
                for use_copy in (False, True):
                    random.seed(4)
                    transform = pipeline()
                    draws(transform)
                    copied = draws(duplicate(transform)) if use_copy else None
                    results.append(draws(transform))
                self.assertEqual(results[0], results[1])
                self.assertLess(equal(copied, results[1]), 8)

    def test_seeds_set_by_the_user_are_kept(self) -> None:
        def with_state(transform) -> None:
            transform.set_random_state(np.random.default_rng(7), random.Random(7))

        for name, seed in (("seed", lambda t: t.set_random_seed(7)), ("state", with_state)):
            for used in (False, True):
                with self.subTest(name, used=used):
                    results = []
                    for _ in range(2):
                        transform = pipeline()
                        if used:
                            draws(transform)
                        seed(transform)
                        results.append(draws(transform))
                    self.assertEqual(*results)
        # Workers still differ, and None goes back to seeds from random.
        seeded = pipeline()
        seeded.set_random_seed(7)
        items = epochs(Tiles(seeded), 1, "fork", count=1)[0][0]
        self.assertLess(equal(items[::2], items[1::2]), 4)
        results = []
        for _ in range(2):
            random.seed(6)
            seeded.set_random_seed(None)
            results.append(draws(seeded))
        self.assertEqual(*results)

    def test_transforms_draw_independently(self) -> None:
        # Three transforms at 50% each skip 12.5% of tiles together; with one stream per transform it would be 50%.
        random.seed(5)
        transform = pipeline()
        applied = {"HorizontalFlip": [], "VerticalFlip": [], "RandomRotate90": []}
        members = [t for t in transform.transforms if type(t).__name__ in applied]
        self.assertEqual(len(members), 3)
        for member in members:
            original = member.should_apply

            def record(*args, _name=type(member).__name__, _original=original, **kwargs):
                applied[_name].append(_original(*args, **kwargs))
                return applied[_name][-1]

            member.should_apply = record
        draws(transform, 2000)
        table = np.array(list(applied.values()))
        self.assertEqual(table.shape, (3, 2000))
        np.testing.assert_allclose(table.mean(axis=1), 0.5, atol=0.05)
        self.assertAlmostEqual((~table.any(axis=0)).mean(), 0.125, delta=0.04)

    def test_nested_transforms_share_the_generators(self) -> None:
        transform = _RandomCompose([A.OneOf([A.HorizontalFlip(), A.VerticalFlip()]), A.RandomRotate90()])
        draws(transform, 1)

        def members(parent):
            for child in parent.transforms:
                yield child
                if hasattr(child, "transforms"):
                    yield from members(child)

        found = list(members(transform))
        self.assertGreater(len(found), len(transform.transforms))
        for child in found:
            self.assertIs(child.py_random, transform.py_random)
            self.assertIs(child.random_generator, transform.random_generator)

    def test_deterministic_pipelines_do_not_use_random(self) -> None:
        for settings in ({"split": "val"}, {"split": "test"}, {"split": "train", "enable_augmentation": False}):
            with self.subTest(settings):
                state = random.getstate()
                transform = pipeline(**settings)
                self.assertIs(type(transform), A.Compose)
                self.assertEqual(len(set(draws(transform))), 1)
                self.assertEqual(random.getstate(), state)


if __name__ == "__main__":
    unittest.main()
