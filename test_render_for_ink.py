import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from compare_renders import metrics
from render_for_ink import calibrate, command, render, stack_settings


class TestCompatibility(unittest.TestCase):
    def setUp(self):
        self.recipe = {
            "id": "demo", "volume": "source.zarr", "mesh": "patch.tifxyz",
            "pixels_per_voxel": 1, "level": 0, "slices": 2, "slice_step": 1,
            "voxel_um": 9.362, "crop": [12, 8, 2, 3], "flip_normals": True,
        }
        self.renderer = {"name": "linear", "executable": "/fake/vc_render_tifxyz",
                         "interpolation": "linear", "sha256": "demo"}

    def test_metrics_ignore_shared_background(self):
        expected = np.array([[[0, 100, 30, 0]]], dtype=np.uint8)
        actual = np.array([[[0, 100, 25, 25]]], dtype=np.uint8)
        result = metrics(expected, actual)
        self.assertEqual(result["voxels"], 3)
        self.assertEqual(result["exact_fraction"], 1 / 3)
        self.assertEqual(result["mean_absolute_error"], 10)

    def test_metrics_reject_wrong_shape_and_empty(self):
        a = np.zeros((2, 3, 2), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "contains a rendered surface"):
            metrics(a, a)
        with self.assertRaisesRegex(ValueError, "Expected"):
            metrics(a, a[:1])

    def test_builds_the_exact_arguments(self):
        argv = command(self.renderer, self.recipe, Path("out.zarr"))
        self.assertIn("--flip-normals", argv)
        self.assertEqual(argv[argv.index("--crop-y") + 1], "8")
        self.assertEqual(argv[argv.index("--surface-interpolation") + 1], "linear")
        with self.assertRaises(ValueError):
            command(self.renderer, {**self.recipe, "crop": [-1, 0, 2, 3]}, Path("out.zarr"))

    def test_uses_worst_case_and_requires_every_case(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            first = np.ones((2, 3, 2), dtype=np.uint8)
            second = first + 1
            for name, reference in [("first", first), ("second", second)]:
                np.save(root / f"{name}.npy", reference, allow_pickle=False)
            cases = [{**self.recipe, "id": name, "reference": str(root / f"{name}.npy")}
                     for name in ("first", "second")]
            configuration, report = root / "config.json", root / "report.json"
            renderers = [{**self.renderer, "name": name} for name in ("A", "B")]
            configuration.write_text(json.dumps({"cases": cases, "renderers": renderers}))
            with patch("render_for_ink.digest", return_value="verified"), patch(
                "render_for_ink.render_stack", side_effect=[first, first, first, second]
            ):
                calibrate(configuration, report, 0.98)
            self.assertEqual(json.loads(report.read_text())["winner"]["renderer"]["name"], "B")
            with patch("render_for_ink.digest", return_value="verified"), patch(
                "render_for_ink.render_stack", side_effect=[first, second + 1, first + 1, second]
            ), self.assertRaises(SystemExit):
                calibrate(configuration, report, 0.98)
            self.assertIsNone(json.loads(report.read_text())["winner"])

    def test_rejects_recipe_without_matching_calibration(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            report, recipe = root / "report.json", root / "recipe.json"
            report.write_text(json.dumps({"winner": {
                "renderer": self.renderer, "cases": [{"settings": stack_settings(self.recipe)}],
            }}))
            recipe.write_text(json.dumps({**self.recipe, "flip_normals": False}))
            with self.assertRaisesRegex(ValueError, "no matching calibration"):
                render(report, recipe, root / "out.zarr")


if __name__ == "__main__":
    unittest.main()
