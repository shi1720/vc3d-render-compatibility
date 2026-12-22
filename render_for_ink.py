"""Select and run a VC3D renderer that reproduces a published ink model input."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import numpy as np
import zarr

from compare_renders import metrics


def load(path):
    return json.loads(Path(path).read_text())


def save(data, path):
    Path(path).write_text(json.dumps(data, indent=2) + "\n")


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def command(renderer, recipe, output):
    x, y, width, height = recipe["crop"]
    if min(x, y) < 0 or min(width, height) < 1:
        raise ValueError("Crop requires nonnegative origins and positive dimensions")
    argv = [
        renderer["executable"],
        "--volume", recipe["volume"],
        "--segmentation", recipe["mesh"],
        "--scale", str(recipe["pixels_per_voxel"]),
        "--group-idx", str(recipe["level"]),
        "--num-slices", str(recipe["slices"]),
        "--voxel-size", str(recipe["voxel_um"]),
        "--voxel-unit", "micrometer",
        "--slice-step", str(recipe["slice_step"]),
        "--surface-interpolation", renderer["interpolation"],
        "--crop-x", str(x), "--crop-y", str(y),
        "--crop-width", str(width), "--crop-height", str(height),
        "--cache-gb", "1", "--zarr-output", str(output),
    ]
    if recipe["flip_normals"]:
        argv.append("--flip-normals")
    return argv


def render_stack(renderer, recipe, output):
    if digest(renderer["executable"]) != renderer["sha256"]:
        raise ValueError("The selected VC3D executable has changed")
    run(command(renderer, recipe, output), check=True, timeout=480)
    array = zarr.open_group(output, mode="r", use_consolidated=False)["0"]
    _, _, width, height = recipe["crop"]
    if array.shape != (recipe["slices"], height, width):
        raise ValueError(f"Unexpected output shape {array.shape}")
    if array.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 model input, got {array.dtype}")
    return array


def stack_settings(recipe):
    keys = ("voxel_um", "slices", "slice_step", "level", "pixels_per_voxel", "flip_normals")
    return {key: recipe[key] for key in keys}


def calibrate(benchmark, report_path, minimum_exact):
    data = load(benchmark)
    if not data["cases"] or not data["renderers"]:
        raise ValueError("Calibration requires at least one case and renderer")
    reports = []
    for specification in data["renderers"]:
        candidate = {**specification, "sha256": digest(specification["executable"])}
        runs = []
        for recipe in data["cases"]:
            with TemporaryDirectory(prefix="vc3d-ink-calibration-") as scratch:
                array = render_stack(candidate, recipe, Path(scratch) / "calibration.zarr")
                reference = np.load(recipe["reference"], allow_pickle=False)
                rendered = np.asarray(array[:])
                scores = metrics(reference, rendered)
            runs.append({
                "case": recipe["id"], "settings": stack_settings(recipe),
                "published_sha256": digest(recipe["reference"]),
                "raster_sha256": sha256(rendered.tobytes()).hexdigest(), **scores,
            })
        reports.append({
            "renderer": candidate, "cases": runs,
            "minimum_exact": min(record["exact_fraction"] for record in runs),
        })
    best = max(reports, key=lambda record: record["minimum_exact"])
    winner = best if best["minimum_exact"] >= minimum_exact else None
    result = {"minimum_required": minimum_exact, "winner": winner, "candidates": reports}
    save(result, report_path)
    if winner is None:
        raise SystemExit("No renderer meets the required agreement on every reference crop")


def render(report_path, recipe_path, output):
    winner = load(report_path)["winner"]
    recipe = load(recipe_path)
    if winner is None:
        raise ValueError("There is no qualifying renderer")
    if stack_settings(recipe) not in [case["settings"] for case in winner["cases"]]:
        raise ValueError("This stack recipe has no matching calibration")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(prefix=".vc3d-ink-render-", dir=output.parent) as scratch:
        temporary = Path(scratch) / "model-input.zarr"
        render_stack(winner["renderer"], recipe, temporary)
        if output.exists():
            raise FileExistsError(output)
        os.rename(temporary, output)


def main():
    parser = ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="subcommand", required=True)
    check = subcommands.add_parser("calibrate")
    check.add_argument("benchmark")
    check.add_argument("report")
    check.add_argument("--minimum-exact", type=float, default=0.98)
    production = subcommands.add_parser("render")
    production.add_argument("report")
    production.add_argument("recipe")
    production.add_argument("output")
    args = parser.parse_args()
    if args.subcommand == "calibrate":
        if not 0 < args.minimum_exact <= 1:
            parser.error("--minimum-exact must be greater than zero and at most one")
        calibrate(args.benchmark, args.report, args.minimum_exact)
    else:
        render(args.report, args.recipe, args.output)


if __name__ == "__main__":
    main()
