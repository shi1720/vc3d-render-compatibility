# VC3D renderer calibration for ink models

Render a tifxyz surface to a standard OME-Zarr stack using a VC3D executable and interpolation mode tested against a published reference. The calibration compares every voxel across matched depth planes and selects the candidate with the best worst-crop agreement. It records the executable digest and stack settings so the same recipe can be run on a new crop without relying on the installed release's defaults.

[Scroll Prize issue #3093](https://github.com/ScrollPrize/villa/issues/3093) reported the discrepancy. The comparison below uses the published CT, registered mesh and published surface stack. It measures agreement with existing model inputs. Ink prediction accuracy requires a separate validation.

## Measured on two PHerc0139 scans

| Renderer | w035 at (2816, 2560) | w035 at (1952, 2208) | w050 at (7200, 9728) |
| --- | ---: | ---: | ---: |
| Archived `f7756c7`, linear | 99.754% | 99.790% | 99.247% |
| Current `adbc99a`, linear | 43.149% | 36.438% | 36.065% |
| Current `adbc99a`, bicubic | 32.171% | 19.213% | 28.616% |

The w035 crops are 64 × 64 pixels across 28 native depth layers at 9.362 µm. The w050 crop is 32 × 32 pixels across 109 native depth layers at 2.399 µm. Positions where both stacks were zero were excluded. The production command reproduced the calibration rasters byte for byte on the first w035 crop and w050. The archived render still differs from the published stack at some voxels. All three crops come from one scroll.

![Published input and render comparison for PHerc0139 w035](verification/w035-render-comparison.png)

## Run

Use Python 3.11 or newer with NumPy and Zarr. Supply the native `vc_render_tifxyz` executables from the official release bundles. Keep each executable in its bundle so that it can find its libraries.

```sh
python -m pip install -r requirements.txt
python -m unittest -v test_render_for_ink
python prepare_examples.py --legacy /path/to/archived/vc_render_tifxyz --current /path/to/current/vc_render_tifxyz
python render_for_ink.py calibrate example-data/calibration-input.json calibration-report.json
python render_for_ink.py render calibration-report.json example-data/new-render-recipe.json model-input.zarr
```

The calibration input has `renderers` and `cases` arrays. A renderer identifies an executable path, descriptive name, and the `linear` or `bicubic` mode to test. A case is a render recipe with a `reference` path containing the exact published crop as a `uint8` NumPy array in ZYX order. Use the same pixel scale, depth plane count, voxel size, and normal direction as the published reference. The report lists per-crop coverage and absolute error as well as exact voxel agreement. Use a fresh output directory for the OME-Zarr result.

A recipe uses the same case fields for `volume`, `mesh`, `crop`, `level`, `slices`, `slice_step`, `pixels_per_voxel`, `voxel_um`, and `flip_normals`. Crop order is `x, y, width, height`. Point `volume` at the original OME-Zarr source. Use the mesh registered to that source. A matching calibration checks stack settings. Test representative published crops before using the profile on a different scroll or scan. The code checks the executable digest. Keep the release bundle hash as well when reproducing a specific build.

## Provenance

The [ScrollPrize/villa releases](https://github.com/ScrollPrize/villa/releases) include both VC3D builds. The pinned runs used Apple ARM64. Both release archives were checked against GitHub's published SHA-256 digests. Source coordinates, window hashes and per-candidate results appear under `verification/`.

Data citation. Angelotti and colleagues, *Vesuvius Challenge — CT Scans of Herculaneum Papyri*, Vesuvius Challenge. CT data and the comparison image are attributed to that dataset under CC BY-NC 4.0. The software is MIT licensed. [Data citation and license](https://scrollprize.org/data#how-to-cite) · [PHerc0139 2.399 µm dataset](https://doi.org/10.15151/ESRF-DC-2488816678)

## Run the released 9 µm ink model

Use the `predict_ink.py` companion to turn a calibrated render into an ink TIFF. It accepts the same qualified calibration and recipe used by `render_for_ink.py`. It can also open a rendered Zarr directly with `--surface`. For inference, use the Villa model code at commit `adbc99a`, PyTorch and torchvision, and its model support libraries, including einops, timm, dynamic-network-architectures, fvcore and yacs. Install tifffile for TIFF output.

```sh
export PYTHONPATH="/path/to/villa/vesuvius/src${PYTHONPATH:+:$PYTHONPATH}"
python predict_ink.py \
  --calibration calibration-report.json --recipe example-data/new-render-recipe.json \
  --checkpoint /path/to/hybrid_3d2d-seed42/step-020000.pth \
  --direction forward --output w035-ink
```

Use `--direction both` when you need to compare the two depth orientations. The output includes the 8-bit prediction TIFFs and provenance recording the checkpoint hash and exact source depth layers. The inference uses the checkpoint's model architecture and robust intensity normalization with Hann-blended overlapping windows.

### Model-output comparison

On a 256 × 256 w035 crop at native 9.362 µm, the archived render matched 99.79% of 1,834,924 comparable CT samples. The current default matched 21.80%. Rescoring the published and rerendered inputs with the same released seed 42 checkpoint gave mean absolute TIFF differences of 0.09 for the calibrated render and 5.15 for the current default on the 8-bit score scale. The maximum score differences were 1 and 31. The calibration-to-inference command reproduced the independently run archived-render TIFF byte for byte.

![Comparison of ink scores for the published, archived and current renders](verification/w035-ink-score-comparison.png)

The published reference is a training crop. This comparison measures reproducibility of the model output. See [the measured values](verification/ink-replay.json), the [Vesuvius ink tutorial](https://scrollprize.org/tutorial5#ink-detection-at-9-µm-pretrained-cross-scroll-models) and the [data citation](https://scrollprize.org/data#how-to-cite).
