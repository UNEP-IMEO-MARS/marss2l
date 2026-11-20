# Photon-noise floors of methane retrieval: reproducing the paper

Code behind *On the limits of methane detection for Sentinel-2 and Landsat* (in preparation).

The paper propagates photon noise through the multi-band multi-pass (MBMP) retrieval to a per-pixel
floor on the retrieved ΔXCH₄, at three levels of what a background estimate may replace (L1, L2,
L3). It compares those floors with the noise the retrieval actually reads on plume-free pixels over
the MARS-S2L test split and a worldwide CloudSEN12 control corpus, and converts both into the
smallest source rate detected half the time.

## Data

Everything below reads a local copy of the
[MARS-S2L dataset on Hugging Face](https://huggingface.co/datasets/UNEP-IMEO/MARS-S2L), with the
layout of the repository:

```bash
hf download --local-dir <MARS-S2L root> --repo-type dataset UNEP-IMEO/MARS-S2L
```

The files the analysis uses (columns are described in the dataset card):

| File | What it holds |
| --- | --- |
| `validated_images_all.csv` | Validated images and their metadata |
| `validated_images_plumes.csv` | Validated plumes and their source rates (`ch4_fluxrate`) |
| `data/stats_dataset.csv` | Per-image statistics of the train, validation and test images on the 10 m chips, with the photon-noise columns |
| `data/stats_dataset_native.csv` | The paper's statistics: test split, Sentinel-2 at 20 m and Landsat at 30 m |
| `cloudsen12_clear_images.csv` | Metadata of the CloudSEN12 control scenes |
| `cloudsen12_data/cloudsen12_stats_dataset.csv` | CloudSEN12 statistics on the 10 m chips |
| `cloudsen12_data/cloudsen12_stats_dataset_native.csv` | CloudSEN12 statistics at 20 m, used by the paper |

The Permian basin label needs the EIA's `PermianBasin_Extent` layer, from
[PermianBasin_Boundary_Structural_Tectonic.zip](https://www.eia.gov/maps/map_data/PermianBasin_Boundary_Structural_Tectonic.zip).

## Code

| Module | Role |
| --- | --- |
| `marss2l/shot_noise.py` | Reflectance to radiance, SNR scaled to the radiance of each pixel, the L1/L2/L3 floors, σ(ΔXCH₄) and the minimum significant enhancement ε (L2 and L3 through the inverse of the band ratio, L1 through the inverse of the 2.3 µm band alone), and the Monte-Carlo check of the closed forms |
| `marss2l/stats_dataset.py` | The per-image sweep: measured noise on plume-free pixels and the floors, one row per image |
| `marss2l/resampling.py` | Sentinel-2 back on its native 20 m grid, by inverting the bilinear 20 → 10 m step of the chips |
| `scripts/shot_noise/figure_regional.py` | Every data figure (floors, gap, drivers, CloudSEN12 supplement, detectable source rate, probability of detection by region) and the per-region table |
| `scripts/shot_noise/figure_example_scenes.py` | The raster figures: example scenes and plumes drawn against their per-pixel floor |
| `scripts/shot_noise/figure_corpora_map.py` | The map of where the scenes of the two corpora are |
| `scripts/shot_noise/figure_detection_gain.py` | The gain in detections by region when the scene-structure noise is removed: the detection fraction of each scene under the source-rate distributions of East et al. (2026) and Ehret et al. (2022) |
| `scripts/shot_noise/figure_lut_inverse.py` | The look-up-table inverse, ΔXCH₄ against the transmittance ratio and against the 2.3 µm band alone, each with the quadratic fitted around one at each air-mass factor |
| `scripts/shot_noise/figure_monte_carlo.py` | The agreement of the first-order expansions with Monte Carlo |
| `scripts/shot_noise/make_paper_figures.sh` | All the figures in one command, every scene id pinned |

## Reproducing each product

Run from the root of this repository.

| Product | How to regenerate it | Data it needs |
| --- | --- | --- |
| All figures and the per-region table | `bash scripts/shot_noise/make_paper_figures.sh <MARS-S2L root> <PermianBasin_Extent shapefile> <output dir>` | Public. The Landsat-9 rows of `example_plumes.png` were drawn from 30 m chips: *private only* (see below); from the public 10 m chips they look smoother, with the same labels |
| Look-up-table figure alone | `python -m scripts.shot_noise.figure_lut_inverse figure --output-path <dir>/lut_inverse.png` | None |
| Detection-gain figure alone | `python -m scripts.shot_noise.figure_detection_gain figure <root>/data/stats_dataset_native.csv <images csv> <root>/cloudsen12_data/cloudsen12_stats_dataset_native.csv <root>/cloudsen12_clear_images.csv --permian-shapefile <PermianBasin_Extent shapefile> --output-path <dir>/detection_gain_by_region.png` | Public |
| Monte-Carlo figure alone | `python -m scripts.shot_noise.figure_monte_carlo figures --output-dir <dir>` | None |
| `data/stats_dataset.csv` | `python -m marss2l.stats_dataset --csv-path <root>/validated_images_all.csv --path-prepend-data <root> --split <split> --output-file <file>` for `train_2023`, `val_2023` and `test_2023`, then concatenated | Public |
| Sentinel-2 rows of `data/stats_dataset_native.csv` | the same command with `--split test_2023 --native-grid --window-size 100` | Public |
| Landsat rows of `data/stats_dataset_native.csv` | the same sweep with `--window-size 67` over Landsat chips exported at 30 m | *Private only*: the 30 m chips are not published |
| `ch4_valid_noplume_std_10m` of the native files | `ch4_valid_noplume_std` of the same image in the 10 m statistics | Public for MARS-S2L, *private only* for CloudSEN12 |
| `xch4_stdnoise_nooutliers_noplume_10m` of the native files | `xch4_stdnoise_nooutliers_noplume` of the same image in the 10 m statistics | As above |
| CloudSEN12 statistics, 10 m and 20 m | `python -m marss2l.stats_dataset --dataset-name CloudSEN12` over the CloudSEN12 scenes, with `--native-grid --window-size 100` for 20 m | *Private only*: the CloudSEN12 imagery is not published |

The sweep takes `--num-workers` data-loader processes (default 4). A sweep over all splits runs for
a few hours on a workstation; `--max-iter` stops it early for a quick look.

## Tests

`tests/test_shot_noise.py`, `tests/test_stats_dataset.py` and `tests/test_resampling.py` cover the
modules above, including the Monte-Carlo agreement of the closed forms.
