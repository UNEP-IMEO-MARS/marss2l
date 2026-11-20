#!/usr/bin/env bash
# The figures of "On the limits of methane detection for Sentinel-2 and Landsat", from a local
# copy of the MARS-S2L dataset (Hugging Face: UNEP-IMEO/MARS-S2L).
#
# Usage, from the root of this repository:
#
#     scripts/shot_noise/make_paper_figures.sh <MARS-S2L root> <Permian basin shapefile> <output dir>
#
# The Permian basin polygon is the EIA's PermianBasin_Extent layer
# (PermianBasin_Boundary_Structural_Tectonic.zip).
#
# The raster figures draw Sentinel-2 on its native 20 m grid, recovered from the 10 m chips.
# Landsat is drawn from the chips the images CSV points to: the Landsat-9 rows of
# example_plumes.png were drawn from 30 m chips, which are not part of the dataset, so from the
# published 10 m chips those rows look smoother than in the paper. Their
# labels, which come from the statistics, are the same. Set IMAGES to an images CSV pointing at
# 30 m Landsat chips to reproduce them exactly.
set -euo pipefail

DATA=$1
PERMIAN=$2
OUT=$3
STATS=$DATA/data/stats_dataset_native.csv
IMAGES=${IMAGES:-$DATA/validated_images_all.csv}
mkdir -p "$OUT"

# Floors, gap, noise drivers, CloudSEN12 supplement, detectable flux and the
# probability of detection by region (pod_by_region.png), and the per-region table the text quotes.
python -m scripts.shot_noise.figure_regional figures "$STATS" "$IMAGES" \
    --extra-stats-csv "$DATA/cloudsen12_data/cloudsen12_stats_dataset_native.csv" \
    --extra-images-csv "$DATA/cloudsen12_clear_images.csv" \
    --permian-shapefile "$PERMIAN" --output-dir "$OUT" --summary-csv "$OUT/region_summary.csv"

# Appendix: the gain in detections by region when the scene-structure noise is removed, from the
# source-rate distributions of East et al. (2026) and Ehret et al. (2022).
python -m scripts.shot_noise.figure_detection_gain figure "$STATS" "$IMAGES" \
    "$DATA/cloudsen12_data/cloudsen12_stats_dataset_native.csv" "$DATA/cloudsen12_clear_images.csv" \
    --permian-shapefile "$PERMIAN" --output-path "$OUT/detection_gain_by_region.png"

# Figure 2: where the scenes of the two corpora are. Natural Earth coastlines, which cartopy
# downloads on first use.
python -m scripts.shot_noise.figure_corpora_map figure "$STATS" "$IMAGES" \
    "$DATA/cloudsen12_data/cloudsen12_stats_dataset_native.csv" "$DATA/cloudsen12_clear_images.csv" \
    --output-path "$OUT/corpora_map.png"

# Figure 1: the look-up-table inverse, against the band ratio with its quadratic fits and against the
# 2.3 um band alone, Sentinel-2A and Landsat-8. No data needed.
python -m scripts.shot_noise.figure_lut_inverse figure --output-path "$OUT/lut_inverse.png"

# Appendix B: the first-order expansions against Monte Carlo. No data needed.
python -m scripts.shot_noise.figure_monte_carlo figures --output-dir "$OUT"

scenes() {
    python -m scripts.shot_noise.figure_example_scenes figure "$STATS" "$IMAGES" \
        --permian-shapefile "$PERMIAN" --path-prepend-data "$DATA" --native-grid "$@"
}

# Three plume-free Sentinel-2A scenes: Permian basin, Uzbekistan & Kazakhstan, China.
scenes --output-path "$OUT/example_scenes.png" \
    --only 98e49b1f-4838-4c31-a684-efe3e23c48b8 \
    --only 2da11c8c-b70c-427c-bcb9-7e2d179e6cf2 \
    --only 303719b4-fcde-48e5-81d0-c4a63af07748

# Five validated plumes against the L1 floor: Algeria, Turkmenistan, Syria, Permian basin, Iran.
scenes --rung L1 --plumes --show-flux --output-path "$OUT/example_plumes.png" \
    --only d16faad1-3b99-44d8-a85c-4667a58b9a4d \
    --only 57485b16-9c17-46fc-9a3a-9d74a44aa6b8 \
    --only a6032970-a58f-410d-94d8-1cb5815c121b \
    --only e57557e3-ec88-4bd3-9189-b9af1648454d \
    --only b16dd610-f395-436b-b144-4e364fe01434
