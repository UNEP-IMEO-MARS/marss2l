"""How many more plumes a lower retrieval noise would reveal, region by region (``detection_gain_by_region.png``).

For every plume-free scene, the PoD of :func:`scripts.shot_noise.figure_regional.add_detectable_flux` gives the
wind-normalised source rate detected half of the time, ``x50`` (kg/h per m/s), from the noise of the scene. The
detection fraction of a scene is the share of active sources it detects (East et al., 2026, Eq. 7),

    C = integral of PoD(x) rho(x) dx,    x = Q / U,

with ``rho`` the frequency distribution of wind-normalised source rates. The noise of each scene is lowered by
removing a fraction ``f`` of its scene-structure variance,

    sigma(f)^2 = sigma_L3^2 + (1 - f) (sigma_obs^2 - sigma_L3^2),

up to ``f = 1`` (every scene at its L3 floor), and then by taking it to its L2 and L1 floors; a scene already below
a floor keeps its noise. The gain of a region is the sum of ``C`` over its scenes over the same sum as operated.

``rho`` is taken from three sources: the log-normal that East et al. (2026, Fig. 2) fit to the Sentinel-2 and
Landsat detections (each scene with its own family), their log-normal for Tanager, and the power law of Ehret et
al. (2022), with an exponent of about 2.1 read from their Fig. 15 and truncated to 100-600,000 kg/h per m/s.

Run::

    python -m scripts.shot_noise.figure_detection_gain figure <stats csv> <images csv> \\
        <extra stats csv> <extra images csv> --permian-shapefile <shp> --output-path <dir>/detection_gain_by_region.png
"""

import json
from typing import Optional

import cyclopts
import matplotlib as mpl
import numpy as np
import pandas as pd
from scipy import stats

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from marss2l import shot_noise  # noqa: E402
from scripts.shot_noise import figure_regional as fr  # noqa: E402

app = cyclopts.App()

INK, INK_SOFT, GRID = "#0b0b0b", "#52514e", "#dededa"

#: East et al. (2026), Fig. 2: mean and standard deviation of ln x for the sources each instrument detects.
EAST_LOGNORMAL = {"Sentinel-2": (5.7, 1.3), "Landsat": (6.0, 1.3), "Tanager": (3.1, 1.7)}
#: Ehret et al. (2022), Fig. 15: exponent of the power law in rate, and the range they consider valid.
EHRET_ALPHA = 2.1
EHRET_RANGE = (100.0, 6.0e5)

#: Distributions drawn, with their legend labels and colours.
MODELS = (
    ("own", "log-normal, Sentinel-2/Landsat population (East et al., 2026)", "#2a78d6"),
    ("Tanager", "log-normal, Tanager population (East et al., 2026)", "#eb6834"),
    ("power law", rf"power law, $\alpha = {EHRET_ALPHA}$ (Ehret et al., 2022)", "#1baf7a"),
)
FRACTIONS = np.round(np.linspace(0.0, 1.0, 21), 2)
FLOORS = ("L2", "L1")
#: Regions left out of the figure: too few scenes for a regional estimate.
DROP = ("Venezuela",)
NAMES = {"Iran (Islamic Republic of)": "Iran", "Syrian Arab Republic": "Syria", "Rest": "Other regions"}

LNX = np.linspace(np.log(0.05), np.log(5.0e7), 1501)
X = np.exp(LNX)
DLN = LNX[1] - LNX[0]


def lognormal_weights(mu: float, sigma: float) -> np.ndarray:
    """``rho(x) dx`` on the ln-x grid."""
    return stats.norm.pdf(LNX, mu, sigma) * DLN


def powerlaw_weights(alpha: float, x_range: tuple) -> np.ndarray:
    """``x^-alpha dx`` on the ln-x grid within ``x_range``, unnormalised (only ratios are used)."""
    weights = X ** (1.0 - alpha) * DLN
    weights[(X < x_range[0]) | (X > x_range[1])] = 0.0
    return weights


def x50_at(scenes: pd.DataFrame, scenario) -> np.ndarray:
    """``x50`` of each scene with a fraction of its structural variance removed, or at a floor."""
    observed = scenes.q50_measured.to_numpy(float)
    if isinstance(scenario, str):
        return np.minimum(scenes[f"q50_{scenario}"].to_numpy(float), observed)
    l3 = np.minimum(scenes.q50_L3.to_numpy(float), observed)
    return np.sqrt(l3**2 + (1.0 - scenario) * (observed**2 - l3**2))


def detection_fractions(x50: np.ndarray, slope: np.ndarray, weights: np.ndarray, chunk: int = 3000) -> np.ndarray:
    """``C`` of every scene (rows) for every distribution (columns of ``weights``)."""
    out = np.empty((len(x50), weights.shape[1]))
    for start in range(0, len(x50), chunk):
        pod = shot_noise.probability_of_detection(
            X[None, :], x50[start : start + chunk, None], slope[start : start + chunk, None]
        )
        out[start : start + chunk] = pod @ weights
    return out


def gains_by_region(scenes: pd.DataFrame) -> dict:
    """Gain in detections of each region, distribution and scenario, relative to the noise as operated."""
    weights = np.stack(
        [
            lognormal_weights(*EAST_LOGNORMAL["Sentinel-2"]),
            lognormal_weights(*EAST_LOGNORMAL["Landsat"]),
            lognormal_weights(*EAST_LOGNORMAL["Tanager"]),
            powerlaw_weights(EHRET_ALPHA, EHRET_RANGE),
        ],
        axis=1,
    )
    slope = scenes.satellite.map(shot_noise.POD_SLOPE).to_numpy(float)
    is_s2 = (scenes.family == "Sentinel-2").to_numpy()
    scenarios = [*FRACTIONS.tolist(), *FLOORS]
    per_scene = {}
    for scenario in scenarios:
        c = detection_fractions(x50_at(scenes, scenario), slope, weights)
        per_scene[str(scenario)] = {"own": np.where(is_s2, c[:, 0], c[:, 1]), "Tanager": c[:, 2], "power law": c[:, 3]}

    out = {}
    for region in scenes.case_study.unique():
        mask = (scenes.case_study == region).to_numpy()
        out[region] = {"n": int(mask.sum())}
        for model, _, _ in MODELS:
            base = per_scene["0.0"][model][mask].sum()
            out[region][model] = {s: float(per_scene[s][model][mask].sum() / base) for s in per_scene}
    return out


def draw(gains: dict, path: str, ncols: int = 4) -> None:
    """One panel per region: gain against the structural variance removed, and the floors as dots."""
    regions = sorted(
        ((k, v) for k, v in gains.items() if k not in DROP), key=lambda kv: -kv[1]["own"]["1.0"]
    )
    nrows = int(np.ceil(len(regions) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(9.6, 2.45 * nrows + 0.4), sharey=True, squeeze=False)
    for ax in axes.flat[len(regions) :]:
        ax.set_visible(False)

    for ax, (region, g) in zip(axes.flat, regions, strict=False):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.set_yscale("log")
        ax.set_ylim(1.0, 10.0)
        ax.set_xlim(-0.05, 1.62)
        ax.grid(True, axis="y", which="major", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.axvline(1.17, color=GRID, linewidth=0.6)
        for k, (model, _, colour) in enumerate(MODELS):
            ax.plot(FRACTIONS, [g[model][str(f)] for f in FRACTIONS.tolist()], color=colour, linewidth=1.5)
            for floor, xc in zip(FLOORS, (1.3, 1.5), strict=True):
                ax.plot(xc + (k - 1) * 0.04, g[model][floor], "o", ms=3.6, color=colour,
                        markeredgecolor="white", markeredgewidth=0.6)
        ax.set_xticks([0, 0.5, 1.0, 1.3, 1.5], ["0", "50", "100", "$L_2$", "$L_1$"])
        ax.set_yticks([1, 1.5, 2, 3, 5, 10], ["1", "1.5", "2", "3", "5", "10"])
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.tick_params(colors=INK_SOFT, labelsize=7, width=0.6)
        ax.set_title(NAMES.get(region, region), color=INK, fontsize=8.5, loc="left", pad=13)
        ax.text(0.0, 1.02, f"{g['n']:,} scenes", transform=ax.transAxes, color=INK_SOFT, fontsize=7, va="bottom")

    fig.supxlabel("structural variance removed (%), and every scene at its floor", color=INK_SOFT, fontsize=8.5)
    fig.supylabel("detections relative to the retrieval as operated", color=INK_SOFT, fontsize=8.5)
    fig.tight_layout(rect=(0.01, 0.0, 1.0, 0.95))
    handles = [mpl.lines.Line2D([], [], color=c, linewidth=1.8) for _, _, c in MODELS]
    fig.legend(handles, [m[1] for m in MODELS], loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2,
               frameon=False, fontsize=7.5, labelcolor=INK_SOFT)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {path}")


@app.command
def figure(
    stats_csv: str,
    images_csv: str,
    extra_stats_csv: str,
    extra_images_csv: str,
    *,
    permian_shapefile: Optional[str] = None,
    output_path: str = "detection_gain_by_region.png",
    gains_json: Optional[str] = None,
) -> None:
    """Draw the gain in detections by region, the scenes selected as in the other figures.

    Args:
        stats_csv: Output of ``marss2l.stats_dataset`` on the native grids (MARS-S2L).
        images_csv: Image metadata CSV of MARS-S2L.
        extra_stats_csv: The same for CloudSEN12, drawn as one further region.
        extra_images_csv: Image metadata CSV of CloudSEN12.
        permian_shapefile: Polygon of the Permian basin (see :func:`figure_regional.apply_permian_labels`).
        output_path: Where to write the figure.
        gains_json: Optional path to write the gains behind the figure.
    """
    scenes = fr.load_scenes(stats_csv, images_csv)
    if permian_shapefile is not None:
        scenes = fr.apply_permian_labels(scenes, permian_shapefile)
    extra = fr.load_scenes(extra_stats_csv, extra_images_csv, label=fr.DEFAULT_EXTRA_LABEL)
    flux = fr.add_detectable_flux(pd.concat([scenes, extra], ignore_index=True))
    free = flux[(flux.isplume != 1) & flux.q50_measured.notna() & (flux.q50_measured > 0)]

    gains = gains_by_region(free)
    if gains_json:
        with open(gains_json, "w") as f:
            json.dump(gains, f, indent=1)
        print(f"wrote {gains_json}")
    draw(gains, output_path)


if __name__ == "__main__":
    app()
