"""
Color-chart error psi (Sea-thru, Eq. 18) of a raw and a recovered image of one scene.

Measured as in the public evaluation code of Berman et al. (SQUID, eval_color.m), which Sea-thru cites for psi:
each image as stored, scaled to [0, 1] (no sRGB decoding, no color conversion) the RGB of a gray patch is the
per-channel median of the 5 x 5 pixels at its center:
    psi = angle between that RGB and the gray axis (1, 1, 1).
A chart's psi_bar (Eq. 18) is the mean of its six values.

Usage:
    psi_raw, psi_rec = evaluate(raw, recovered, "T_S04910")    # (charts, 6) degrees each, white -> black
    psi_bar = psi_rec.mean(axis=1)                              # psi_bar per chart (Eq. 18)

Author:  NathanEl Mark, Tel-Hai University
Date:    December 2026
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from numpy.typing import NDArray

ND64 = NDArray[np.float64]

CHARTS_JSON = Path(__file__).with_name("charts.json")  # gray-patch centres per scene and chart
WINDOW = 5  # side [px] of the window whose per-channel median is a patch's RGB
STEP_TOLERANCE = 1.02  # a chart is skipped above max_step * this: the scale of a resize is rarely an exact integer


def evaluate(raw: NDArray, recovered: NDArray, name: str, charts_path: str | Path = CHARTS_JSON,
             plot: bool = True) -> tuple[ND64, ND64]:
    """
    psi (Eq. 18) of the six gray patches of every chart of one scene, in the raw and in the recovered image.
    :param raw: the scene's raw image, (h, w, 3), linear float in [0, 1] (as main.RGBD_pairs yields it).
    :param recovered: the recovered image, same shape as raw, integer as stored (e.g. 16-bit sRGB); not decoded,
                      only scaled to [0, 1] by its type's full scale.
    :param name: the scene's file name as in the project, e.g. "T_S04910" or "T_S04910.png".
    :param charts_path: charts.json holding the scene's gray-patch centres.
    :param plot: show the recovered image with the measured patches and their psi (plot_patches); blocks until the
                 window is closed.
    :return: psi_raw, psi_recovered: (charts, 6) degrees, white -> black, charts in charts.json order;
             (0, 6) when the scene has no chart; NaN for a patch whose window is outside the image or black, and
             for a chart whose gray patches are narrower than the window at this scale (warned, see max_step).
    """

    if raw.shape != recovered.shape or raw.ndim != 3 or raw.shape[2] != 3:
        raise ValueError(f"raw {raw.shape} and recovered {recovered.shape} must have the same (h, w, 3) shape")
    if not np.issubdtype(recovered.dtype, np.integer):
        raise ValueError(f"recovered must be an integer image as stored (e.g. uint16), got {recovered.dtype}")

    scene = Path(name).stem
    images = json.loads(Path(charts_path).read_text())["images"]

    if scene not in images:
        raise KeyError(f"{scene} is not annotated in {charts_path}")

    size, charts = tuple(images[scene]["size"]), images[scene]["charts"]

    # [0, 1]: raw is already; recovered by its type's full scale (65535 for uint16), as MATLAB's im2double
    targets = [np.asarray(raw, dtype=np.float64), recovered / np.iinfo(recovered.dtype).max]

    centres = np.asarray([chart["gray_centres"] for chart in charts], dtype=np.float64).reshape(-1, 2)
    centres, scale = _to_image_grid(centres, size, raw.shape[:2])  # checks the grid also for a scene without a chart
    centres = centres.reshape(len(charts), 6, 2)

    r = WINDOW // 2
    psi_out = np.full((2, len(charts), 6), np.nan)

    for k, chart in enumerate(charts):
        if scale > chart.get("max_step", np.inf) * STEP_TOLERANCE:
            # warnings.warn(f"{scene} chart {k + 1}: skipped (psi = NaN), at scale 1/{scale:g} the {WINDOW} x {WINDOW} "
            #               f"window is wider than its gray patches (fits up to 1/{chart['max_step']})")
            continue
        for i, image in enumerate(targets):
            for j, (x, y) in enumerate(centres[k]):
                xi, yi = int(np.floor(x + .5)), int(np.floor(y + .5))  # round half up
                window = image[max(yi - r, 0):max(yi + r + 1, 0), max(xi - r, 0):max(xi + r + 1, 0)].reshape(-1, 3)
                if len(window):
                    psi_out[i, k, j] = psi(np.median(window, axis=0))  # per-channel median of the window

    if plot:
        plot_patches(recovered, name, psi_out[1], charts_path)
        plt.show()

    return psi_out[0], psi_out[1]


def psi(rgb: ND64) -> float:
    """
    The angle between its RGB and the gray axis (1, 1, 1), 0 = perfectly gray.
        psi = arccos( (I_R + I_G + I_B) / (sqrt(3) * sqrt(I_R^2 + I_G^2 + I_B^2)) )
            cos(psi) = I . (1, 1, 1) / (|I| * |(1, 1, 1)|), with |(1, 1, 1)| = sqrt(3).
    (Eq. 18's psi_bar = (1/6) * sum of psi over the six gray patches is taken by the caller.)
    :param rgb: (3,) the patch's RGB, (I_R, I_G, I_B).
    :return: psi in degrees. 'nan' for a black or non-finite RGB (no direction).
    """

    I_R, I_G, I_B = (float(c) for c in rgb)
    numerator = I_R + I_G + I_B  # I . (1, 1, 1)
    denominator = np.sqrt(3.) * np.sqrt(I_R ** 2 + I_G ** 2 + I_B ** 2)  # |(1, 1, 1)| * |I|

    if not np.isfinite(denominator) or denominator == 0.:
        return np.nan

    cos_psi = np.clip(numerator / denominator, -1., 1.)  # rounding can put it a hair above 1

    return float(np.degrees(np.arccos(cos_psi)))


def _to_image_grid(points: ND64, size: tuple[int, int], shape: tuple[int, int]) -> tuple[ND64, float]:
    """
    Points on the annotated full-resolution grid -> pixels of an image of `shape` resized from that grid with the same
    aspect ratio, pixel centre to pixel centre: x' = (x + 0.5) * w / W - 0.5 (as cv2.resize); and a check that the
    image is such a copy (also with no points: an empty (0, 2) array is mapped to an empty one).
    (An image made by slicing, I[::s, ::s], is mapped the same way: off by (s - 1) / (2 s) < 0.5 pixel.)
    :param points: (n, 2) [x, y] on the annotated grid, any number of charts' centres flattened; n may be 0.
    :param size: (H, W) of the annotated grid.
    :param shape: (h, w) of the image.
    :return: the points in image pixels, (n, 2); the scale, annotated pixels per image pixel.
    :raises ValueError: the image is not a same-aspect resize of the annotated grid.
    """
    (H, W), (h, w) = size, shape
    sx, sy = w / W, h / H
    if abs(sx / sy - 1.) > .01:
        raise ValueError(f"image {shape} is not a scaled copy of the annotated {size} grid")
    return (points + .5) * [sx, sy] - .5, 1. / sx


def plot_patches(recovered: NDArray, name: str, psi_rec: ND64 | None = None,
                 charts_path: str | Path = CHARTS_JSON) -> Figure:
    """
    The recovered image zoomed on each chart: the chart's outline (yellow) and the measured window of each gray patch
    (red), numbered 1 (white) .. 6 (black), with its psi when given. One panel per chart. A chart evaluate skips at
    this scale (patches narrower than the window) has its windows dashed gray and "skipped" in its title.
    :param recovered: the recovered image as stored (e.g. 16-bit sRGB), (h, w, 3), on any grid evaluate accepts.
    :param name: the scene's file name as in the project, e.g. "T_S04910".
    :param psi_rec: optional (charts, 6) psi of the recovered image, as evaluate returns it, written at each patch.
    :param charts_path: charts.json holding the scene's corners and gray-patch centres.
    :return: the figure (call plt.show() or fig.savefig(...)).
    """
    scene = Path(name).stem
    entry = json.loads(Path(charts_path).read_text())["images"][scene]
    size, charts = tuple(entry["size"]), entry["charts"]
    full = {np.dtype(np.uint8): 255., np.dtype(np.uint16): 65535.}
    image = np.clip(np.asarray(recovered, dtype=np.float64) / full.get(recovered.dtype, 1.), 0., 1.)

    points = np.asarray([chart["corners"] + chart["gray_centres"] for chart in charts], dtype=np.float64).reshape(-1, 2)
    points, scale = _to_image_grid(points, size, image.shape[:2])
    points = points.reshape(len(charts), 10, 2)  # 4 corners, 6 centres

    fig, axes = plt.subplots(1, max(len(charts), 1), figsize=(4.5 * max(len(charts), 1), 4.), squeeze=False)
    r = WINDOW // 2
    for k, ax in enumerate(axes[0]):
        ax.imshow(image, interpolation="nearest")
        ax.axis("off")
        if not charts:
            ax.set_title(f"{scene}: no chart", fontsize="small")
            break
        corners, centres = points[k, :4], points[k, 4:]
        lo, hi = corners.min(axis=0), corners.max(axis=0)
        pad = .15 * (hi - lo).max() + WINDOW
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(hi[1] + pad, lo[1] - pad)
        skipped = scale > charts[k].get("max_step", np.inf) * STEP_TOLERANCE  # as in evaluate
        color, style = ("gray", "--") if skipped else ("red", "-")
        ax.plot(*np.vstack([corners, corners[:1]]).T, "-", color="yellow", lw=1.)
        for j, (x, y) in enumerate(centres):
            xi, yi = np.floor(x + .5), np.floor(y + .5)
            ax.add_patch(Rectangle((xi - r - .5, yi - r - .5), WINDOW, WINDOW, fill=False, ec=color, ls=style, lw=1.))
            label = f"{j + 1}" if psi_rec is None or skipped else f"{j + 1}: {psi_rec[k, j]:.1f}°"
            ax.annotate(label, (xi + r, yi - r), xytext=(2, 2), textcoords="offset points", color=color,
                        fontsize="x-small", bbox=dict(fc="white", ec="none", alpha=.6, pad=.5))
        title = f"{scene} chart {k + 1}"
        if skipped:
            title += f"  skipped: window wider than its patches at 1/{scale:.3g}"
        elif psi_rec is not None:
            title += rf"  $\bar\psi$ = {np.mean(psi_rec[k]):.2f}°"
        ax.set_title(title, fontsize="small")
    fig.tight_layout()
    return fig