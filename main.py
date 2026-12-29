"""
Sea-thru on the underwater RGBD pairs of the Sea-thru dataset.

For every pair of the organized dataset (linearPNG/<name>.png with depth/depth<name>.tif, see organize_dataset.py)
the linear image and its range map are loaded on one pixel grid, resized by a scale factor (cv2.INTER_AREA), and the
image is recovered by Sea-Thru.

Each recovered image can be shown, exported as a 16-bit sRGB PNG, and evaluated by the color-chart error psi (Eq. 18)
of the raw and the recovered image, per chart annotated in dataset_sea_thru/charts.json (dataset_sea_thru/eval.py).
The evaluations of all images are collected in one table (a row per chart, NaN where a scene has no chart) and printed
at the end.

Usage:
    python main.py                                       every pair, default settings
    python main.py --names T_S04910 LFT_3412 --scale .5  two scenes, at half size
    python main.py --no-show --export                  save the recovered images instead of showing them
    python main.py --help                              all arguments and their defaults

Author:  NathanEl Mark, Tel-Hai University
Date:    December 2026
Credits: D. Akkaynak, T. Treibitz. Sea-thru: A Method for Removing Water From Underwater Images. CVPR 2019
         (the method, and the RGBD dataset D1-D5 used here).
         M. Ebner, J. Hansen. Depth map color constancy. Bio-Algorithms and Med-Systems 9(4), 2013
         (local space average color, used in seathru.py).
"""

from __future__ import annotations

from seathru import SeaThru, Config
from dataset_sea_thru.eval import evaluate

import argparse
import warnings
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
import cv2
import numpy as np
from numpy.typing import NDArray
import matplotlib.pyplot as plt
import pandas as pd
from scipy.ndimage import binary_dilation, label

ND64 = NDArray[np.float64]
ND16ui = NDArray[np.uint16]

# -------------------------------------------------------------------------------------------------------------------- #
#                               SCRIPT DEFAULT SETTINGS (each can be overridden by an argument)
# -------------------------------------------------------------------------------------------------------------------- #

# Script setting
SCALE = .25
DATASET_DIR = Path("dataset_sea_thru")  # linearPNG/<name>.png and depth/depth<name>.tif, made by organize_dataset.py
SHOW_RECOVERED = True
COLOR_CHART_EVALUATION = True  # charts and patches from dataset_sea_thru/charts.json, read by dataset_sea_thru/eval.py
EVAL_COLUMNS = ["RAW psi_bar [deg]", "Recovered psi_bar [deg]"]  # per chart: mean psi over its six gray patches
EXPORT_RECOVERED = True
EXPORT_DIR = Path("dataset_sea_thru/results")  # recovered images are saved as <EXPORT_DIR>/<name>.png
# inner SeaThru method running setting
VERBOSE = True
PLOT_GRAPHING_DIAGNOSTICS = True


# -------------------------------------------------------------------------------------------------------------------- #

# ONLY FOR CURRENT DATASET

# XYZ (D65) -> camera RGB, x 1e-4: LibRaw src/tables/colordata.cpp (matrices from Adobe DNG Converter)
XYZ_TO_CAM: dict[str, ND64] = {
    "Sony ILCE-7RM3": np.array([6640, -1847, -503, -5238, 13010, 2474, -993, 1673, 6527], float).reshape(3, 3) / 1e4,
    "Nikon D810":     np.array([9369, -3195, -791, -4488, 12430, 2301, -893, 1796, 6872], float).reshape(3, 3) / 1e4,
}
# image file-name prefix -> camera (Sea-thru Table 1):
#   D1-D3 Sony a7R III (T_S...), D4 (RGT_...)
#   D5 (LFT_...) Nikon D810
SEA_THRU_DATASET_IMAGE_TO_CAM: dict[str, str] = {
    "T_S": "Sony ILCE-7RM3",
    "RGT_": "Nikon D810",
    "LFT_": "Nikon D810",
}

# -------------------------------------------------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> None:
    """
    Recover, and optionally show, export and evaluate, every RGBD pair of the dataset, resized to `--scale` of its
    grid (cv2.INTER_AREA). The raw image passed to the evaluation is the same resized image Sea-thru recovers.
    :param argv: command-line arguments without the program name; None reads them from sys.argv.
    """

    args = parse_args(argv)
    df_evals = pd.DataFrame(columns=EVAL_COLUMNS, dtype=np.float64)
    df_evals.index.name = "image"

    for name, srcRGB, Z in RGBD_pairs(args.dataset_dir, names=args.names, scale=args.scale):
        print(f"Recovering {name}... ", end="" if not args.verbose else "\n")
        # camera color matrix of this image: camera RGB -> linear sRGB in photofinishing (None: not applied)
        camera = next((c for prefix, c in SEA_THRU_DATASET_IMAGE_TO_CAM.items() if name.startswith(prefix)), None)
        config = Config(
            XYZ_TO_CAM=None if camera is None else XYZ_TO_CAM[camera],
            verbose=args.verbose,
            plot_graphing_diagnostics=args.diagnostics
        )
        recovered: ND16ui = SeaThru(
            rgb_image=srcRGB,
            range_image=Z,
            config=config
        )
        print("done." if not args.verbose else f"Recovering {name} is done.")
        if args.show:
            show(recovered=recovered, title=name)
        if args.export:
            export(recovered=recovered, path=args.export_dir / f"{name}.png")
        if args.evaluate:
            psi_raw, psi_recovered = evaluate(raw=srcRGB, recovered=recovered, name=name)  # (charts, 6) each
            raw_per_chart_mean, rec_per_chart_mean = psi_raw.mean(axis=1), psi_recovered.mean(axis=1)
            n = len(raw_per_chart_mean)  # (charts,)
            if n == 0:
                df_evals.loc[name] = np.nan
            for k in range(n):
                df_evals.loc[name if n == 1 else f"{name} ({k + 1})"] = (raw_per_chart_mean[k], rec_per_chart_mean[k])

    if args.evaluate and not df_evals.empty:
        print(
            f"\nEvaluation of all images at scale {args.scale:g}: psi_bar (Eq. 18) per chart, mean psi over its "
            f"six gray patches\n"
            f"{df_evals}"
        )


def RGBD_pairs(dataset_dir: Path, names: Iterable[str] | None = None, scale: float = 1.) \
        -> Iterator[tuple[str, ND64, ND64]]:
    """
    RGBD pairs of the organized dataset, one at a time and in name order: linearPNG/<name>.png with
    depth/depth<name>.tif, on one grid and resized by `scale` (see _preprocess_pair).
    :param dataset_dir: folder holding linearPNG/ and depth/ (see organize_dataset.py).
    :param names: only these scenes, e.g. ("T_S04910",); None for every image in linearPNG/.
    :param scale: fraction of the grid to resize to, in (0, 1]; 1 keeps the full size.
    :return: iterator of (name, linear image (h, w, 3) in [0, 1], range map (h, w) [m], NaN where invalid).
    """
    image_dir, depth_dir = dataset_dir / "linearPNG", dataset_dir / "depth"
    if names is None:
        names = sorted(path.stem for path in image_dir.glob("*.png"))
    names = list(names)
    if not names:
        raise FileNotFoundError(f"no image in {image_dir}: run organize_dataset.py first")
    for name in names:
        I, Z = _preprocess_pair(
            image_path=image_dir / f"{name}.png",
            depth_path=depth_dir / f"depth{name}.tif",
            scale=scale
        )
        yield name, I, Z


def _preprocess_pair(image_path: str | Path, depth_path: str | Path, scale: float = 1., min_hole_px: int = 50) \
        -> tuple[ND64, ND64]:
    """
    Load a linear image and its range map on one pixel grid, invalid range -> NaN, and resize both by `scale`.
    Holes of the range map (open water, SfM failures) are invalid; holes of at least `min_hole_px` pixels also
    lose a margin of 1 % of the image side, where SfM ranges are unreliable (near-zero values in T_S04901). Holes and
    margins are found on the full grid, before the resize.
    Resize: cv2.INTER_AREA (area averaging) for both, to round(scale * W) x round(scale * H) the output size is given
    explicitly, so the image is an exact same-aspect copy of the grid (what dataset_sea_thru/eval.py maps its chart
    In the range map a NaN spreads to every output pixel whose area touches it.
    """
    if not 0. < scale <= 1.:
        raise ValueError(f"scale must be in (0, 1], got {scale}")

    raw = cv2.imread(str(image_path), cv2.IMREAD_COLOR_RGB | cv2.IMREAD_ANYDEPTH)
    Z = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)

    if raw is None or Z is None:
        raise FileNotFoundError(image_path if raw is None else depth_path)

    if raw.dtype != np.uint16:
        raise ValueError(f"{Path(image_path).name}: expected a linear 16-bit image, got {raw.dtype}")

    raw_ = raw.astype(np.float64) / np.iinfo(raw.dtype).max  # [0, 1]
    Z = Z.astype(np.float64)

    # mismatched shapes: bring the image to the depth map's grid
    if raw_.shape[:2] != Z.shape:
        aspect_gap = abs((raw_.shape[1] / raw_.shape[0]) / (Z.shape[1] / Z.shape[0]) - 1.)
        if aspect_gap > 0.005:
            warnings.warn(f"{Path(image_path).name}: aspect ratios differ by {aspect_gap:.1%}; check alignment")
        shrink = raw_.shape[0] >= Z.shape[0] and raw_.shape[1] >= Z.shape[1]
        raw_ = cv2.resize(raw_, (Z.shape[1], Z.shape[0]), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)

    # depth: holes (open water, SfM failures) are invalid, plus a safety margin around the large ones only
    valid = np.isfinite(Z) & (Z > 0.)
    holes, _ = label(~valid)  # scipy.ndimage.label
    big_holes = (np.bincount(holes.ravel())[holes] >= min_hole_px) & (holes > 0)
    hole_margin = max(1, round(0.01 * max(Z.shape)))
    valid &= ~binary_dilation(big_holes, iterations=hole_margin)

    # mask Z
    Z_ = np.where(valid, Z, np.nan).astype(np.float64)

    # resize both by area averaging, to an explicit output size
    if scale != 1.:
        size = (max(1, round(scale * Z_.shape[1])), max(1, round(scale * Z_.shape[0])))  # (w, h)
        raw_ = np.asarray(cv2.resize(raw_, size, interpolation=cv2.INTER_AREA)).astype(np.float64)
        Z_ = np.asarray(cv2.resize(Z_, size, interpolation=cv2.INTER_AREA)).astype(np.float64)

    return raw_, Z_


def show(recovered: ND16ui, title: str = "") -> None:
    """ Show the recovered image """
    H, W = recovered.shape[:2]
    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    ax.imshow(recovered.astype(np.float64) / 65535., interpolation="none")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(title)
    plt.show()


def export(recovered: ND16ui, path: Path) -> Path:
    """
    Save a recovered image as a 16-bit sRGB PNG.
    :param recovered: Sea-thru output, (H, W, 3) uint16 RGB.
    :param path: output file; its folder is created if needed.
    :return: the path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.ascontiguousarray(recovered[..., ::-1])):
        raise OSError(f"could not write {path}")
    return path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """
    Command-line arguments; an argument not given keeps its default from the settings above.
    :param argv: arguments without the program name; None reads them from sys.argv.
    :return: the parsed arguments.
    """

    def unit_scale(text: str) -> float:
        """ argparse type: a scale factor in (0, 1] """
        value = float(text)
        if not 0. < value <= 1.:
            raise argparse.ArgumentTypeError(f"must be in (0, 1], got {text}")
        return value

    parser = argparse.ArgumentParser(
        prog="main.py", description="Sea-thru on the RGBD pairs of the organized Sea-thru dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    bool_flag = argparse.BooleanOptionalAction  # --flag / --no-flag

    data = parser.add_argument_group("data")
    data.add_argument("--dataset-dir", type=Path, default=DATASET_DIR, help="folder holding linearPNG/ and depth/")
    data.add_argument("--names", nargs="+", metavar="NAME", default=None,
                      help="only these scenes, e.g. T_S04910 LFT_3412; None: every image in linearPNG/")
    data.add_argument("--scale", type=unit_scale, default=SCALE,
                      help="resize images and range maps to this fraction of their grid (cv2.INTER_AREA), in (0, 1]")

    output = parser.add_argument_group("output")
    output.add_argument("--show", action=bool_flag, default=SHOW_RECOVERED, help="show each recovered image")
    output.add_argument("--export", action=bool_flag, default=EXPORT_RECOVERED,
                        help="save each recovered image as <export-dir>/<name>.png")
    output.add_argument("--export-dir", type=Path, default=EXPORT_DIR, help="folder of the exported images")
    output.add_argument("--evaluate", action=bool_flag, default=COLOR_CHART_EVALUATION,
                        help="color-chart error psi (Eq. 18) of the raw and the recovered image (charts.json)")

    seathru = parser.add_argument_group("Sea-thru")
    seathru.add_argument("--verbose", action=bool_flag, default=VERBOSE, help="print the fitted coefficients")
    seathru.add_argument("--diagnostics", action=bool_flag, default=PLOT_GRAPHING_DIAGNOSTICS,
                         help="plot the fits, dark pixels and illuminant of each image")

    return parser.parse_args(argv)


if __name__ == "__main__":
    main()