"""
Above-water recovery with Sea-thru, scored by open-vocabulary detection.

Drone photographs of marine animals seen through the sea surface (dataset_research/<dataset>) are recovered by
Sea-thru, one configuration for every dataset.

Provided dataset:
    sharks1, sharks2
    Each pair is a linear 16-bit PNG and a range map of the water path along each ray [m].
    NOTE: All range images are synthetic, using Perlin noise.

The shark is detected by YOLOE before and after recovery.

Usage:
    python research.py                                          every dataset, default settings
    python research.py --datasets sharks1 --names 13_blacktip_school
    python research.py --datasets dolphins --prompts dolphin "bottlenose dolphin" --no-plot --export
    python research.py --help                                   all arguments and their defaults

Author:  NathanEl Mark, Tel-Hai University
Date:    December 2026
Credits: D. Akkaynak, T. Treibitz. Sea-thru: A Method for Removing Water From Underwater Images. CVPR 2019.
         A. Wang et al. YOLOE: Real-Time Seeing Anything. arXiv:2503.07465, 2025 (open-vocabulary detector).
         sharks1: "Drone Shark Detection Dataset", Kaggle (erick88santos),
                  https://www.kaggle.com/datasets/erick88santos/drone-shark-detection-dataset
         sharks2: "UAV Shark Detection" v1, Princeton University, Roboflow Universe, MIT licence,
                  https://universe.roboflow.com/princeton-university/uav-shark-detection
         dolphins: Bigal et al., Remote Sensing 14(16):4118, 2022, data on Zenodo 7013418 (CC BY 4.0).
"""

from __future__ import annotations

from seathru import SeaThru, Config
from detection import Detection, ObjectDetection, box_iou, linear_to_display

import argparse
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
import csv
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from numpy.typing import NDArray

ND64 = NDArray[np.float64]
NDu8 = NDArray[np.uint8]
ND16ui = NDArray[np.uint16]

# -------------------------------------------------------------------------------------------------------------------- #
#                                         SEA-THRU SETTINGS (every dataset)                                            #
# -------------------------------------------------------------------------------------------------------------------- #

SEA_THRU_CONFIG = Config(
    verbose=False,
    plot_graphing_diagnostics=False,
    # backscatter
    omega_clusters=1,
    backscatter_multi_starts=4,
    # illuminant
    LSAC_ni_eps=.5,  # for scene like those, it is Z-free
    LSAC_p_sigma=.12,  # small areas
    illumination_a_factor=2.,  # f = 2 for a camera facing the scene
    # attenuation
    attenuation_multi_starts=4,
    # photofinishing
    sharpen_scale=.1,
)

# -------------------------------------------------------------------------------------------------------------------- #
#                                                    DATASETS                                                          #
# -------------------------------------------------------------------------------------------------------------------- #

DATASET_ROOT = Path("dataset_research")  # <DATASET_ROOT>/<dataset>/linearPNG/*.png and depth/*.tif

DATASETS = ("sharks1", "sharks2")
DEFAULT_PROMPTS = {
    "sharks1": ("shark",),
    "sharks2": ("shark",),
}
# CSV in the dataset folder, name, x0, y0, x1, y1 per object (full-size px). None or missing: unlabelled
BOXES_CSV = {
    "sharks1": "sharks1.csv",
    "sharks2": "sharks2.csv",
}
GROUP_IMAGES = {
    "sharks1": ("13_blacktip_school", "23_swimmer_shark_school"),
}

# -------------------------------------------------------------------------------------------------------------------- #
#                               SCRIPT DEFAULT SETTINGS (each can be overridden by an argument)
# -------------------------------------------------------------------------------------------------------------------- #

OUTPUT_DIR = Path("dataset_research/results")  # <OUTPUT_DIR>/<dataset>/<name>.png and <dataset>_detection.csv
MAX_SIDE = 640  # automatic step
YOLOE_WEIGHTS = "yoloe-11m-seg.pt"  # on sharks1 11m finds more sharks than 11s or 11l (downloaded on first use)
IOU = .5  # least box overlap for a detection to count as the animal
MIN_CONF = .1  # least detector confidence counted (text-prompted scores are low on aerial views)
PLOT_DETECTIONS = False
SHOW_RECOVERED = False
EXPORT_RECOVERED = True
LUMA = np.array([0.2126, 0.7152, 0.0722])  # Rec. 709


# -------------------------------------------------------------------------------------------------------------------- #


def main(argv: Sequence[str] | None = None) -> dict[str, list[dict]]:
    """
    Recover every pair of the chosen datasets and score detection before and after.
    :param argv: command-line arguments without the program name, None reads them from sys.argv.
    :return: dataset -> one dict of scores per image (before = input, after = recovered).
    """
    args = _parse_args(argv)
    config = replace(SEA_THRU_CONFIG, verbose=args.verbose, plot_graphing_diagnostics=args.diagnostics)

    return {dataset: _research_dataset(dataset, config, args) for dataset in args.datasets}


def _research_dataset(dataset: str, config: Config, args: argparse.Namespace) -> list[dict]:
    """
    Recover each pair of one dataset with Sea-thru and score detection before and after.
    :param dataset: a name in DATASETS.
    :param config: Sea-thru configuration.
    :param args: script arguments (see _parse_args).
    :return: one dict of scores per image.
    """
    boxes_csv = DATASET_ROOT / dataset / BOXES_CSV[dataset] if dataset in BOXES_CSV else None
    labelled = boxes_csv is not None and boxes_csv.is_file()
    if boxes_csv is not None and not labelled:
        print(f"(!) no boxes file {boxes_csv}: {dataset} is scored without boxes (detections and confidence only)")
    all_boxes = _read_boxes(boxes_csv) if labelled else {}
    detector = ObjectDetection(list(args.prompts or DEFAULT_PROMPTS[dataset]), weights=args.weights)
    p_white = 100.
    out_dir = args.export_dir / dataset

    results = []
    for name, I, Z in _RGBD_pairs(DATASET_ROOT / dataset, names=args.names):
        print(f"\n{'#' * 80}\n{dataset}: {name}\n{'#' * 80}")

        s = args.step or max(1, int(np.ceil(max(Z.shape) / args.max_side)))
        I, Z = I[::s, ::s], Z[::s, ::s]
        try:
            recovered: ND16ui = SeaThru(rgb_image=I, range_image=Z, config=config)
        except Exception:
            print(f"FAILED TO RECOVER {name}")
            continue

        before = linear_to_display(I, p=p_white)  # the input, exposed and encoded like the output
        after = np.round(recovered / 257.).astype(np.uint8)
        boxes = all_boxes.get(name, np.zeros((0, 4))) / s
        underwater = np.isfinite(Z)

        result: dict = dict(dataset=dataset, name=name, step=s, objects=len(boxes) if labelled else np.nan)
        found = {}
        for tag, image in (("before", before), ("after", after)):
            candidates = detector.detect(image)  # every detection the detector keeps (conf >= detector.conf)
            found[tag] = [d for d in candidates if d.confidence >= args.min_conf]
            scores = _detection_scores(found[tag], boxes, args.iou, labelled=labelled)
            if name in GROUP_IMAGES.get(dataset, ()):  # unboxed animals would count as false detections
                scores["precision"] = np.nan
            scores["score"] = _object_score(candidates, boxes, args.iou)
            result.update({f"{k}_{tag}": v for k, v in scores.items()})
            result[f"cnr_{tag}"] = _cnr(image, before, boxes, underwater)
        results.append(result)

        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in result.items()))

        if args.plot:
            _plot(before, after, boxes, found, labelled=labelled, title=f"{dataset}: {name}")
        if args.show:
            _show(recovered=recovered, title=name)
        if args.export:
            _export(before, after, boxes, found, path=out_dir / f"{name}.png")

    _summary(results, title=dataset)
    # if args.export and results:
    print(f"scores: {_export_scores(results, path=out_dir / f'{dataset}_detection.csv')}")

    return results


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """
    Command-line arguments, an argument not given keeps its default from the settings above.
    :param argv: arguments without the program name, None reads them from sys.argv.
    :return: the parsed arguments.
    """
    parser = argparse.ArgumentParser(
        prog="research.py", description="Above-water Sea-thru on the research datasets, scored by detection.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    bool_flag = argparse.BooleanOptionalAction  # --flag / --no-flag

    data = parser.add_argument_group("data")
    data.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS), metavar="DATASET",
                      help=f"datasets under {DATASET_ROOT}, of {', '.join(DATASETS)}")
    data.add_argument("--names", nargs="+", metavar="NAME", default=None,
                      help="only these images (file stems), None: every image of each dataset")
    data.add_argument("--step", type=_positive_int, default=None,
                      help="Sea-thru gets every STEP-th pixel, None: the least step that meets --max-side")
    data.add_argument("--max-side", type=_positive_int, default=MAX_SIDE, help="long side [px] for the automatic step")

    detection = parser.add_argument_group("detection")
    detection.add_argument("--prompts", nargs="+", metavar="PROMPT", default=None,
                           help="detector text prompts for every dataset, None: DEFAULT_PROMPTS of each dataset")
    detection.add_argument("--weights", default=YOLOE_WEIGHTS, help="YOLOE weights")
    detection.add_argument("--iou", type=_fraction, default=IOU, help="least box overlap of a match")
    detection.add_argument("--min-conf", type=_fraction, default=MIN_CONF, help="least detector confidence counted")

    output = parser.add_argument_group("output")
    output.add_argument("--plot", action=bool_flag, default=PLOT_DETECTIONS,
                        help="plot input | recovered with the boxes and the detections")
    output.add_argument("--show", action=bool_flag, default=SHOW_RECOVERED, help="show each recovered image")
    output.add_argument("--export", action=bool_flag, default=EXPORT_RECOVERED,
                        help="save the recovered images and the scores in <export-dir>/<dataset>/")
    output.add_argument("--export-dir", type=Path, default=OUTPUT_DIR, help="folder of the exported files")

    seathru = parser.add_argument_group("Sea-thru")
    seathru.add_argument("--verbose", action=bool_flag, default=SEA_THRU_CONFIG.verbose,
                         help="print the fitted coefficients")
    seathru.add_argument("--diagnostics", action=bool_flag, default=SEA_THRU_CONFIG.plot_graphing_diagnostics,
                         help="plot the fits, dark pixels and illuminant of each image")

    return parser.parse_args(argv)


def _positive_int(text: str) -> int:
    """ argparse type: an integer >= 1 """
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {text}")
    return value


def _fraction(text: str) -> float:
    """ argparse type: a number in [0, 1] """
    value = float(text)
    if not 0. <= value <= 1.:
        raise argparse.ArgumentTypeError(f"must be in [0, 1], got {text}")
    return value


# -------------------------------------------------------------------------------------------------------------------- #
#                                                    HELPERS                                                           #
# -------------------------------------------------------------------------------------------------------------------- #

def _RGBD_pairs(dataset_dir: Path, names: Iterable[str] | None = None) -> Iterator[tuple[str, ND64, ND64]]:
    """
    Pairs of a research dataset, one at a time and in name order: linearPNG/<name>.png with depth/<name>.tif
    (or depth/depth<name>.tif, as in the Sea-thru dataset).
    :param dataset_dir: folder holding linearPNG/ and depth/.
    :param names: only these images (file stems), None for every image in linearPNG/.
    :return: iterator of (name, linear image (H, W, 3) in [0, 1], range map (H, W) [m], NaN where invalid).
    """
    image_dir, depth_dir = dataset_dir / "linearPNG", dataset_dir / "depth"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"no folder {image_dir.resolve()}")
    names = sorted(path.stem for path in image_dir.glob("*.png")) if names is None else list(names)
    if not names:
        raise FileNotFoundError(f"no image in {image_dir}")

    for name in names:
        depth_path = next((p for p in (depth_dir / f"{name}.tif", depth_dir / f"depth{name}.tif") if p.exists()), None)
        if depth_path is None:
            raise FileNotFoundError(f"no range map for {name} in {depth_dir}")
        I, Z = __preprocess(image_path=image_dir / f"{name}.png", depth_path=depth_path)
        yield name, I, Z


def __preprocess(image_path: str | Path, depth_path: str | Path) -> tuple[ND64, ND64]:
    """
    Load a linear image and its water-path range map, z <= 0 (nothing under water) -> NaN.
    :param image_path: linear RGB image, 16-bit PNG.
    :param depth_path: range map [m], float TIFF, same size.
    :return: linear image (H, W, 3) in [0, 1], range map (H, W) [m], NaN where invalid.
    """
    raw = cv2.imread(str(image_path), cv2.IMREAD_COLOR_RGB | cv2.IMREAD_ANYDEPTH)
    Z = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
    if raw is None or Z is None:
        raise FileNotFoundError(image_path if raw is None else depth_path)
    if raw.shape[:2] != Z.shape:
        raise ValueError(f"{Path(image_path).name}: image {raw.shape[:2]} and range map {Z.shape} differ in size")
    I = raw.astype(np.float64) / (65535. if raw.dtype == np.uint16 else 255.)
    Z = Z.astype(np.float64)
    return I, np.where(np.isfinite(Z) & (Z > 0.), Z, np.nan)


def _read_boxes(path: Path) -> dict[str, ND64]:
    """
    Hand-drawn object boxes per image.
    :param path: CSV with columns name, x0, y0, x1, y1 (full-size pixels), one row per object.
    :return: name -> (n, 4) boxes, images without a row have no object.
    """
    boxes: dict[str, list[list[float]]] = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            boxes.setdefault(row["name"], []).append([float(row[k]) for k in ("x0", "y0", "x1", "y1")])
    return {name: np.array(b, dtype=np.float64) for name, b in boxes.items()}


def _detection_scores(found: list[Detection], boxes: ND64, iou: float, labelled: bool = True) -> dict:
    """
    Greedy matching, most confident detection first, to the box it overlaps most (IoU >= iou).
    :param found: detections of one image.
    :param boxes: (n, 4) object boxes of that image.
    :param iou: least overlap of a match.
    :param labelled: False for a dataset without boxes: no matching, only the detections.
    :return: detections, matched, recall (NaN without objects), precision (NaN without detections),
             conf = mean confidence of the matched detections (unlabelled: of all detections, NaN without any).
    """
    if not labelled:
        return dict(detections=len(found), matched=np.nan, recall=np.nan, precision=np.nan,
                    conf=float(np.mean([d.confidence for d in found])) if found else np.nan)

    free = list(range(len(boxes)))
    matched_conf = []
    for det in found:  # already sorted by confidence
        overlaps = [(box_iou(det.box, boxes[k]), k) for k in free]
        best = max(overlaps, default=(0., -1))
        if best[0] >= iou:
            free.remove(best[1])
            matched_conf.append(det.confidence)

    tp = len(matched_conf)
    return dict(detections=len(found), matched=tp,
                recall=tp / len(boxes) if len(boxes) else np.nan,
                precision=tp / len(found) if found else np.nan,
                conf=float(np.mean(matched_conf)) if matched_conf else np.nan)


def _object_score(found: list[Detection], boxes: ND64, iou: float) -> float:
    """
    Threshold-free detection score: for each boxed object, the highest confidence of a detection overlapping it
    (IoU >= iou), 0 if none, mean over the objects.
    :param found: all detections of one image.
    :param boxes: (n, 4) object boxes of that image.
    :param iou: least overlap.
    :return: mean best confidence (NaN without boxes).
    """
    if len(boxes) == 0:
        return np.nan
    return float(np.mean([max((d.confidence for d in found if box_iou(d.box, b) >= iou), default=0.)
                          for b in boxes]))


def _cnr(image: NDu8, reference: NDu8, boxes: ND64, underwater: NDArray[np.bool_]) -> float:
    """
    Object-to-water contrast, mean over the boxes, on sRGB luminance:
        CNR = |mean(object) - mean(water)| / sqrt(std(object) ** 2 + std(water) ** 2)
    Inside each box, the object is the Otsu class of the reference image (the input) farther from the water,
    the water is a ring around the box (half the box size wide). Same pixels for every image of a scene,
    pixels with nothing under water are left out. Stds below one 8-bit code count as one code.
    :param image: image to measure, RGB uint8.
    :param reference: image that defines the object and water pixels (the input), RGB uint8.
    :param boxes: (n, 4) object boxes.
    :param underwater: (H, W) pixels with a valid range.
    :return: mean CNR over the boxes (NaN without boxes).
    """
    Y = image.astype(np.float64) / 255. @ LUMA
    Y_ref = reference.astype(np.float64) / 255. @ LUMA
    h, w = Y.shape
    values = []
    for x0, y0, x1, y1 in boxes:
        bx = np.zeros((h, w), bool)
        bx[max(int(y0), 0):int(np.ceil(y1)), max(int(x0), 0):int(np.ceil(x1))] = True
        px, py = .5 * (x1 - x0), .5 * (y1 - y0)
        ring = np.zeros((h, w), bool)
        ring[max(int(y0 - py), 0):int(np.ceil(y1 + py)), max(int(x0 - px), 0):int(np.ceil(x1 + px))] = True
        ring &= ~bx & underwater
        bx &= underwater
        if bx.sum() < 10 or ring.sum() < 10:
            continue
        threshold, _ = cv2.threshold(np.round(Y_ref[bx] * 255.).astype(np.uint8), 0, 255,
                                     cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        low, high = bx & (Y_ref * 255. <= threshold), bx & (Y_ref * 255. > threshold)
        water = Y_ref[ring].mean()
        target = low if abs(Y_ref[low].mean() - water) >= abs(Y_ref[high].mean() - water) else high
        if target.sum() < 5:
            continue
        noise = np.hypot(max(Y[target].std(), 1. / 255.), max(Y[ring].std(), 1. / 255.))
        values.append(abs(Y[target].mean() - Y[ring].mean()) / noise)
    return float(np.mean(values)) if values else np.nan


def _summary(results: list[dict], title: str = "") -> None:
    """ Mean scores before / after over the images (NaN-aware, '-' when a score is undefined), and how many improved """
    if not results:
        return
    fmt = lambda x: f"{np.nanmean(x):>10.3f}" if np.isfinite(x).any() else f"{'-':>10}"
    print(f"\n{title}\n{'score':<12}{'before':>10}{'after':>10}{'improved':>12}")
    for key in ("detections", "recall", "precision", "conf", "score", "cnr"):
        b = np.array([r[f"{key}_before"] for r in results], dtype=np.float64)
        a = np.array([r[f"{key}_after"] for r in results], dtype=np.float64)
        both = np.isfinite(b) & np.isfinite(a)
        improved = f"{int(np.sum(a[both] > b[both]))}/{int(both.sum())}" if both.any() else "-"
        print(f"{key:<12}{fmt(b)}{fmt(a)}{improved:>12}")


def _plot(before: NDu8, after: NDu8, boxes: ND64, found: dict[str, list[Detection]], labelled: bool = True,
          title: str = "") -> None:
    """
    Input | recovered, with the object boxes (white, dashed) and the detections
    (green: matched, red: not, yellow: unlabelled dataset, not scored).
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, image, tag in zip(axes, (before, after), ("before", "after")):
        ax.imshow(image)
        ax.set_title(f"{'input' if tag == 'before' else 'recovered'}: {len(found[tag])} detection(s)")
        ax.axis("off")

        for x0, y0, x1, y1 in boxes:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", ls="--", lw=1))

        for det in found[tag]:
            color = "yellow" if not labelled else "lime" if any(box_iou(det.box, b) >= .5 for b in boxes) else "red"
            x0, y0, x1, y1 = det.box
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=1.2))
            ax.text(x0, y0, f"{det.confidence:.2f}", color=color, fontsize=16, va="bottom")

    fig.suptitle(title)
    fig.tight_layout()
    plt.show()


def _show(recovered: ND16ui, title: str = "") -> None:
    """ Show a recovered image at its pixel size """
    H, W = recovered.shape[:2]
    fig, ax = plt.subplots(figsize=(W / 100, H / 100), dpi=100)
    ax.imshow(recovered.astype(np.float64) / 65535., interpolation="none")
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    if fig.canvas.manager is not None:
        fig.canvas.manager.set_window_title(title)
    plt.show()


def _export(before: NDu8, after: NDu8, boxes: ND64, found: dict[str, list[Detection]], path: Path,
            labelled: bool = True, name: str = "") -> Path:
    """
    Save input | recovered side by side at pixel size, with no frame or gap, showing what _plot shows: the object boxes
    (white, dashed) and the detections (green: matched, red: not, yellow: unlabelled dataset, not scored).
    :param before: input image, (H, W, 3) uint8 RGB.
    :param after: recovered image, same shape.
    :param boxes: object boxes, (N, 4) x0, y0, x1, y1 in pixels.
    :param found: detections per image, keys "before" and "after".
    :param path: output PNG, 2W x H; its folder is created if needed.
    :param labelled: False when the dataset has no boxes: detections are drawn yellow and not scored.
    :param name: source file shown on the input (no dataset name); defaults to the output file's stem.
    :return: the path written.
    """
    H, W = before.shape[:2]
    assert after.shape[:2] == (H, W), "before and after must have the same size"
    s = max(1., W / 600)        # _plot draws each panel about 600 px wide: keep its line and text sizes relative to it

    fig = plt.figure(figsize=(2 * W / 100, H / 100), dpi=100)
    for i, (image, tag) in enumerate(zip((before, after), ("before", "after"))):
        ax = fig.add_axes((i / 2, 0, .5, 1))
        ax.imshow(image, interpolation="none")
        ax.axis("off")
        label = (name or path.stem) if tag == "before" else f"recovered: {len(found[tag])} detection(s)"
        ax.text(.01, .99, label, transform=ax.transAxes, color="white", fontsize=12 * s, va="top",
                bbox=dict(fc="black", alpha=.5, lw=0, pad=2 * s))

        for x0, y0, x1, y1 in boxes:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="white", ls="--", lw=s))

        for det in found[tag]:
            color = "yellow" if not labelled else "lime" if any(box_iou(det.box, b) >= .5 for b in boxes) else "red"
            x0, y0, x1, y1 = det.box
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=1.2 * s))
            ax.text(x0, y0, f"{det.confidence:.2f}", color=color, fontsize=16 * s, va="bottom", clip_on=True)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return path


def _export_scores(results: list[dict], path: Path) -> Path:
    """
    Save the scores of one dataset as CSV, one row per image.
    :param results: one dict of scores per image, all with the same keys.
    :param path: output file, its folder is created if needed.
    :return: the path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    return path


if __name__ == "__main__":
    main()