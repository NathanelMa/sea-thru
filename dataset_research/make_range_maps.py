"""
Synthetic range maps for above-water (drone) Sea-thru, from the camera geometry and the water depth only.

For each image, a pinhole camera hangs cam_height metres above a flat water surface, tilted pitch degrees from
straight down (nadir), with a horizontal field of view hfov.
Each pixel's ray enters the water, refracts (Snell,n = 1.34) and travels to a sea floor whose
depth is the estimated water depth plus fractal Perlin noise [1] (a random terrain mesh with small height differences).
The range written per pixel is the water path along that ray, from the surface to the floor, in metres:
the path that attenuates the light (the path in air does not).

Usage
    one image:   python make_range_maps.py --name 02_shark --width 1920 --height 1331 --cam-height 8 --pitch 0 \
                                           --hfov 60 --water-depth 3 --out depth
    many images: python make_range_maps.py --csv range_properties.csv --out depth [--preview preview.png]

CSV columns:
    name, width, height, cam_height_m, pitch_deg, hfov_deg, water_depth_m, relief_m, feature_m,
    octaves, seed, vfov_deg (the last five optional)
Output:
    <out>/<name>.tif,
        float32 metres in 1 mm steps, Deflate-compressed, same size as the image.

[1] K. Perlin. Improving noise. SIGGRAPH 2002; fractal sum of noise layers as in Scratchapixel, "Perlin noise:
    part 2" (terrain mesh): each octave doubles the frequency and halves the amplitude.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

ND64 = NDArray[np.float64]

N_WATER = 1.34  # refractive index of seawater
MIN_DEPTH = 0.05  # [m] the shallowest floor
GRID_MAX_SIDE = 640  # the range map is computed on a grid of this long side, then resized (it is smooth)

# 8 gradient directions of 2D improved Perlin noise
_GRADIENTS = np.array([[1., 1.], [-1., 1.], [1., -1.], [-1., -1.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.]])


def main(argv: Sequence[str] | None = None) -> None:
    """
    Command line: one image from its arguments, or every row of a CSV.
    :param argv: arguments (None: sys.argv).
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--csv", help="CSV with one row of properties per image")
    parser.add_argument("--out", default="depth", help="output folder of the range maps")
    parser.add_argument("--preview", help="optional PNG with every range map, for a visual check")
    one = parser.add_argument_group("one image (without --csv)")
    one.add_argument("--name")
    one.add_argument("--width", type=int)
    one.add_argument("--height", type=int)
    one.add_argument("--cam-height", type=float, help="camera height above the water surface [m]")
    one.add_argument("--pitch", type=float, default=0., help="camera tilt from straight down [deg]")
    one.add_argument("--hfov", type=float, default=60., help="horizontal field of view [deg]")
    one.add_argument("--water-depth", type=float, help="mean water depth below the scene [m]")
    one.add_argument("--relief", type=float, default=None, help="largest floor height deviation [m]")
    one.add_argument("--feature", type=float, default=None, help="size of the largest floor features [m]")
    one.add_argument("--octaves", type=int, default=4)
    one.add_argument("--seed", type=int, default=1773)
    one.add_argument("--vfov", type=float, default=None, help="vertical field of view [deg], stretched frames only")
    args = parser.parse_args(argv)

    if args.csv:
        rows = read_properties(args.csv)
    else:
        missing = [k for k in ("name", "width", "height", "cam_height", "water_depth") if getattr(args, k) is None]
        if missing:
            parser.error(f"without --csv, give --{', --'.join(m.replace('_', '-') for m in missing)}")
        rows = [dict(name=args.name, width=args.width, height=args.height, cam_height_m=args.cam_height,
                     pitch_deg=args.pitch, hfov_deg=args.hfov, water_depth_m=args.water_depth,
                     relief_m=args.relief, feature_m=args.feature, octaves=args.octaves, seed=args.seed,
                     vfov_deg=args.vfov)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    maps = {}
    for row in rows:
        Z = range_map(**{k: row[k] for k in ("width", "height", "cam_height_m", "pitch_deg", "hfov_deg",
                                             "water_depth_m", "relief_m", "feature_m", "octaves", "seed",
                                             "vfov_deg")})
        path = out / f"{row['name']}.tif"
        write_range_map(path, Z)
        valid = Z > 0.
        print(f"{row['name']}: {Z.shape[1]}x{Z.shape[0]}, range {Z[valid].min():.2f}-{Z[valid].max():.2f} m, "
              f"{(~valid).mean():.1%} above the horizon -> {path}")
        maps[row["name"]] = Z
    if args.preview:
        _preview(maps, args.preview)


def write_range_map(path: Path, Z: NDArray[np.float32]) -> None:
    """
    Save a range map as a float32 TIFF, Deflate-compressed; values rounded to 1 mm so that it compresses.
    Read back with cv2.imread(path, cv2.IMREAD_UNCHANGED).
    :param path: output file (.tif).
    :param Z: range map [m].
    """
    Z_mm = (np.round(Z.astype(np.float64) * 1000.) / 1000.).astype(np.float32)
    if not cv2.imwrite(str(path), Z_mm, [cv2.IMWRITE_TIFF_COMPRESSION, 8]):  # 8: Adobe Deflate
        raise OSError(f"could not write {path}")


def read_properties(path: str) -> list[dict]:
    """
    Image properties from a CSV; empty or missing relief, feature, octaves and seed take their defaults.
    :param path: CSV with columns name, width, height, cam_height_m, pitch_deg, hfov_deg, water_depth_m
                 [, relief_m, feature_m, octaves, seed].
    :return: one dict per row, typed.
    """
    rows = []
    with open(path, newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            get = lambda k, cast, default=None: cast(r[k]) if r.get(k, "") not in ("", None) else default
            rows.append(dict(name=r["name"], width=int(r["width"]), height=int(r["height"]),
                             cam_height_m=float(r["cam_height_m"]), pitch_deg=get("pitch_deg", float, 0.),
                             hfov_deg=get("hfov_deg", float, 60.), water_depth_m=float(r["water_depth_m"]),
                             relief_m=get("relief_m", float), feature_m=get("feature_m", float),
                             octaves=get("octaves", int, 4), seed=get("seed", int, 1773 + i),
                             vfov_deg=get("vfov_deg", float)))
    return rows


def range_map(width: int, height: int, cam_height_m: float, pitch_deg: float, hfov_deg: float,
              water_depth_m: float, relief_m: float | None = None, feature_m: float | None = None,
              octaves: int = 4, seed: int = 1773, vfov_deg: float | None = None) -> NDArray[np.float32]:
    """
    Water path along each pixel's ray to a Perlin-noise sea floor.
    :param width: image width [px].
    :param height: image height [px].
    :param cam_height_m: camera height above the water surface [m].
    :param pitch_deg: camera tilt from straight down [deg]; the top of the frame is the far side.
    :param hfov_deg: horizontal field of view [deg].
    :param water_depth_m: mean water depth (vertical) [m].
    :param relief_m: largest deviation of the floor from the mean depth [m]; None: 15 % of the depth, at most 0.4 m.
    :param feature_m: size of the largest floor features [m]; None: a quarter of the frame's footprint width on
                      the water, within 2-12 m.
    :param octaves: noise layers; each halves the feature size and the amplitude.
    :param seed: noise seed.
    :param vfov_deg: vertical field of view [deg] of a frame stretched to another aspect ratio; None: square pixels.
    :return: range map (height, width), float32 [m]; 0 where the ray does not reach the water.
    """
    scale = min(1., GRID_MAX_SIDE / max(width, height))
    w, h = max(2, round(width * scale)), max(2, round(height * scale))
    rays = _camera_rays(w, h, pitch_deg, hfov_deg, cam_height_m, vfov_deg=vfov_deg)

    hit = rays["hit"]
    if relief_m is None:
        relief_m = min(0.15 * water_depth_m, 0.4)
    if feature_m is None:
        footprint = np.ptp(rays["X0"][hit]) if hit.any() else 10.
        feature_m = float(np.clip(footprint / 4., 2., 12.))

    rng = np.random.default_rng(seed)
    perm = np.concatenate([rng.permutation(256)] * 2).astype(np.int64)
    offset = rng.uniform(0., 256., size=2)  # random place in the noise, not its lattice origin

    def floor_depth(X: ND64, Y: ND64) -> ND64:
        noise = fractal_noise(X / feature_m + offset[0], Y / feature_m + offset[1], perm, octaves)
        return np.maximum(water_depth_m + relief_m * noise, MIN_DEPTH)

    # the ray enters at (X0, Y0), travels s metres in water at theta_w from vertical along the horizontal u:
    #   s * cos(theta_w) = floor depth at (X0, Y0) + s * sin(theta_w) * u   (fixed point; the floor is smooth)
    X0, Y0 = rays["X0"][hit], rays["Y0"][hit]
    cos_w, sin_w = rays["cos_w"][hit], rays["sin_w"][hit]
    ux, uy = rays["ux"][hit], rays["uy"][hit]
    s = floor_depth(X0, Y0) / cos_w
    for _ in range(8):
        s = floor_depth(X0 + s * sin_w * ux, Y0 + s * sin_w * uy) / cos_w

    Z_grid = np.zeros((h, w), dtype=np.float64)
    Z_grid[hit] = s
    if (w, h) == (width, height):
        return Z_grid.astype(np.float32)
    Z = np.asarray(cv2.resize(Z_grid, (width, height), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
    Z[cv2.resize(hit.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) == 0] = 0.
    return Z


def _camera_rays(width: int, height: int, pitch_deg: float, hfov_deg: float, cam_height_m: float,
                 n: float = N_WATER, vfov_deg: float | None = None) -> dict[str, NDArray]:
    """
    Per pixel of a pinhole camera above a flat water surface: where its ray enters the water and how it refracts.
    World axes follow the image: +X = image right, +Y = image down (toward the camera in an oblique view).
    :param vfov_deg: vertical field of view of a stretched frame; None: square pixels (fy = fx).
    :return: hit (ray reaches the water), X0, Y0 entry point [m], ux, uy horizontal direction of travel,
             cos_w, sin_w of the refracted angle from vertical.
    """
    fx = (width / 2.) / np.tan(np.radians(hfov_deg) / 2.)
    fy = fx if vfov_deg is None else (height / 2.) / np.tan(np.radians(vfov_deg) / 2.)
    Xc, Yc = np.meshgrid((np.arange(width) + .5 - width / 2.) / fx, (np.arange(height) + .5 - height / 2.) / fy)
    p = np.radians(pitch_deg)
    right = Xc
    forward = np.sin(p) - Yc * np.cos(p)
    down = np.cos(p) + Yc * np.sin(p)
    hit = down > 1e-3 * np.sqrt(right ** 2 + forward ** 2 + down ** 2)  # below the horizon
    down = np.where(hit, down, 1.)

    t = cam_height_m / down  # camera to surface along the (unnormalized) ray
    horizontal = np.maximum(np.hypot(right, forward), 1e-12)
    sin_a = horizontal / np.sqrt(horizontal ** 2 + down ** 2)  # angle from vertical, in air
    sin_w = sin_a / n  # Snell
    return dict(hit=hit, X0=t * right, Y0=-t * forward, ux=right / horizontal, uy=-forward / horizontal,
                cos_w=np.sqrt(1. - sin_w ** 2), sin_w=sin_w)


def fractal_noise(x: ND64, y: ND64, perm: NDArray[np.int64], octaves: int = 4) -> ND64:
    """
    Fractal sum of Perlin noise layers: frequency x2 and amplitude x0.5 per octave, normalized to about [-1, 1].
    :param x: noise coordinates (units of the largest feature).
    :param y: noise coordinates.
    :param perm: permutation table, 512 entries (256 repeated).
    :param octaves: number of layers.
    :return: noise, same shape as x.
    """
    total, amplitude, frequency, norm = np.zeros_like(x), 1., 1., 0.
    for _ in range(octaves):
        total += amplitude * perlin2d(x * frequency, y * frequency, perm)
        norm += amplitude
        amplitude *= .5
        frequency *= 2.
    return total / norm


def perlin2d(x: ND64, y: ND64, perm: NDArray[np.int64]) -> ND64:
    """
    2D improved Perlin noise (Perlin 2002): gradients at the integer lattice, quintic fade, bilinear blend.
    :param x: coordinates.
    :param y: coordinates.
    :param perm: permutation table, 512 entries.
    :return: noise in about [-1, 1], 0 at the lattice points.
    """
    xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    xf, yf = x - xi, y - yi
    xi, yi = xi & 255, yi & 255
    fade = lambda t: t * t * t * (t * (t * 6. - 15.) + 10.)
    u, v = fade(xf), fade(yf)

    def corner(hash_: NDArray[np.int64], dx: ND64, dy: ND64) -> ND64:
        g = _GRADIENTS[hash_ & 7]
        return g[..., 0] * dx + g[..., 1] * dy

    aa, ab = perm[perm[xi] + yi], perm[perm[xi] + yi + 1]
    ba, bb = perm[perm[xi + 1] + yi], perm[perm[xi + 1] + yi + 1]
    bottom = corner(aa, xf, yf) + u * (corner(ba, xf - 1., yf) - corner(aa, xf, yf))
    top = corner(ab, xf, yf - 1.) + u * (corner(bb, xf - 1., yf - 1.) - corner(ab, xf, yf - 1.))
    return bottom + v * (top - bottom)


def _preview(maps: dict[str, NDArray[np.float32]], path: str) -> None:
    """ One panel per range map, each on its own colour scale """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(maps)
    cols = min(5, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3. * cols, 2.3 * rows), squeeze=False, layout="constrained")
    cmap = plt.get_cmap("viridis").with_extremes(bad="black")
    for ax, (name, Z) in zip(axes.flat, maps.items()):
        Zm = np.where(Z > 0., Z, np.nan)
        im = ax.imshow(Zm, cmap=cmap)
        ax.set_title(name, fontsize=7, loc="left")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=.046, pad=.02).set_label("range [m]", fontsize=7)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.savefig(path, dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()
