"""
Sea-thru: color recovery of underwater images from their range maps.
An independent Python implementation of the Sea-thru method [1].

Given a linear RGB image and the range z to each pixel, it estimates and removes the water's effect,
following the revised image formation model [3]:
    I_c = D_c + B_c, D_c = J_c * exp(-beta_c^D(z) * z), B_c = B_c^inf * (1 - exp(-beta_c^B * z))

where I is the captured image, D the attenuated direct signal, B the backscatter and J the recovered scene.

Pipeline (SeaThru):
    1. Backscatter: dark pixels per range cluster, fit of Eq. 10, B_c subtracted -> direct signal D_c.
    2. Illuminant: local space average color of D_c over a range-aware pixel graph [2], solved directly by a
       sparse LU factorization; E_c = f * a_c.
    3. Attenuation: beta_c^D(z) of Eq. 11, a coarse multi-start fit to -log(Ec) / z (Eq. 12) on a weighted
       sample spread over range and -log(E_c), refined on z over every pixel (Eqs. 16-17), J_c by Eq. 8.
    4. Photofinishing: Gray World white balance, exposure normalization, sRGB encoding, optional saturation
       and sharpening (display only, not part of [1]).

Usage:
    from seathru import SeaThru, Config
    recovered = SeaThru(rgb_image, range_image, Config(verbose=False))  # (H, W, 3) uint16 sRGB

    rgb_image:   linear RGB, (H, W, 3) float in [0, 1].
    range_image: range map [m], (H, W); non-finite or z <= 0 marks pixels without a range.

Equation numbers refer to [1].

This implementation is not affiliated with or endorsed by the authors of [1].

Author:  NathanEl Mark, Tel-Hai University
Date:    December 2026
Requires: Python 3.10+, NumPy, SciPy, OpenCV, Matplotlib.

References:
    [1] D. Akkaynak, T. Treibitz. Sea-thru: A Method for Removing Water From Underwater Images. CVPR 2019. doi:10.1109/CVPR.2019.00178
    [2] M. Ebner, J. Hansen. Depth map color constancy. Bio-Algorithms and Med-Systems 9(4), 2013.
        doi:10.1515/bams-2013-0152
    [3] D. Akkaynak, T. Treibitz. A Revised Underwater Image Formation Model. CVPR 2018.
        doi:10.1109/CVPR.2018.00703
"""

from __future__ import annotations

__all__ = ["SeaThru", "Config"]

from dataclasses import dataclass, field
from typing import Callable

import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import distance_transform_edt
from scipy.optimize import minimize, least_squares, OptimizeResult
from scipy.sparse import coo_matrix, diags, identity
from scipy.sparse.linalg import splu

# -------------------------------------------------------------------------------------------------------------------- #
#                                     METHOD PRESET CONSTS & COMMON TYPES                                              #
# -------------------------------------------------------------------------------------------------------------------- #

ND64 = NDArray[np.float64]
Mask = NDArray[np.bool_]
Func_Z_Tau = Callable[[ND64, ND64], ND64]  # f(z; tue) -> ND64


@dataclass(eq=False)
class Config:
    """ Configuration for Sea-Thru method """

    seed: int = 1773
    verbose: bool = True
    plot_graphing_diagnostics: bool = True

    # water properties
    water_extremely_turbid = False  # else 'clean'

    # (STAGE 1) BACKSCATTER ESTIMATION
    omega_clusters: int = 10
    backscatter_multi_starts: int = 10
    backscatter_threshold_large_scene = 20.  # [meter]
    backscatter_bounds: tuple[ND64, ND64] = field(
        default_factory=lambda: (
            np.array([0., 0., 0., 0.]).astype(np.float64),
            np.array([1., 5., 1., 5.],).astype(np.float64)
        )
    )  # (B_inf, beta_B, J', beta_D')

    # (STAGE 2) LOCAL SPACE AVERAGE COLOR
    LSAC_ni_eps: float = .25  # neighbor range threshold [meter]
    LSAC_p_sigma: float = .5  # area of support, fraction of max(H, W): p = 1 / (1 + (sigma * max(H, W)) ** 2)
    illumination_a_factor: float = 2.  # E_c = f * a_c (Sec. 4.4.2)

    # (STAGE 2) ATTENUATION COEFFICIENT OPTIMIZATION
    attenuation_short_range_scene_threshold = 1.  # [meter] defined beta_D as linear
    attenuation_multi_starts: int = 10
    tau_D_bounds: tuple[ND64, ND64] = field(
        default_factory=lambda: (
            np.array([0., -np.inf, 0., -np.inf]).astype(np.float64),
            np.array([np.inf, 0., np.inf, 0.]).astype(np.float64)
        )
    )  # (a, b, c, d)

    # (STAGE 3) PHOTOFINISHING
    white_balance: bool = True
    # camera RGB -> linear sRGB in photofinishing, if XYZ_TO_CAM None: no color matrix
    SRGB_TO_XYZ: ND64 | None = field(
        default_factory=lambda: np.array([
            [0.4124564, 0.3575761, 0.1804375],  # IEC 61966-2-1, D65
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041]
        ]).astype(np.float64)
    )
    XYZ_TO_CAM: ND64 | None = None  # XYZ (D65) -> camera
    # (not part of Sea-Thru) display only, not in the paper: kept None for evaluating
    sharpen_scale: float | None = None  # None = no sharpening, else: (0. < s < 1.)
    blend_invalid_depth_pixels: bool = False  # True - fill invalid pixels with zero values (black)


# -------------------------------------------------------------------------------------------------------------------- #
#                                                 RECONSTRUCTION                                                       #
# -------------------------------------------------------------------------------------------------------------------- #


def SeaThru(rgb_image: ND64, range_image: ND64, config: Config | None = None) -> NDArray[np.uint16]:
    """
    Recover an underwater image as if it was taken without water.
    :param rgb_image: normalized linear RGB image, (H, W, 3) in [0, 1].
    :param range_image: range map z [m], (H, W); z <= 0 or non-finite is invalid and ignored.
    :param config: method configuration; default Config().
    :return: recovered sRGB image, (H, W, 3) uint16.
    """

    # MAIN PIPELINE

    config = Config() if config is None else config
    __inputs_validation(rgb_image, range_image, config)  # raise if input is invalid

    # ---------------------------------------------------------------------------------------------------------------- #
    # Prepare data: Z[x,y]<=0 or Z[x,y]->inf: mark 'nan' on the RGB and Z.
    # ---------------------------------------------------------------------------------------------------------------- #

    valid: Mask = (np.isfinite(range_image) & (range_image > 0.))  # (H, W)

    RGB = np.where(valid[..., None], rgb_image, np.nan)  # (H, W, 3)
    Z2d = np.where(valid, range_image, np.nan).astype(np.float64)  # (H, W)
    Z3d = np.repeat(Z2d[..., None], 3, axis=2)  # (H, W, 3)

    # ---------------------------------------------------------------------------------------------------------------- #
    #                                   [STAGE 1] Backscatter Estimation
    # ---------------------------------------------------------------------------------------------------------------- #

    omega_zs, omega_ic, omega_mask = _extract_dark_pixels(RGB, Z2d, config)  # (|omega|,), (|omega|, 3), (H, W)
    tau_B, Bc_hat, residual_out = _fit_backscatter(omega_zs, omega_ic, config)

    # pixel-wise
    #   residual term left out or in 'Bc_hat'
    D = RGB - Bc_hat(Z3d, tau_B.T)
    D = np.maximum(D, 0.)

    # ---------------------------------------------------------------------------------------------------------------- #
    #                               [STAGE 2] Attenuation Coefficient Estimation
    # ---------------------------------------------------------------------------------------------------------------- #

    f = config.illumination_a_factor
    a = _LSAC(D, Z2d, config)
    E3d = a * f

    tau_D, betaD_hat = _fit_attenuation(E3d, Z2d, config)

    # pixel-wise
    #   J = D * exp((a * exp(b * zs) + c * exp(d * zs)) * z)
    J = D * np.exp(betaD_hat(Z3d, tau_D.T) * Z3d)

    # ---------------------------------------------------------------------------------------------------------------- #
    #                                   [STAGE 3] Basic Photofinishing
    # ---------------------------------------------------------------------------------------------------------------- #

    args = J, rgb_image, tau_B, residual_out, tau_D, Z2d, omega_zs, omega_ic, omega_mask, E3d, Bc_hat, betaD_hat, config

    return _photofinishing(*args)


# -------------------------------------------------------------------------------------------------------------------- #
# Backscatter Estimation ///////////////////////////////////////////////////////////////////////////////////////////// #
# -------------------------------------------------------------------------------------------------------------------- #

def _extract_dark_pixels(RGB: ND64, Z2d: ND64, config: Config) -> tuple[ND64, ND64, Mask]:
    """
    Dark pixels 'Omega': the range map is split into evenly spaced clusters between min and max z.
    in each cluster, the RGB triplets in the bottom 1 percentile of brightness by Linear Relative Luminance.
    :param RGB: linear RGB image, (H, W, 3), 'nan' where invalid.
    :param Z2d: range map [m], (H, W), 'nan' where invalid.
    :param config: number of clusters and optional cap of pixels per cluster.
    :return: z of Omega (|Omega|,); RGB of Omega (|Omega|, 3); mask of Omega (H, W).
    """

    # 4.3
    #   "We estimate backscatter as follows: first we partition the
    #   range map into 10 evenly spaced clusters spanning the minimum
    #   and maximum values of z. In each range cluster, we
    #   search Ic for the RGB triplets in the bottom 1 percentile,
    #   which we denote by Ω..."

    # Linear Relative Luminance
    W = np.array([0.2126, 0.7152, 0.0722]).astype(np.float64)
    L = lambda cRGB: cRGB @ W

    n_clusters = config.omega_clusters

    valid = np.isfinite(Z2d) & (Z2d > 0.) & np.all(np.isfinite(RGB), axis=2)
    flatRGB, flatZ = RGB[valid], Z2d[valid]

    valid_z = np.isfinite(flatZ) & (flatZ > 0.)
    l, h = np.nanpercentile(flatZ[valid_z], [0., 100.])
    cluster_edges = np.linspace(l, h, n_clusters + 1)
    cluster_index = np.digitize(flatZ, cluster_edges[1:-1])
    cluster_index[~valid_z] = -1

    omega: Mask = np.zeros(flatZ.shape, dtype=np.bool_)

    for cluster_i in range(n_clusters):
        cluster_idx = np.flatnonzero(cluster_index == cluster_i)  # positions of this cluster's pixels
        if cluster_idx.size == 0:
            continue
        cluster_ic = flatRGB[cluster_idx]  # (C, 3)
        cluster_l = L(cluster_ic)
        cluster_dark_threshold = np.nanpercentile(cluster_l, 1)
        dark_mask = cluster_l <= cluster_dark_threshold
        if np.any(dark_mask):
            selected_idx = cluster_idx[dark_mask]
            omega[selected_idx] = True

    omega_mask = np.zeros(Z2d.shape, dtype=np.bool_)
    omega_mask[valid] = omega

    if np.sum(omega_mask) < 10:
        raise RuntimeError(
            f"Can't recovered underwater image: "
            f"There are not enough dark pixel to estimate backscatter, found: {np.sum(omega_mask)} dark pixels."
        )

    return flatZ[omega], flatRGB[omega], omega_mask


def _fit_backscatter(omega_zs: ND64, omega_ics: ND64, config: Config) -> tuple[NDArray, Func_Z_Tau, bool]:
    """
    Fit Eq. 10 to Omega per channel, multi-start bounded non-linear least squares:
        Bc(z; tau_c) = B_inf * (1 - exp(-beta_B * z)) + J' * exp(-beta_D' * z)
            where tau_c = (B_inf, beta_B, J', beta_D')
    If residual left out (4.3) - depending on the scene:
            Bc(z; tau_c) = B_inf * (1 - exp(-beta_B * z))
    :param omega_zs: z of Omega [m], (|Omega|,).
    :param omega_ics: RGB of Omega, (|Omega|, 3).
    :param config: bounds, multi-starts and seed.
    :return: tau_B (3, 4), rows R,G,B; f_Bc_hat(z, tau_c), bool: residual out for f_Bc_hat
    """

    # ---------------------------------------------------------------------------------------------------------------- #
    #                                                   setting
    # ---------------------------------------------------------------------------------------------------------------- #

    resets = config.backscatter_multi_starts
    lbs, ubs = config.backscatter_bounds[0], config.backscatter_bounds[1]
    rng = np.random.default_rng(config.seed)

    # ---------------------------------------------------------------------------------------------------------------- #
    #                           evaluation fit: decide is residual term left out or not
    # ---------------------------------------------------------------------------------------------------------------- #

    # 4.3
    #   "Depending on the scene, the residual can be left out of
    #    Eq. 10 if the reflectance of found dark pixels are perfect
    #    black; if they are under a shadow; if z is large; or if the water
    #    is extremely turbid (Bc >> Dc). In all other cases, the inclusion
    #    of the residual term is important. In reef scenes, due to
    #    their complex 3D structure, there are often many shadowed
    #    pixels which provide direct estimates of backscatter...."

    darkness = np.nanmedian(omega_ics @ np.array([0.2126, 0.7152, 0.0722]).astype(np.float64))
    dark_omega = darkness < 1e-5
    large_z = np.nanmax(omega_zs) > config.backscatter_threshold_large_scene
    residual_out = bool(config.water_extremely_turbid or large_z or dark_omega)

    f_Bc_hat: Func_Z_Tau
    if residual_out:
        # B_c(z; tau_c) = B_inf * (1 - exp(-beta_B * z))
        f_Bc_hat = lambda z, tau_c: tau_c[0] * (1. - np.exp(-tau_c[1] * z))
    else:
        # B_c(z; tau_c) = B_inf * (1 - exp(-beta_B * z)) + J' * exp(-beta_D' * z)
        f_Bc_hat = lambda z, tau_c: tau_c[0] * (1. - np.exp(-tau_c[1] * z)) + tau_c[2] * np.exp(-tau_c[3] * z)

    # ---------------------------------------------------------------------------------------------------------------- #
    #                                                objectives
    # ---------------------------------------------------------------------------------------------------------------- #

    tau_B = np.zeros((3, 4), dtype=np.float64)

    def nl_ls_fit(color, x0t, fs) -> OptimizeResult:
        return least_squares(
            loss='soft_l1',
            x_scale='jac',
            jac='2-point',
            f_scale=fs,
            args=(omega_zs, omega_ics[:, color]),
            fun=lambda tau_c, z, ic: ic - f_Bc_hat(z, tau_c),
            bounds=(lbs, ubs),
            x0=x0t,
        )

    # ---------------------------------------------------------------------------------------------------------------- #
    #                                     R,G,B independently, multi-start
    # ---------------------------------------------------------------------------------------------------------------- #

    x0s3d = rng.uniform(lbs, ubs, size=(3, resets, 4))  # (color, restart, param)
    for c in range(3):
        f_scales = np.logspace(-2, .5, resets)  # 0.001 to 1.0
        best_fit, min_loss = None, np.inf
        for x0, f_scale in zip(x0s3d[c], f_scales):
            solution = nl_ls_fit(color=c, x0t=x0, fs=f_scale)
            if not solution.success:
                continue
            else:
                loss = 1000000 * np.mean(solution.fun ** 2)  # f_scale free compare
                if loss < min_loss:
                    best_fit, min_loss = solution, loss
        if best_fit is None:
            raise Exception("failed to fit backscatter coefficients, increase multi-starts for fitting")
        else:
            tau_B[c, :] = best_fit.x

    if config.verbose:
        resi_status = (
            f"Darkness(omega): {float(darkness):.4f}\n"
            f"max(Z(omega)): {float(np.nanmax(omega_zs)):.3f} [meters]"
            )
        __verbose_fitted_backscatter(tau_B, residual_out, resi_status)

    return tau_B, f_Bc_hat, residual_out


# -------------------------------------------------------------------------------------------------------------------- #
# Attenuation Coefficient Estimation ///////////////////////////////////////////////////////////////////////////////// #
# -------------------------------------------------------------------------------------------------------------------- #


def _LSAC(D: ND64, Z2d: ND64, config: Config) -> ND64:
    """
    Compute local space average color (Eqs. 13-15, [2]), solved directly as the fixed point of the iteration:
        a = p * D + (1 - p) * N^-1 A a   <=>   (I - (1 - p) N^-1 A) a = p * D
    :param D: direct signal, (H, W, 3), 'nan' where invalid. ([2] D is already linear: D = I − B.)
    :param Z2d: range map [m], (H, W), 'nan' where invalid, z > 0.
    :param config: eps (fraction of the range span) and sigma (fraction of max(H', W'), the valid region's extent).
    :return: a, (H, W, 3), 'nan' where invalid.
    """

    # processing LSAC rules:
    #   1. D: finite; values clipped to [0, 1] (D < 0 -> 0 and kept in the average, [2] assumes [0, 1])
    #   2. Z: finite and > 0

    valid = np.isfinite(Z2d) & (Z2d > 0.) & np.all(np.isfinite(D), axis=2)
    if not np.any(valid):
        raise ValueError("LSAC: no pixel with a valid range and a finite D")

    H: int
    W: int
    C: int
    H, W, C = D.shape
    HW = H * W

    sigma = config.LSAC_p_sigma
    p = 1. / ((sigma * max(H, W)) ** 2 + 1)  # [2]

    eps = config.LSAC_ni_eps

    # adjacency matrix A of the pixel graph:
    #   A[i, j] = A[j, i] = 1 iff i, j are 4-neighbors and |dz| <= eps
    index = np.arange(HW).reshape(H, W)
    rows = []
    cols = []
    for first, second in (((slice(None), slice(None, -1)), (slice(None), slice(1, None))),  # right neighbour
                          ((slice(None, -1), slice(None)), (slice(1, None), slice(None)))):  # bottom neighbour
        linked = valid[first] & valid[second] & (np.abs(Z2d[first] - Z2d[second]) <= eps)
        i, j = index[first][linked], index[second][linked]
        rows += [i, j]
        cols += [j, i]
    r, c_ = np.concatenate(rows), np.concatenate(cols)
    A = coo_matrix((np.ones(r.size), (r, c_)), shape=(HW, HW)).tocsr()

    N = np.asarray(A.sum(axis=1)).ravel()  # links per pixel
    isolated = N == 0  # invalid pixels and valid pixels without links
    T = (1. - p) * (diags(np.where(isolated, 0., 1. / np.maximum(N, 1.))) @ A)
    T = T.tocsc()

    # rows of T sum to (1 - p) < 1 or 0, so (I - T) is invertible: one LU, reused for R, G, B
    D_ = np.where(valid[..., None], np.clip(D, 0., 1.), 0.).reshape(HW, C)  # values: D < 0 -> 0, stays in the average
    BIAS = np.where(isolated, 1., p)[:, None] * D_
    LU = splu((identity(HW, format="csc") - T).tocsc())
    a = np.column_stack([LU.solve(BIAS[:, c]) for c in range(C)])

    rows_valid = valid.ravel()

    if config.verbose:
        residual = float(np.max(np.abs(a[rows_valid] - (BIAS + T @ a)[rows_valid])))
        print(
            f"LSAC (LU) status\n"
            f"{'-' * 80}\n"
            f"\tp = {p:.2e}\n"
            f"\teps = {eps:.3f} m\n"
            f"\tmax |a - (p D + T a)| = {residual:.1e}\n"
            f"\t{A.nnz // 2} links, {int((isolated & valid.ravel()).sum())} valid pixels without links\n"
            f"{'+' * 80}"
        )

    a[~valid.ravel()] = np.nan
    return a.reshape(H, W, C).astype(np.float64)

    # ---------------------------------------------------------------------------------------------------------------- #
    # ITERATIVE VERSION using conditions: max_iters | tolerance
    # ---------------------------------------------------------------------------------------------------------------- #
    # max_iters = np.iinfo(np.int_).max if config.LSAC_max_iters is None else config.LSAC_max_iters
    # tol = config.LSAC_tol
    # # one layer, applied again and again:
    # #   T @ a reads only the previous a and returns a new array, so all nodes update simultaneously
    # a = D.copy()
    #
    # for it in range(1, max_iters + 1):
    #     a_next = BIAS + T @ a
    #     change = float(np.max(np.abs(a_next - a)))  # sample the worst pixel
    #     a = a_next
    #     if change < tol:
    #         status = f"tolerance {tol} reached after {it} iterations"
    #         break
    # ---------------------------------------------------------------------------------------------------------------- #


def _fit_attenuation(E3d: ND64, Z2d: ND64, config: Config) -> tuple[NDArray, Func_Z_Tau]:
    """
    Fit beta_D(z; tau_D) = a * exp(b * z) + c * exp(d * z) per channel:
        1. coarse fit to -log(E_c) / z      (Eq. 12)
        2. refined on z                     (Eqs. 16-17).
    Depending on Z, first-order Taylor:
        beta_D(z; tau_D) = (a * exp(b * z)) ~ (a + a * b * z)
    :param E3d: local illuminant map, (H, W, 3), in range (0, 1) else will mask with 'nan'
    :param Z2d: masked range map [m], (H, W), 'nan' where invalid.
    :param config: bounds, multi-starts, samples and seed.
    :return: tau_D (3, 4), rows R,G,B of (a, b, c, d), f_beta_D_hat(z, tau_c)
    """

    # ---------------------------------------------------------------------------------------------------------------- #
    #                                                   setting
    # ---------------------------------------------------------------------------------------------------------------- #

    tau_D = np.zeros((3, 4), dtype=np.float64)

    rng = np.random.default_rng(config.seed)
    resets = config.attenuation_multi_starts
    short_range_threshold = config.attenuation_short_range_scene_threshold
    coarse_fit_samples = (max(E3d.shape[:2]) ** 2) // 10
    global_lbs, global_ubs = config.tau_D_bounds[0], config.tau_D_bounds[1]
    global_bounds = list(zip(global_lbs, global_ubs))

    # ---------------------------------------------------------------------------------------------------------------- #
    #                                                   fit masking
    # ---------------------------------------------------------------------------------------------------------------- #

    # mask rule and reasons:
    #   * shallower water handling for any case
    #   * execute 'log(E)', therefore: (0 < E < 1)
    #   * execute 'log(E) / z', therefore: (z > 0)

    fit_mask = np.all(np.isfinite(E3d) & (E3d > 0.) & (E3d < 1.), axis=2)
    fit_mask &= np.isfinite(Z2d) & (Z2d > 0.)

    # nothing to fit into, therefore: J = D * exp(0) = D
    if not fit_mask.any():
        return tau_D, lambda zs0, tauD0: tauD0[0] * np.exp(tauD0[1] * zs0) + tauD0[2] * np.exp(tauD0[3] * zs0)

    E3d_, Z2d_ = np.where(fit_mask[..., None], E3d, np.nan), np.where(fit_mask, Z2d, np.nan)

    as_linear = bool(np.nanmax(Z2d) <= short_range_threshold)

    # ---------------------------------------------------------------------------------------------------------------- #
    #                                  defined objectives - func(z; tau)
    # ---------------------------------------------------------------------------------------------------------------- #

    def beta_D(zs0: ND64, tauD: ND64) -> ND64:
        """ beta_D(z; tau_D) = a * exp(b * z) + c * exp(d * z) or if linear (a + c) + (ab + cd)z """
        a0, b0, c0, d0 = tauD
        if as_linear:
            # first-order Taylor:
            #   a * exp(b * z) + c * exp(d * z) ~ ... ~ (a + c) + (ab + cd)z
            return (a0 + c0) + (a0 * b0 + c0 * d0) * zs0
        else:
            return a0 * np.exp(b0 * zs0) + c0 * np.exp(d0 * zs0)

    def course(tau_c0: ND64, zs0: ND64, lnEs0: ND64) -> np.float64:
        """ Eq. 12: || beta(z; tau_D) - (-log(E) / z) ||_2  , where: log(E) is log(1. / E) """
        resi = beta_D(zs0, tau_c0) - (lnEs0 / zs0)
        return np.float64(resi @ resi)

    def residuals_refined(tau_c0: ND64, zs0: ND64, lnEs0: ND64) -> ND64:
        """ Eqs. 16-17: || z - z_hat ||_2  , where: log(E) is log(1. / E) """
        z_hat = lnEs0 / np.maximum(beta_D(zs0, tau_c0), 1e-12)
        return zs0 - z_hat

    def solve(x0beta, co_zs, co_lnEs, ref_zs, ref_lnEs, fs) -> OptimizeResult:
        """
        Find (single) solution tau_D, using objective_course with coarse samples than refined
        on global data with objective_refined using coarse init start - all s.t global bounds.
        """
        coarse_solution = minimize(
            method='L-BFGS-B',
            x0=x0beta,
            fun=course,
            args=(co_zs, co_lnEs),
            bounds=global_bounds
        )
        refined_solution = least_squares(
            fun=residuals_refined,
            args=(ref_zs, ref_lnEs),
            x0=coarse_solution.x if coarse_solution.success else x0beta,
            bounds=(global_lbs, global_ubs),
            loss='soft_l1',
            f_scale=fs,
            x_scale='jac',
            jac='2-point',
        )
        if refined_solution.success:
            return refined_solution
        if coarse_solution.success:
            return coarse_solution
        return refined_solution

    # ---------------------------------------------------------------------------------------------------------------- #
    #                             solve R,G,B independently, multi-start
    # ---------------------------------------------------------------------------------------------------------------- #

    def x0gen(scale: float = 1.) -> ND64:
        """ Generate tau_D params, s.t: (inf > a, c >= 0) & (-inf < b, d <= 0), used for warm start (init guess) """
        return np.array(
            [rng.exponential(scale), -rng.exponential(scale), rng.exponential(scale), -rng.exponential(scale)]
        ).astype(np.float64)

    for c in range(3):
        E = E3d_[..., c]
        valid = np.isfinite(Z2d_) & np.isfinite(E)
        z, lnE = Z2d_[valid], np.log(1. / E[valid])  # (N,), (N,)  where lnE is -(lnE)

        # warm-starts: slow to steep starting curves
        scales = np.logspace(1. / resets, 1., resets, base=10, dtype=np.float64)
        x0s = [x0gen(scales[t]) for t in range(resets)]
        # f_scale [0.1, 3.162]
        f_scales = np.logspace(-1., .5, resets).astype(np.float16)

        best_solution, min_norm = None, np.inf
        for x0, f_scale in zip(x0s, f_scales):
            zs, lnEs = __sampler(z, lnE, n_samples=coarse_fit_samples, rng=rng)  # coarse data uniform samples
            solution = solve(x0, zs, lnEs, z, lnE, f_scale)
            if solution.success:
                # compare norm: f_scale free
                residuals = residuals_refined(solution.x, z, lnE)
                obj_norm = np.linalg.norm(residuals)
                if obj_norm < min_norm:
                    best_solution, min_norm = solution, obj_norm
        if best_solution is not None:
            tau_D[c] = best_solution.x
        else:
            raise RuntimeError("failed to fit attenuation coefficients, increase multi-starts for fitting")

    if config.verbose:
        __verbose_fitted_attenuation(tau_D)

    return tau_D, beta_D


def __sampler(xs, ys, n_samples, rng):
    """Stratified sampling distributed across the full range of xs """

    if n_samples is None or len(xs) <= n_samples:
        return xs, ys

    bins = np.linspace(xs.min(), xs.max(), n_samples + 1)
    bin_indices = np.digitize(xs, bins[1:-1])

    samples = np.array([
        rng.choice(np.flatnonzero(bin_indices == i))
        for i in range(n_samples)
        if np.any(bin_indices == i)
    ])

    return xs[samples], ys[samples]


# -------------------------------------------------------------------------------------------------------------------- #
# Photofinishing ///////////////////////////////////////////////////////////////////////////////////////////////////// #
# -------------------------------------------------------------------------------------------------------------------- #


def _photofinishing(*args) -> NDArray[np.uint16]:
    """
    Simulate a camera pipeline sensor to
    Gray World white balance, camera RGB -> linear sRGB (camera color matrix), exposure normalization, sRGB,
    optional saturation and sharpening. Returning sRGB image, (H, W, 3) uint16.
    """

    J: ND64
    srcRGB: ND64
    tau_B: ND64
    residual_out: bool
    tau_D: ND64
    Z2d: ND64
    zs_omega: ND64
    ic_omega: ND64
    omega: Mask
    E3d: ND64
    Bc_hat: Func_Z_Tau
    betaD_hat: Func_Z_Tau
    config: Config
    J, srcRGB, tau_B, residual_out, tau_D, Z2d, zs_omega, ic_omega, omega, E3d, Bc_hat, betaD_hat, config = args

    # not part of Sea-Thru
    if config.verbose:
        __data_status(J)
    if config.plot_graphing_diagnostics:
        __graphic_diagnose(*args)
    if config.blend_invalid_depth_pixels:
        J = __blend(J, srcRGB, Z2d, tau_B, tau_D, Bc_hat, betaD_hat)

    measured = np.isfinite(Z2d) & (Z2d > 0.) & np.all(np.isfinite(J), axis=2)
    usable = np.all(np.isfinite(J), axis=2) & (measured | bool(config.blend_invalid_depth_pixels))

    if not np.any(measured):
        raise RuntimeError("photofinishing: no pixel with a valid range and a finite J")

    J = np.where(usable[..., None], J, np.nan)

    # ---------------------------------------------------------------------------------------------------------------- #
    #                                           Part of Sea-Thru Pipeline
    # ---------------------------------------------------------------------------------------------------------------- #

    # White balancing - Gray World Assumption
    #   Js = Jc / W
    if config.white_balance:
        mu = np.nanmean(J, axis=(0, 1))  # (mu_red, mu_green, mu_blue)
        mu_mean = np.sum(mu) / 3.
        W = (mu / mu_mean).astype(np.float64)
        J = J / W

    # Camera RGB -> linear sRGB
    #   SRGB_TO_CAM = XYZ_TO_CAM @ SRGB_TO_XYZ
    #       rows normalized to sum 1 (camera white -> sRGB white, grays stay gray)
    #   J_srgb = SRGB_TO_CAM^-1 J
    if config.XYZ_TO_CAM is not None and config.SRGB_TO_XYZ is not None:
        XYZ_TO_CAM = np.asarray(config.XYZ_TO_CAM).astype(np.float64)
        SRGB_TO_XYZ = np.asarray(config.SRGB_TO_XYZ).astype(np.float64)
        assert not (XYZ_TO_CAM.shape != (3, 3) or SRGB_TO_XYZ.shape != (3, 3))
        SRGB_TO_CAM = XYZ_TO_CAM @ SRGB_TO_XYZ
        SRGB_TO_CAM = SRGB_TO_CAM / SRGB_TO_CAM.sum(axis=1, keepdims=True)
        J = J @ np.linalg.inv(SRGB_TO_CAM).T

    # exposure and clip

    # exposure from L luminance (same L metric as for omega), one factor for all channels
    Y = J[measured] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float64)
    Y_med = float(np.nanmedian(Y))
    sRGB = J * (0.18 / Y_med)

    # # draft
    # common_whites = np.nanpercentile(J, 99.5,  axis=(0, 1))
    # sRGB = J / np.nanmean(common_whites)

    sRGB = np.clip(sRGB, 0., 1.)

    # sRGB encoding (IEC 61966-2-1) of a linear image
    sRGB = np.where(
        sRGB <= 0.0031308,
        12.92 * sRGB,
        1.055 * np.power(sRGB, 1. / 2.4) - 0.055
    )

    # ---------------------------------------------------------------------------------------------------------------- #
    #                                        Not part of Sea-Thru
    # ---------------------------------------------------------------------------------------------------------------- #

    # sharpening by a constant 3x3 kernel
    #   K = delta + s * Laplacian
    if config.sharpen_scale is not None and config.sharpen_scale > 0.:
        K = np.zeros((3, 3), dtype=np.float32)
        K[1, 1] = 1.
        K += np.float32(config.sharpen_scale) * np.array([[0., -1., 0.], [-1., 4., -1.], [0., -1., 0.]], np.float32)
        Y = cv2.filter2D(sRGB.astype(np.float32), ddepth=-1, kernel=K, borderType=cv2.BORDER_REFLECT_101)
        # a pixel whose 3x3 neighborhood reaches a pixel not shown keeps its value: no black ring, no halo
        near = cv2.dilate((~usable).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        sRGB = np.where(near[..., None], sRGB, np.clip(Y, 0., 1.).astype(np.float64))

    # not recovered: fill with black
    sRGB = np.where(usable[..., None], sRGB, 0.)

    # [0., 1.] to [0, 65535] 16-bit preserves more quantization
    return np.round(sRGB * 65535.).astype(np.uint16)


def __blend(*args):
    """ Invalid-range pixels recovered by the fitted model, at the range of their nearest valid pixel """

    J: ND64
    srcRGB: ND64
    Z2d: ND64
    tau_B: ND64
    tau_D: ND64
    Bc_hat: Func_Z_Tau
    betaD_hat: Func_Z_Tau
    J, srcRGB, Z2d, tau_B, tau_D, Bc_hat, betaD_hat = args

    invalid = ~np.isfinite(Z2d)
    if not invalid.any():
        return J

    # nearest valid pixel of every pixel
    _, (iy, ix) = distance_transform_edt(invalid, return_indices=True)
    z = np.repeat(Z2d[iy, ix][:, :, None], 3, axis=2)
    D = np.maximum(srcRGB - Bc_hat(z, tau_B.T), 0.)
    J = D * np.exp(betaD_hat(z, tau_D.T) * z)
    return np.where(invalid[:, :, None], J, J)


# -------------------------------------------------------------------------------------------------------------------- #
# Helpers //////////////////////////////////////////////////////////////////////////////////////////////////////////// #
# -------------------------------------------------------------------------------------------------------------------- #

def __inputs_validation(I_c: ND64, Z: ND64, config: Config) -> None:
    """ Raise for inputs SeaThru cannot use: matching shapes, Z > 0. and finite, RGB finite in  """

    if I_c.ndim != 3 or I_c.shape[2] != 3:
        raise Exception("input image must be linear RGB, (H, W, 3)")

    if I_c.shape[:2] != Z.shape:
        raise Exception("input image and depth image must have the same shape")

    valid = np.isfinite(Z) & (Z > 0.)

    if not np.any(valid):
        raise Exception("all 2D values on depth image found to be invalid")

    if not np.all(np.isfinite(I_c)):
        raise Exception("some inf values found in RGB image")

    if config.verbose:
        n_valid_pixels = np.sum(np.isfinite(Z) & (Z > 0.))
        HW = Z.shape[0] * Z.shape[1]
        print(
            f"{'+' * 80}\n"
            f"INPUT STATUS\n"
            f"{'-' * 80}\n"
            f"RGBD {I_c.shape}\n"
            f"usable pixels: {float(n_valid_pixels / HW):.2%}, {n_valid_pixels}/{HW}\n"
            f"Z: "
            f"bounds = ({float(np.nanmin(Z)):.2f}, {float(np.nanmax(Z)):.2f}) [meters], "
            f"mean = {float(np.nanmean(Z)):.2f} [meters], "
            f"std = {float(np.nanstd(Z)):.2f}\n"
            f"{'+' * 80}"
        )
        if not np.all(valid):
            print(f"\n(!) WARNING: range image 'Z': {int((~valid).sum())} invalid pixels, those will be ignored\n")


def __verbose_fitted_backscatter(tau_B: NDArray, residual_out: bool, residual_status: str):
    print(
        f"{'+' * 80}\nBackscatter Coefficients Status\n{'-' * 80}\n"
        f"Residual out: {residual_out}\n"
        f"{residual_status}"
    )

    if residual_out:
        print(f"B_c(z; tau_B) = B_inf * (1 - exp(-beta_B * z))")
    else:
        print(f"B_c(z; tau_B) = B_inf * (1 - exp(-beta_B * z)) + J' * exp(-beta_D' * z)")

    for ic, ch in enumerate(['R', 'G', 'B']):
        vl, bB, J_, bD_ = tau_B[ic]
        if residual_out:
            print(f"\tB_{ch} (z ; tau_{ch}) = {vl:.3f} * (1 - exp(-1. * {bB:.3f} z))")
        else:
            print(
                f"\tB_{ch} (z ; tau_{ch}) = {vl:.3f} * (1 - exp(-1. * {bB:.3f} z)) "
                f"+ {J_:.10f} * exp(-1. * {bD_:.3f} z)"
            )

    print('+' * 80)


def __verbose_fitted_attenuation(tau_D: NDArray):
    print(
        f"Attenuation Coefficients Estimation\n{'-' * 80}\n"
        f"beta_D(z; tau_D) = a * exp(b * z) + c * exp(d * z)"
    )
    for ic, ch in enumerate(['R', 'G', 'B']):
        a, b, c, d = tau_D[ic]
        print(f"\tbeta_{ch}_D (z ; tau_{ch}) = {a:.3f} * exp({b:.3f} * z) + {c:.3f} * exp({d:.3f} * z)")

    print('+' * 80)


def __graphic_diagnose(*args) -> None:
    """
    Plot the fitted B_c(z) and beta_D(z) over their data, Omega on the image and the range map, and E_c.
    The curves are drawn with the callables returned by the fitting methods, so they show exactly what is used.
    """

    J: ND64
    srcRGB: ND64
    tau_B: ND64
    residual_out: bool
    tau_D: ND64
    Z2d: ND64
    zs_omega: ND64
    ic_omega: ND64
    omega_mask: Mask
    E3d: ND64
    Bc_hat: Func_Z_Tau
    betaD_hat: Func_Z_Tau
    config: Config
    J, srcRGB, tau_B, residual_out, tau_D, Z2d, zs_omega, ic_omega, omega_mask, E3d, Bc_hat, betaD_hat, config = args

    rng = np.random.default_rng(config.seed)
    valid = np.isfinite(Z2d) & (Z2d > 0.)

    if not np.any(valid):
        raise ValueError("graphic diagnose: no pixel with a valid range")

    zs_u = np.unique(Z2d[valid], sorted=True)  # sorted unique valid ranges, for the curves
    zs_min, zs_max = zs_u[0], zs_u[-1]
    zs_full = np.linspace(np.floor(zs_min * .85), np.ceil(zs_max * 1.15), 5_000)

    def to_display(X):
        # linear RGB -> displayable: common scale for all channels, gamma, no nans
        X = np.where(valid[:, :, None] & np.isfinite(X), X, 0.).clip(0., None)
        scale = np.percentile(X[valid], 99.5) if np.any(X[valid] > 0.) else 1.
        return np.clip(X / max(scale, 1e-12), 0., 1.) ** (1. / 2.2)

    fig, axs = plt.subplots(3, 2, figsize=(10, 10), gridspec_kw={"height_ratios": [1., 1., 1.]})

    beta_top = 0.

    ax_B, ax_D = axs[0, 0], axs[0, 1]
    names = ("R", "G", "B")
    for ci, color in enumerate(("tab:red", "tab:green", "tab:blue")):

        # B_c(z): the backscatter that is subtracted, B_c_hat(z; tau_B[c]), over the Omega points
        vl, bB, J_, bD_ = tau_B[ci]
        label_B = (
            rf"$\hat{{B}}_{names[ci]}(z) = {vl:.3f}\,(1 - e^{{{-bB:.3f}\,z}})"
            rf" + {J_:.3f}\,e^{{{-bD_:.3f}\,z}}$"
        )
        if residual_out:
            label_B = rf"$\hat{{B}}_{names[ci]}(z) = {vl:.3f}\,(1 - e^{{{-bB:.3f}\,z}})$"
        ax_B.plot(zs_u, Bc_hat(zs_u, tau_B[ci]), color=color, lw=1, label=label_B, zorder=10)
        ax_B.plot(zs_full, Bc_hat(zs_full, tau_B[ci]), color=color, lw=1, alpha=0.35, zorder=3)
        if len(zs_omega):
            ax_B.scatter(zs_omega, ic_omega[:, ci], s=1, color=color, alpha=0.1, linewidths=0, zorder=2)

        # beta_D(z): the attenuation that is applied, beta_D_hat(z; tau_D[c]), over the coarse estimate -ln(E)/z
        a, b, c, d = tau_D[ci]
        label_D = rf"$\hat{{\beta}}^D_{names[ci]}(z) = {a:.3f}\,e^{{{b:.3f}\,z}} {c:+.3f}\,e^{{{d:.3f}\,z}}$"
        ax_D.plot(zs_u, betaD_hat(zs_u, tau_D[ci]), color=color, lw=1, label=label_D, zorder=10)
        ax_D.plot(zs_full, betaD_hat(zs_full, tau_D[ci]), color=color, lw=1, alpha=0.25, zorder=3)

        e, z = E3d[..., ci].ravel(), Z2d.ravel()
        usable = np.flatnonzero(valid.ravel() & np.isfinite(e) & (e > 0.) & (e < 1.))
        if usable.size:
            usable = rng.choice(usable, size=max(1, usable.size // 100), replace=False)  # 1 % of the pixels
            beta_D = -1. * np.log(e[usable]) / z[usable]
            ax_D.scatter(z[usable], beta_D, s=1, color=color, alpha=0.1, linewidths=0, zorder=3)
            beta_top = max(beta_top, np.percentile(beta_D, 99))

    Bc_title = r"$\hat{B}_c(z;\, \tau_B)$ Residual out" if residual_out else \
        r"$\hat{B}_c(z;\, \tau_B)$ Residual included"
    ax_B.set(
        title=Bc_title,
        xlabel=r"$z$ [m]",
        ylabel=r"$\hat{B}_c$"
    )
    ax_D.set(
        title=r"$\hat{\beta}_c^D(z;\, \tau_D)$",
        xlabel=r"$z$ [m]",
        ylabel=r"$\hat{\beta}_c^D$ [m$^{-1}$]"
    )

    if np.isfinite(beta_top) and beta_top > 0.:
        ax_D.set_ylim(0., 1.15 * beta_top)
    ax_B.set_xlim(0, zs_max * 1.15)
    ax_D.set_xlim(0, zs_max * 1.15)
    for ax in (ax_B, ax_D):
        ax.axvline(x=zs_min, color="black", linestyle="--", linewidth=1., alpha=0.85, zorder=2)
        ax.axvline(x=zs_max, color="black", linestyle="--", linewidth=1., alpha=0.85, zorder=2)
        ax.grid(alpha=0.75)

    ax_B.legend(fontsize="x-small", loc="best")
    ax_D.legend(fontsize="x-small", loc="best")

    ax_scene_omega, ax_depth_omega = axs[1, 0], axs[1, 1]
    rs, cs = np.nonzero(omega_mask)
    ax_scene_omega.imshow(to_display(srcRGB))
    ax_scene_omega.set_title(f"|omega| = {rs.size}")
    ax_scene_omega.scatter(cs, rs, s=1, c="magenta", marker="s", linewidths=0, alpha=0.65)
    ax_scene_omega.axis("off")

    Zv = np.where(valid, Z2d, np.nan)
    color_map = plt.get_cmap("managua").copy()
    color_map.set_bad("black")
    im = ax_depth_omega.imshow(Zv, cmap=color_map, norm=PowerNorm(gamma=0.5, vmin=zs_min, vmax=zs_max), aspect="auto")
    ax_depth_omega.set_title(f"Range Map [{zs_min:.1f}, {zs_max:.1f}] meter")
    ax_depth_omega.axis("off")
    fig.colorbar(im, ax=ax_depth_omega, label="z[m]", spacing="uniform")

    ax_E = axs[2, 0]
    ax_E.imshow(to_display(E3d))
    ax_E.set_title(
        r"Local illuminant $\hat{E}_c(z_i)$" +
        f" [{float(np.nanmin(E3d)):.2f}, {float(np.nanmax(E3d)):.2f}]"
    )
    ax_E.axis("off")

    ax_E_int = axs[2, 1]
    E_mag = np.linalg.norm(E3d, axis=2)
    im_E_int = ax_E_int.imshow(
        E_mag, cmap="magma", vmin=np.nanpercentile(E_mag, 1.), vmax=np.nanpercentile(E_mag, 99.),
        aspect="auto"
    )
    fig.colorbar(im_E_int, ax=ax_E_int, label=r"$\|\hat{E_c(z_i)}\|$", spacing="uniform")
    ax_E_int.set_title(r"Local illuminant intensity $\|\hat{E}_c(z_i)\|$")
    ax_E_int.axis("off")

    plt.tight_layout()
    plt.show()


def __data_status(data: NDArray) -> None:
    # data shape: (H,W,3), (H,W), or (N,)

    import pandas as pd

    counts = {
        "== 0": int(np.sum(data == 0.)),
        "< 0": int(np.sum(np.isfinite(data) & (data < 0.))),
        "> 1": int(np.sum(np.isfinite(data) & (data > 1.))),
        "+inf": int(np.sum(np.isposinf(data))),
        "-inf": int(np.sum(np.isneginf(data))),
        "nan": int(np.sum(np.isnan(data))),
    }

    finite = data[np.isfinite(data)]
    finite_min = float(finite.min()) if finite.size else float("nan")
    finite_max = float(finite.max()) if finite.size else float("nan")

    total = data.size

    df = pd.DataFrame.from_dict(counts, orient="index", columns=["Count"])
    df["Percentage"] = 100. * df["Count"] / total

    print('~' * 80)
    print(f"shape = {data.shape}")
    print(f"finite min : {finite_min:.3f}")
    print(f"finite max : {finite_max:.3f}")
    print(df.to_string(formatters={"Percentage": "{:.2f}%".format}))
    print('~' * 80)
