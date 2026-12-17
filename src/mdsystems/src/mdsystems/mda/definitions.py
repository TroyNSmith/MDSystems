"""Mathematical functions for analysis."""

import MDAnalysis.analysis.distances as mad_dist
import numpy as np
from MDAnalysis import AtomGroup
from scipy.special import jn, legendre

from ..types import Axis
from ..utils import extract_axis


def msd(start: np.ndarray, positions: np.ndarray, axis: Axis = Axis.ALL) -> np.ndarray:
    """
    Compute mean squared displacement between start and positions.

    Parameters
    ----------
    start : np.ndarray
        Starting coordinates of shape (n_atoms, 3).
    positions : np.ndarray
        Lag coordinates of shape (n_lags, n_atoms, 3).
    axis : Axis, default Axis.ALL
        Spatial axis or axes to consider.

    Returns
    -------
    np.ndarray
        Mean squared displacement profile of shape (n_lags,).
    """
    vec = positions - start
    sliced_vec, _ = extract_axis(vec, axis)

    return (sliced_vec**2).sum(axis=-1).mean(axis=1)


def isf(
    start: np.ndarray,
    positions: np.ndarray,
    *,
    q: float,
    axis: Axis = Axis.ALL,
    per_atom: bool = False,
) -> np.ndarray:
    """
    Compute incoherent scattering function between start and positions.

    Parameters
    ----------
    start : np.ndarray
        Starting coordinates of shape (n_atoms, 3).
    positions : np.ndarray
        Lag coordinates of shape (n_lags, n_atoms, 3).
    q : float
        Magnitude of the scattering vector.
    axis : Axis, default Axis.ALL
        Spatial axis or axes to consider.
    per_atom : bool, optional
        If True, return ISF per atom.

    Returns
    -------
    np.ndarray
        Incoherent intermediate scattering values of shape (n_lags,).
    """
    vec = positions - start
    sliced_vec, dim = extract_axis(vec, axis)

    if dim == 1:
        delta_r = np.abs(np.squeeze(sliced_vec, axis=-1))
    else:
        delta_r = np.linalg.norm(sliced_vec, axis=2)

    if axis is Axis.ALL:
        isf_vals = np.sinc(delta_r * q / np.pi)

    elif axis in (Axis.XY, Axis.XZ, Axis.YZ):
        isf_vals = np.real(jn(0, delta_r * q))

    else:
        isf_vals = np.cos(q * delta_r)

    if per_atom:
        return isf_vals

    return isf_vals.mean(axis=1)


def van_hove_self(
    start: np.ndarray, positions: np.ndarray, *, bins: np.ndarray, axis: Axis = Axis.ALL
) -> np.ndarray:
    """
    Compute translational self part of the Van Hove autocorrelation function.

    Parameters
    ----------
    start : np.ndarray
        Starting coordinates of shape (n_atoms, 3).
    positions : np.ndarray
        Lag coordinates of shape (n_lags, n_atoms, 3).
    bins : np.ndarray
        Edges of the spatial histogram bins.
    axis : Axis, default Axis.ALL
        Spatial axis or axes to consider.

    Returns
    -------
    np.ndarray
        Normalized Van Hove distribution profiles of shape (n_lags, n_bins).
    """
    vec = positions - start
    sliced_vec, dim = extract_axis(vec, axis)

    if dim == 1:
        delta_r = np.abs(np.squeeze(sliced_vec, axis=-1))
    else:
        delta_r = np.linalg.norm(sliced_vec, axis=2)

    n_lags, n_atoms, _ = positions.shape
    n_bins = len(bins) - 1
    bin_widths = bins[1:] - bins[:-1]

    distributions = np.empty((n_lags, n_bins), dtype=float)
    for i in range(n_lags):
        hist, _ = np.histogram(delta_r[i], bins=bins, range=(bins[0], bins[-1]))
        distributions[i] = hist / (bin_widths * n_atoms)

    return distributions


def non_gaussian_parameter(
    start: np.ndarray, positions: np.ndarray, axis: Axis = Axis.ALL
) -> np.ndarray:
    """
    Calculate the non-Gaussian parameter alpha_2 across multiple lag times.

    Parameters
    ----------
    start : np.ndarray
        Starting coordinates of shape (n_atoms, 3).
    positions : np.ndarray
        Lag coordinates of shape (n_lags, n_atoms, 3).
    axis : Axis, default Axis.ALL
        Spatial axis or axes to consider.

    Returns
    -------
    np.ndarray
        Non-Gaussian parameter across lag steps of shape (n_lags,).
    """
    vec = positions - start
    sliced_vec, dim = extract_axis(vec, axis)

    r = (sliced_vec**2).sum(axis=-1)

    mean_r4 = np.mean(r**2, axis=1)
    mean_r2 = np.mean(r, axis=1)

    return (mean_r4 / ((1 + 2 / dim) * (mean_r2**2))) - 1


def rotational_autocorrelation(
    start: np.ndarray, positions: np.ndarray, *, order: int = 1
) -> np.ndarray:
    """
    Compute the rotational autocorrelation function between start and positions.

    Parameters
    ----------
    start : np.ndarray
        Starting vector orientations of shape (n_atoms, 3).
    positions : np.ndarray
        Lag vector orientations of shape (n_lags, n_atoms, 3).
    order : int, default 1
        Order of the Legendre polynomial to use for the correlation.

    Returns
    -------
    np.ndarray
        Rotational autocorrelation function values of shape (n_lags,).
    """
    eps = 1e-8

    u_start = start / (np.linalg.norm(start, axis=1, keepdims=True) + eps)
    u_positions = positions / (np.linalg.norm(positions, axis=2, keepdims=True) + eps)

    cos_theta = np.einsum("ac,tac->ta", u_start, u_positions)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    P_l = legendre(order)

    return np.mean(P_l(cos_theta), axis=1)


def angle_distribution(
    vectors_start: np.ndarray, vectors_positions: np.ndarray, bins: np.ndarray
) -> np.ndarray:
    """
    Compute the normalized angular displacement distribution over multiple lag times.

    Parameters
    ----------
    vectors_start : np.ndarray
        Starting displacement vectors of shape (n_vectors, 3).
    vectors_positions : np.ndarray
        Subsequent lag displacement vectors of shape (n_lags, n_vectors, 3).
    bins : np.ndarray
        Edges of the distribution histogram bins.

    Returns
    -------
    np.ndarray
        Normalized angular distributions of shape (n_lags, n_bins).
    """
    eps = 1e-8

    u_start = vectors_start / (
        np.linalg.norm(vectors_start, axis=1, keepdims=True) + eps
    )
    u_start = u_start[np.newaxis, ...]

    u_end = vectors_positions / (
        np.linalg.norm(vectors_positions, axis=2, keepdims=True) + eps
    )

    cos_theta = (u_start * u_end).sum(axis=-1)
    cos_theta = np.clip(cos_theta, -1.0, 1.0)

    n_lags, n_vectors, _ = vectors_positions.shape
    n_bins = len(bins) - 1
    angles_deg = np.degrees(np.arccos(cos_theta))

    distributions = np.empty((n_lags, n_bins), dtype=float)
    for i in range(n_lags):
        histogram, _ = np.histogram(angles_deg[i], bins=bins)
        distributions[i] = histogram / n_vectors

    return distributions


def radius_of_gyration(
    start: np.ndarray,
    positions: np.ndarray,
    com_trajectory: np.ndarray,
    masses: np.ndarray | None = None,
) -> np.ndarray:
    """
    Compute the Radius of Gyration over multiple lag frames using
    pre-calculated Center of Mass coordinates.

    Parameters
    ----------
    start
        Array of starting coordinates shape (n_atoms, 3). (Unused interface wrapper).
    positions
        Subsequent lag frame coordinates of shape (n_lags, n_atoms, 3).
    com_trajectory : np.ndarray
        Pre-calculated Center of Mass coordinates for each lag step of shape (n_lags, 3).
    masses : np.ndarray, optional
        Mass weights of target selections of shape (n_atoms,).

    Returns
    -------
    np.ndarray
        Radius of gyration values across lag steps of shape (n_lags,).
    """
    centers = com_trajectory[:, np.newaxis, :]
    sq_distances = np.sum((positions - centers) ** 2, axis=2)

    if masses is not None:
        return np.sqrt(np.sum(sq_distances * masses, axis=1) / np.sum(masses))

    return np.sqrt(np.mean(sq_distances, axis=1))


def spatial_density(
    coords: np.ndarray, *, bins: np.ndarray, axis: Axis = Axis.XY
) -> np.ndarray:
    """Compute the radial probability density profile for a coordinate subset."""
    n_atoms = len(coords)
    if n_atoms == 0:
        return np.zeros(len(bins) - 1)

    coords, _ = extract_axis(coords, axis)

    radial_distances = np.linalg.norm(coords, axis=1)
    hist, _ = np.histogram(radial_distances, bins=bins, range=(bins[0], bins[-1]))

    bin_widths = bins[1:] - bins[:-1]
    return (hist / bin_widths) / n_atoms


def radial_distribution_pure(
    coords1: np.ndarray,
    coords2: np.ndarray,
    *,
    bins: np.ndarray,
    box: np.ndarray,
    exclude_same: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Stateless frame-by-frame calculation of pair distances.

    Parameters
    ----------
    coords1, coords2 : np.ndarray
        Coordinates of groups scaled to NM. Shape: (N, 3)
    bins : np.ndarray
        Histogram bin edges in NM.
    box : np.ndarray
        Simulation box dimensions for PBC wrapping [X, Y, Z, alpha, beta, gamma] in NM.
    """
    n1, n2 = len(coords1), len(coords2)
    if n1 == 0 or n2 == 0:
        return np.zeros(len(bins) - 1), np.zeros(len(bins) - 1)

    # Compute minimal-image distance matrix honoring PBC boundaries
    dist_matrix = mad_dist.distance_array(coords1, coords2, box=box)

    if exclude_same:
        # Zero-out self interactions if tracking identical selections
        np.fill_diagonal(dist_matrix, np.inf)

    counts, _ = np.histogram(dist_matrix, bins=bins, range=(bins[0], bins[-1]))

    # Calculate ideal gas spherical shell volumes for proper g(r) normalization
    shell_volumes = (4.0 / 3.0) * np.pi * (bins[1:] ** 3 - bins[:-1] ** 3)

    return counts, shell_volumes
