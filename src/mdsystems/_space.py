"""Space: the pore centre and the radial density profile around the pore axis (ADR 0003)."""

from dataclasses import dataclass

import numpy as np
from MDAnalysis import AtomGroup
from MDAnalysis.lib.distances import distance_array
from MDAnalysis.lib.mdamath import triclinic_vectors
from pint import Quantity

from ._simulation import Simulation, _frameworks
from ._sites import Sites
from ._units import ANGSTROM, magnitude, quantity, ureg

_BIN_WIDTH = 0.1 * ureg.angstrom


@dataclass(frozen=True)
class RadialDensityProfile:
    """A radial density profile, histogrammed over distance from the pore axis.

    Attributes
    ----------
    r
        Histogram bin centres, as lengths in Å.
    counts
        Atoms counted in each histogram bin, summed over frames.
    density
        Number density in each histogram bin, averaged over frames, in 1/Å³.
    """

    r: Quantity
    counts: np.ndarray
    density: Quantity


# Below this, the wall's mean phase is noise: it has no single hole to point away from
_MIN_AMPLITUDE = 1e-3


def pore_centre(
    sim: Simulation,
    *,
    wall: AtomGroup | None = None,
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
) -> Quantity:
    r"""Find where the pore axis crosses the xy plane in each frame.

    The pore axis is always z. The centre is found from the wall's mean
    position taken over periodic images, which lies in the middle of the
    solid, half a box away from the pore. It works for any position of the
    pore in the box, for a wall that drifts across box faces, for triclinic
    boxes, and in any wrapping state.

    Parameters
    ----------
    sim
        The simulation.
    wall
        Atoms of the pore wall. Defaults to the simulation's frameworks.
    start, stop, step
        Frames to find the centre in. Defaults to every frame.

    Returns
    -------
    Quantity
        The centre's x and y in each frame, shape ``(M, 2)``, in Å. It lies
        inside the box cell spanned by the box vectors $\mathbf{a}$ and
        $\mathbf{b}$.

    Raises
    ------
    ValueError
        If the wall has no atoms, as in an unconfined system, if the box's third
        vector is not along z, or if the wall has no single hole to locate, such
        as a wall with two identical pores.

    Notes
    -----
    In each frame, with box vectors $\mathbf{a}$ and $\mathbf{b}$ in the xy
    plane and $\mathbf{c}$ along z,

    $$
    \mathbf{x}_\text{c} = \left( \frac{\phi_a}{2\pi} + \frac{1}{2} \right) \mathbf{a}
        + \left( \frac{\phi_b}{2\pi} + \frac{1}{2} \right) \mathbf{b},
    \qquad
    A_\alpha e^{i \phi_\alpha} = \frac{1}{N} \sum_{j=1}^{N} e^{2\pi i \, s_{j\alpha}},
    \quad \alpha \in \{a, b\},
    $$

    reduced into $[0, 1)$ along each of $\mathbf{a}$ and $\mathbf{b}$, where:

    - $N$ is the number of wall atoms;
    - $s_{ja}$ and $s_{jb}$ are the fractional coordinates of wall atom $j$
      along $\mathbf{a}$ and $\mathbf{b}$, from
      $(x_j, y_j) = s_{ja} \mathbf{a} + s_{jb} \mathbf{b}$;
    - $\phi_\alpha$ is the circular mean of the $s_{j\alpha}$ as an angle, and
      $A_\alpha \in [0, 1]$ is how concentrated they are;
    - $\mathbf{x}_\text{c}$ is the pore centre.

    A wall filling the box apart from a hole has density $1 - h(\mathbf{x})$,
    where $h$ is the hole, so its first Fourier component is minus the hole's
    and its phase sits exactly $\pi$ from the hole's: hence the half box. A
    plain mean of the wrapped wall would instead give the middle of the box,
    wherever the pore is. If $A_a$ or $A_b$ falls below $10^{-3}$ the phase
    is undefined and the frame is refused.
    """
    group = sim.frameworks if wall is None else wall
    trajectory = group.universe.trajectory
    first, last, stride = slice(start, stop, step).indices(trajectory.n_frames)
    centres = [
        _centre(group.positions, ts.dimensions) for ts in trajectory[first:last:stride]
    ]
    return quantity(np.array(centres).reshape(-1, 2), ANGSTROM)


def _centre(wall: np.ndarray, dimensions: np.ndarray) -> np.ndarray:
    """Pore centre (x, y) in Å for one frame's wall positions."""
    if len(wall) == 0:
        msg = (
            "The wall has no atoms: pass wall=, or open a simulation with a framework."
        )
        raise ValueError(msg)
    plane = _plane(dimensions)
    fractional = wall[:, :2] @ np.linalg.inv(plane)
    mean = np.exp(2j * np.pi * fractional).mean(axis=0)
    if np.abs(mean).min() < _MIN_AMPLITUDE:
        msg = (
            "The wall's periodic mean is undefined in this frame: it has no single "
            "hole, as with two identical pores, so the pore centre cannot be found."
        )
        raise ValueError(msg)
    hole = (np.angle(mean) / (2 * np.pi) + 0.5) % 1.0
    return hole @ plane


def _plane(dimensions: np.ndarray) -> np.ndarray:
    """Rows are the box vectors a and b in the xy plane; c must lie along z."""
    alpha, beta = dimensions[3:5]
    if not (np.isclose(alpha, 90.0) and np.isclose(beta, 90.0)):
        msg = (
            f"The box angles alpha = {alpha:.1f}° and beta = {beta:.1f}° tilt its third "
            "vector away from z, but the pore axis is always z."
        )
        raise ValueError(msg)
    vectors = triclinic_vectors(dimensions).astype(np.float64)
    return vectors[:2, :2]


def radial_density(
    group: AtomGroup | Sites,
    *,
    wall: AtomGroup | None = None,
    r_max: Quantity | None = None,
    bin_width: Quantity = _BIN_WIDTH,
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
) -> RadialDensityProfile:
    r"""Compute the number density of ``group`` against distance from the pore axis.

    Distances are measured in the xy plane from each frame's pore centre (see
    [](`~mdsystems.pore_centre`)), over periodic images, so any wrapping state
    works. A uniform liquid gives a flat profile.

    Parameters
    ----------
    group
        The atoms to count, or [](`~mdsystems.Sites`) such as centres of mass.
    wall
        Atoms of the pore wall, which place the pore centre. Defaults to the
        frameworks of ``group``'s universe.
    r_max
        Largest distance from the pore axis, a length. Defaults to, and may not
        exceed, the radius of the largest circle inside the first frame's box
        in the xy plane.
    bin_width
        Width of each histogram bin, a length.
    start, stop, step
        Frames to average over. Defaults to every frame.

    Returns
    -------
    RadialDensityProfile
        The profile, with bin centres in Å and densities in 1/Å³.

    Raises
    ------
    ValueError
        If the pore centre cannot be found, as in an unconfined system, or if
        ``r_max`` is too large.

    Notes
    -----
    Histogram bin $k$ covers $r_{k-1} \le r < r_k$, and

    $$
    \rho(\bar r_k) = \frac{1}{M} \sum_t \frac{N_k(t)}{\pi \left( r_k^2 - r_{k-1}^2 \right) L_z(t)},
    \qquad
    N_k(t) = \sum_{i} \mathbf{1}\!\left[ r_{k-1} \le \lVert \mathbf{x}_i(t) - \mathbf{x}_\text{c}(t) \rVert < r_k \right],
    $$

    where:

    - $r_k = k \, \Delta r$ for $k = 0, \dots, K$, with $\Delta r$ the ``bin_width``
      and $K = \lfloor r_\text{max} / \Delta r \rfloor$;
    - $\bar r_k = (r_{k-1} + r_k) / 2$ is the bin centre, returned as ``r``;
    - $t$ runs over the $M$ frames chosen by ``start``, ``stop`` and ``step``;
    - $i$ runs over the atoms of ``group``;
    - $\mathbf{x}_i(t)$ is atom $i$'s position in the xy plane, and
      $\lVert \cdot \rVert$ the minimum-image distance in that plane;
    - $\mathbf{x}_\text{c}(t)$ is the pore centre;
    - $L_z(t)$ is the box height, so the denominator is the volume of the
      cylindrical shell for bin $k$;
    - $\sum_t N_k(t)$ is returned as ``counts`` and $\rho(\bar r_k)$ as ``density``.

    $r_\text{max}$ may not exceed $\tfrac{1}{2} \min(h_a, h_b)$, with
    $h_a = S / \lvert \mathbf{b} \rvert$ and $h_b = S / \lvert \mathbf{a} \rvert$
    the distances between opposite box faces in the xy plane, $\mathbf{a}$ and
    $\mathbf{b}$ the box vectors in that plane and $S$ the area they span.
    Beyond it, the minimum-image distance from the centre misses atoms.
    """
    walls = _frameworks(group.universe) if wall is None else wall
    trajectory = group.universe.trajectory
    first, last, stride = slice(start, stop, step).indices(trajectory.n_frames)

    trajectory[first]
    edges = _edges(group.dimensions, r_max, bin_width)
    shell_areas = np.pi * np.diff(edges**2)

    counts = np.zeros(len(edges) - 1, dtype=np.int64)
    density = np.zeros(len(edges) - 1)
    n_frames = 0
    for ts in trajectory[first:last:stride]:
        centre = _centre(walls.positions, ts.dimensions)
        frame_counts = np.histogram(
            _axial_distances(group.positions, centre, ts.dimensions), bins=edges
        )[0]
        counts += frame_counts
        density += frame_counts / (shell_areas * ts.dimensions[2])
        n_frames += 1

    return RadialDensityProfile(
        r=quantity((edges[:-1] + edges[1:]) / 2, ANGSTROM),
        counts=counts,
        density=quantity(density / n_frames, ANGSTROM**-3),
    )


def _axial_distances(
    positions: np.ndarray, centre: np.ndarray, dimensions: np.ndarray
) -> np.ndarray:
    """Minimum-image distances in the xy plane from the pore centre, in Å."""
    flat = np.zeros_like(positions, dtype=np.float32)
    flat[:, :2] = positions[:, :2]
    origin = np.zeros((1, 3), dtype=np.float32)
    origin[0, :2] = centre
    return distance_array(origin, flat, box=dimensions)[0]


def _edges(
    dimensions: np.ndarray, r_max: Quantity | None, bin_width: Quantity
) -> np.ndarray:
    """Histogram bin edges from 0 to ``r_max`` in Å, which minimum image must allow."""
    width = magnitude(bin_width, ANGSTROM, "bin_width")
    limit = _inscribed_circle(dimensions)
    largest = limit if r_max is None else magnitude(r_max, ANGSTROM, "r_max")
    if largest > limit:
        msg = (
            f"r_max = {largest:.2f} Å exceeds {limit:.2f} Å, the radius of the largest "
            "circle inside the box in the xy plane; minimum-image distances from the "
            "pore centre undercount beyond it."
        )
        raise ValueError(msg)

    n_bins = int(largest / width)
    return np.linspace(0.0, n_bins * width, n_bins + 1)


def _inscribed_circle(dimensions: np.ndarray) -> float:
    """Radius of the largest circle inside the box's cell in the xy plane."""
    a, b = _plane(dimensions)
    area = abs(a[0] * b[1] - a[1] * b[0])
    return float(min(area / np.linalg.norm(a), area / np.linalg.norm(b)) / 2)
