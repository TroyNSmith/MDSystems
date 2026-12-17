"""Space: the pore centre, the origin for distances from the pore axis (ADR 0003)."""

import numpy as np
from MDAnalysis import AtomGroup
from MDAnalysis.lib.mdamath import triclinic_vectors
from pint import Quantity

from ._simulation import Simulation
from ._units import ANGSTROM, quantity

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
        If the box's third vector is not along z, or if the wall has no single
        hole to locate, such as a wall with two identical pores.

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
    if group.n_atoms == 0:
        msg = (
            "The wall has no atoms: pass wall=, or open a simulation with a framework."
        )
        raise ValueError(msg)

    trajectory = group.universe.trajectory
    first, last, stride = slice(start, stop, step).indices(trajectory.n_frames)
    centres = [
        _centre(group.positions, ts.dimensions) for ts in trajectory[first:last:stride]
    ]
    return quantity(np.array(centres).reshape(-1, 2), ANGSTROM)


def _centre(wall: np.ndarray, dimensions: np.ndarray) -> np.ndarray:
    """Pore centre (x, y) in Å for one frame's wall positions."""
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
