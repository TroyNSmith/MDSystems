import numpy as np
from .types import Axis

from collections.abc import Iterator

from MDAnalysis import AtomGroup


def histogram(data, bins):
    """Compute the histogram of the given data. Uses numpy.bincount function, if possible."""
    dbins = np.diff(bins)
    dx = dbins.mean()
    if bins.min() == 0 and dbins.std() < 1e-6:
        hist = np.bincount((data // dx).astype(int), minlength=len(dbins))[: len(dbins)]
    else:
        hist = np.histogram(data, bins=bins)[0]

    return hist, runningmean(bins, 2)


def runningmean(data, nav):
    """
    Compute the running mean of a 1-dimenional array.

    Args:
        data: Input data of shape (N, )
        nav: Number of points over which the data will be averaged

    Returns:
        Array of shape (N-(nav-1), )
    """
    return np.convolve(data, np.ones((nav,)) / nav, mode="valid")


class replace_with_com:
    """Replace special atom `COM` in each residue with COM of the residue.

    https://gist.github.com/orbeckst/b611626e7640f399580e233195c6429c"""

    def __init__(self, ag_res: AtomGroup, ag_com: AtomGroup):
        self.ag_res = ag_res
        self.ag_com = ag_com

        assert self.get_com().shape == self.ag_com.positions.shape

    def get_com(self):
        return self.ag_res.center_of_mass(unwrap=True, compound="residues")

    def __call__(self, ts):
        self.ag_com.positions = self.get_com()
        return ts


class replace_with_displacement:
    """MDAnalysis transformation that replaces the positions of `ag_target`
    with the displacement vectors (ag2 - ag1) for every residue.
    """

    def __init__(self, ag1, ag2, ag_target):
        self.ag1 = ag1
        self.ag2 = ag2
        self.ag_target = ag_target

        assert len(self.ag1) == len(self.ag2) == len(self.ag_target), (
            "AtomGroups must have the exact same number of atoms!"
        )

    def __call__(self, ts):
        self.ag_target.positions = self.ag2.positions - self.ag1.positions
        return ts


def extract_axis(vec: np.ndarray, axis: Axis) -> tuple[np.ndarray, int]:
    """Internal helper to slice displacement vectors and track dimensionality.

    Parameters
    ----------
    vec
        Input array of shape (N, 3) containing displacement vectors.
    axis
        Axis enum value specifying which spatial axes to extract.

    Returns
    -------
    sliced_vec
        Array of shape (N, D) where D is the number of dimensions corresponding to the selected axis.
    dimensions
        Integer representing the number of dimensions in the sliced vector (1 for X/Y/Z, 2 for XY/XZ/YZ, 3 for ALL).
    """
    axis_mapping = {
        Axis.ALL: (slice(None), 3),
        Axis.XY: ([0, 1], 2),
        Axis.XZ: ([0, 2], 2),
        Axis.YZ: ([1, 2], 2),
        Axis.X: ([0], 1),
        Axis.Y: ([1], 1),
        Axis.Z: ([2], 1),
    }

    indices, dimensions = axis_mapping[axis]

    if axis is Axis.ALL:
        return vec, dimensions

    return vec[..., indices], dimensions


class DiscSelector:
    def __init__(
        self,
        bins: np.ndarray | list[float] | None = None,
        plane: Axis = Axis.XY,
        z_bounds: tuple[float, float] | list[float] | None = None,
    ) -> None:
        """
        Concentric radial spatial selector bounded along an orthogonal axis.

        Parameters
        ----------
        bins : np.ndarray or list[float], optional
            The bin edges defining the concentric rings (e.g., [0.0, 2.0, 4.0]).
            If None, the selector slices purely based on z_bounds.
        plane : Axis, default Axis.XY
            The 2D plane to evaluate for radial distances.
        z_bounds : tuple[float, float] or list[float], optional
            The [min, max] bounds along the orthogonal axis to restrict the selection.
            Must match scaled coordinate units (e.g. Nanometers if coords are / 10).
        """
        # Explicitly cast to numpy array or keep as None
        self.bins = np.array(bins) if bins is not None else None
        self.plane = plane
        self.z_bounds = z_bounds

        if self.z_bounds is not None and len(self.z_bounds) != 2:
            msg = f"z_bounds must be exactly 2 elements [min, max], got {z_bounds}"
            raise ValueError(msg)

    @property
    def n_bins(self) -> int:
        """Return the number of bins."""
        return len(self.bins) - 1 if self.bins is not None else 1

    def indices(self, *, coords: np.ndarray) -> Iterator[np.ndarray]:
        """
        Yield arrays of atom indices corresponding to concentric radial bins or height slabs.

        Parameters
        ----------
        coords : np.ndarray
            The full 3D coordinates of shape (n_atoms, 3).
        """
        # 1. Map orthogonal and planar axes
        if self.plane == Axis.XY:
            plane_coords = coords[:, [0, 1]]
            ortho_coords = coords[:, 2]
        elif self.plane == Axis.XZ:
            plane_coords = coords[:, [0, 2]]
            ortho_coords = coords[:, 1]
        elif self.plane == Axis.YZ:
            plane_coords = coords[:, [1, 2]]
            ortho_coords = coords[:, 0]
        else:
            msg = f"DiscSelector plane '{self.plane}' must be evaluated on a 2D plane (XY, XZ, or YZ)."
            raise ValueError(msg)

        # 2. Build height mask if bounds are provided
        if self.z_bounds is not None:
            z_min, z_max = self.z_bounds
            height_mask = (ortho_coords >= z_min) & (ortho_coords <= z_max)
        else:
            height_mask = None

        # 3. Evaluate radial configurations
        if self.bins is not None:
            distances = np.linalg.norm(plane_coords, axis=1)
            for r_inner, r_outer in zip(self.bins[:-1], self.bins[1:]):
                ring_mask = (distances >= r_inner) & (distances < r_outer)

                if height_mask is not None:
                    combined_mask = ring_mask & height_mask
                else:
                    combined_mask = ring_mask

                yield np.flatnonzero(combined_mask)

        # 4. Fallback loops if no radial bins are requested
        else:
            if height_mask is not None:
                # User wants a pure spatial slab selection
                yield np.flatnonzero(height_mask)
            else:
                # Fallback pass-through: select everything
                yield np.arange(len(coords))
