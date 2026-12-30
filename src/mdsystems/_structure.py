"""Structure: RDFs, intramolecular distance distributions and the radius of gyration."""

from dataclasses import dataclass

import numpy as np
from MDAnalysis import AtomGroup
from MDAnalysis.analysis.base import AnalysisBase
from MDAnalysis.analysis.rdf import InterRDF
from MDAnalysis.lib.distances import calc_bonds, capped_distance
from MDAnalysis.lib.mdamath import triclinic_vectors
from pint import Quantity

from ._sites import Sites
from ._units import ANGSTROM, PICOSECOND, magnitude, quantity, ureg

_BIN_WIDTH = 0.1 * ureg.angstrom

type Points = AtomGroup | Sites


@dataclass(frozen=True)
class RDF:
    """An RDF, histogrammed over distance.

    Attributes
    ----------
    r
        Histogram bin centres, as lengths in Å.
    counts
        Pairs counted in each histogram bin, summed over frames.
    g
        g(r), normalised by the density over the whole box. In a pore it does
        not settle at 1: the liquid is denser than the box average, and near the
        pore radius the wall leaves fewer neighbours.
    """

    r: Quantity
    counts: np.ndarray
    g: np.ndarray


@dataclass(frozen=True)
class IntramolecularDistances:
    """An intramolecular distance distribution, histogrammed over distance.

    Attributes
    ----------
    r
        Histogram bin centres, as lengths in Å.
    counts
        Pairs counted in each histogram bin, summed over frames.
    density
        Probability density over r, in 1/Å. Integrates to 1 when every distance
        is shorter than ``r_max``.
    """

    r: Quantity
    counts: np.ndarray
    density: Quantity


@dataclass(frozen=True)
class RadiusOfGyration:
    """The radius of gyration of molecules, frame by frame.

    Attributes
    ----------
    time
        The time of each frame, in ps.
    rg
        Radius of gyration in each frame, averaged over molecules, in Å.
    rg_parallel
        The part along the pore axis (z), averaged over molecules, in Å.
    rg_perpendicular
        The part perpendicular to the pore axis (in xy), averaged over
        molecules, in Å.
    tensor
        Gyration tensor in each frame, averaged over molecules, shape
        ``(M, 3, 3)``, in Å².
    """

    time: Quantity
    rg: Quantity
    rg_parallel: Quantity
    rg_perpendicular: Quantity
    tensor: Quantity


def rdf(
    a: Points,
    b: Points,
    *,
    r_max: Quantity | None = None,
    bin_width: Quantity = _BIN_WIDTH,
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
) -> RDF:
    r"""Compute the RDF of ``b`` around ``a``, never counting pairs in one residue.

    Distances are minimum-image, so any wrapping state works. g(r) is
    normalised by the density of ``b`` over the whole box.

    Parameters
    ----------
    a, b
        Sites of the two selections: atoms, or [](`~mdsystems.Sites`) such as
        centres of mass.
    r_max
        Largest distance, a length. Defaults to, and may not exceed, the radius
        of the largest sphere inside the first frame's box.
    bin_width
        Width of each histogram bin, a length.
    start, stop, step
        Frames to average over. Defaults to every frame.

    Returns
    -------
    RDF
        The RDF, with bin centres in Å whatever unit ``r_max`` was given in.
    Notes
    -----
    Histogram bin $k$ covers $r_{k-1} \le r < r_k$, and

    $$
    g(\bar r_k) = \frac{\langle V \rangle}{M N_a N_b} \, \frac{n_k}{\Delta V_k},
    \qquad
    n_k = \sum_{t} \sum_{i \in a} \sum_{\substack{j \in b \\ \operatorname{res}(j) \ne \operatorname{res}(i)}}
        \mathbf{1}\!\left[ r_{k-1} \le d_{ij}(t) < r_k \right],
    \qquad
    \Delta V_k = \tfrac{4}{3} \pi \left( r_k^3 - r_{k-1}^3 \right),
    $$

    where:

    - $r_k = k \, \Delta r$ for $k = 0, \dots, K$, with $\Delta r$ the ``bin_width``
      and $K = \lfloor r_\text{max} / \Delta r \rfloor$, so the last edge $r_K$ may
      fall just short of $r_\text{max}$;
    - $\bar r_k = (r_{k-1} + r_k) / 2$ is the bin centre, returned as ``r``;
    - $t$ runs over the $M$ frames chosen by ``start``, ``stop`` and ``step``;
    - $N_a$ and $N_b$ are the numbers of sites in ``a`` and ``b``;
    - $d_{ij}(t)$ is the minimum-image distance between sites $i$ and $j$ at frame $t$;
    - $\operatorname{res}(i)$ is the residue of site $i$;
    - $n_k$ is the pair count, returned as ``counts``;
    - $\langle V \rangle$ is the box volume averaged over the $M$ frames.

    The normalisation counts all $N_a N_b$ pairs, including the pairs in one
    residue that $n_k$ leaves out.

    $r_\text{max}$ may not exceed the inscribed radius of the first frame's box,
    $\tfrac{1}{2} \min(h_1, h_2, h_3)$, where $h_1 = V / \lvert \mathbf{b} \times
    \mathbf{c} \rvert$ is the distance between the box faces spanned by
    $\mathbf{b}$ and $\mathbf{c}$, and likewise for $h_2$ and $h_3$; $\mathbf{a}$,
    $\mathbf{b}$, $\mathbf{c}$ are the box vectors and $V$ the box volume.
    Beyond it, minimum-image distances miss pairs.
    """
    edges = _edges(a, r_max, bin_width)
    first, last, stride = _frames(a, start, stop, step)
    if isinstance(a, Sites) or isinstance(b, Sites):
        analysis = _SiteRDF(a, b, edges).run(start=first, stop=last, step=stride)
        return RDF(
            r=quantity((edges[:-1] + edges[1:]) / 2, ANGSTROM),
            counts=analysis.results.counts,
            g=analysis.results.g,
        )

    analysis = InterRDF(
        a,
        b,
        nbins=len(edges) - 1,
        range=(edges[0], edges[-1]),
        exclude_same="residue",
    )
    analysis.run(start=first, stop=last, step=stride)

    results = analysis.results
    return RDF(r=quantity(results.bins, ANGSTROM), counts=results.count, g=results.rdf)


class _SiteRDF(AnalysisBase):
    """The RDF with InterRDF's normalisation, for sites InterRDF cannot take."""

    def __init__(self, a: Points, b: Points, edges: np.ndarray) -> None:
        super().__init__(a.universe.trajectory)
        self.a = a
        self.b = b
        self.edges = edges

    def _prepare(self) -> None:
        self.results.counts = np.zeros(len(self.edges) - 1, dtype=np.int64)
        self.volume = 0.0

    def _single_frame(self) -> None:
        pairs, distances = capped_distance(
            self.a.positions,
            self.b.positions,
            max_cutoff=self.edges[-1],
            box=self._ts.dimensions,
        )
        i, j = pairs.T
        other = self.a.resindices[i] != self.b.resindices[j]
        self.results.counts += np.histogram(distances[other], bins=self.edges)[0]
        self.volume += self._ts.volume

    def _conclude(self) -> None:
        shells = 4 / 3 * np.pi * np.diff(self.edges**3)
        mean_volume = self.volume / self.n_frames
        n_pairs = len(self.a) * len(self.b)
        self.results.g = (
            self.results.counts * mean_volume / (self.n_frames * n_pairs * shells)
        )


def intramolecular_distances(
    a: Points,
    b: Points,
    *,
    r_max: Quantity | None = None,
    bin_width: Quantity = _BIN_WIDTH,
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
) -> IntramolecularDistances:
    r"""Compute the distribution of distances between sites of ``a`` and ``b`` in one residue.

    Every pair of an atom of ``a`` and a different atom of ``b`` in the same
    residue is counted. Distances are minimum-image, so any wrapping state works.

    Parameters
    ----------
    a, b
        Sites of the two selections: atoms, or [](`~mdsystems.Sites`) such as
        centres of mass.
    r_max
        Largest distance, a length. Defaults to, and may not exceed, the radius
        of the largest sphere inside the first frame's box.
    bin_width
        Width of each histogram bin, a length.
    start, stop, step
        Frames to average over. Defaults to every frame.

    Returns
    -------
    IntramolecularDistances
        The distribution, with bin centres in Å.

    Raises
    ------
    ValueError
        If no pair of different sites shares a residue, such as a site paired
        only with itself.
    Notes
    -----
    Histogram bin $k$ covers $r_{k-1} \le r < r_k$, and

    $$
    p(\bar r_k) = \frac{n_k}{M \, \lvert P \rvert \, \Delta r},
    \qquad
    n_k = \sum_{t} \sum_{(i, j) \in P} \mathbf{1}\!\left[ r_{k-1} \le d_{ij}(t) < r_k \right],
    \qquad
    P = \{ (i, j) : i \in a,\ j \in b,\ i \ne j,\ \operatorname{res}(i) = \operatorname{res}(j) \},
    $$

    where:

    - $r_k = k \, \Delta r$ for $k = 0, \dots, K$, with $\Delta r$ the ``bin_width``
      and $K = \lfloor r_\text{max} / \Delta r \rfloor$;
    - $\bar r_k = (r_{k-1} + r_k) / 2$ is the bin centre, returned as ``r``;
    - $t$ runs over the $M$ frames chosen by ``start``, ``stop`` and ``step``;
    - $P$ is the set of pairs counted, the same in every frame;
    - $d_{ij}(t)$ is the minimum-image distance between sites $i$ and $j$ at frame $t$;
    - $\operatorname{res}(i)$ is the residue of site $i$;
    - $n_k$ is the pair count, returned as ``counts``;
    - $p(\bar r_k)$ is the probability density, returned as ``density``.

    $\sum_k p(\bar r_k) \, \Delta r$ is the fraction of distances shorter than
    $r_K$, so it is 1 when every distance is.
    """
    edges = _edges(a, r_max, bin_width)
    first, last, stride = _frames(a, start, stop, step)
    analysis = _Intramolecular(a, b, edges).run(start=first, stop=last, step=stride)

    counts = analysis.results.counts
    n_samples = len(analysis.pairs[0]) * analysis.n_frames
    density = counts / (n_samples * np.diff(edges))
    return IntramolecularDistances(
        r=quantity((edges[:-1] + edges[1:]) / 2, ANGSTROM),
        counts=counts,
        density=quantity(density, 1 / ANGSTROM),
    )


def radius_of_gyration(
    group: AtomGroup,
    *,
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
) -> RadiusOfGyration:
    r"""Compute the mass-weighted radius of gyration of each molecule, averaged over molecules.

    Each residue's atoms in ``group`` form one molecule. It is made whole
    before its spread is measured, so any wrapping state works. Besides the
    total, the radius of gyration is split into the part along the pore axis
    (z) and the part perpendicular to it, which together show whether
    molecules line up with the channel.

    Parameters
    ----------
    group
        The atoms to measure, such as ``select_atoms("resname OCT")``. The
        topology must have masses and bonds.
    start, stop, step
        Frames to measure. Defaults to every frame.

    Returns
    -------
    RadiusOfGyration
        The radius of gyration in each frame, in Å.

    Notes
    -----
    For molecule $m$ at frame $t$, the gyration tensor is

    $$
    \mathsf{S}_m = \frac{1}{M_m} \sum_{i \in m} m_i
        \left( \mathbf{x}_i - \mathbf{R}_m \right)
        \left( \mathbf{x}_i - \mathbf{R}_m \right)^{\mathsf{T}},
    \qquad
    \mathbf{R}_m = \frac{1}{M_m} \sum_{i \in m} m_i \mathbf{x}_i,
    \qquad
    M_m = \sum_{i \in m} m_i,
    $$

    and the results are

    $$
    R_g = \Big\langle \sqrt{\operatorname{tr} \mathsf{S}_m} \Big\rangle_m,
    \qquad
    R_{g,\parallel} = \Big\langle \sqrt{S_{m,zz}} \Big\rangle_m,
    \qquad
    R_{g,\perp} = \Big\langle \sqrt{S_{m,xx} + S_{m,yy}} \Big\rangle_m,
    \qquad
    \bar{\mathsf{S}} = \big\langle \mathsf{S}_m \big\rangle_m,
    $$

    where:

    - $i$ runs over the atoms of ``group`` in molecule $m$, with mass $m_i$ and
      position $\mathbf{x}_i$ once the molecule is whole;
    - $\mathbf{R}_m$ is the molecule's centre of mass and $M_m$ its mass;
    - $\langle \cdot \rangle_m$ is the mean over molecules in one frame;
    - $R_g$, $R_{g,\parallel}$, $R_{g,\perp}$ and $\bar{\mathsf{S}}$ are returned as
      ``rg``, ``rg_parallel``, ``rg_perpendicular`` and ``tensor``.

    For each molecule $R_g^2 = R_{g,\parallel}^2 + R_{g,\perp}^2$. The means are
    taken of the square roots, so that identity does not hold exactly for the
    averages, and $\operatorname{tr} \bar{\mathsf{S}}$ is the mean of $R_g^2$,
    not the square of ``rg``. For a molecule that is randomly oriented,
    $R_{g,\parallel}^2 = R_g^2 / 3$; larger means it lies along the pore axis.
    """
    first, last, stride = _frames(group, start, stop, step)
    analysis = _Gyration(group).run(start=first, stop=last, step=stride)

    tensors = analysis.results.tensors
    diagonal = np.diagonal(tensors, axis1=2, axis2=3)
    return RadiusOfGyration(
        time=quantity(analysis.times, PICOSECOND),
        rg=quantity(np.sqrt(diagonal.sum(axis=2)).mean(axis=1), ANGSTROM),
        rg_parallel=quantity(np.sqrt(diagonal[..., 2]).mean(axis=1), ANGSTROM),
        rg_perpendicular=quantity(
            np.sqrt(diagonal[..., :2].sum(axis=2)).mean(axis=1), ANGSTROM
        ),
        tensor=quantity(tensors.mean(axis=1), ANGSTROM**2),
    )


class _Gyration(AnalysisBase):
    """Each molecule's gyration tensor in each frame, shape ``(M, n_molecules, 3, 3)``."""

    def __init__(self, group: AtomGroup) -> None:
        super().__init__(group.universe.trajectory)
        order = np.argsort(group.resindices, kind="stable")
        self.group = group[order]
        resindices = self.group.resindices
        self.starts = np.flatnonzero(np.r_[True, resindices[1:] != resindices[:-1]])
        masses = self.group.masses.astype(np.float64)
        self.weights = masses / np.repeat(
            np.add.reduceat(masses, self.starts),
            np.diff(np.r_[self.starts, len(masses)]),
        )

    def _prepare(self) -> None:
        self.tensors = []

    def _single_frame(self) -> None:
        positions = self.group.unwrap(
            compound="residues", reference=None, inplace=False
        ).astype(np.float64)
        counts = np.diff(np.r_[self.starts, len(positions)])
        weighted = positions * self.weights[:, None]
        centres = np.add.reduceat(weighted, self.starts)
        offsets = positions - np.repeat(centres, counts, axis=0)
        outer = self.weights[:, None, None] * offsets[:, :, None] * offsets[:, None, :]
        self.tensors.append(np.add.reduceat(outer, self.starts))

    def _conclude(self) -> None:
        self.results.tensors = np.array(self.tensors).reshape(
            -1, len(self.starts), 3, 3
        )


class _Intramolecular(AnalysisBase):
    def __init__(self, a: Points, b: Points, edges: np.ndarray) -> None:
        super().__init__(a.universe.trajectory)
        self.a = a
        self.b = b
        self.edges = edges
        self.pairs = _same_residue_pairs(a, b)
        if len(self.pairs[0]) == 0:
            msg = (
                "No pair of different sites shares a residue, so there are no "
                "intramolecular distances to count."
            )
            raise ValueError(msg)

    def _prepare(self) -> None:
        self.results.counts = np.zeros(len(self.edges) - 1, dtype=np.int64)

    def _single_frame(self) -> None:
        i, j = self.pairs
        distances = calc_bonds(
            self.a.positions[i], self.b.positions[j], box=self._ts.dimensions
        )
        self.results.counts += np.histogram(distances, bins=self.edges)[0]


def _same_residue_pairs(a: Points, b: Points) -> tuple[np.ndarray, np.ndarray]:
    """Indices into ``a`` and ``b`` of every pair of different sites in one residue."""
    same_residue = a.resindices[:, None] == b.resindices[None, :]
    i, j = np.nonzero(same_residue & _different(a, b))
    return i, j


def _different(a: Points, b: Points) -> np.ndarray | bool:
    """Which pairs of a site of ``a`` and a site of ``b`` are not one site."""
    ids_a, ids_b = _atom_ids(a), _atom_ids(b)
    if ids_a is not None and ids_b is not None:
        return ids_a[:, None] != ids_b[None, :]
    if a is b:
        return ~np.eye(len(a), dtype=bool)
    return True


def _atom_ids(points: Points) -> np.ndarray | None:
    """The atom at each site, or None for sites that are not atoms."""
    if isinstance(points, AtomGroup):
        return points.ix
    if points.kind == "atom":
        return points.atoms.ix
    return None


def _frames(
    group: Points, start: int | None, stop: int | None, step: int | None
) -> tuple[int, int, int]:
    """Frame range as plain ints; ``AnalysisBase.run`` types its defaults as ``int``."""
    n_frames = group.universe.trajectory.n_frames
    return slice(start, stop, step).indices(n_frames)


def _edges(group: Points, r_max: Quantity | None, bin_width: Quantity) -> np.ndarray:
    """Histogram bin edges from 0 to ``r_max`` in Å, which minimum image must allow."""
    width = magnitude(bin_width, ANGSTROM, "bin_width")
    group.universe.trajectory[0]
    limit = _inscribed_radius(group.dimensions)

    if r_max is None:
        largest = limit
    else:
        largest = magnitude(r_max, ANGSTROM, "r_max")
    if largest > limit:
        msg = (
            f"r_max = {largest:.2f} Å exceeds {limit:.2f} Å, the radius of the largest "
            "sphere inside the box; minimum-image distances undercount beyond it."
        )
        raise ValueError(msg)

    n_bins = int(largest / width)
    return np.linspace(0.0, n_bins * width, n_bins + 1)


def _inscribed_radius(dimensions: np.ndarray) -> float:
    """Radius of the largest sphere inside a (possibly triclinic) box."""
    a, b, c = triclinic_vectors(dimensions).astype(np.float64)
    volume = abs(np.dot(a, np.cross(b, c)))
    heights = [
        volume / np.linalg.norm(np.cross(u, v)) for u, v in ((b, c), (c, a), (a, b))
    ]
    return float(min(heights) / 2)
