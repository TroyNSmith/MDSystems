"""Structure: RDFs and intramolecular distance distributions."""

from dataclasses import dataclass

import numpy as np
from MDAnalysis import AtomGroup
from MDAnalysis.analysis.base import AnalysisBase
from MDAnalysis.analysis.rdf import InterRDF
from MDAnalysis.lib.distances import calc_bonds
from MDAnalysis.lib.mdamath import triclinic_vectors
from pint import Quantity

from ._units import ANGSTROM, magnitude, quantity, ureg

_BIN_WIDTH = 0.1 * ureg.angstrom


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


def rdf(
    a: AtomGroup,
    b: AtomGroup,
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
        Sites of the two selections.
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
    analysis = InterRDF(
        a,
        b,
        nbins=len(edges) - 1,
        range=(edges[0], edges[-1]),
        exclude_same="residue",
    )
    first, last, stride = _frames(a, start, stop, step)
    analysis.run(start=first, stop=last, step=stride)

    results = analysis.results
    return RDF(r=quantity(results.bins, ANGSTROM), counts=results.count, g=results.rdf)


def intramolecular_distances(
    a: AtomGroup,
    b: AtomGroup,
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
        Sites of the two selections.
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


class _Intramolecular(AnalysisBase):
    def __init__(self, a: AtomGroup, b: AtomGroup, edges: np.ndarray) -> None:
        super().__init__(a.universe.trajectory)
        self.a = a
        self.b = b
        self.edges = edges
        self.pairs = _same_residue_pairs(a, b)

    def _prepare(self) -> None:
        self.results.counts = np.zeros(len(self.edges) - 1, dtype=np.int64)

    def _single_frame(self) -> None:
        i, j = self.pairs
        distances = calc_bonds(
            self.a.positions[i], self.b.positions[j], box=self._ts.dimensions
        )
        self.results.counts += np.histogram(distances, bins=self.edges)[0]


def _same_residue_pairs(a: AtomGroup, b: AtomGroup) -> tuple[np.ndarray, np.ndarray]:
    """Indices into ``a`` and ``b`` of every pair of different atoms in one residue."""
    same_residue = a.resindices[:, None] == b.resindices[None, :]
    different_atom = a.ix[:, None] != b.ix[None, :]
    i, j = np.nonzero(same_residue & different_atom)
    return i, j


def _frames(
    group: AtomGroup, start: int | None, stop: int | None, step: int | None
) -> tuple[int, int, int]:
    """Frame range as plain ints; ``AnalysisBase.run`` types its defaults as ``int``."""
    n_frames = group.universe.trajectory.n_frames
    return slice(start, stop, step).indices(n_frames)


def _edges(group: AtomGroup, r_max: Quantity | None, bin_width: Quantity) -> np.ndarray:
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
