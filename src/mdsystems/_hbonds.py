"""Hydrogen bonds: detection, and statistics by hydrogen bond class."""

import warnings
from dataclasses import dataclass

import numpy as np
from MDAnalysis import AtomGroup, Universe
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
from pint import Quantity
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from ._simulation import _atoms, _frameworks
from ._space import _axial_distances, _centre, _edges
from ._units import ANGSTROM, PICOSECOND, magnitude, quantity, ureg

DEGREE = ureg.degree

CLASSES = ("intramolecular", "intermolecular", "wall")
"""The hydrogen bond classes, in the order results list them."""

_D_A_CUTOFF = 3.5 * ANGSTROM
_D_H_A_ANGLE_CUTOFF = 150.0 * DEGREE

# Lighter than any atom but hydrogen, including deuterium
_HYDROGEN_MASS = 2.5


@dataclass(frozen=True, eq=False)
class HydrogenBonds:
    """Every hydrogen bond found, one row per bond per frame.

    Attributes
    ----------
    universe
        The universe the atom indices refer to.
    frames
        Every frame searched, shape ``(M,)``, including frames with no bonds.
    time
        The time of each searched frame, in ps.
    frame
        The frame of each bond.
    donor, hydrogen, acceptor
        Atom indices of each bond's donor, hydrogen and acceptor, into
        ``universe.atoms``.
    distance
        Donor–acceptor distance of each bond, in Å.
    angle
        Donor–hydrogen–acceptor angle of each bond, in degrees.
    bond_class
        Each bond's hydrogen bond class: ``"intramolecular"``,
        ``"intermolecular"`` or ``"wall"``.
    """

    universe: Universe
    frames: np.ndarray
    time: Quantity
    frame: np.ndarray
    donor: np.ndarray
    hydrogen: np.ndarray
    acceptor: np.ndarray
    distance: Quantity
    angle: Quantity
    bond_class: np.ndarray

    def __len__(self) -> int:
        """The number of bonds, summed over frames."""
        return len(self.frame)


@dataclass(frozen=True)
class HydrogenBondStatistics:
    """Hydrogen bonds counted per frame, by class and by the atoms they join.

    Attributes
    ----------
    per_frame
        Bonds in each searched frame, by class and as ``"total"``.
    mean, std
        Mean and standard deviation over frames of ``per_frame``.
    pairs
        Mean bonds per frame for each (donor residue name, donor atom name,
        acceptor residue name, acceptor atom name), most frequent first.
    """

    per_frame: dict[str, np.ndarray]
    mean: dict[str, float]
    std: dict[str, float]
    pairs: dict[tuple[str, str, str, str], float]


@dataclass(frozen=True)
class HydrogenBondClusters:
    """Hydrogen-bond clusters counted by size, frame by frame.

    Attributes
    ----------
    sizes
        Cluster sizes, in molecules: 1, 2, … up to the largest found.
    counts
        Clusters of each size in each frame, shape ``(M, len(sizes))``.
    mean_size
        Mean cluster size in each frame, in molecules.
    n_molecules
        Liquid molecules in each frame's graph; ``sizes @ counts[t]`` equals it.
    """

    sizes: np.ndarray
    counts: np.ndarray
    mean_size: np.ndarray
    n_molecules: int


@dataclass(frozen=True)
class HydrogenBondProfile:
    """Hydrogen bonds per donor and per acceptor against distance from the pore axis.

    Attributes
    ----------
    r
        Histogram bin centres, as lengths in Å.
    donors, acceptors
        Donors and acceptors counted in each histogram bin, summed over frames.
    per_donor, per_acceptor
        Bonds per donor (or acceptor) in each histogram bin, by hydrogen bond
        class and as ``"total"``. NaN where the bin holds no donor (or
        acceptor).
    """

    r: Quantity
    donors: np.ndarray
    acceptors: np.ndarray
    per_donor: dict[str, np.ndarray]
    per_acceptor: dict[str, np.ndarray]


def hydrogen_bonds(
    donors: AtomGroup,
    acceptors: AtomGroup,
    *,
    d_a_cutoff: Quantity = _D_A_CUTOFF,
    d_h_a_angle_cutoff: Quantity = _D_H_A_ANGLE_CUTOFF,
    start: int | None = None,
    stop: int | None = None,
    step: int | None = None,
) -> HydrogenBonds:
    r"""Find the hydrogen bonds from ``donors`` to ``acceptors`` in each frame.

    Each donor's hydrogens are the atoms bonded to it in the topology that
    are lighter than 2.5 u; a donor with none, such as a siloxane oxygen,
    gives no bonds. Distances are minimum-image, so any wrapping state works.
    The defaults are close to GROMACS's, so results compare with
    ``gmx hbond``.

    Parameters
    ----------
    donors
        Atoms that donate a hydrogen, such as hydroxyl oxygens.
    acceptors
        Atoms that accept one.
    d_a_cutoff
        Largest donor–acceptor distance, a length.
    d_h_a_angle_cutoff
        Smallest donor–hydrogen–acceptor angle, an angle such as
        ``150 * ureg.degree``.
    start, stop, step
        Frames to search. Defaults to every frame.

    Returns
    -------
    HydrogenBonds
        Every bond found, with its hydrogen bond class.

    Raises
    ------
    ValueError
        If no donor has a hydrogen bonded to it, or ``acceptors`` is empty.

    Notes
    -----
    Donor $D$, its hydrogen $H$ and acceptor $A$ are hydrogen-bonded at a frame
    when

    $$
    \lVert \mathbf{x}_A - \mathbf{x}_D \rVert \le d_\text{DA}
    \quad\text{and}\quad
    \angle DHA \ge \theta_\text{DHA},
    $$

    where $\mathbf{x}$ are minimum-image positions, $\angle DHA$ is the angle at
    the hydrogen between $D$ and $A$, $d_\text{DA}$ is ``d_a_cutoff`` and
    $\theta_\text{DHA}$ is ``d_h_a_angle_cutoff``. GROMACS instead asks for the
    angle at the donor, $\angle HDA \le 30°$, which is close to
    $\angle DHA \ge 150°$ for an O–H bond of 1 Å and $d_\text{DA} = 3.5$ Å.

    A bond's class is decided by molecule, never by atom: ``"wall"`` if the
    donor or acceptor is in a framework, otherwise ``"intramolecular"`` if
    both are in one residue and ``"intermolecular"`` if not.
    """
    distance = magnitude(d_a_cutoff, ANGSTROM, "d_a_cutoff")
    angle = magnitude(d_h_a_angle_cutoff, DEGREE, "d_h_a_angle_cutoff")
    universe = donors.universe
    hydrogens = _hydrogens(donors)
    if acceptors.n_atoms == 0:
        msg = "No acceptors: the acceptor selection is empty."
        raise ValueError(msg)

    analysis = HydrogenBondAnalysis(
        universe,
        hydrogens_sel=_index_selection(hydrogens),
        acceptors_sel=_index_selection(acceptors),
        d_a_cutoff=distance,
        d_h_a_angle_cutoff=angle,
        update_selections=False,
    )
    first, last, stride = slice(start, stop, step).indices(universe.trajectory.n_frames)
    with warnings.catch_warnings():
        # MDAnalysis warns for every frame without a bond, which is no error
        warnings.filterwarnings("ignore", "No hydrogen bonds were found")
        analysis.run(start=first, stop=last, step=stride)

    table = analysis.results.hbonds
    donor = table[:, 1].astype(np.int64)
    acceptor = table[:, 3].astype(np.int64)
    return HydrogenBonds(
        universe=universe,
        frames=np.asarray(analysis.frames, dtype=np.int64),
        time=quantity(np.asarray(analysis.times), PICOSECOND),
        frame=table[:, 0].astype(np.int64),
        donor=donor,
        hydrogen=table[:, 2].astype(np.int64),
        acceptor=acceptor,
        distance=quantity(table[:, 4], ANGSTROM),
        angle=quantity(table[:, 5], DEGREE),
        bond_class=_classify(universe, donor, acceptor),
    )


def hydrogen_bond_statistics(bonds: HydrogenBonds) -> HydrogenBondStatistics:
    r"""Count hydrogen bonds per frame, by hydrogen bond class and by atom pair.

    Parameters
    ----------
    bonds
        Bonds from [](`~mdsystems.hydrogen_bonds`).

    Returns
    -------
    HydrogenBondStatistics
        Counts per frame, their mean and standard deviation, and the mean
        count per frame of each donor–acceptor atom pair.

    Notes
    -----
    For class $c$,

    $$
    n_c(t) = \sum_{b} \mathbf{1}\!\left[ t_b = t,\ c_b = c \right],
    \qquad
    \bar n_c = \frac{1}{M} \sum_t n_c(t),
    \qquad
    \sigma_c = \sqrt{\frac{1}{M} \sum_t \left( n_c(t) - \bar n_c \right)^2},
    $$

    where $b$ runs over the bonds, $t_b$ is the frame of bond $b$ and $c_b$ its
    class, and $t$ runs over the $M$ frames searched, including frames with no
    bonds. ``"total"`` counts every class. Each atom pair's count is
    $\bar n$ over the bonds whose donor and acceptor have those residue and
    atom names.
    """
    frames = bonds.frames
    position = np.searchsorted(frames, bonds.frame)

    per_frame = {}
    for name in CLASSES:
        mask = bonds.bond_class == name
        per_frame[name] = np.bincount(position[mask], minlength=len(frames))
    per_frame["total"] = np.bincount(position, minlength=len(frames))

    atoms = _atoms(bonds.universe)
    donors, acceptors = atoms[bonds.donor], atoms[bonds.acceptor]
    columns = (donors.resnames, donors.names, acceptors.resnames, acceptors.names)
    counts: dict[tuple[str, str, str, str], int] = {}
    for d_res, d_name, a_res, a_name in zip(*columns, strict=True):
        key = (str(d_res), str(d_name), str(a_res), str(a_name))
        counts[key] = counts.get(key, 0) + 1
    pairs = {
        key: n / len(frames)
        for key, n in sorted(counts.items(), key=lambda item: -item[1])
    }

    return HydrogenBondStatistics(
        per_frame=per_frame,
        mean={name: float(n.mean()) for name, n in per_frame.items()},
        std={name: float(n.std()) for name, n in per_frame.items()},
        pairs=pairs,
    )


def _hydrogens(donors: AtomGroup) -> AtomGroup:
    """The light atoms bonded to ``donors`` in the topology."""
    if donors.n_atoms == 0:
        msg = "No donors: the donor selection is empty."
        raise ValueError(msg)

    pairs = donors.bonds.indices
    partners = np.where(np.isin(pairs[:, 0], donors.ix), pairs[:, 1], pairs[:, 0])
    bonded = _atoms(donors.universe)[np.unique(partners)]
    hydrogens = bonded[bonded.masses < _HYDROGEN_MASS]
    if hydrogens.n_atoms == 0:
        msg = (
            "No donor has a hydrogen bonded to it in the topology, so none can "
            "donate a hydrogen bond."
        )
        raise ValueError(msg)
    return hydrogens


def _index_selection(group: AtomGroup) -> str:
    return "index " + " ".join(map(str, group.ix))


def _classify(
    universe: Universe, donor: np.ndarray, acceptor: np.ndarray
) -> np.ndarray:
    """Each bond's hydrogen bond class, decided by molecule."""
    in_wall = np.zeros(_atoms(universe).n_atoms, dtype=bool)
    in_wall[_frameworks(universe).ix] = True
    resindex = _atoms(universe).resindices

    classes = np.where(
        resindex[donor] == resindex[acceptor], "intramolecular", "intermolecular"
    ).astype(object)
    classes[in_wall[donor] | in_wall[acceptor]] = "wall"
    return classes.astype(str)


def hydrogen_bond_clusters(
    bonds: HydrogenBonds, molecules: AtomGroup | None = None
) -> HydrogenBondClusters:
    r"""Group liquid molecules into hydrogen-bond clusters in each frame.

    Two molecules are in one cluster when intermolecular hydrogen bonds join
    them, directly or through other molecules. The wall never joins two
    molecules, and a molecule with no intermolecular bond is a cluster of size
    1, so every molecule belongs to exactly one cluster.

    Parameters
    ----------
    bonds
        Bonds from [](`~mdsystems.hydrogen_bonds`).
    molecules
        Atoms whose residues are the liquid molecules to group. Defaults to
        every residue outside the frameworks. Bonds to other residues are
        ignored.

    Returns
    -------
    HydrogenBondClusters
        Clusters counted by size in each frame.

    Notes
    -----
    In each frame $t$, the graph has a node for each of the $N$ liquid
    molecules and an edge for each intermolecular hydrogen bond between two of
    them. Its clusters are the connected components, and

    $$
    n_s(t) = \left\lvert \{ C \in \mathcal{C}(t) : \lvert C \rvert = s \} \right\rvert,
    \qquad
    \sum_s s \, n_s(t) = N,
    \qquad
    \langle s \rangle(t) = \frac{N}{\sum_s n_s(t)},
    $$

    where $\mathcal{C}(t)$ is the set of clusters at frame $t$, $\lvert C \rvert$
    the number of molecules in cluster $C$, $n_s(t)$ is returned as ``counts``
    and $\langle s \rangle(t)$, the mean size over clusters, as ``mean_size``.
    """
    universe = bonds.universe
    atoms = _atoms(universe)
    if molecules is None:
        liquid = atoms.subtract(_frameworks(universe)).residues.resindices
    else:
        liquid = molecules.residues.resindices
    node = np.full(atoms.resindices.max() + 1, -1)
    node[liquid] = np.arange(len(liquid))
    n_nodes = len(liquid)

    donor_node = node[atoms.resindices[bonds.donor]]
    acceptor_node = node[atoms.resindices[bonds.acceptor]]
    joins = (
        (bonds.bond_class == "intermolecular")
        & (donor_node >= 0)
        & (acceptor_node >= 0)
    )

    sizes_per_frame = []
    for frame in bonds.frames:
        edge = joins & (bonds.frame == frame)
        graph = coo_array(
            (np.ones(np.count_nonzero(edge)), (donor_node[edge], acceptor_node[edge])),
            shape=(n_nodes, n_nodes),
        )
        _, labels = connected_components(graph, directed=False)
        sizes_per_frame.append(np.bincount(np.bincount(labels))[1:])

    largest = max((len(s) for s in sizes_per_frame), default=0)
    counts = np.zeros((len(bonds.frames), largest), dtype=np.int64)
    for t, frame_counts in enumerate(sizes_per_frame):
        counts[t, : len(frame_counts)] = frame_counts

    return HydrogenBondClusters(
        sizes=np.arange(1, largest + 1),
        counts=counts,
        mean_size=n_nodes / counts.sum(axis=1),
        n_molecules=n_nodes,
    )


def hydrogen_bond_profile(
    bonds: HydrogenBonds,
    donors: AtomGroup,
    acceptors: AtomGroup,
    *,
    wall: AtomGroup | None = None,
    r_max: Quantity | None = None,
    bin_width: Quantity = 0.5 * ANGSTROM,
) -> HydrogenBondProfile:
    r"""Count hydrogen bonds per donor and per acceptor against distance from the pore axis.

    Dividing by the donors (or acceptors) at each distance takes out the
    layering of the density, so what is left says whether molecules at that
    distance bond less, or bond to the wall instead.

    Parameters
    ----------
    bonds
        Bonds from [](`~mdsystems.hydrogen_bonds`), whose frames are used.
    donors, acceptors
        The donors and acceptors to count, such as the liquid's alone. Only
        bonds whose donor is in ``donors`` count towards ``per_donor``, and
        only bonds whose acceptor is in ``acceptors`` towards ``per_acceptor``.
    wall
        Atoms of the pore wall, which place the pore centre. Defaults to the
        frameworks.
    r_max
        Largest distance from the pore axis, a length. Defaults to, and may not
        exceed, the radius of the largest circle inside the first frame's box
        in the xy plane.
    bin_width
        Width of each histogram bin, a length.

    Returns
    -------
    HydrogenBondProfile
        Bonds per donor and per acceptor in each histogram bin.

    Raises
    ------
    ValueError
        If the pore centre cannot be found, as in an unconfined system, or if
        ``r_max`` is too large.

    Notes
    -----
    Histogram bin $k$ covers $r_{k-1} \le r < r_k$, and for class $c$

    $$
    n^\text{D}_c(\bar r_k) = \frac{\sum_t B^\text{D}_{c,k}(t)}{\sum_t D_k(t)},
    \qquad
    B^\text{D}_{c,k}(t) = \sum_{b} \mathbf{1}\!\left[ t_b = t,\ c_b = c,\
        r_{k-1} \le \rho_{D_b}(t) < r_k \right],
    \qquad
    D_k(t) = \sum_{i \in \text{donors}} \mathbf{1}\!\left[ r_{k-1} \le \rho_i(t) < r_k \right],
    $$

    where:

    - $r_k = k \, \Delta r$ are the bin edges, with $\Delta r$ the ``bin_width``,
      and $\bar r_k$ the bin centres, returned as ``r``;
    - $t$ runs over the frames of ``bonds``, and $b$ over its bonds whose donor
      $D_b$ is in ``donors``, with frame $t_b$ and class $c_b$;
    - $\rho_i(t)$ is atom $i$'s minimum-image distance in the xy plane from the
      pore centre at frame $t$;
    - $\sum_t D_k(t)$ is returned as ``donors`` and $n^\text{D}_c$ as
      ``per_donor[c]``.

    ``per_acceptor`` is the same with each bond placed at its acceptor and
    divided by the acceptors in each bin. Summed over classes, it gives
    ``"total"``.
    """
    universe = bonds.universe
    walls = _frameworks(universe) if wall is None else wall
    trajectory = universe.trajectory

    trajectory[int(bonds.frames[0])]
    edges = _edges(universe.dimensions, r_max, bin_width)
    n_bins = len(edges) - 1
    names = (*CLASSES, "total")
    bonded = {role: {name: np.zeros(n_bins) for name in names} for role in ("D", "A")}
    present = {
        "D": np.zeros(n_bins, dtype=np.int64),
        "A": np.zeros(n_bins, dtype=np.int64),
    }
    radius = np.full(_atoms(universe).n_atoms, np.inf)

    for frame in bonds.frames:
        ts = trajectory[int(frame)]
        centre = _centre(walls.positions, ts.dimensions)
        in_frame = bonds.frame == frame
        for role, group, ends in (
            ("D", donors, bonds.donor),
            ("A", acceptors, bonds.acceptor),
        ):
            radius[:] = np.inf
            radius[group.ix] = _axial_distances(group.positions, centre, ts.dimensions)
            present[role] += np.histogram(radius[group.ix], bins=edges)[0]
            # Ends outside the group stay at infinity, beyond every bin
            at = radius[ends[in_frame]]
            for name in CLASSES:
                mine = bonds.bond_class[in_frame] == name
                bonded[role][name] += np.histogram(at[mine], bins=edges)[0]
            bonded[role]["total"] += np.histogram(at, bins=edges)[0]

    def per(role: str) -> dict[str, np.ndarray]:
        with np.errstate(invalid="ignore", divide="ignore"):
            return {
                name: np.where(present[role] > 0, counts / present[role], np.nan)
                for name, counts in bonded[role].items()
            }

    return HydrogenBondProfile(
        r=quantity((edges[:-1] + edges[1:]) / 2, ANGSTROM),
        donors=present["D"],
        acceptors=present["A"],
        per_donor=per("D"),
        per_acceptor=per("A"),
    )
