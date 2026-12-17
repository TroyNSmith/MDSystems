"""Opening a simulation with a declared wrapping state."""

import os
from dataclasses import dataclass
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from MDAnalysis import AtomGroup, Universe
from MDAnalysis.transformations import NoJump, unwrap

type PathLike = str | os.PathLike[str]


@dataclass(frozen=True, eq=False)
class Simulation:
    """A trajectory together with its wrapping state.

    Attributes
    ----------
    universe
        The MDAnalysis universe. Positions are in Å.
    whole
        Every molecule is unbroken across the box faces in every frame.
    nojump
        No atom jumps by a box vector between consecutive frames.
    """

    universe: Universe
    whole: bool
    nojump: bool
    frameworks: AtomGroup
    """Atoms of fragments bonded to their own periodic images, like a pore wall."""

    @property
    def molecules(self) -> AtomGroup:
        """Atoms of fragments that can be made whole: everything but frameworks."""
        return _atoms(self.universe).subtract(self.frameworks)


def open(
    topology: PathLike,
    trajectory: PathLike,
    *,
    whole: bool,
    nojump: bool,
    make_whole: bool = False,
) -> Simulation:
    """Open a simulation, declaring the wrapping state of its trajectory file.

    Parameters
    ----------
    topology
        Topology file with bonds, e.g. a GROMACS ``.tpr``.
    trajectory
        Trajectory file, e.g. an ``.xtc``.
    whole
        Whether the file's molecules are whole. Checked on the first frame.
    nojump
        Whether the file is nojump, e.g. written by [](`~mdsystems.write_nojump`).
    make_whole
        Make molecules whole as each frame is read. Frameworks are left as they
        are. Only for files that are not whole; keeps a nojump file nojump.

    Returns
    -------
    Simulation
        The opened simulation, whole if ``whole`` or ``make_whole``.
    """
    if make_whole and whole:
        msg = "make_whole was requested, but the trajectory is already whole."
        raise ValueError(msg)

    universe = _universe(topology, trajectory)
    frameworks = _frameworks(universe)
    molecules = _atoms(universe).subtract(frameworks)

    if whole:
        _check_whole(molecules, trajectory)

    if make_whole:
        universe.trajectory.add_transformations(unwrap(molecules))

    return Simulation(
        universe=universe,
        whole=whole or make_whole,
        nojump=nojump,
        frameworks=frameworks,
    )


def write_nojump(
    topology: PathLike,
    trajectory: PathLike,
    output: PathLike,
    *,
    whole: bool,
) -> Path:
    """Write a whole, nojump copy of a trajectory.

    Reads every frame in order, so it takes one full pass over the file.

    Parameters
    ----------
    topology
        Topology file with bonds, e.g. a GROMACS ``.tpr``.
    trajectory
        Trajectory file to prepare, wrapped or whole.
    output
        Path of the trajectory to write.
    whole
        Whether the input file's molecules are already whole.

    Returns
    -------
    Path
        The written trajectory, to open with ``whole=True, nojump=True``.
    """
    universe = _universe(topology, trajectory)
    molecules = _atoms(universe).subtract(_frameworks(universe))

    if whole:
        _check_whole(molecules, trajectory)

    # MDAnalysis accepts transformations only once, so add them together
    transformations = [] if whole else [unwrap(molecules)]
    universe.trajectory.add_transformations(*transformations, NoJump())

    output = Path(output)
    atoms = _atoms(universe)
    with mda.Writer(str(output), atoms.n_atoms) as writer:
        for _ in universe.trajectory:
            writer.write(atoms)

    return output


def _universe(topology: PathLike, trajectory: PathLike) -> Universe:
    for path in (topology, trajectory):
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    return Universe(str(topology), str(trajectory))


def _atoms(universe: Universe) -> AtomGroup:
    """All atoms of a universe; MDAnalysis types the attribute as optional."""
    atoms = universe.atoms
    assert atoms is not None
    return atoms


def _frameworks(universe: Universe) -> AtomGroup:
    """Find the fragments that cannot be made whole.

    A fragment is a framework if, made whole in the first frame, it still has a
    bond longer than half the shortest box length.
    """
    universe.trajectory[0]
    half_box = universe.dimensions[:3].min() / 2

    atoms = _atoms(universe)
    is_framework = np.zeros(atoms.n_atoms, dtype=bool)
    for fragment in atoms.fragments:
        if _longest_bond(fragment, unwrapped=True) > half_box:
            is_framework[fragment.ix] = True

    return atoms[is_framework]


def _check_whole(molecules: AtomGroup, trajectory: PathLike) -> None:
    """Raise if a molecule is broken across the box in the first frame."""
    molecules.universe.trajectory[0]
    half_box = molecules.dimensions[:3].min() / 2

    for fragment in molecules.fragments:
        if _longest_bond(fragment, unwrapped=False) > half_box:
            resname = fragment.residues.resnames[0]
            resid = fragment.residues.resids[0]
            msg = (
                f"{trajectory} is not whole: residue {resname} {resid} is broken "
                "across the box in the first frame."
            )
            raise ValueError(msg)


def _longest_bond(fragment: AtomGroup, *, unwrapped: bool) -> float:
    if len(fragment.bonds) == 0:
        return 0.0

    if unwrapped:
        positions = fragment.unwrap(reference=None, inplace=False)
    else:
        positions = fragment.positions

    order = np.argsort(fragment.ix)
    pairs = order[np.searchsorted(fragment.ix, fragment.bonds.indices, sorter=order)]
    lengths = np.linalg.norm(positions[pairs[:, 0]] - positions[pairs[:, 1]], axis=1)
    return float(lengths.max())
