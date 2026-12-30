"""Sites: one point per molecule, its own type rather than a pseudo-atom (ADR 0004)."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
from MDAnalysis import AtomGroup, Universe


@dataclass(frozen=True, eq=False)
class Sites:
    r"""One site per residue, such as a named atom or the residue's centre of mass.

    Make sites with [](`~mdsystems.Sites.from_atoms`) or
    [](`~mdsystems.Sites.centres_of_mass`). They are read at the universe's
    current frame, like an AtomGroup's positions, and analyses such as
    [](`~mdsystems.rdf`) take them in place of an AtomGroup.

    Attributes
    ----------
    atoms
        The atoms the sites are built from.
    kind
        ``"atom"`` for a named atom in each residue, or ``"centre of mass"``.
    """

    atoms: AtomGroup
    kind: Literal["atom", "centre of mass"]

    @classmethod
    def from_atoms(cls, atoms: AtomGroup) -> Sites:
        """Make one site of each atom, which must be the only one of ``atoms`` in its residue.

        Parameters
        ----------
        atoms
            Exactly one atom in each residue, such as
            ``select_atoms("resname OCT and name O01")``.

        Returns
        -------
        Sites
            A site at each atom.

        Raises
        ------
        ValueError
            If ``atoms`` is empty or holds two atoms of one residue.
        """
        _check_not_empty(atoms)
        per_residue = np.bincount(atoms.resindices)
        if per_residue.max() > 1:
            resindex = int(np.argmax(per_residue))
            residue = atoms.universe.residues[resindex]
            msg = (
                f"Residue {residue.resname} {residue.resid} has "
                f"{per_residue[resindex]} of the atoms; atom sites need exactly one "
                "per residue."
            )
            raise ValueError(msg)
        return cls(atoms=atoms, kind="atom")

    @classmethod
    def centres_of_mass(cls, atoms: AtomGroup) -> Sites:
        r"""Make one site at the centre of mass of each residue's atoms in ``atoms``.

        Each residue is made whole before its centre of mass is taken, so any
        wrapping state works, and in a nojump trajectory the sites move
        continuously.

        Parameters
        ----------
        atoms
            The atoms to weigh, such as ``select_atoms("resname OCT")``. The
            topology must have masses and bonds.

        Returns
        -------
        Sites
            A site at the centre of mass of each residue.

        Notes
        -----
        The site of residue $m$ is

        $$
        \mathbf{R}_m = \frac{\sum_{i \in m} m_i \mathbf{x}_i}{\sum_{i \in m} m_i},
        $$

        where $i$ runs over the atoms of ``atoms`` in residue $m$, $m_i$ is the
        mass of atom $i$, and $\mathbf{x}_i$ its position after residue $m$
        has been made whole across the box faces.
        """
        _check_not_empty(atoms)
        return cls(atoms=atoms, kind="centre of mass")

    @property
    def universe(self) -> Universe:
        """The universe the sites belong to."""
        return self.atoms.universe

    @property
    def dimensions(self) -> np.ndarray:
        """The box at the current frame, as an AtomGroup gives it."""
        return self.atoms.dimensions

    @property
    def resindices(self) -> np.ndarray:
        """The residue index of each site, in the order of ``positions``."""
        if self.kind == "atom":
            return self.atoms.resindices
        return self.atoms.residues.resindices

    @property
    def positions(self) -> np.ndarray:
        """Each site's position at the current frame, shape ``(n_sites, 3)``, in Å."""
        if self.kind == "atom":
            return self.atoms.positions
        return self.atoms.center_of_mass(compound="residues", unwrap=True)

    def __len__(self) -> int:
        """The number of sites, one per residue."""
        return len(self.resindices)


def _check_not_empty(atoms: AtomGroup) -> None:
    if atoms.n_atoms == 0:
        msg = "No atoms to make sites from: the selection is empty."
        raise ValueError(msg)
