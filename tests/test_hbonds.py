"""Hydrogen bonds: detection and statistics."""

from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
from MDAnalysis.coordinates.memory import MemoryReader

import mdsystems
from mdsystems import ureg

ANGSTROM = ureg.angstrom

FIXTURE = Path(__file__).parent / "fixtures" / "pore_oct"
TOPOLOGY = FIXTURE / "run.tpr"
WRAPPED = FIXTURE / "traj.xtc"

DONORS = "(resname OCT and name O01) or (resname PORE and name Oh)"
ACCEPTORS = "(resname OCT and name O01) or (resname PORE and name Oh Os)"


@pytest.fixture(scope="module")
def universe():
    return mdsystems.open(TOPOLOGY, WRAPPED, whole=False, nojump=False).universe


@pytest.fixture(scope="module")
def bonds(universe):
    donors = universe.select_atoms(DONORS)
    acceptors = universe.select_atoms(ACCEPTORS)
    return mdsystems.hydrogen_bonds(donors, acceptors)


def test_bonds_match_mdanalysis(universe, bonds):
    reference = HydrogenBondAnalysis(
        universe,
        donors_sel=None,
        hydrogens_sel="(resname OCT and name H00) or (resname PORE and name Ho)",
        acceptors_sel=ACCEPTORS,
        d_a_cutoff=3.5,
        d_h_a_angle_cutoff=150,
    ).run()

    table = reference.results.hbonds
    assert len(bonds) == len(table) > 0
    np.testing.assert_array_equal(bonds.frame, table[:, 0])
    np.testing.assert_array_equal(bonds.donor, table[:, 1])
    np.testing.assert_array_equal(bonds.hydrogen, table[:, 2])
    np.testing.assert_array_equal(bonds.acceptor, table[:, 3])
    np.testing.assert_allclose(bonds.distance.m_as(ANGSTROM), table[:, 4])
    np.testing.assert_allclose(bonds.angle.m_as(ureg.degree), table[:, 5])
    np.testing.assert_array_equal(bonds.frames, np.arange(20))


def test_bonds_to_the_wall_are_wall_bonds(universe, bonds):
    atoms = universe.atoms
    touches_pore = (atoms[bonds.donor].resnames == "PORE") | (
        atoms[bonds.acceptor].resnames == "PORE"
    )

    assert touches_pore.any()
    assert (bonds.bond_class[touches_pore] == "wall").all()
    assert (bonds.bond_class[~touches_pore] == "intermolecular").all()


def test_tighter_criteria_find_fewer_bonds(universe, bonds):
    donors = universe.select_atoms(DONORS)
    acceptors = universe.select_atoms(ACCEPTORS)

    tight = mdsystems.hydrogen_bonds(
        donors,
        acceptors,
        d_a_cutoff=0.3 * ureg.nm,
        d_h_a_angle_cutoff=160 * ureg.degree,
        stop=5,
    )

    assert 0 < len(tight) < np.count_nonzero(bonds.frame < 5)
    assert tight.distance.m_as(ANGSTROM).max() <= 3.0
    assert tight.angle.m_as(ureg.degree).min() >= 160


def test_statistics_add_up(bonds):
    stats = mdsystems.hydrogen_bond_statistics(bonds)

    total = stats.per_frame["total"]
    assert total.sum() == len(bonds)
    by_class = sum(
        stats.per_frame[c] for c in ("intramolecular", "intermolecular", "wall")
    )
    np.testing.assert_array_equal(by_class, total)
    assert stats.mean["total"] == pytest.approx(len(bonds) / 20)
    assert stats.std["total"] == pytest.approx(total.std())
    assert sum(stats.pairs.values()) == pytest.approx(stats.mean["total"])
    counts = list(stats.pairs.values())
    assert counts == sorted(counts, reverse=True)
    assert ("OCT", "O01", "OCT", "O01") in stats.pairs


def _toy(frames):
    """Two molecules: A is O0-H1 ... O2-H3 bent back on itself; B is O4-H5."""
    universe = mda.Universe.empty(
        6, n_residues=2, atom_resindex=[0, 0, 0, 0, 1, 1], trajectory=False
    )
    universe.add_TopologyAttr("names", ["O", "H", "O", "H", "O", "H"])
    universe.add_TopologyAttr("resnames", ["A", "B"])
    universe.add_TopologyAttr("masses", [16.0, 1.0, 16.0, 1.0, 16.0, 1.0])
    # O0-H1 and O2-H3 are joined through a long bond so both sit in molecule A
    universe.add_TopologyAttr("bonds", [(0, 1), (2, 3), (0, 2), (4, 5)])
    universe.load_new(np.array(frames, dtype=np.float32), format=MemoryReader)
    for ts in universe.trajectory:
        ts.dimensions = [40.0, 40.0, 40.0, 90.0, 90.0, 90.0]
    return universe


def test_a_bond_within_one_molecule_is_intramolecular_and_empty_frames_count():
    # Frame 0: H1 points from O0 at O2 (same molecule); O4-H5 far away.
    # Frame 1: everything apart, no bonds.
    bonded = [
        [0, 0, 0],
        [1, 0, 0],
        [2.8, 0, 0],
        [2.8, 1, 0],
        [20, 20, 20],
        [21, 20, 20],
    ]
    apart = [[0, 0, 0], [1, 0, 0], [0, 10, 0], [0, 11, 0], [20, 20, 20], [21, 20, 20]]
    universe = _toy([bonded, apart])
    oxygens = universe.select_atoms("name O")

    bonds = mdsystems.hydrogen_bonds(oxygens, oxygens)
    stats = mdsystems.hydrogen_bond_statistics(bonds)

    assert len(bonds) == 1
    assert bonds.bond_class[0] == "intramolecular"
    np.testing.assert_array_equal(stats.per_frame["intramolecular"], [1, 0])
    assert stats.mean["intramolecular"] == 0.5
    assert stats.pairs == {("A", "O", "A", "O"): 0.5}


def test_donors_without_hydrogens_are_refused(universe):
    siloxane = universe.select_atoms("resname PORE and name Os")

    with pytest.raises(ValueError, match="No donor has a hydrogen"):
        mdsystems.hydrogen_bonds(siloxane, siloxane)


def test_empty_selections_are_refused(universe):
    o = universe.select_atoms("resname OCT and name O01")
    nothing = universe.select_atoms("resname NOPE")

    with pytest.raises(ValueError, match="No donors"):
        mdsystems.hydrogen_bonds(nothing, o)
    with pytest.raises(ValueError, match="No acceptors"):
        mdsystems.hydrogen_bonds(o, nothing)


def test_criteria_must_be_quantities(universe):
    o = universe.select_atoms("resname OCT and name O01")

    with pytest.raises(TypeError, match="d_a_cutoff must be a Pint Quantity"):
        mdsystems.hydrogen_bonds(o, o, d_a_cutoff=3.5)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="d_h_a_angle_cutoff"):
        mdsystems.hydrogen_bonds(o, o, d_h_a_angle_cutoff=150)  # ty: ignore[invalid-argument-type]
