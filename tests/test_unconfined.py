"""What only an unconfined system can show, on a mixture of 1-octanol and PEG-200."""

from pathlib import Path

import numpy as np
import pytest

import mdsystems
from mdsystems import Sites, ureg

ANGSTROM = ureg.angstrom

FIXTURE = Path(__file__).parent / "fixtures" / "oct_peg"
TOPOLOGY = FIXTURE / "run.tpr"
WRAPPED = FIXTURE / "traj.xtc"

N_FRAMES = 17
N_OCTANOL = 200
N_PEG = 800

DONORS = "(resname UNK and name O01) or (not resname UNK and name OA*)"


@pytest.fixture(scope="module")
def sim():
    return mdsystems.open(TOPOLOGY, WRAPPED, whole=False, nojump=False)


@pytest.fixture(scope="module")
def universe(sim):
    return sim.universe


@pytest.fixture(scope="module")
def bonds(universe):
    return mdsystems.hydrogen_bonds(
        universe.select_atoms(DONORS), universe.select_atoms("name O*")
    )


def _longest_bond(sim):
    """Longest bond over all frames, without minimum image."""
    bonds = sim.universe.bonds
    return max(bonds.values(pbc=False).max() for _ in sim.universe.trajectory)


def test_there_are_no_frameworks(sim):
    assert sim.frameworks.n_atoms == 0
    assert sim.molecules.n_atoms == sim.universe.atoms.n_atoms


def test_every_molecule_can_be_made_whole(sim):
    made_whole = mdsystems.open(
        TOPOLOGY, WRAPPED, whole=False, nojump=False, make_whole=True
    )

    assert _longest_bond(sim) > 60.0  # broken across the 67.7 Å box
    assert _longest_bond(made_whole) < 2.0


def test_write_nojump_from_wrapped(tmp_path):
    out = mdsystems.write_nojump(
        TOPOLOGY, WRAPPED, tmp_path / "nojump.xtc", whole=False
    )
    sim = mdsystems.open(TOPOLOGY, out, whole=True, nojump=True)

    assert _longest_bond(sim) < 2.0
    trajectory = sim.universe.trajectory
    positions = np.array([ts.positions.copy() for ts in trajectory])
    assert len(positions) == N_FRAMES
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=2)
    assert steps.max() < 20.0  # a jump is ~68 Å; atoms move up to ~13 Å in 60 ps


def test_centres_of_mass_of_molecules_of_different_sizes(universe):
    atoms = universe.atoms

    sites = Sites.centres_of_mass(atoms)

    assert len(np.unique(np.bincount(atoms.resindices))) == 7
    assert len(sites) == N_OCTANOL + N_PEG
    expected = atoms.center_of_mass(compound="residues", unwrap=True)
    np.testing.assert_allclose(sites.positions, expected)


def test_rdf_settles_at_one(universe):
    sites = Sites.centres_of_mass(universe.atoms)

    result = mdsystems.rdf(sites, sites, bin_width=0.5 * ANGSTROM)

    far = result.r.m_as(ANGSTROM) > 20.0
    np.testing.assert_allclose(result.g[far].mean(), 1.0, atol=0.01)


def test_molecules_have_no_preferred_direction(universe):
    result = mdsystems.radius_of_gyration(universe.atoms)

    tensor = result.tensor.m_as(ANGSTROM**2).mean(axis=0)
    isotropic = np.eye(3) * np.trace(tensor) / 3
    np.testing.assert_allclose(tensor / isotropic[0, 0], np.eye(3), atol=0.05)


def test_bonds_are_within_or_between_molecules_never_to_a_wall(universe, bonds):
    stats = mdsystems.hydrogen_bond_statistics(bonds)

    resindices = universe.atoms.resindices
    same = resindices[bonds.donor] == resindices[bonds.acceptor]
    assert (bonds.bond_class[same] == "intramolecular").all()
    assert (bonds.bond_class[~same] == "intermolecular").all()
    assert stats.per_frame["wall"].sum() == 0
    # PEG can bend back on itself; octanol has only one oxygen
    assert same.any()
    assert (universe.atoms[bonds.donor[same]].resnames != "UNK").all()


def test_clusters_cover_every_molecule_in_every_frame(bonds):
    clusters = mdsystems.hydrogen_bond_clusters(bonds)

    assert clusters.n_molecules == N_OCTANOL + N_PEG
    assert clusters.counts.shape[0] == N_FRAMES
    np.testing.assert_array_equal(clusters.counts @ clusters.sizes, N_OCTANOL + N_PEG)


def test_pore_centre_needs_a_wall(sim):
    with pytest.raises(ValueError, match="The wall has no atoms"):
        mdsystems.pore_centre(sim)


def test_radial_density_needs_a_wall(universe):
    with pytest.raises(ValueError, match="The wall has no atoms"):
        mdsystems.radial_density(universe.select_atoms("name O01"))


def test_hydrogen_bond_profile_needs_a_wall(universe, bonds):
    o = universe.select_atoms("name O01")

    with pytest.raises(ValueError, match="The wall has no atoms"):
        mdsystems.hydrogen_bond_profile(bonds, o, o)
