"""Sites: named atoms and centres of mass, and analyses that take them."""

from pathlib import Path

import numpy as np
import pytest
from MDAnalysis.lib.mdamath import triclinic_vectors

import mdsystems
from mdsystems import Sites, ureg

ANGSTROM = ureg.angstrom

FIXTURE = Path(__file__).parent / "fixtures" / "pore_oct"
TOPOLOGY = FIXTURE / "run.tpr"
WRAPPED = FIXTURE / "traj.xtc"
WHOLE = FIXTURE / "traj_whole.xtc"


@pytest.fixture
def universe():
    return mdsystems.open(TOPOLOGY, WRAPPED, whole=False, nojump=False).universe


def _minimum_image(delta, dimensions):
    box = triclinic_vectors(dimensions)
    fractional = delta @ np.linalg.inv(box)
    return (fractional - np.round(fractional)) @ box


def test_atom_sites_are_at_the_atoms(universe):
    o = universe.select_atoms("resname OCT and name O01")

    sites = Sites.from_atoms(o)

    assert len(sites) == len(o) == 157
    np.testing.assert_array_equal(sites.positions, o.positions)
    np.testing.assert_array_equal(sites.resindices, o.resindices)


def test_atom_sites_refuse_two_atoms_in_a_residue(universe):
    oh = universe.select_atoms("resname OCT and (name O01 or name H*)")

    with pytest.raises(ValueError, match="exactly one per residue"):
        Sites.from_atoms(oh)


def test_sites_refuse_an_empty_selection(universe):
    nothing = universe.select_atoms("resname NOPE")

    with pytest.raises(ValueError, match="empty"):
        Sites.centres_of_mass(nothing)


def test_centres_of_mass_match_mdanalysis(universe):
    octanol = universe.select_atoms("resname OCT")

    sites = Sites.centres_of_mass(octanol)

    expected = octanol.center_of_mass(compound="residues", unwrap=True)
    np.testing.assert_allclose(sites.positions, expected)
    assert len(sites) == 157
    np.testing.assert_array_equal(sites.resindices, octanol.residues.resindices)


def test_centres_of_mass_agree_between_wrapped_and_whole_files(universe):
    whole = mdsystems.open(TOPOLOGY, WHOLE, whole=True, nojump=False).universe
    from_wrapped = Sites.centres_of_mass(universe.select_atoms("resname OCT"))
    from_whole = Sites.centres_of_mass(whole.select_atoms("resname OCT"))

    for frame in (0, 7, 19):
        universe.trajectory[frame]
        whole.trajectory[frame]
        delta = from_wrapped.positions - from_whole.positions
        offset = _minimum_image(delta, universe.dimensions)
        # xtc stores positions to 0.01 Å, so the two files differ by rounding
        np.testing.assert_allclose(offset, 0.0, atol=1e-2)


def test_rdf_of_atom_sites_matches_rdf_of_the_atoms(universe):
    o = universe.select_atoms("resname OCT and name O01")
    c = universe.select_atoms("resname OCT and name C0O")

    of_atoms = mdsystems.rdf(o, c, r_max=12.0 * ANGSTROM)
    of_sites = mdsystems.rdf(
        Sites.from_atoms(o), Sites.from_atoms(c), r_max=12.0 * ANGSTROM
    )

    np.testing.assert_allclose(of_sites.r.m_as(ANGSTROM), of_atoms.r.m_as(ANGSTROM))
    np.testing.assert_array_equal(of_sites.counts, of_atoms.counts)
    np.testing.assert_allclose(of_sites.g, of_atoms.g, rtol=1e-5)


def test_centre_of_mass_rdf_counts_every_other_molecule(universe):
    sites = Sites.centres_of_mass(universe.select_atoms("resname OCT"))

    result = mdsystems.rdf(sites, sites, stop=1)

    universe.trajectory[0]
    positions = sites.positions
    delta = _minimum_image(
        positions[:, None, :] - positions[None, :, :], universe.dimensions
    ).reshape(-1, 3)
    distances = np.linalg.norm(delta, axis=1)
    r_last = result.r[-1].m_as(ANGSTROM) + 0.05
    expected = np.count_nonzero((distances > 0) & (distances < r_last))
    assert result.counts.sum() == expected


def test_intramolecular_distance_from_centre_of_mass_to_an_atom(universe):
    octanol = universe.select_atoms("resname OCT")
    o = universe.select_atoms("resname OCT and name O01")
    centres = Sites.centres_of_mass(octanol)

    result = mdsystems.intramolecular_distances(centres, o, stop=1)

    assert result.counts.sum() == len(o)
    universe.trajectory[0]
    distances = np.linalg.norm(
        _minimum_image(centres.positions - o.positions, universe.dimensions), axis=1
    )
    expected = np.histogram(
        distances, bins=len(result.r), range=(0, len(result.r) * 0.1)
    )
    np.testing.assert_array_equal(result.counts, expected[0])


def test_intramolecular_skips_a_site_with_itself(universe):
    centres = Sites.centres_of_mass(universe.select_atoms("resname OCT"))
    o = Sites.from_atoms(universe.select_atoms("resname OCT and name O01"))

    for sites in (centres, o):
        with pytest.raises(ValueError, match="No pair of different sites"):
            mdsystems.intramolecular_distances(sites, sites, stop=1)


def test_radial_density_of_centres_of_mass(universe):
    centres = Sites.centres_of_mass(universe.select_atoms("resname OCT"))

    profile = mdsystems.radial_density(centres, stop=2)

    assert profile.counts.sum() == 2 * 157
