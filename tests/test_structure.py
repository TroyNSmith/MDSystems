"""RDFs and intramolecular distance distributions."""

from pathlib import Path

import numpy as np
import pytest
from MDAnalysis.analysis.rdf import InterRDF
from MDAnalysis.lib.distances import calc_bonds

import mdsystems
from mdsystems import ureg

ANGSTROM = ureg.angstrom

FIXTURE = Path(__file__).parent / "fixtures" / "pore_oct"
TOPOLOGY = FIXTURE / "run.tpr"
WRAPPED = FIXTURE / "traj.xtc"

# Radius of the largest sphere inside pore_oct's hexagonal box: a sin(60°) / 2
INSCRIBED = 48.2881 * np.sin(np.pi / 3) / 2


@pytest.fixture
def universe():
    sim = mdsystems.open(TOPOLOGY, WRAPPED, whole=False, nojump=False)
    return sim.universe


def test_rdf_matches_interrdf_excluding_same_residue(universe):
    o = universe.select_atoms("resname OCT and name O01")
    c = universe.select_atoms("resname OCT and name C0O")

    result = mdsystems.rdf(o, c, r_max=12.0 * ANGSTROM, bin_width=0.1 * ANGSTROM)

    ref = InterRDF(o, c, nbins=120, range=(0.0, 12.0), exclude_same="residue").run()
    np.testing.assert_allclose(result.r.m_as(ANGSTROM), ref.results.bins)
    np.testing.assert_allclose(result.counts, ref.results.count)
    np.testing.assert_allclose(result.g, ref.results.rdf)


def test_rdf_never_counts_pairs_in_the_same_molecule(universe):
    o = universe.select_atoms("resname OCT and name O01")
    c = universe.select_atoms("resname OCT and name C0O")
    # Every O01-C0O pair within a molecule is shorter than 12 Å
    longest_intra = calc_bonds(o.positions, c.positions, box=universe.dimensions)
    assert longest_intra.max() < 12.0

    result = mdsystems.rdf(o, c, r_max=12.0 * ANGSTROM, stop=1)

    every_pair = InterRDF(o, c, nbins=120, range=(0.0, 12.0)).run(stop=1)
    assert every_pair.results.count.sum() - result.counts.sum() == len(o)


def test_rdf_defaults_to_inscribed_sphere(universe):
    o = universe.select_atoms("resname OCT and name O01")

    result = mdsystems.rdf(o, o, stop=1)

    assert result.r[-1].m_as(ANGSTROM) < INSCRIBED
    assert result.r[-1].m_as(ANGSTROM) > INSCRIBED - 0.1


def test_rdf_refuses_r_max_beyond_inscribed_sphere(universe):
    o = universe.select_atoms("resname OCT and name O01")

    with pytest.raises(ValueError, match="r_max"):
        mdsystems.rdf(o, o, r_max=25.0 * ANGSTROM)


def test_intramolecular_density_integrates_to_one(universe):
    o = universe.select_atoms("resname OCT and name O01")
    c = universe.select_atoms("resname OCT and name C0O")

    width = 0.05 * ANGSTROM
    result = mdsystems.intramolecular_distances(o, c, bin_width=width)

    assert result.counts.sum() == len(o) * universe.trajectory.n_frames
    np.testing.assert_allclose((result.density.sum() * width).m_as(""), 1.0)


def test_intramolecular_distance_matches_hand_calculation(universe):
    residue = universe.select_atoms("resname OCT").residues[0]
    o = residue.atoms.select_atoms("name O01")
    c = residue.atoms.select_atoms("name C0O")

    result = mdsystems.intramolecular_distances(o, c, bin_width=0.1 * ANGSTROM, stop=1)

    universe.trajectory[0]
    distance = calc_bonds(o.positions, c.positions, box=universe.dimensions)[0]
    assert result.counts.sum() == 1
    assert result.counts[int(distance / 0.1)] == 1


def test_intramolecular_pairs_skip_an_atom_with_itself(universe):
    residue = universe.select_atoms("resname OCT").residues[0]
    carbons = residue.atoms.select_atoms("name C*")

    result = mdsystems.intramolecular_distances(carbons, carbons, stop=1)

    n = len(carbons)
    assert result.counts.sum() == n * (n - 1)


def test_r_max_in_nm_gives_bin_centres_in_angstrom(universe):
    o = universe.select_atoms("resname OCT and name O01")
    c = universe.select_atoms("resname OCT and name C0O")

    in_nm = mdsystems.rdf(o, c, r_max=1.2 * ureg.nm, bin_width=0.01 * ureg.nm, stop=1)
    in_angstrom = mdsystems.rdf(
        o, c, r_max=12.0 * ANGSTROM, bin_width=0.1 * ANGSTROM, stop=1
    )

    assert in_nm.r.units == ANGSTROM
    np.testing.assert_allclose(in_nm.r.m_as(ANGSTROM), in_angstrom.r.m_as(ANGSTROM))
    np.testing.assert_allclose(in_nm.g, in_angstrom.g)


def test_bare_numbers_are_refused(universe):
    o = universe.select_atoms("resname OCT and name O01")

    with pytest.raises(TypeError, match="r_max must be a Pint Quantity"):
        mdsystems.rdf(o, o, r_max=12.0)  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="bin_width must be a Pint Quantity"):
        mdsystems.rdf(o, o, bin_width=0.1)  # ty: ignore[invalid-argument-type]


def test_a_time_is_refused_as_a_length(universe):
    o = universe.select_atoms("resname OCT and name O01")

    with pytest.raises(TypeError, match="r_max"):
        mdsystems.intramolecular_distances(o, o, r_max=5.0 * ureg.ps)


def test_density_is_per_length(universe):
    residue = universe.select_atoms("resname OCT").residues[0]
    o = residue.atoms.select_atoms("name O01")
    c = residue.atoms.select_atoms("name C0O")

    result = mdsystems.intramolecular_distances(o, c, stop=1)

    assert result.density.units == 1 / ANGSTROM
