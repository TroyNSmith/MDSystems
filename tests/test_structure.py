"""RDFs and intramolecular distance distributions."""

from pathlib import Path

import numpy as np
import pytest
from MDAnalysis.analysis.rdf import InterRDF
from MDAnalysis.lib.distances import calc_bonds

import mdsystems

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

    result = mdsystems.rdf(o, c, r_max=12.0, bin_width=0.1)

    ref = InterRDF(o, c, nbins=120, range=(0.0, 12.0), exclude_same="residue").run()
    np.testing.assert_allclose(result.r, ref.results.bins)
    np.testing.assert_allclose(result.counts, ref.results.count)
    np.testing.assert_allclose(result.g, ref.results.rdf)


def test_rdf_never_counts_pairs_in_the_same_molecule(universe):
    o = universe.select_atoms("resname OCT and name O01")
    c = universe.select_atoms("resname OCT and name C0O")
    # Every O01-C0O pair within a molecule is shorter than 12 Å
    longest_intra = calc_bonds(o.positions, c.positions, box=universe.dimensions)
    assert longest_intra.max() < 12.0

    result = mdsystems.rdf(o, c, r_max=12.0, stop=1)

    every_pair = InterRDF(o, c, nbins=120, range=(0.0, 12.0)).run(stop=1)
    assert every_pair.results.count.sum() - result.counts.sum() == len(o)


def test_rdf_defaults_to_inscribed_sphere(universe):
    o = universe.select_atoms("resname OCT and name O01")

    result = mdsystems.rdf(o, o, stop=1)

    assert result.r[-1] < INSCRIBED
    assert result.r[-1] > INSCRIBED - 0.1


def test_rdf_refuses_r_max_beyond_inscribed_sphere(universe):
    o = universe.select_atoms("resname OCT and name O01")

    with pytest.raises(ValueError, match="r_max"):
        mdsystems.rdf(o, o, r_max=25.0)


def test_intramolecular_density_integrates_to_one(universe):
    o = universe.select_atoms("resname OCT and name O01")
    c = universe.select_atoms("resname OCT and name C0O")

    result = mdsystems.intramolecular_distances(o, c, bin_width=0.05)

    assert result.counts.sum() == len(o) * universe.trajectory.n_frames
    np.testing.assert_allclose(result.density.sum() * 0.05, 1.0)


def test_intramolecular_distance_matches_hand_calculation(universe):
    residue = universe.select_atoms("resname OCT").residues[0]
    o = residue.atoms.select_atoms("name O01")
    c = residue.atoms.select_atoms("name C0O")

    result = mdsystems.intramolecular_distances(o, c, bin_width=0.1, stop=1)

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
