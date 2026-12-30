"""The pore centre."""

from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest
from MDAnalysis.lib.mdamath import triclinic_vectors
from MDAnalysis.transformations import translate, wrap
from MDAnalysis.transformations.boxdimensions import set_dimensions

import mdsystems
from mdsystems import ureg

ANGSTROM = ureg.angstrom

FIXTURE = Path(__file__).parent / "fixtures" / "pore_oct"
TOPOLOGY = FIXTURE / "run.tpr"
WRAPPED = FIXTURE / "traj.xtc"
WHOLE = FIXTURE / "traj_whole.xtc"
NOJUMP = FIXTURE / "traj_unwrapped.xtc"


def _wrapped():
    return mdsystems.open(TOPOLOGY, WRAPPED, whole=False, nojump=False)


def _periodic_mean(positions, dimensions):
    """Circular mean in xy, the centre of whatever fills a channel."""
    plane = triclinic_vectors(dimensions)[:2, :2]
    fractional = positions[:, :2] @ np.linalg.inv(plane)
    mean = np.exp(2j * np.pi * fractional).mean(axis=0)
    return (np.angle(mean) / (2 * np.pi) % 1.0) @ plane


def _difference(a, b, dimensions):
    """Shortest xy difference between two points, over periodic images."""
    plane = triclinic_vectors(dimensions)[:2, :2]
    fractional = (np.asarray(a) - np.asarray(b)) @ np.linalg.inv(plane)
    return (fractional - np.round(fractional)) @ plane


def test_centre_is_where_the_liquid_fills_the_channel():
    sim = _wrapped()

    centre = mdsystems.pore_centre(sim)

    assert centre.units == ANGSTROM
    assert centre.shape == (sim.universe.trajectory.n_frames, 2)
    sim.universe.trajectory[0]
    liquid = _periodic_mean(sim.molecules.positions, sim.universe.dimensions)
    offset = _difference(centre[0].m_as(ANGSTROM), liquid, sim.universe.dimensions)
    assert np.linalg.norm(offset) < 0.5


def test_centre_follows_a_pore_moved_across_the_box_faces():
    shift = np.array([17.0, -9.0, 3.0])
    original = mdsystems.pore_centre(_wrapped(), stop=3).m_as(ANGSTROM)

    moved = _wrapped()
    atoms = moved.universe.atoms
    moved.universe.trajectory.add_transformations(translate(shift), wrap(atoms))
    centre = mdsystems.pore_centre(moved, stop=3).m_as(ANGSTROM)

    dimensions = moved.universe.dimensions
    for before, after in zip(original, centre, strict=True):
        offset = _difference(after, before + shift[:2], dimensions)
        np.testing.assert_allclose(offset, 0.0, atol=1e-3)


@pytest.mark.parametrize(
    ("trajectory", "whole", "nojump"),
    [(WHOLE, True, False), (NOJUMP, False, True)],
)
def test_centre_is_the_same_in_every_wrapping_state(trajectory, whole, nojump):
    expected = mdsystems.pore_centre(_wrapped()).m_as(ANGSTROM)
    sim = mdsystems.open(TOPOLOGY, trajectory, whole=whole, nojump=nojump)

    centre = mdsystems.pore_centre(sim).m_as(ANGSTROM)

    dimensions = sim.universe.dimensions
    for a, b in zip(centre, expected, strict=True):
        np.testing.assert_allclose(_difference(a, b, dimensions), 0.0, atol=1e-2)


def test_frame_range_selects_frames():
    sim = _wrapped()

    every = mdsystems.pore_centre(sim)
    some = mdsystems.pore_centre(sim, start=2, stop=10, step=3)

    np.testing.assert_allclose(some.m_as(ANGSTROM), every[2:10:3].m_as(ANGSTROM))


def test_an_explicit_wall_replaces_the_frameworks():
    sim = _wrapped()
    oxygens = sim.universe.select_atoms("resname PORE and name Os")

    by_oxygen = mdsystems.pore_centre(sim, wall=oxygens, stop=1).m_as(ANGSTROM)
    by_default = mdsystems.pore_centre(sim, stop=1).m_as(ANGSTROM)

    offset = _difference(by_oxygen[0], by_default[0], sim.universe.dimensions)
    assert np.linalg.norm(offset) < 1.0


def test_a_box_tilted_away_from_z_is_refused():
    sim = _wrapped()
    sim.universe.trajectory.add_transformations(
        set_dimensions([48.2881, 48.2881, 67.6346, 80.0, 90.0, 60.0])
    )

    with pytest.raises(ValueError, match="pore axis is always z"):
        mdsystems.pore_centre(sim, stop=1)


def _toy(positions):
    universe = mda.Universe.empty(len(positions), trajectory=True)
    universe.atoms.positions = positions
    universe.dimensions = [10.0, 10.0, 10.0, 90.0, 90.0, 90.0]
    atoms = universe.atoms
    return mdsystems.Simulation(universe, whole=True, nojump=False, frameworks=atoms)


def test_a_wall_with_two_identical_holes_is_refused():
    sim = _toy(np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 0.0]]))

    with pytest.raises(ValueError, match="no single hole"):
        mdsystems.pore_centre(sim)


def test_an_empty_wall_is_refused():
    sim = _toy(np.array([[0.0, 0.0, 0.0]]))

    with pytest.raises(ValueError, match="no atoms"):
        mdsystems.pore_centre(sim, wall=sim.universe.atoms[[]])
