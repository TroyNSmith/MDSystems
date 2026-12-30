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


def _octanol_oxygens(sim):
    return sim.universe.select_atoms("resname OCT and name O01")


def test_profile_counts_every_atom_inside_the_box():
    sim = _wrapped()
    o = _octanol_oxygens(sim)

    profile = mdsystems.radial_density(o, bin_width=0.5 * ANGSTROM)

    assert profile.counts.sum() == len(o) * sim.universe.trajectory.n_frames
    edges = np.append(0.0, profile.r.m_as(ANGSTROM) + 0.25)
    volumes = np.pi * np.diff(edges**2) * sim.universe.dimensions[2]
    total = (profile.density.m_as(ANGSTROM**-3) * volumes).sum()
    np.testing.assert_allclose(total, len(o), rtol=1e-4)


_BOX_50 = np.array([50.0, 50.0, 20.0, 90.0, 90.0, 90.0])


def test_profile_of_a_uniform_cylinder_is_flat():
    rng = np.random.default_rng(0)
    n, radius, height = 200_000, 10.0, 20.0
    r = radius * np.sqrt(rng.random(n))
    theta = 2 * np.pi * rng.random(n)
    centre = np.array([31.0, 18.0])
    liquid = np.column_stack(
        [
            centre[0] + r * np.cos(theta),
            centre[1] + r * np.sin(theta),
            height * rng.random(n),
        ]
    )
    # A wall filling the rest of a 50 Å square box, on a grid
    grid = np.stack(np.meshgrid(np.arange(0, 50, 1.0), np.arange(0, 50, 1.0)), -1)
    grid = grid.reshape(-1, 2)
    grid = grid[np.linalg.norm(_difference(grid, centre, _BOX_50), axis=1) > 12.0]
    wall = np.column_stack([grid, np.zeros(len(grid))])
    universe = mda.Universe.empty(n + len(wall), trajectory=True)
    universe.atoms.positions = np.concatenate([liquid, wall])
    universe.dimensions = _BOX_50
    atoms = universe.atoms

    profile = mdsystems.radial_density(
        atoms[:n], wall=atoms[n:], r_max=9.0 * ANGSTROM, bin_width=1.0 * ANGSTROM
    )

    expected = n / (np.pi * radius**2 * height)
    np.testing.assert_allclose(profile.density.m_as(ANGSTROM**-3), expected, rtol=0.05)


def test_profile_places_an_atom_by_its_distance_from_the_pore_axis():
    sim = _wrapped()
    o = _octanol_oxygens(sim)[:1]

    profile = mdsystems.radial_density(o, bin_width=0.1 * ANGSTROM, stop=1)

    sim.universe.trajectory[0]
    centre = mdsystems.pore_centre(sim, stop=1)[0].m_as(ANGSTROM)
    offset = _difference(o.positions[0, :2], centre, sim.universe.dimensions)
    (k,) = np.nonzero(profile.counts)
    assert k[0] == int(np.linalg.norm(offset) / 0.1)


def test_profile_refuses_r_max_beyond_the_inscribed_circle():
    o = _octanol_oxygens(_wrapped())

    with pytest.raises(ValueError, match="r_max"):
        mdsystems.radial_density(o, r_max=25.0 * ANGSTROM)


def test_profile_defaults_to_the_inscribed_circle_and_reports_per_volume():
    o = _octanol_oxygens(_wrapped())

    profile = mdsystems.radial_density(o, stop=1)

    # 48.2881 Å · sin 60° / 2: half the distance between the box's faces in xy
    assert 20.8 < profile.r[-1].m_as(ANGSTROM) < 20.92
    assert profile.density.units == ANGSTROM**-3
