"""The radius of gyration."""

from pathlib import Path

import MDAnalysis as mda
import numpy as np
import pytest

import mdsystems
from mdsystems import ureg
from mdsystems._structure import _Gyration

ANGSTROM = ureg.angstrom

FIXTURE = Path(__file__).parent / "fixtures" / "pore_oct"
TOPOLOGY = FIXTURE / "run.tpr"
WRAPPED = FIXTURE / "traj.xtc"
WHOLE = FIXTURE / "traj_whole.xtc"


@pytest.fixture
def wrapped():
    return mdsystems.open(TOPOLOGY, WRAPPED, whole=False, nojump=False).universe


@pytest.fixture
def whole():
    return mdsystems.open(TOPOLOGY, WHOLE, whole=True, nojump=False).universe


def test_rg_matches_mdanalysis_per_molecule(wrapped, whole):
    result = mdsystems.radius_of_gyration(wrapped.select_atoms("resname OCT"), stop=3)

    for frame in range(3):
        whole.trajectory[frame]
        residues = whole.select_atoms("resname OCT").residues
        expected = np.mean([r.atoms.radius_of_gyration() for r in residues])
        np.testing.assert_allclose(result.rg[frame].m_as(ANGSTROM), expected, rtol=1e-4)


def test_wrapped_and_whole_files_agree(wrapped, whole):
    from_wrapped = mdsystems.radius_of_gyration(wrapped.select_atoms("resname OCT"))
    from_whole = mdsystems.radius_of_gyration(whole.select_atoms("resname OCT"))

    for field in ("rg", "rg_parallel", "rg_perpendicular", "tensor"):
        np.testing.assert_allclose(
            getattr(from_wrapped, field).m, getattr(from_whole, field).m, atol=1e-3
        )


def test_parts_add_up_for_each_molecule_and_the_tensor_traces_to_mean_rg_squared(
    wrapped,
):
    octanol = wrapped.select_atoms("resname OCT")
    tensors = _Gyration(octanol).run(stop=2).results.tensors
    result = mdsystems.radius_of_gyration(octanol, stop=2)

    diagonal = np.diagonal(tensors, axis1=2, axis2=3)
    rg_squared = diagonal.sum(axis=2)
    parallel_squared = diagonal[..., 2]
    perpendicular_squared = diagonal[..., :2].sum(axis=2)
    np.testing.assert_allclose(rg_squared, parallel_squared + perpendicular_squared)
    np.testing.assert_allclose(
        np.trace(result.tensor.m_as(ANGSTROM**2), axis1=1, axis2=2),
        rg_squared.mean(axis=1),
    )
    np.testing.assert_allclose(
        result.rg_parallel.m_as(ANGSTROM), np.sqrt(parallel_squared).mean(axis=1)
    )


def test_a_rod_along_z_has_all_its_spread_parallel():
    universe = mda.Universe.empty(
        4, n_residues=2, atom_resindex=[0, 0, 1, 1], trajectory=True
    )
    universe.add_TopologyAttr("masses", [1.0, 3.0, 2.0, 2.0])
    universe.add_TopologyAttr("bonds", [(0, 1), (2, 3)])
    universe.atoms.positions = [[1, 1, 1], [1, 1, 5], [5, 5, 2], [5, 5, 8]]
    universe.dimensions = [20.0, 20.0, 20.0, 90.0, 90.0, 90.0]

    result = mdsystems.radius_of_gyration(universe.atoms)

    # Masses 1 and 3, 4 Å apart: spread 4·√3/4 = √3 Å; masses 2 and 2, 6 Å apart: 3 Å
    expected = (np.sqrt(3.0) + 3.0) / 2
    np.testing.assert_allclose(result.rg.m_as(ANGSTROM), [expected])
    np.testing.assert_allclose(result.rg_parallel.m_as(ANGSTROM), [expected])
    np.testing.assert_allclose(result.rg_perpendicular.m_as(ANGSTROM), [0.0])
    assert result.time.units == ureg.picosecond


def test_frame_range_and_units(wrapped):
    octanol = wrapped.select_atoms("resname OCT")

    result = mdsystems.radius_of_gyration(octanol, start=1, stop=7, step=2)

    assert result.rg.shape == (3,)
    assert result.tensor.shape == (3, 3, 3)
    np.testing.assert_allclose(result.time.m_as(ureg.ps), [0.5, 1.5, 2.5])
    assert result.tensor.units == ANGSTROM**2
