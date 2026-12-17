"""Opening simulations and preparing nojump trajectories."""

from pathlib import Path

import numpy as np
import pytest

import mdsystems
from mdsystems import Simulation

FIXTURE = Path(__file__).parent / "fixtures" / "pore_oct"
TOPOLOGY = FIXTURE / "run.tpr"
WRAPPED = FIXTURE / "traj.xtc"
WHOLE = FIXTURE / "traj_whole.xtc"
# Prepared with gmx trjconv -pbc nojump against the broken run.tpr: nojump, not whole
NOJUMP_BROKEN = FIXTURE / "traj_unwrapped.xtc"


def max_liquid_bond(sim: Simulation) -> float:
    """Longest bond in the liquid (non-PORE) over all frames, without minimum image."""
    liquid = sim.universe.select_atoms("not resname PORE")
    return max(liquid.bonds.values(pbc=False).max() for _ in sim.universe.trajectory)


def max_step(sim: Simulation) -> float:
    """Largest distance any atom moves between consecutive frames."""
    traj = sim.universe.trajectory
    prev = traj[0].positions.copy()
    largest = 0.0
    for ts in traj[1:]:
        largest = max(largest, np.linalg.norm(ts.positions - prev, axis=1).max())
        prev = ts.positions.copy()
    return largest


def test_open_records_declared_state():
    sim = mdsystems.open(TOPOLOGY, WHOLE, whole=True, nojump=False)

    assert (sim.whole, sim.nojump) == (True, False)
    assert sim.universe.trajectory.n_frames == 20


def test_open_missing_file():
    with pytest.raises(FileNotFoundError):
        mdsystems.open(TOPOLOGY, FIXTURE / "missing.xtc", whole=False, nojump=False)


def test_open_rejects_false_whole_claim():
    with pytest.raises(ValueError, match="not whole"):
        mdsystems.open(TOPOLOGY, WRAPPED, whole=True, nojump=False)


def test_make_whole_on_wrapped():
    sim = mdsystems.open(TOPOLOGY, WRAPPED, whole=False, nojump=False, make_whole=True)

    assert (sim.whole, sim.nojump) == (True, False)
    assert max_liquid_bond(sim) < 2.0


def test_make_whole_keeps_nojump():
    sim = mdsystems.open(
        TOPOLOGY, NOJUMP_BROKEN, whole=False, nojump=True, make_whole=True
    )

    assert (sim.whole, sim.nojump) == (True, True)
    assert max_liquid_bond(sim) < 2.0
    assert max_step(sim) < 10.0  # a jump is ~48 Å; atoms move a few Å


def test_make_whole_on_whole_file():
    with pytest.raises(ValueError, match="already whole"):
        mdsystems.open(TOPOLOGY, WHOLE, whole=True, nojump=False, make_whole=True)


def test_make_whole_leaves_framework_alone():
    raw = mdsystems.open(TOPOLOGY, WRAPPED, whole=False, nojump=False)
    sim = mdsystems.open(TOPOLOGY, WRAPPED, whole=False, nojump=False, make_whole=True)

    pore_raw = raw.universe.select_atoms("resname PORE").positions
    pore = sim.universe.select_atoms("resname PORE").positions
    np.testing.assert_array_equal(pore, pore_raw)


def test_frameworks():
    sim = mdsystems.open(TOPOLOGY, WRAPPED, whole=False, nojump=False)

    assert set(sim.frameworks.residues.resnames) == {"PORE"}
    assert set(sim.molecules.residues.resnames) == {"OCT"}


def test_write_nojump_from_wrapped(tmp_path):
    out = mdsystems.write_nojump(
        TOPOLOGY, WRAPPED, tmp_path / "nojump.xtc", whole=False
    )
    sim = mdsystems.open(TOPOLOGY, out, whole=True, nojump=True)

    assert sim.universe.trajectory.n_frames == 20
    assert max_liquid_bond(sim) < 2.0
    assert max_step(sim) < 10.0  # a jump is ~48 Å; atoms move a few Å
