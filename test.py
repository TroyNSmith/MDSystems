"""Test."""

from pathlib import Path

import MDAnalysis as mda

data_dir = Path.cwd() / "tests/data/5_nvt_prod_system_40000ps_run"

u = mda.Universe(data_dir / "run.tpr", data_dir / "out/traj.xtc")

print(dir(u))
