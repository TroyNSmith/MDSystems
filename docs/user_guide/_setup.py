"""Run a guide page's code in a scratch directory holding the test fixture.

Guide pages call mdsystems on plain file names such as "run.tpr". Each page runs
this first, in a hidden cell, so those names point at tests/fixtures/pore_oct
and anything a page writes lands in a throwaway directory.
"""

import os
import tempfile
from pathlib import Path

FIXTURE = (
    Path(os.environ["GREAT_DOCS_PACKAGE_ROOT"]) / "tests" / "fixtures" / "pore_oct"
)

os.chdir(tempfile.mkdtemp(prefix="mdsystems-guide-"))
for name in ("run.tpr", "traj.xtc", "traj_whole.xtc"):
    Path(name).symlink_to(FIXTURE / name)
