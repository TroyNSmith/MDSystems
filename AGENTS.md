# mdsystems

Analysis of molecular dynamics trajectories, built on MDAnalysis. This is Troy's own project, separate from the Auto-Mech repos in `~/code/home`.

- **Vocabulary and decisions**: `GLOSSARY.md` and `docs/adr/`. Read both before changing how trajectories are opened, positioned or analysed.
- **Reference code**: `ref/` is read-only and gitignored. It holds the old mdsystems (`ref/mdsystems-old`, also in commit `2a544c2`), mdevaluate, and MDAnalysis 2.11.0 (`ref/mdanalysis`).
- **Test data**: `tests/data/` is the full 12 GB run and stays out of git. `tests/fixtures/pore_oct/` holds its first 20 frames, wrapped, whole and nojump.
- **Checks**: `uv run task check` runs every pre-commit hook. `uv run task --list` shows the individual tasks.
- **Typing gotcha**: ty reads MDAnalysis's `universe.atoms` as optional and `AtomGroup - AtomGroup` as unsupported. Go through `_atoms()` in `simulation.py` and use `AtomGroup.subtract`.
