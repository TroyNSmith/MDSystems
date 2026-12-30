# mdsystems

Analysis of molecular dynamics trajectories, built on MDAnalysis. This is Troy's own project, separate from the Auto-Mech repos in `~/code/home`.

- **Vocabulary and decisions**: `GLOSSARY.md` and `docs/adr/`. Read both before changing how trajectories are opened, positioned or analysed.
- **Reference code**: `ref/` holds the old mdsystems, mdevaluate and MDAnalysis, read-only and gitignored. `docs/reference.md` says how to recreate it and where to start reading; open it before porting behaviour or relying on how MDAnalysis works internally.
- **Test data**: `tests/data/` holds the full runs (12 GB) and stays out of git. `tests/fixtures/pore_oct/` holds the first 20 frames of the pore run, wrapped, whole and nojump. `tests/fixtures/oct_peg/` is an unconfined mixture, 1-octanol (`UNK`) in PEG-200, with 17 wrapped frames 60 ps apart.
- **Issues**: GitHub issues on TroyNSmith/MDSystems; `docs/agents/issue-tracker.md` and `docs/agents/triage-labels.md` give the `gh` commands and labels.
- **Docs site**: Great Docs, configured in `docs/great-docs.yml`. The user guide is `docs/user_guide/*.qmd`, and its code runs against the fixture on every build. The API reference comes from `__all__` and NumPy docstrings. `uv run task docs-build` builds it; CI deploys `main` to GitHub Pages. The rest of `docs/` is for developers and is not published.
- **Checks**: `uv run task check` runs every pre-commit hook. `uv run task cov` runs the tests as CI does, failing under 80% coverage. `uv run task --list` shows the individual tasks.
- **Typing gotcha**: ty reads MDAnalysis's `universe.atoms` as optional and `AtomGroup - AtomGroup` as unsupported. Go through `_atoms()` in `_simulation.py` and use `AtomGroup.subtract`.
