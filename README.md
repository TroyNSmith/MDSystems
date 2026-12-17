<div class="content-hidden">
<!-- GitHub only: the docs homepage shows the logo in its hero instead -->
<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/lockup-dark.svg">
    <img alt="mdsystems" src="docs/assets/lockup.svg" height="64">
  </picture>
</h1>
</div>

Analysis of molecular dynamics trajectories, especially of liquids confined in pores, built on [MDAnalysis](https://www.mdanalysis.org).

Documentation, with a user guide and the API reference: https://troynsmith.github.io/MDSystems/

```python
import mdsystems

# Prepare once: a whole, nojump copy of the trajectory
mdsystems.write_nojump("run.tpr", "traj.xtc", "traj_nojump.xtc", whole=False)

# Open it, declaring its wrapping state
sim = mdsystems.open("run.tpr", "traj_nojump.xtc", whole=True, nojump=True)
sim.universe  # the MDAnalysis Universe; positions in Å
```

## Development

```sh
uv sync --extra dev
uv run pre-commit install
uv run task check
```

Terms are defined in `GLOSSARY.md`, and decisions are recorded in `docs/adr/`.

The docs site is built with [Great Docs](https://posit-dev.github.io/great-docs/) from `docs/great-docs.yml`, the guide pages in `docs/user_guide/` and the docstrings:

```sh
uv run task docs-build    # into docs/_site
uv run task docs-preview  # serve it locally
```
