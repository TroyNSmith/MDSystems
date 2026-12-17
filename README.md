# mdsystems

Analysis of molecular dynamics trajectories, especially of liquids confined in pores, built on [MDAnalysis](https://www.mdanalysis.org).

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
