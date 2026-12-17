# Reference code

`ref/` holds read-only code to read, never to import. It is gitignored, so recreate it on a fresh clone:

```sh
# MDAnalysis at the version in uv.lock (bump the tag when the dependency moves)
git clone --depth 1 --branch release-2.11.0 https://github.com/MDAnalysis/mdanalysis.git ref/mdanalysis

# mdevaluate, the package mdsystems grew out of
git clone https://github.com/mdevaluate/mdevaluate.git ref/mdevaluate

# The old mdsystems, as it was before the restart
mkdir -p ref/mdsystems-old && git archive 2a544c2 src/mdsystems | tar -x --strip-components=2 -C ref/mdsystems-old
```

## Where to start reading

**MDAnalysis** (`ref/mdanalysis/package/MDAnalysis/`):

- `transformations/wrap.py` (`unwrap`) and `transformations/nojump.py` (`NoJump`): the on-the-fly transformations behind `open(make_whole=True)` and `write_nojump`. `NoJump` is only correct when frames are read in order.
- `core/groups.py` (`AtomGroup.unwrap`) and `core/topologyattrs.py` (`center_of_mass(compound=...)`): per-molecule unwrapping and centres of mass, the building blocks for site functions.
- `analysis/base.py` (`AnalysisBase`, `AnalysisFromFunction`): MDAnalysis's frame-loop framework, to compare against when building the correlation engine.

**mdevaluate** (`ref/mdevaluate/mdevaluate/`):

- `correlation.py` (`shifted_correlation`): the original model for start frames and log-spaced lags.
- `coordinates.py` (`CoordinatesMap`, `centers_of_mass`, `vectors`): the predecessors of site functions and orientation vectors.

**Old mdsystems** (`ref/mdsystems-old/src/mdsystems/`): behaviour still to be ported.

- `mda/correlation.py` (`shifted`, `shifted_chi4`): the correlation engine, with spatial bins decided at the start frame.
- `workflow/pore.py`: the end-to-end pore analysis, and the CLI options users know.
- `utils.py` (`DiscSelector`): ring and slab spatial binning.
