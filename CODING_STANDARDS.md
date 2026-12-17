# Coding standards

Read during review. Ruff, ty and pytest already run as pre-commit hooks; these rules cover what they can't check.

## Units

Coordinates are Å everywhere inside the package (ADR 0001). Convert units only at a user-facing edge (a CLI option, a CSV column, a plot label), and name the unit at that edge, e.g. `--z-bounds-nm`. A `/ 10` or `* 10` on positions anywhere else is a finding.

## Wrapping state

An analysis that needs real displacements (MSD, ISF, van Hove) checks `sim.nojump`. One that needs unbroken molecules (centres of mass, orientation vectors) checks `sim.whole`. In both cases it raises an error when the flag is false, rather than computing on the wrong state.

## Vocabulary

Names follow `GLOSSARY.md`: use the term it defines, not one it lists under _Avoid_. A new concept gets its glossary entry in the same change.

## Public and private names

The public API of `mdsystems`, and of each public submodule, is exactly its `__all__`. Every other name starts with an underscore, modules included: `_simulation.py`, not `simulation.py`. A public submodule is listed in its parent's `__all__` and follows the same rule. `tests/test_api.py` checks this.

Inside a private module, an underscore means "used only in this module". A name that other modules of the package import needs no underscore of its own: `from ._units import magnitude`, not `_magnitude`.

Tests use only public names. A helper that seems to need its own test is a sign that it should be public, or that a public test is missing a case.

## User guide

A change to the public API updates `docs/user_guide/` in the same change: a new name gets a place in the guide, and a changed one gets its examples updated. A new public name also gets a place in the `reference:` sections of `docs/great-docs.yml`. The guide's examples run on every docs build, so one that now raises fails it, but only a reader notices one that is missing or quietly out of date.
