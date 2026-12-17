# Coding standards

Read during review. Ruff, ty and pytest already run as pre-commit hooks; these rules cover what they can't check.

## Units

Coordinates are Å everywhere inside the package (ADR 0001). Convert units only at a user-facing edge (a CLI option, a CSV column, a plot label), and name the unit at that edge, e.g. `--z-bounds-nm`. A `/ 10` or `* 10` on positions anywhere else is a finding.

## Wrapping state

An analysis that needs real displacements (MSD, ISF, van Hove) checks `sim.nojump`. One that needs unbroken molecules (centres of mass, orientation vectors) checks `sim.whole`. In both cases it raises an error when the flag is false, rather than computing on the wrong state.

## Vocabulary

Names follow `GLOSSARY.md`: use the term it defines, not one it lists under _Avoid_. A new concept gets its glossary entry in the same change.
