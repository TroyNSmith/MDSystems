# Pint Quantities at the public API, plain Å and ps inside

ADR 0001 keeps coordinates in Å inside the package and has each user-facing edge name its unit. That rule was only a convention: `rdf(a, b, r_max=1.2)` was quietly read as 1.2 Å even when the caller meant nm. Pint now enforces it at the public API, and the inside stays as it was:

- **Dimensional inputs must be Pint Quantities.** `r_max`, `bin_width` and, later, lags and time intervals reject bare numbers with a `TypeError`. A bare float read as Å would leave the original ambiguity in place. Pint also rejects the wrong dimension, such as a time passed as a length. Defaults are Quantities too.
- **Dimensional result fields are Quantities in the internal unit.** A length comes back in Å and a time in ps, whatever unit the caller passed in. Converting is one `.to("nm")`. Echoing the caller's unit breaks down when two inputs use different ones. Dimensionless results (`g`, counts) stay plain arrays.
- **Inside, everything is plain numpy in Å and ps**, the units of MDAnalysis's `positions`, `ts.time` and `trajectory.dt`. Each Quantity is turned into a magnitude once, at entry. We rejected Pint throughout the package: it costs a wrap every frame, it fights MDAnalysis and the type checker, and it buys nothing once the inside has a single unit for each dimension.
- **The registry is Pint's application registry**, re-exported as `mdsystems.ureg`. Quantities from a caller's own Pint setup then combine with ours. A private registry would raise on every mix.
- **Frame ranges stay frame indices.** `start`, `stop` and `step` count frames and take plain ints. Selecting frames by time would need a rule for times that fall between frames, and nobody needs it yet.
