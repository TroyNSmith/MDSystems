# mdsystems

Analysis of molecular dynamics trajectories, especially of liquids confined in pores, built on MDAnalysis.

## Language

### Trajectories

**Wrapping state**:
Which of *whole* and *nojump* hold for a trajectory. They are independent: a trajectory can be nojump without being whole.
_Avoid_: mode, PBC mode

**Wrapped**:
Neither whole nor nojump: every atom is folded back into the primary box, so molecules may be split across its faces.
_Avoid_: pbc

**Whole**:
Every molecule is unbroken across box faces in every frame. Frameworks are exempt.

**Nojump**:
No atom jumps by a box vector between consecutive frames, so displacements over any lag are real displacements.
_Avoid_: unwrapped (it can mean whole, nojump or both)

**Framework**:
A fragment bonded to its own periodic images, such as the pore wall. It can never be whole.
_Avoid_: periodic molecule, infinite molecule

**Start frame**:
The frame from which a correlation measures displacements or reorientations, paired with frames a lag later.
_Avoid_: origin, reference frame, segment

### Sites

**Site**:
One point per molecule whose motion is analysed, such as a named atom or the molecule's centre of mass.
_Avoid_: pseudo-atom, COM atom

**Site function**:
A rule that gives every site's position at the current frame, one site per residue.
_Avoid_: transformation

**Orientation vector**:
One vector per molecule between two of its sites, such as O01→C0O. It is a direction, not a position.
_Avoid_: displacement (that is a site's movement over a lag), bond vector

**Anchor**:
The site that places an orientation vector's molecule in space for spatial binning. It defaults to the vector's tail.

### Space

**Pore centre**:
The geometric centre of the pore atoms in each frame. It is the origin for radial distances and z bounds.
_Avoid_: box centre, system centre

**Spatial bin**:
A region (ring or slab) relative to the pore centre. For a correlation, a molecule belongs to the spatial bin it occupies at the start frame.
_Avoid_: bin (on its own), shell, layer

**Histogram bin**:
An interval of a computed quantity (distance, angle) in a distribution such as the van Hove function.
_Avoid_: bin (on its own)

**Selection**:
Which molecules and atoms are analysed, named by residue and atom names, never by where they are.
_Avoid_: using a selection to filter by position (that is a spatial bin)

### Structure

**RDF**:
The radial distribution function g(r) between two selections: how many sites of the second lie at distance r from a site of the first, relative to an even spread at the overall density of the box. Pairs within the same molecule are never counted. In a pore it does not settle at 1: the liquid is denser than the box average, and at distances near the pore radius the wall leaves fewer neighbours.
_Avoid_: pair distribution (for the intramolecular case), RDF (for a radial density profile)

**Intramolecular distance distribution**:
How the distances between two sites of the same molecule are distributed. It is not a g(r) and is never normalised by density.
_Avoid_: intramolecular RDF

**Radial density profile**:
The density of a selection as a function of distance from the pore centre.
_Avoid_: RDF, spatial RDF, radial distribution
