# The pore centre is a periodic mean of the wall, flipped by half a box

The pore wall is a framework that fills the box around a channel, so the plain mean of its wrapped atoms is the box centre, whatever the pore's position. The old code used that, and it was right only because the pore sat in the middle of the box and never crossed a face. We take, for each frame, the circular mean of the wall's fractional x and y coordinates. That points to the middle of the solid, opposite the hole, so we add half a box vector to land on the pore axis. This works for any offset, for drift across box faces and for triclinic boxes.

## Considered options

- **Plain mean of the wall**: gives the box centre, wrong for an off-centre or drifting pore.
- **Periodic mean of the liquid**: simpler, but wrong once a system has bulk reservoirs beyond the pore ends, since the liquid then fills more than the channel.
- **Centre passed in by the user**: cannot follow drift.
