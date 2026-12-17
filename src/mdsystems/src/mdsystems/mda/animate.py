import matplotlib.animation as animation
import matplotlib.pyplot as plt
import MDAnalysis
import numpy as np
from matplotlib import cm
from matplotlib.animation import FFMpegWriter


def residue(
    atoms: MDAnalysis.AtomGroup,
    *,
    filename: str,
    resname: str,
    diameter: float,
    mod_resid: int = 10,
    mod_frame: int = 15,
) -> None:
    """
    Animate a residue type.

    Parameters
    ----------
    atoms
        Subset of atoms to include from the Universe.
    filename
        Path to the output file.
    resname
        Topological name of the residue.
    diameter
        Diameter of the pore in nm.
    mod_resids
        Include every mod_resid-th residue.
    mod_frame
        Include every mod_frame-th frame.
    """
    proximity_threshold_nm = 0.55

    def _update(frame):
        ax.set_title(f"{resname} Residue Motion (Time = {times[frame] / 1000:.1f} ns)")

        xs, ys, zs, labels = [], [], [], []
        for resid, coords in positions_by_resid.items():
            x, y, z = coords[frame]
            xs.append(x)
            ys.append(y)
            zs.append(z)
            labels.append(str(resid))

        sc.set_offsets(np.column_stack((xs, ys)))
        sc.set_array(np.array(zs))

        for text in texts:
            text.remove()
        texts.clear()

        for x, y, label in zip(xs, ys, labels):
            texts.append(
                ax.text(x, y, label, fontsize=8, ha="right", va="bottom", color="black")
            )

        for patch in decor_circles:
            patch.remove()
        for label in decor_labels:
            label.remove()
        decor_circles.clear()
        decor_labels.clear()

        for res, coords in positions_by_decoration.items():
            dx, dy, dz = coords[frame]

            for oct_coords in positions_by_resid.values():  # Check proximity to OCTs
                ox, oy, oz = oct_coords[frame]
                distance = np.sqrt((dx - ox) ** 2 + (dy - oy) ** 2 + (dz - oz) ** 2)
                if distance <= proximity_threshold_nm:
                    color = cmap(norm(dz))
                    circle = plt.Circle(
                        (dx, dy),
                        radius=0.2,
                        facecolor=color,
                        edgecolor="black",
                        linewidth=1.5,
                        alpha=0.5,
                    )
                    ax.add_patch(circle)
                    decor_circles.append(circle)

                    text = ax.text(
                        dx,
                        dy,
                        res.resname,
                        fontsize=9,
                        weight="bold",
                        ha="center",
                        va="center",
                        color="k",
                    )
                    decor_labels.append(text)
                    break
        return [sc] + texts + decor_circles + decor_labels

    oct_residues = atoms.select_atoms(f"resname {resname}").residues[
        ::mod_resid
    ]  # Select every n_res OCT residue

    decoration_residues = atoms.select_atoms("resname VAN LNK ETH").residues

    pore_residues = atoms.select_atoms("resname PORE").residues
    pore_coms = [res.atoms.center_of_mass() / 10 for res in pore_residues]

    positions_by_resid = {res.resid: [] for res in oct_residues}
    positions_by_decoration = {res: [] for res in decoration_residues}
    times = []

    for ts in atoms.universe.trajectory[::mod_frame]:  # Sample every mod_frame
        times.append(ts.time)
        for res in oct_residues:
            com = res.atoms.center_of_mass() / 10
            positions_by_resid[res.resid].append(com)
        for res in decoration_residues:
            com = res.atoms.center_of_mass() / 10
            positions_by_decoration[res].append(com)

    for resid in positions_by_resid:
        positions_by_resid[resid] = np.array(positions_by_resid[resid])
    for res in positions_by_decoration:
        positions_by_decoration[res] = np.array(positions_by_decoration[res])

    all_xyz = np.vstack([positions_by_resid[r] for r in positions_by_resid])
    xlim = (np.min(all_xyz[:, 0]) - 1, np.max(all_xyz[:, 0]) + 1)
    ylim = (np.min(all_xyz[:, 1]) - 1, np.max(all_xyz[:, 1]) + 1)
    zlim = (np.min(all_xyz[:, 2]), np.max(all_xyz[:, 2]))  # for colormap

    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter([], [], s=50, c=[], cmap="viridis", vmin=zlim[0], vmax=zlim[1])
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Z depth (nm)")

    texts = []  # labels for OCT
    decor_circles = []  # patches for decorations
    decor_labels = []  # white labels inside decorations

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xlabel("X (nm)")
    ax.set_ylabel("Y (nm)")

    cmap = cm.get_cmap("viridis")
    norm = plt.Normalize(vmin=zlim[0], vmax=zlim[1])

    for pore_com in pore_coms:
        pore_circle = plt.Circle(
            (pore_com[0], pore_com[1]),
            radius=diameter / 2,
            edgecolor="red",
            facecolor="none",
            linewidth=2,
            linestyle="--",
        )
        ax.add_patch(pore_circle)

    ani = animation.FuncAnimation(
        fig, _update, frames=len(times), interval=500, blit=False
    )
    writer = FFMpegWriter(fps=1, extra_args=["-vcodec", "libx264"])

    ani.save(filename, writer=writer, dpi=150)
