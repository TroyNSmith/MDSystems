"""Click interface for pore workflow."""

import json
import os
from datetime import datetime
from pathlib import Path

import click
import MDAnalysis
import MDAnalysis.transformations as trans
import numpy as np
import pandas as pd

from mdsystems import mda, plotting, utils
from mdsystems.analysis import dynamics, structural
from mdsystems.mda import functions
from mdsystems.types import Axis
from mdsystems.utils import DiscSelector


@click.group()
def cli():
    """Main CLI entry point."""
    pass


@click.command()
@click.option(
    "--inp",
    help="Path to input files.",
    default=None,
)
@click.option(
    "--out",
    help="Path to dump output files from analysis. Defaults to out = inp/results",
    default=None,
)
@click.option(
    "--traj",
    help="Name of the trajectory file located within -d / --directory.",
)
@click.option(
    "--top",
    help="Name of the topology file located within -d / --directory.",
)
@click.option(
    "--resname",
    help="Name of the residue to be analyzed.",
    default=None,
)
@click.option(
    "--atoms",
    nargs=2,  # Allows us to use 1 argument for both inputs rather than 2 individual arguments. Ex: -a O01 C0O
    help="Two atoms for analysis located on the residue specified in -res / --resname.",
    default=None,
)
@click.option(
    "--z_bounds",
    nargs=2,
    type=float,
    help="Min and Max Z bounds in nm relative to the center (e.g., --z_bounds -10 10).",
    default=None,
)
@click.option(
    "--segments",
    help="Number of starting points to use with correlation functions.",
    type=click.IntRange(
        5, 1000, clamp=True
    ),  # IntRange does a check on the user input to verify 1) it is an int in range (n, m)
    # and 2) if you go over the range, clamp=True will round it up to n or down to m
    default=500,
)
@click.option(
    "--diameter",
    help="Diameter of the pore in A.",
    type=click.FloatRange(
        0, 1000, clamp=False
    ),  # FloatRange is the same as IntRange, but allows decimal values.
    default=None,
)
@click.option(
    "--q",
    type=float,
    help="Magnitude of the scattering vector, q.",
    default=None,
)
@click.option(
    "--overwrite",  # Extended terminal input
    help="Overwrite existing results.",
    is_flag=True,  # A flag is only True when present in the command line input (default = False)
)
def run(
    inp: Path,
    out: Path,
    traj: str,
    top: str,
    resname: str,
    atoms: list[str],
    z_bounds: list[float] | None,
    segments: int,
    diameter: float,
    q: float,
    overwrite: bool,  # Terminal output -> Function input
):
    # Set output destination to input/results by default
    inp = Path(inp)
    out = inp / "results" if out is None else Path(out)
    out.mkdir(exist_ok=True)
    if z_bounds is not None:
        out = out / f"z_{z_bounds[0]:.2f}_to_{z_bounds[1]:.2f}"
    else:
        out = out / "bulk"
    out.mkdir(exist_ok=True)

    # = = = = = = = = = = = = = = = = = = = = =
    # --- MDAnalysis object initialization  ---
    # = = = = = = = = = = = = = = = = = = = = =
    if ".gro" in top:
        msg = (
            "Please use a topology specifying bond and mass information (e.g., '.tpr')"
        )
        raise NotImplementedError(msg)

    # Load the base universe
    uni = MDAnalysis.Universe(os.path.join(inp, top), os.path.join(inp, traj))
    orig_center = uni.select_atoms("all").center_of_geometry() / 10

    # Ensure that z_bounds aligns with recentering (only considers first frame)
    if z_bounds is not None:
        z_bounds = (z_bounds[0] - orig_center[2], z_bounds[1] - orig_center[2])

    transformations = [
        trans.center_in_box(uni.select_atoms("all"), center="geometry", point=(0, 0, 0))
    ]
    uni.trajectory.add_transformations(*transformations)

    # Load the com universe
    com_uni = MDAnalysis.Universe(os.path.join(inp, top), os.path.join(inp, traj))
    com_transformations = [
        trans.center_in_box(
            com_uni.select_atoms("all"), center="geometry", point=(0, 0, 0)
        ),
        utils.replace_with_com(
            com_uni.select_atoms(f"resname {resname}"),
            com_uni.select_atoms(f"resname {resname} and name {atoms[0]}"),
        ),
    ]
    com_uni.trajectory.add_transformations(*com_transformations)

    # Load the vec universe
    vec_uni = MDAnalysis.Universe(os.path.join(inp, top), os.path.join(inp, traj))
    vec_transformations = [
        trans.center_in_box(
            vec_uni.select_atoms("all"), center="geometry", point=(0, 0, 0)
        ),
        utils.replace_with_displacement(
            vec_uni.select_atoms(f"resname {resname} and name {atoms[0]}"),
            vec_uni.select_atoms(f"resname {resname} and name {atoms[1]}"),
            vec_uni.select_atoms(f"resname {resname} and name {atoms[0]}"),
        ),
    ]
    vec_uni.trajectory.add_transformations(*vec_transformations)

    # Relevant atom selections
    if z_bounds is not None:
        z_stmt = f"prop z > {z_bounds[0] * 10:.3f} and prop z < {z_bounds[1] * 10:.3f}"
        updating = True
    else:
        z_stmt = None
        updating = False

    all_stmt = z_stmt or "all"
    res_stmt = f"resname {resname}"
    at1_stmt = f"name {atoms[0]}"
    at2_stmt = f"name {atoms[1]}"

    ag1_stmt = " and ".join([s for s in [z_stmt, res_stmt, at1_stmt] if s is not None])
    ag2_stmt = " and ".join([at2_stmt, f"same resid as ({ag1_stmt})"])

    ag_all = uni.select_atoms(all_stmt, updating=updating)
    ag_at1 = uni.select_atoms(ag1_stmt, updating=updating)
    ag_at2 = uni.select_atoms(ag2_stmt, updating=updating)

    # NOTE: Correlation functions prohibit updating (atoms cannot "disappear")
    ag_com = com_uni.select_atoms(ag1_stmt, updating=False)
    vec_stmt = " and ".join(
        [
            at1_stmt,
            f"same resid as ({' and '.join([s for s in [z_stmt, res_stmt, at2_stmt] if s is not None])})",
        ]
    )
    ag_vec = vec_uni.select_atoms(vec_stmt, updating=False)

    disc_selector = DiscSelector(
        bins=np.linspace(0, diameter / 2, 9), z_bounds=z_bounds
    )

    # # = = = = = = = = = = = = = =
    # # - - - Structural      - - -
    # # = = = = = = = = = = = = = =
    com_RDF = structural.RadialDistribution.Inter(
        out_dir=out / "RDF", ag1=ag_com, ag2=ag_com, step=500
    )
    com_RDF.run(overwrite=overwrite)
    q = q or com_RDF.bin_of_maximum()

    for agi, agj in [
        (ag_at1, ag_at1),
        (ag_at1, ag_at2),
        (ag_at2, ag_at2),
    ]:
        inter_RDF = structural.RadialDistribution.Inter(
            out_dir=out / "RDF", ag1=agi, ag2=agj, step=500
        )
        inter_RDF.run(overwrite=overwrite)

    intra_RDF = structural.RadialDistribution.Intra(
        out_dir=out / "RDF", uni=uni, ag1=ag_at1, ag2=ag_at2, step=500
    )
    intra_RDF.run(overwrite=overwrite)

    for res, atm in [
        (resname, atoms[0]),
        (resname, atoms[1]),
        ("PORE", "Oh"),
        ("PORE", "Os"),
    ]:
        stmt = " and ".join(
            [s for s in [z_stmt, f"resname {res}", f"name {atm}"] if s is not None]
        )
        ag = uni.select_atoms(stmt, updating=updating)
        if len(ag) == 0:
            continue

        spatial_RDF = structural.SpatialDensity(out_dir=out / "RDF", atoms=ag)
        spatial_RDF.run(overwrite=overwrite)

    ROG = structural.RadiusOfGyration(
        out_dir=out / "ROG", uni=uni, atoms=ag_all, resname=resname
    )
    ROG.run(overwrite=overwrite)

    # # = = = = = = = = = = = = = =
    # # - - - Dynamics        - - -
    # # = = = = = = = = = = = = = =

    for axis in (Axis.ALL, Axis.XY, Axis.Z):
        MSD = dynamics.MeanSquareDisplacement(
            out_dir=out / "MSD",
            resname=resname,
            atoms=ag_com,
            segments=segments,
            axis=axis,
        )
        MSD.run(overwrite=overwrite)

        ISF = dynamics.IncoherentScattering(
            out_dir=out / "ISF",
            resname=resname,
            atoms=ag_com,
            q=q,
            segments=segments,
            axis=axis,
        )
        ISF.run(overwrite=overwrite)

        if axis == Axis.ALL:
            MSD.run(selector=disc_selector, overwrite=overwrite)
            ISF.run(selector=disc_selector, overwrite=overwrite)

    CHS = dynamics.ChiSusceptibility(
        out_dir=out / "ISF", resname=resname, atoms=ag_com, q=q, segments=segments
    )
    CHS.run(overwrite=overwrite)

    SVH = dynamics.SelfVanHove(
        out_dir=out / "VanHove", resname=resname, atoms=ag_com, segments=segments
    )
    SVH.run(overwrite=overwrite)

    RVH = dynamics.RotationalVanHove(
        out_dir=out / "VanHove", resname=resname, vectors=ag_vec, segments=segments
    )
    RVH.run(selector=None, overwrite=overwrite)

    for order in (1, 2):
        RCC = dynamics.RotationalCorrelationCoeffs(
            out_dir=out / "UNK",
            resname=resname,
            vectors=ag_vec,
            order=order,
            segments=segments,
        )
        RCC.run(overwrite=overwrite)

    NGP = dynamics.NonGaussianParameter(
        out_dir=out / "UNK", resname=resname, atoms=ag_com, segments=segments
    )
    NGP.run(overwrite=overwrite)

    donors_sel = " and ".join(
        [s for s in [z_stmt, "(name O* or name N*)"] if s is not None]
    )
    acceptors_sel = " and ".join(
        [s for s in [z_stmt, "(name O* or name N*)"] if s is not None]
    )
    HBA = structural.HydrogenBonds(
        out_dir=out / "HBA",
        universe=uni,
        donors_sel=donors_sel,
        acceptors_sel=acceptors_sel,
        step=250,
    )
    HBA.run(overwrite=True)

    filename = out / f"animate/{resname}_animation.mp4"
    if overwrite or not filename.exists():
        print(f"[PROGRESS] Animating {resname}.")
        filename.parent.mkdir(parents=True, exist_ok=True)
        mda.animate.residue(
            ag_all, filename=filename, resname=resname, diameter=2.5, mod_frame=250
        )


cli.add_command(run)

if __name__ == "__main__":
    cli()
