"""Functions using AnalysisFromFunction."""

import numpy as np
import MDAnalysis as mda
from MDAnalysis.analysis.base import AnalysisBase, AnalysisFromFunction, analysis_class
import pandas as pd


def radius_of_gyration(uni, atomgroup, step):
    # Pre-isolate residues to avoid calling select_atoms() inside the expensive trajectory loop
    residues_list = [res.atoms for res in atomgroup.residues]

    def _radgyr(atomgroup, masses, total_mass=None):
        # Arrays to accumulate the structural components across all residues in this frame
        frame_rogs = []

        for res_atoms in residues_list:
            res_coordinates = res_atoms.positions
            res_masses = res_atoms.masses
            res_total_mass = np.sum(res_masses)

            # Calculate center of mass for this specific residue
            res_center_of_mass = res_atoms.center_of_mass()

            # Get squared distance from the residue's center of mass
            ri_sq = (res_coordinates - res_center_of_mass) ** 2

            # Sum unweighted positions across spatial combinations
            sq = np.sum(ri_sq, axis=1)
            sq_x = np.sum(ri_sq[:, [1, 2]], axis=1)  # sum over y and z
            sq_y = np.sum(ri_sq[:, [0, 2]], axis=1)  # sum over x and z
            sq_z = np.sum(ri_sq[:, [0, 1]], axis=1)  # sum over x and y

            # Weight positions by individual residue masses
            rog_sq = np.sum(res_masses * sq) / res_total_mass
            rog_x_sq = np.sum(res_masses * sq_x) / res_total_mass
            rog_y_sq = np.sum(res_masses * sq_y) / res_total_mass
            rog_z_sq = np.sum(res_masses * sq_z) / res_total_mass

            # Take the square root of the components for this residue
            frame_rogs.append(
                [
                    np.sqrt(rog_sq),
                    np.sqrt(rog_x_sq),
                    np.sqrt(rog_y_sq),
                    np.sqrt(rog_z_sq),
                ]
            )

        # Average the Rg components across all residues for this single frame
        # Mean along axis 0 reduces shape (n_residues, 4) down to (4,)
        return np.mean(frame_rogs, axis=0)

    # Package the calculation hook
    rog = AnalysisFromFunction(
        _radgyr,
        uni.trajectory,
        atomgroup,
        atomgroup.masses,
        np.sum(atomgroup.masses),
    )
    rog.run(verbose=True, step=step)

    # Extract multi-column matrix from timeseries
    results_matrix = np.array(rog.results.timeseries)

    # Return per-frame averages structured into a clear DataFrame
    return pd.DataFrame(
        {
            "times": rog.times,
            "Total": results_matrix[:, 0],
            "X-Axis": results_matrix[:, 1],
            "Y-Axis": results_matrix[:, 2],
            "Z-Axis": results_matrix[:, 3],
        }
    )


def gyration_tensor(uni, atomgroup):
    # Pre-isolate residue atom groups to avoid string parsing overhead in the loop
    residues_list = [res.atoms for res in atomgroup.residues]

    def _gyrtensor(atomgroup, masses, total_mass=None):
        frame_tensors = []

        for res_atoms in residues_list:
            res_masses = res_atoms.masses
            res_total_mass = np.sum(res_masses)

            # 1. Compute displacements from the residue's own center of mass
            # dr shape: (n_atoms, 3) where columns 0, 1, 2 are x, y, z
            dr = res_atoms.positions - res_atoms.center_of_mass()

            # 2. Compute the 6 unique components of the tensor for this residue
            # We weight by atom masses and normalize by the residue's total mass
            s_xx = np.sum(res_masses * dr[:, 0] * dr[:, 0]) / res_total_mass
            s_yy = np.sum(res_masses * dr[:, 1] * dr[:, 1]) / res_total_mass
            s_zz = np.sum(res_masses * dr[:, 2] * dr[:, 2]) / res_total_mass

            s_xy = np.sum(res_masses * dr[:, 0] * dr[:, 1]) / res_total_mass
            s_xz = np.sum(res_masses * dr[:, 0] * dr[:, 2]) / res_total_mass
            s_yz = np.sum(res_masses * dr[:, 1] * dr[:, 2]) / res_total_mass

            frame_tensors.append([s_xx, s_yy, s_zz, s_xy, s_xz, s_yz])

        # Average the tensor components across all residues for this single frame
        # Shape changes from (n_residues, 6) down to a flat (6,)
        return np.mean(frame_tensors, axis=0)

    # Package into the MDAnalysis pipeline wrapper
    tensor_analysis = AnalysisFromFunction(
        _gyrtensor,
        uni.trajectory,
        atomgroup,
        atomgroup.masses,
        np.sum(atomgroup.masses),
    )
    tensor_analysis.run(verbose=True, step=100)

    # Extract our multi-column results matrix
    results_matrix = np.array(tensor_analysis.results.timeseries)

    # Return elements cleanly structured into a DataFrame
    return pd.DataFrame(
        {
            "times": tensor_analysis.times,
            "S_xx": results_matrix[:, 0],
            "S_yy": results_matrix[:, 1],
            "S_zz": results_matrix[:, 2],
            "S_xy": results_matrix[:, 3],
            "S_xz": results_matrix[:, 4],
            "S_yz": results_matrix[:, 5],
        }
    )
