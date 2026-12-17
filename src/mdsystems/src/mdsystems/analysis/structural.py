"""Analysis for structural properties of MD trajectories."""

import json
from collections import defaultdict
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

import altair as alt
import MDAnalysis as mda
import numpy as np
import pandas as pd
from MDAnalysis import AtomGroup, Universe
from MDAnalysis.analysis import rdf
from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from tqdm import tqdm

from .. import plotting
from ..mda import correlation, definitions, functions
from .base import AnalysisBaseMDA


class RadialDistribution:
    class Inter(AnalysisBaseMDA):
        """Calculates intermolecular RDF."""

        def __init__(
            self,
            *,
            out_dir: Path,
            ag1: AtomGroup,
            ag2: AtomGroup,
            step: int = 100,
        ) -> None:
            self.ag1 = ag1
            self.ag2 = ag2

            res1 = sorted(list(set([r.resname for r in self.ag1.residues])))
            atm1 = sorted(list(set([a.name for a in self.ag1.atoms])))

            res2 = sorted(list(set([r.resname for r in self.ag2.residues])))
            atm2 = sorted(list(set([r.resname for r in self.ag2.residues])))

            self.label = ""
            self.label += "_".join(res1)
            self.label += "_" + "_".join(atm1)
            self.label += "_" + "_".join(res2)
            self.label += "_" + "_".join(atm2)

            self.exclude_same = "residue" if res1 == res2 else None

            super().__init__(out_dir=out_dir, resname=self.label)

            self.step = step

        @property
        def file_suffix(self) -> str:
            return "rdf_inter"

        def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any] | None]:
            fn = rdf.InterRDF(
                self.ag1,
                self.ag2,
                range=(0, 50),
                exclude_same=self.exclude_same,
                nbins=500,
            )
            fn.run(step=self.step, verbose=True)

            df = pd.DataFrame(
                {
                    "bin_center": fn.results["bins"],
                    "rdf": fn.results["rdf"],
                    "count": fn.results["count"],
                }
            )

            metadata = {"Cumulative volume": fn.results.get("volume_cum", "Null")}

            return df, metadata

        def _plot_data(self, data: pd.DataFrame) -> None:
            chart = (
                alt.Chart(data)
                .mark_line()
                .encode(
                    x=alt.X("bin_center:Q", title="r / A"),
                    y=alt.Y("rdf:Q", title="g(r)"),
                    tooltip=[
                        alt.Tooltip("bin_center", format=".2f"),
                        alt.Tooltip("rdf", format=".2f"),
                    ],
                )
                .properties(width=600, height=600)
                .interactive()
            )
            chart.save(self.filename.with_suffix(".html"))

        def bin_of_maximum(self) -> float:
            "Return the bin corresponding to maximum rdf value."
            max_y = self.data.iloc[:, 1].idxmax()
            max_x = self.data.iloc[max_y, 0]
            return float(round(2 * np.pi / max_x, 3))

    class Intra(AnalysisBaseMDA):
        """Calculates intramolecular RDF."""

        def __init__(
            self,
            *,
            out_dir: Path,
            uni: Universe,
            ag1: AtomGroup,
            ag2: AtomGroup,
            step: int = 100,
        ) -> None:
            self.uni = uni

            if len(ag1.residues) != len(ag2.residues):
                raise ValueError(
                    f"Mismatched residue counts! ag1 has {len(ag1.residues)} residues, "
                    f"while ag2 has {len(ag2.residues)} residues."
                )

            res1 = sorted(list(set(r.resname for r in ag1.residues)))
            atm1 = sorted(list(set(a.name for a in ag1.atoms)))
            atm2 = sorted(list(set(a.name for a in ag2.atoms)))

            self.ags1 = [res.atoms & ag1 for res in ag1.residues]
            self.ags2 = [res.atoms & ag2 for res in ag2.residues]

            self.label = f"{'_'.join(res1)}_{'_'.join(atm1)}_{'_'.join(atm2)}"
            super().__init__(out_dir=out_dir, resname=self.label)

            self.step = step

        @property
        def file_suffix(self) -> str:
            return "rdf_intra"

        def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any] | None]:
            print(
                "[WARNING] Standard density normalization is not physically recommended for "
                "intramolecular RDFs; primarily bins and raw counts should be analyzed."
            )

            ags = list(zip(self.ags1, self.ags2))

            fn = rdf.InterRDF_s(
                u=self.uni,
                ags=ags,
                range=(0, 50),
                nbins=500,
            )
            fn.run(step=self.step, verbose=True)

            averaged_rdf = np.mean(
                [res_matrix.sum(axis=(0, 1)) for res_matrix in fn.results["rdf"]],
                axis=0,
            )

            averaged_count = np.mean(
                [res_matrix.sum(axis=(0, 1)) for res_matrix in fn.results["count"]],
                axis=0,
            )

            df = pd.DataFrame(
                {
                    "bin_center": fn.results["bins"],
                    "rdf": averaged_rdf,
                    "count": averaged_count,
                }
            )

            metadata = {
                "Cumulative volume": fn.results.get("volume_cum", "Null"),
                "Note": "Intramolecular calculation restricted via parallel residue AtomGroup lists",
            }

            return df, metadata

        def _plot_data(self, data: pd.DataFrame) -> None:
            chart = (
                alt.Chart(data)
                .mark_line()
                .encode(
                    x=alt.X("bin_center:Q", title="r / A"),
                    y=alt.Y("count:Q", title="Raw Count / N"),
                    tooltip=[
                        alt.Tooltip("bin_center", format=".2f"),
                        alt.Tooltip("count", format=".2f"),
                    ],
                )
                .properties(width=600, height=600)
                .interactive()
            )
            chart.save(self.filename.with_suffix(".html"))


class RadiusOfGyration(AnalysisBaseMDA):
    """Calculates Radius of Gyration."""

    def __init__(
        self,
        *,
        out_dir: Path,
        uni: Universe,
        atoms: AtomGroup,
        resname: str,
        step: int = 100,
    ) -> None:
        super().__init__(out_dir=out_dir, resname=resname)
        self.uni = uni
        self.atoms = atoms
        self.step = step

    @property
    def file_suffix(self) -> str:
        return "rad_of_gyr"

    def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        return functions.radius_of_gyration(self.uni, self.atoms, self.step), None

    def _plot_data(self, data: pd.DataFrame) -> None:
        long_df = data.melt(id_vars=["times"], var_name="Component", value_name="Value")

        chart = (
            alt.Chart(long_df)
            .mark_line()
            .encode(
                x=alt.X("times:Q", title="Time / ps"),
                y=alt.Y(
                    "Value:Q",
                    title="Radius of Gyration / Å",
                    scale=alt.Scale(zero=False),
                ),
                color=alt.Color(
                    "Component:N",
                    title="Directional Dimension",
                    scale=alt.Scale(scheme="set1"),
                ),
                tooltip=[
                    alt.Tooltip("times:Q", format=".2f"),
                    alt.Tooltip("Value:Q", format=".2f"),
                ],
            )
            .properties(width=600, height=600)
            .interactive()
        )

        chart.save(self.filename.with_suffix(".html"))


class SpatialDensity(AnalysisBaseMDA):
    """Calculates spatial density profiles for every unique non-C/H atom type independently."""

    def __init__(
        self,
        *,
        out_dir: Path,
        atoms: AtomGroup,
        step: int = 100,
        skip: float = 0.0,
        bins: np.ndarray | None = None,
    ) -> None:
        # Filter the incoming group immediately to only contain non-C and non-H atoms
        self.atoms = atoms
        self.step = step
        self.skip = skip
        self.bins = bins if bins is not None else np.linspace(0.0, 5.0, 151)

        res = sorted(list(set([r.resname for r in self.atoms.residues])))
        atm = sorted(list(set([a.name for a in self.atoms.atoms])))

        self.label = f"{'_'.join(res)}_{'_'.join(atm)}"

        super().__init__(out_dir=out_dir, resname=self.label)

    @property
    def file_suffix(self) -> str:
        return "spatial_density"

    def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        print(
            f"[PROGRESS] Computing atom-separated spatial density for '{self.resname}'."
        )

        fn = partial(definitions.spatial_density, bins=self.bins)

        df = correlation.time_averaged(
            fn, atoms=self.atoms, selector=None, skip=self.skip, step=self.step
        )

        metadata = {
            "Analysis Timestamp": str(datetime.now()),
            "Step Frequency": self.step,
        }

        return df, metadata

    def _plot_data(self, data: pd.DataFrame) -> None:
        """Plot the density profiles across atom types, optionally faceted by spatial bins."""
        chart = (
            alt.Chart(data)
            .mark_line()
            .encode(
                x=alt.X("func_bin:Q", title="Distance / nm"),
                y=alt.Y("value:Q", title="Density Profile"),
                tooltip=[
                    alt.Tooltip("distance:Q", format=".2f", title="r (nm)"),
                    alt.Tooltip("density:Q", format=".4f", title="Density"),
                    alt.Tooltip("spatial_bin:N"),
                ],
            )
            .properties(width=400, height=400)
            .interactive()
        )

        chart.save(self.filename.with_suffix(".html"))


class HydrogenBonds(AnalysisBaseMDA):
    """Gathers HydrogenBond information and provides methods for analyzing."""

    def __init__(
        self,
        *,
        out_dir: Path,
        universe: Universe,
        donors_sel: str,
        acceptors_sel: str,
        step: int = 100,
    ) -> None:
        # Filter the incoming group immediately to only contain non-C and non-H atoms
        self.out_dir = out_dir
        self.universe = universe
        self.donors_sel = donors_sel
        self.acceptors_sel = acceptors_sel
        self.step = step

        super().__init__(out_dir=out_dir, resname="all")

    @property
    def file_suffix(self) -> str:
        return "hydrogen_bonds"

    def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        print("[PROGRESS] Computing hydrogen bond data and statistics.")

        hbonds = HydrogenBondAnalysis(
            universe=self.universe,
            donors_sel=self.donors_sel,
            acceptors_sel=self.acceptors_sel,
            d_a_cutoff=3.5,  # Change to 3.5 A if you wish to match GMX default parameters or 3.0 A for MDAnalysis default parameters.
            d_h_a_angle_cutoff=150,  # Same as GMX default parameters
            update_selections=True,
        ).run(verbose=True, step=self.step)

        self.hbonds_raw = hbonds.results.hbonds

        donor_idxs = hbonds.results.hbonds[:, 1].astype(int)
        acceptor_idxs = hbonds.results.hbonds[:, 3].astype(int)

        data = np.column_stack(
            [
                hbonds.results.hbonds[:, 0].astype(int),
                hbonds.results.hbonds[:, 1].astype(int),
                self.universe.atoms[donor_idxs].resids,
                self.universe.atoms[donor_idxs].resnames,
                self.universe.atoms[donor_idxs].names,
                hbonds.results.hbonds[:, 3].astype(int),
                self.universe.atoms[acceptor_idxs].resids,
                self.universe.atoms[acceptor_idxs].resnames,
                self.universe.atoms[acceptor_idxs].names,
                hbonds.results.hbonds[:, 4],
                hbonds.results.hbonds[:, 5],
            ]
        )

        labels = [
            "Frame",
            "Donor_index",
            "Donor_resid",
            "Donor_resname",
            "Donor_atom",
            "Acceptor_index",
            "Acceptor_resid",
            "Acceptor_resname",
            "Acceptor_atom",
            "Distance",
            "Angle",
        ]

        self.hbonds_org = pd.DataFrame(data, columns=labels)

        metadata = {
            "Analysis Timestamp": str(datetime.now()),
            "Step Frequency": self.step,
        }

        self.statistics()
        self.clusters()
        self.radial_distribution()

        return self.hbonds_org, metadata

    def _plot_data(self, data: pd.DataFrame) -> None:
        """Plot the density profiles across atom types, optionally faceted by spatial bins."""
        return None
        chart = (
            alt.Chart(data)
            .mark_line()
            .encode(
                x=alt.X("func_bin:Q", title="Distance / nm"),
                y=alt.Y("value:Q", title="Density Profile"),
                tooltip=[
                    alt.Tooltip("distance:Q", format=".2f", title="r (nm)"),
                    alt.Tooltip("density:Q", format=".4f", title="Density"),
                    alt.Tooltip("spatial_bin:N"),
                ],
            )
            .properties(width=400, height=400)
            .interactive()
        )

        chart.save(self.filename.with_suffix(".html"))

    def statistics(self) -> dict:
        """
        Compute H-bond statistics.

        Parameters
        ----------
        hbonds
            Organized hydrogen bond dataframe

        Returns
        -------
        dict
            Dictionary with statistics
        """
        hbonds = self.hbonds_org
        results = {}

        # === Total and average hydrogen bonds per frame
        hbonds_per_frame = hbonds.groupby("Frame").size()
        num_hbonds = len(hbonds)
        results["Total H-Bonds"] = num_hbonds

        avg_hbonds = hbonds_per_frame.mean()
        std_hbonds = hbonds_per_frame.std()
        results["Average H-Bonds / Frame"] = f"{avg_hbonds:.1f} +/- {std_hbonds:.1f}"

        # === Intramolecular hydrogen bonds
        intra_hbonds = hbonds[hbonds["Donor_index"] == hbonds["Acceptor_index"]]
        num_intra = len(intra_hbonds)
        results["Total Intra H-Bonds"] = num_intra

        intra_counts_per_frame = intra_hbonds.groupby("Frame").size()
        avg_intra = intra_counts_per_frame.mean()
        std_intra = intra_counts_per_frame.std()
        results["Average Intra H-Bonds / Frame"] = (
            f"{avg_intra:.1f} +/- {std_intra:.1f}"
        )

        # === Intermolecular hydrogen bonds
        inter_hbonds = hbonds[hbonds["Donor_index"] != hbonds["Acceptor_index"]]
        num_inter = len(inter_hbonds)
        results["Total Inter H-Bonds"] = num_inter

        inter_counts_per_frame = inter_hbonds.groupby("Frame").size()
        avg_inter = inter_counts_per_frame.mean()
        std_inter = inter_counts_per_frame.std()
        results["Average Inter H-Bonds / Frame"] = (
            f"{avg_inter:.1f} +/- {std_inter:.1f}"
        )

        # === Unique donor-acceptor pair counts (index independent)
        unique_pair_counts = (
            hbonds.groupby(
                ["Donor_resname", "Donor_atom", "Acceptor_resname", "Acceptor_atom"]
            )
            .size()
            .reset_index(name="count")
            .sort_values(by="count", ascending=False)
        )

        for row in unique_pair_counts.itertuples(index=False):
            key = f"{row.Donor_resname}/{row.Donor_atom} to {row.Acceptor_resname}/{row.Acceptor_atom} (total)"
            results[key] = row.count

        with open(self.out_dir / "statistics.txt", "w") as f:
            json.dump(results, f, indent=4)

        return results

    def clusters(self) -> tuple[pd.DataFrame, dict[str, int | str]]:
        """
        Compute H-bond clusters with statistical analysis.
        ...
        """
        hbonds = self.hbonds_org
        all_clusters = []

        # Convert Pandas Dataframe columns to np arrays for performance gain
        frames = hbonds["Frame"].values
        don_idx = hbonds["Donor_index"].values
        don_res = hbonds["Donor_resid"].values
        acc_idx = hbonds["Acceptor_index"].values
        acc_res = hbonds["Acceptor_resid"].values

        # Extract residue names to identify PORE vs OCT
        don_resname = hbonds["Donor_resname"].values
        acc_resname = hbonds["Acceptor_resname"].values

        # Frame iterator with built-in progress bar
        unique_frames = np.unique(frames)
        frame_iter = tqdm(unique_frames, "Analyzing clusters")

        for frame in frame_iter:
            # Only analyze data from this frame
            mask = frames == frame
            f_don_idx = don_idx[mask]
            f_don_res = don_res[mask]
            f_acc_idx = acc_idx[mask]
            f_acc_res = acc_res[mask]

            # Boolean masks for the current frame tracking if a residue is a PORE
            f_don_is_pore = don_resname[mask] == "PORE"
            f_acc_is_pore = acc_resname[mask] == "PORE"

            # Skip frame if no bonds
            n_bonds = len(f_don_idx)
            if n_bonds == 0:
                continue

            # Build adjacency matrix where (i, j) represents truth of neighbors
            row_idxs = []
            col_idxs = []

            for i in range(n_bonds):
                # We only allow a connection if the shared element is NOT part of a PORE
                conditions = (
                    (
                        (f_don_idx == f_acc_idx[i]) & ~f_acc_is_pore[i]
                    )  # Shared atom, atom is not PORE
                    | (
                        (f_acc_idx == f_don_idx[i]) & ~f_don_is_pore[i]
                    )  # Shared atom, atom is not PORE
                    | (
                        (f_don_res == f_acc_res[i]) & ~f_acc_is_pore[i]
                    )  # Shared residue, residue is not PORE
                    | (
                        (f_acc_res == f_don_res[i]) & ~f_don_is_pore[i]
                    )  # Shared residue, residue is not PORE
                )

                neighbor_idxs = np.where(conditions)[0]
                for j in neighbor_idxs:
                    if i != j:
                        row_idxs.append(i)
                        col_idxs.append(j)

            if row_idxs:
                data = np.ones(len(row_idxs))
                # Sparse connectivity matrix
                graph = csr_matrix(
                    (data, (row_idxs, col_idxs)), shape=(n_bonds, n_bonds)
                )
                # Find connected components (clusters)
                n_components, labels = connected_components(
                    csgraph=graph, directed=False
                )

                for label in range(n_components):
                    bond_idxs = np.where(labels == label)[0]
                    # Combine donor and acceptor residues for cluster
                    cluster_res = np.unique(
                        np.concatenate([f_don_res[bond_idxs], f_acc_res[bond_idxs]])
                    )
                    if len(cluster_res) > 2:  # Only include clusters of size > 2
                        all_clusters.append(
                            {
                                "Frame": frame,
                                "Members": sorted(cluster_res.astype(int).tolist()),
                            }
                        )

        if not all_clusters:  # Return empty results
            return pd.DataFrame(columns=["Frame", "Members"]), {}

        data = pd.DataFrame(all_clusters)
        data["Size"] = data["Members"].apply(len)

        stats = {
            "Total clusters": len(data),
            "Average clusters / frame": f"{data.groupby('Frame').size().mean():.1f}",
            "Average cluster size": f"{data['Size'].mean():.1f}",
        }

        data.to_csv(self.out_dir / "all_clusters.csv")

        with open(self.out_dir / "cluster_statistics.txt", "w") as f:
            json.dump(stats, f, indent=4)

        return data, stats

    def radial_distribution(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """
        Compute H-bond probability distribution as a function of radial distance from the pore center.

        Parameters
        ----------
        diameter : float
            Diameter of the pore in nm.
        bin_width : float, default 0.02
            Width of each radial bin in nm.
        normalize_by_area : bool, default True
            If True, normalizes by the concentric ring area to compute radial density.
            If False, computes standard probability (counts / total counts).

        Returns
        -------
        bin_centers : np.ndarray
            NumPy array of the radial distance bin centers (in nm).
        radial_profiles : dict
            Dictionary with NumPy arrays of the distribution values for each atom pair and a total sum.
        """

        def _plot(
            bin_centers: np.ndarray,
            radial_profiles: dict[str, np.ndarray],
            output_path: Path,
        ) -> None:
            """
            Convert radial profile arrays into a tidy DataFrame and generate
            an interactive interactive Altair line chart.

            Parameters
            ----------
            bin_centers : np.ndarray
                1D array of the radial distance bin centers (in nm).
            radial_profiles : dict
                Dictionary containing the distribution profile arrays.
            output_path : Path
                The target path (including filename) where the HTML file will be saved.
            """
            # 1. Reshape dictionary data into a long-form DataFrame
            rows = []
            for group_label, profile in radial_profiles.items():
                for r, density_val in zip(bin_centers, profile):
                    rows.append(
                        {"distance": r, "density": density_val, "group": group_label}
                    )

            df = pd.DataFrame(rows)

            chart = (
                alt.Chart(df)
                .mark_line()
                .encode(
                    x=alt.X("distance:Q", title="Distance / nm"),
                    y=alt.Y("density:Q", title="Density Profile"),
                    color=alt.Color(
                        "group:N", title="Atom Group"
                    ),  # Distinct lines per group
                    tooltip=[
                        alt.Tooltip("distance:Q", format=".2f", title="r (nm)"),
                        alt.Tooltip("density:Q", format=".4f", title="Density"),
                        alt.Tooltip("group:N", title="Group"),
                    ],
                )
                .properties(
                    width=500, height=400, title="Hydrogen Bond Radial Distribution"
                )
                .interactive()
            )

            output_path = Path(output_path)
            chart.save(output_path.with_suffix(".html"))

        hbonds = self.hbonds_org
        pos = self.universe.trajectory[0].positions

        # 1. Define the pore center (assuming center of the XY simulation box canvas, in nm)
        center_x = (pos[:, 0].max() + pos[:, 0].min()) / 2.0 / 10.0
        center_y = (pos[:, 1].max() + pos[:, 1].min()) / 2.0 / 10.0

        bin_width = 0.02
        max_r = 5.0

        # 2. Setup 1D radial bins
        r_bins = np.arange(0, max_r + bin_width, bin_width)
        bin_centers = (r_bins[:-1] + r_bins[1:]) / 2.0

        individual_data = defaultdict(list)  # {(resname, atom): [r1, r2, ...]}

        # Frame iterator
        unique_frames = np.unique(hbonds["Frame"].values)
        frame_iter = tqdm(unique_frames, "Analyzing radial distribution")

        for frame in frame_iter:
            h_bonds_frame = hbonds[hbonds["Frame"] == frame]

            for row in h_bonds_frame.itertuples(index=False):
                for type_ in ["Donor", "Acceptor"]:
                    atom_index = int(getattr(row, f"{type_}_index"))
                    resname = getattr(row, f"{type_}_resname")
                    atom = getattr(row, f"{type_}_atom")
                    position = self.universe.atoms[atom_index].position

                    # Convert Å to nm
                    x = position[0] / 10.0
                    y = position[1] / 10.0

                    # 3. Calculate radial distance from center
                    r = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)

                    # Only track inside the defined pore radius
                    if r <= max_r:
                        individual_data[f"{resname}_{atom}"].append(r)

        radial_profiles = {}
        total_counts = np.zeros(len(bin_centers))

        # 4. Compute distribution profiles
        for resname_atom, r_vals in individual_data.items():
            if not r_vals:
                continue

            counts, _ = np.histogram(r_vals, bins=r_bins)
            total_counts += counts

            ring_areas = np.pi * (r_bins[1:] ** 2 - r_bins[:-1] ** 2)
            profile = counts / (ring_areas * len(r_vals))

            radial_profiles[resname_atom] = profile

        _plot(bin_centers, radial_profiles, self.out_dir / "hbonds_rdf.html")

        return bin_centers, radial_profiles
