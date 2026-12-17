"""Analysis for dynamic properties of MD trajectories."""

from functools import partial
from pathlib import Path
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
from MDAnalysis import AtomGroup

from ..mda import correlation, definitions
from ..types import Axis
from .base import AnalysisBaseMDA


def _plot_scalar_metric(
    data: pd.DataFrame, y_title: str, title: str, y_scale_type: str = "log"
) -> alt.Chart:
    """Helper to plot scalar time-dependent metrics across spatial bins cleanly."""
    plot_df = data[data["times"] > 0].copy()

    # Determine columns representing spatial variables (everything except time)
    spatial_cols = [col for col in plot_df.columns if col != "times"]
    is_multi_bin = len(spatial_cols) > 1 or (
        len(spatial_cols) == 1 and spatial_cols[0] != "mean"
    )

    if is_multi_bin:
        plot_df = pd.melt(
            plot_df,
            id_vars=["times"],
            value_vars=spatial_cols,
            var_name="Bin",
            value_name="metric_value",
        )
        color_encode = alt.Color("Bin:N", title="Spatial Bin", sort=spatial_cols)
        y_field = "metric_value:Q"
        tooltip_encode = [
            alt.Tooltip("times:Q", format=".2f", title="t"),
            alt.Tooltip("metric_value:Q", format=".2f", title=y_title),
            alt.Tooltip("Bin:N"),
        ]
    else:
        # Fallback for unbinned calculations
        fallback_col = spatial_cols[0]
        color_encode = alt.value("blue")
        y_field = f"{fallback_col}:Q"
        tooltip_encode = [
            alt.Tooltip("times:Q", format=".2f", title="t"),
            alt.Tooltip(f"{fallback_col}:Q", format=".2f", title=y_title),
        ]

    return (
        alt.Chart(plot_df)
        .mark_line()
        .encode(
            x=alt.X("times:Q", title="t", scale=alt.Scale(type="log")),
            y=alt.Y(y_field, title=y_title, scale=alt.Scale(type=y_scale_type)),
            color=color_encode,
            tooltip=tooltip_encode,
        )
        .properties(width=600, height=500, title=title)
        .interactive()
    )


def _plot_van_hove_metric(data: pd.DataFrame, x_title: str, title: str) -> alt.Chart:
    """Helper to plot multi-dimensional distribution profiles faceted by spatial bins."""
    # Downsample time steps logarithmically to avoid plotting a dense wall of lines
    unique_times = data["times"].unique()
    log_indices = np.unique(
        np.logspace(0, np.log10(len(unique_times) - 1), num=12, dtype=int)
    )
    target_times = unique_times[log_indices]
    plot_df = data[data["times"].isin(target_times)].copy()

    # Convert structural tracking strings back to numbers for proper scale axes
    plot_df["func_bin"] = pd.to_numeric(plot_df["func_bin"], errors="coerce")

    chart = (
        alt.Chart(plot_df)
        .mark_line()
        .encode(
            x=alt.X("func_bin:Q", title=x_title, scale=alt.Scale(type="linear")),
            y=alt.Y("value:Q", title="F(x, t)", scale=alt.Scale(type="linear")),
            color=alt.Color(
                "times:Q",
                title="Lag Time",
                scale=alt.Scale(type="log", scheme="turbo"),
            ),
            tooltip=[
                alt.Tooltip("times:Q", format=".2f", title="Lag Time"),
                alt.Tooltip("func_bin:Q", format=".2f", title=x_title),
                alt.Tooltip("value:Q", format=".4f", title="Probability"),
            ],
        )
        .properties(width=400, height=400)
    )

    # If spatial bins exist, split charts into standalone panels side-by-side
    if "spatial_bin" in plot_df.columns and plot_df["spatial_bin"].nunique() > 1:
        chart = chart.facet(
            column=alt.Column("spatial_bin:N", title="Spatial Regions Extraction")
        )

    return chart.properties(title=title).interactive()


class MeanSquareDisplacement(AnalysisBaseMDA):
    """Calculates mean square displacement."""

    def __init__(
        self,
        *,
        out_dir: Path,
        resname: str,
        atoms: AtomGroup,
        segments: int,
        axis: Axis = Axis.ALL,
    ) -> None:
        super().__init__(out_dir=out_dir, resname=resname)
        self.atoms = atoms
        self.segments = segments
        self.axis = axis

    @property
    def file_suffix(self) -> str:
        axis_str = f"_{self.axis.value}_axis" if self.axis is not Axis.ALL else ""
        return f"msd{axis_str}"

    def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        fn = (
            definitions.msd
            if self.axis is Axis.ALL
            else partial(definitions.msd, axis=self.axis)
        )
        df = correlation.shifted(
            fn,
            atoms=self.atoms,
            segments=self.segments,
            average=True,
            selector=self.selector,
        )
        metadata = {
            "Number of Segments": self.segments,
            "Spatial Axis Mapping": self.axis.name,
        }
        return df, metadata

    def _plot_data(self, data: pd.DataFrame) -> None:
        chart = _plot_scalar_metric(
            data, y_title="MSD", title="Mean Squared Displacement", y_scale_type="log"
        )
        chart.save(self.filename.with_suffix(".html"))


class IncoherentScattering(AnalysisBaseMDA):
    """Calculates incoherent scattering."""

    def __init__(
        self,
        *,
        out_dir: Path,
        resname: str,
        atoms: AtomGroup,
        q: float,
        segments: int,
        axis: Axis = Axis.ALL,
    ) -> None:
        super().__init__(out_dir=out_dir, resname=resname)
        self.atoms = atoms
        self.segments = segments
        self.axis = axis
        self.q = q

    @property
    def file_suffix(self) -> str:
        axis_str = f"_{self.axis.value}_axis" if self.axis is not Axis.ALL else ""
        return f"isf{axis_str}"

    def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        fn = partial(definitions.isf, axis=self.axis, q=self.q)
        df = correlation.shifted(
            fn,
            atoms=self.atoms,
            segments=self.segments,
            average=True,
            selector=self.selector,
        )
        metadata = {
            "Number of Segments": self.segments,
            "Spatial Axis Mapping": self.axis.name,
        }
        return df, metadata

    def _plot_data(self, data: pd.DataFrame) -> None:
        chart = _plot_scalar_metric(
            data,
            y_title="I(Q, t)",
            title="Incoherent Scattering Function",
            y_scale_type="linear",
        )
        chart.save(self.filename.with_suffix(".html"))


class ChiSusceptibility(AnalysisBaseMDA):
    """Calculates chi-4 susceptibility using a dedicated block-variance workflow."""

    def __init__(
        self,
        *,
        out_dir: Path,
        resname: str,
        atoms: AtomGroup,
        q: float,
        segments: int,
        n_blocks: int = 5,  # Added to manage statistical block partitions
        axis: Axis = Axis.ALL,
    ) -> None:
        super().__init__(out_dir=out_dir, resname=resname)
        self.atoms = atoms
        self.segments = segments
        self.n_blocks = n_blocks
        self.axis = axis
        self.q = q

    @property
    def file_suffix(self) -> str:
        axis_str = f"_{self.axis.value}_axis" if self.axis is not Axis.ALL else ""
        return f"chi4_susceptibility{axis_str}"

    def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        # Bind isf to return the un-averaged per-atom details
        fn = partial(definitions.isf, axis=self.axis, q=self.q, per_atom=True)

        # Route directly through our clean custom function
        df = correlation.shifted_chi4(
            fn,
            atoms=self.atoms,
            segments=self.segments,
            n_blocks=self.n_blocks,
            selector=self.selector,
        )

        metadata = {
            "Number of Segments": self.segments,
            "Number of Blocks": self.n_blocks,
            "Spatial Axis Mapping": self.axis.name,
            "Scattering Wavevector (q)": self.q,
        }
        return df, metadata

    def _plot_data(self, data: pd.DataFrame) -> None:
        chart = _plot_scalar_metric(
            data,
            y_title="X4(t)",
            title="Chi-4 Susceptibility",
            y_scale_type="linear",
        )
        chart.save(self.filename.with_suffix(".html"))


class SelfVanHove(AnalysisBaseMDA):
    """Calculates self part of van Hove autocorrelation."""

    def __init__(
        self,
        *,
        out_dir: Path,
        resname: str,
        atoms: AtomGroup,
        segments: int = 500,
        bins: np.ndarray | None = None,
        axis: Axis = Axis.ALL,
    ) -> None:
        super().__init__(out_dir=out_dir, resname=resname)
        self.atoms = atoms
        self.segments = segments
        self.axis = axis
        self.bins = bins or np.linspace(0, 2.5, 250)

    @property
    def file_suffix(self) -> str:
        axis_str = f"_{self.axis.value}_axis" if self.axis is not Axis.ALL else ""
        return f"self_van_hove{axis_str}"

    def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        fn = partial(definitions.van_hove_self, bins=self.bins, axis=self.axis)
        df = correlation.shifted(
            fn,
            atoms=self.atoms,
            segments=self.segments,
            average=True,
            selector=self.selector,
        )
        metadata = {
            "Number of Segments": self.segments,
            "Spatial Axis Mapping": self.axis.name,
        }
        return df, metadata

    def _plot_data(self, data: pd.DataFrame) -> None:
        chart = _plot_van_hove_metric(
            data, x_title="r / A", title="Self Van Hove Correlation Function Gs(r,t)"
        )
        chart.save(self.filename.with_suffix(".html"))


class RotationalVanHove(AnalysisBaseMDA):
    """Calculates rotational Van Hove distribution."""

    def __init__(
        self,
        *,
        out_dir: Path,
        resname: str,
        vectors: AtomGroup,
        segments: int = 500,
        bins: np.ndarray | None = None,
    ) -> None:
        super().__init__(out_dir=out_dir, resname=resname)
        # Note: shifted tracking logic handles target extraction inside 'atoms' keyword parameter execution
        self.atoms = vectors
        self.segments = segments
        self.bins = bins or np.linspace(0, 180, 361)

    @property
    def file_suffix(self) -> str:
        return "rot_van_hove"

    def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        fn = partial(definitions.angle_distribution, bins=self.bins)
        df = correlation.shifted(
            fn,
            atoms=self.atoms,
            segments=self.segments,
            average=True,
            selector=self.selector,
        )
        metadata = {"Number of Segments": self.segments}
        return df, metadata

    def _plot_data(self, data: pd.DataFrame) -> None:
        chart = _plot_van_hove_metric(
            data, x_title="θ / degrees", title="Rotational Van Hove Space Correlation"
        )
        chart.save(self.filename.with_suffix(".html"))


class RotationalCorrelationCoeffs(AnalysisBaseMDA):
    """Calculates rotational correlation coefficients of nth order."""

    def __init__(
        self,
        *,
        out_dir: Path,
        resname: str,
        vectors: AtomGroup,
        order: int,
        segments: int = 500,
    ) -> None:
        super().__init__(out_dir=out_dir, resname=resname)
        self.atoms = vectors
        self.order = order
        self.segments = segments

    @property
    def file_suffix(self) -> str:
        return f"rot_corr_coeffs_order_{self.order}"

    def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        fn = partial(definitions.rotational_autocorrelation, order=self.order)
        df = correlation.shifted(
            fn,
            atoms=self.atoms,
            segments=self.segments,
            average=True,
            selector=self.selector,
        )
        metadata = {"Number of Segments": self.segments}
        return df, metadata

    def _plot_data(self, data: pd.DataFrame) -> None:
        chart = _plot_scalar_metric(
            data,
            y_title=f"C_{self.order}(t)",
            title=f"Rotational Autocorrelation (Order {self.order})",
            y_scale_type="linear",
        )
        chart.save(self.filename.with_suffix(".html"))


class NonGaussianParameter(AnalysisBaseMDA):
    """Calculates non-Gaussian parameter."""

    def __init__(
        self,
        *,
        out_dir: Path,
        resname: str,
        atoms: AtomGroup,
        segments: int,
        axis: Axis = Axis.ALL,
    ) -> None:
        super().__init__(out_dir=out_dir, resname=resname)
        self.atoms = atoms
        self.segments = segments
        self.axis = axis

    @property
    def file_suffix(self) -> str:
        axis_str = f"_{self.axis.value}_axis" if self.axis is not Axis.ALL else ""
        return f"non_gaussian_param{axis_str}"

    def _run_analysis(self) -> tuple[pd.DataFrame, dict[str, Any] | None]:
        fn = partial(definitions.non_gaussian_parameter, axis=self.axis)
        df = correlation.shifted(
            fn,
            atoms=self.atoms,
            segments=self.segments,
            average=True,
            selector=self.selector,
        )
        metadata = {
            "Number of Segments": self.segments,
            "Spatial Axis Mapping": self.axis.name,
        }
        return df, metadata

    def _plot_data(self, data: pd.DataFrame) -> None:
        chart = _plot_scalar_metric(
            data,
            y_title="α_2(t)",
            title="Non-Gaussian Parameter",
            y_scale_type="linear",
        )
        chart.save(self.filename.with_suffix(".html"))
