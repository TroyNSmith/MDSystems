"""Interface to altair for specific plotting functions."""

from pathlib import Path
from typing import Annotated

import altair as alt
import numpy as np
import pandas as pd


def rdf(filename: Path, *, data: pd.DataFrame, intra: bool = False) -> None:
    """
    Plot rdf into an interactive HTML file.

    Parameters
    ----------
    filename
        Path to the output file.
    data
        Pandas DataFrame containing rdf results.
    intra
        If True, plot "count" instead of "rdf".
    """
    y_column = "count" if intra else "rdf"

    chart = (
        alt.Chart(data)
        .mark_line()
        .encode(
            x=alt.X("bin_center:Q", title="r (nm)"),
            y=alt.Y(f"{y_column}:Q", title="g(r)"),
            tooltip=[
                alt.Tooltip("bin_center", format=".2f"),
                alt.Tooltip(y_column, format=".2f"),
            ],
        )
        .properties(width=600, height=600)
        .interactive()
    )
    chart.save(filename.with_suffix(".html"))


def shifted(
    filename: Path,
    *,
    data: pd.DataFrame,
    x_title: str,
    y_title: str,
    x_scale: str = "linear",
    y_scale: str = "linear",
) -> None:
    """
    Plot results from mda/correlation.shifted into an interactive HTML file.

    Data must be averaged (i.e. column 1 = "times" and column 2 = "mean").

    Parameters
    ----------
    filename
        Path to the output file.
    data
        Pandas DataFrame containing rdf results.
    x_title
        Label for the x-axis.
    y_title
        Label for the y-axis.
    x_scale
        Scale for the x-axis.
    y_scale
        Scale for the y-axis.
    """
    data = data[data["times"] > 0]
    chart = (
        alt.Chart(data)
        .mark_line()
        .encode(
            x=alt.X("times:Q", title=x_title, scale=alt.Scale(type=x_scale)),
            y=alt.Y("mean:Q", title=y_title, scale=alt.Scale(type=y_scale)),
            tooltip=[
                alt.Tooltip("times", format=".2f"),
                alt.Tooltip("mean", format=".2f"),
            ],
        )
        .properties(width=600, height=600)
        .interactive()
    )
    chart.save(filename.with_suffix(".html"))


def shifted_2d(
    filename: Path,
    *,
    data: pd.DataFrame,
    x_title: str,
    y_title: str,
    x_scale: str = "linear",
    y_scale: str = "linear",
    select_bins: list[int] = None,
) -> None:
    """
    Plot 2D angular distribution profiles as a series of multi-colored lines
    representing each individual lag time.

    Parameters
    ----------
    filename
        Path to the output HTML file.
    data
        Pandas DataFrame where columns are string angles (e.g., "0.25", "0.75")
        and rows correspond to different "times".
    select_bins
        Optional list of explicit column indices to isolate. If None, plots all bins.
    """
    # 1. Drop t=0 to avoid visual scaling distortions
    data = data[data["times"] > 0]

    # 2. Extract and handle column filtering if select_bins index array is provided
    bin_columns = [col for col in data.columns if col != "times"]
    if select_bins is not None:
        selected_columns = [
            bin_columns[idx] for idx in select_bins if 0 <= idx < len(bin_columns)
        ]
        data = data[["times"] + selected_columns]

    long_data = data.melt(id_vars=["times"], var_name="value", value_name="probability")
    long_data["value"] = pd.to_numeric(long_data["value"])

    # 3. Build the line chart with points
    chart = (
        alt.Chart(long_data)
        .mark_line()
        .encode(
            x=alt.X("value:Q", title=x_title, scale=alt.Scale(type=x_scale)),
            y=alt.Y("probability:Q", title=y_title, scale=alt.Scale(type=y_scale)),
            # Using 'times:Q' maps each lag time to a unique color step along the color scale
            color=alt.Color(
                "times:Q",
                title="Lag Time",
                scale=alt.Scale(
                    type="log",  # Forces logarithmic color spacing
                    scheme="turbo",  # 'turbo' or 'rainbow' offer superior visual separation over 'plasma'
                ),
            ),
            tooltip=[
                alt.Tooltip("times:Q", format=".2f", title="Lag Time"),
                alt.Tooltip("value:Q", format=".2f", title="Value"),
                alt.Tooltip("probability:Q", format=".4f", title="Probability"),
            ],
        )
        .properties(width=800, height=600)
        .interactive()
    )

    chart.save(filename.with_suffix(".html"))


def heatmap(
    filename: Path,
    *,
    x_mesh: Annotated[np.ndarray, "(x,)"],
    y_mesh: Annotated[np.ndarray, "(y,)"],
    data: Annotated[np.ndarray, "(x,y)"],
) -> None:
    """
    Plot H-bond heatmap into an interactive HTML file.

    Parameters
    ----------
    filename
        Path to the output file.
    x_mesh
        NumPy array of the x-axis bins.
    y_mesh
        NumPy array of the y-axis bins.
    data
        NumPy array of the heatmap values.
    """
    df = pd.DataFrame(
        {"x": x_mesh.flatten(), "y": y_mesh.flatten(), "occupancy": data.flatten()}
    )
    df = df[df["occupancy"] > 0]  # Filter out blank space
    chart = (
        alt.Chart(df)
        .mark_rect()
        .encode(
            x=alt.X("x:Q", title="x (nm)", bin=alt.Bin(maxbins=len(x_mesh))),
            y=alt.Y("y:Q", title="y (nm)", bin=alt.Bin(maxbins=len(y_mesh))),
            color=alt.Color(
                "occupancy:Q", scale=alt.Scale(scheme="viridis"), title="Occupancy"
            ),
            tooltip=[
                alt.Tooltip("x:Q", format=".2f"),
                alt.Tooltip("y:Q", format=".2f"),
                alt.Tooltip("occupancy:Q", format=".2e"),
            ],
        )
        .properties(width=600, height=600)
        .interactive()
    )
    chart.save(filename.with_suffix(".html"))


def radius_of_gyration(filename: Path, *, data: pd.DataFrame):
    """
    Plots the structural evolution of Rg components over time using Altair.
    """
    # 1. Melt columns down to prevent Altair numeric schema errors
    long_df = data.melt(id_vars=["times"], var_name="Component", value_name="Value")

    chart = (
        alt.Chart(long_df)
        .mark_line()
        .encode(
            x=alt.X("times:Q", title="Time / ps"),
            y=alt.Y(
                "Value:Q", title="Radius of Gyration / Å", scale=alt.Scale(zero=False)
            ),
            color=alt.Color(
                "Component:N",
                title="Directional Dimension",
                scale=alt.Scale(scheme="set1"),  # High contrast bold category scheme
            ),
            tooltip=[
                alt.Tooltip("times:Q", format=".2f"),
                alt.Tooltip("Value:Q", format=".2f"),
            ],
        )
        .properties(width=600, height=600)
        .interactive()
    )

    chart.save(filename.with_suffix(".html"))


def gyration_tensors(filename: Path, *, data: pd.DataFrame):
    """
    Plots the 6 independent elements of the averaged gyration tensor over time.
    """
    # 1. Melt to long format for Altair compatibility
    long_df = data.melt(
        id_vars=["times"], var_name="Tensor_Element", value_name="Value"
    )

    # 2. Line plot configuration
    chart = (
        alt.Chart(long_df)
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("times:Q", title="Time / ps"),
            y=alt.Y(
                "Value:Q",
                title="Tensor Element Value / Å²",
                scale=alt.Scale(zero=False),
            ),
            color=alt.Color(
                "Tensor_Element:N",
                title="Tensor Element",
                scale=alt.Scale(
                    scheme="category10"
                ),  # 10 highly distinct categorical colors
            ),
            tooltip=[
                alt.Tooltip("times:Q", format=".1f", title="Time (ps)"),
                alt.Tooltip("Tensor_Element:N", title="Element"),
                alt.Tooltip("Value:Q", format=".3f", title="Value (Å²)"),
            ],
        )
        .properties(
            width=800, height=500, title="Averaged Residue Gyration Tensor Elements"
        )
        .interactive()
    )

    chart.save(filename.with_suffix(".html"))

    # chart = (
    #     alt.Chart(data)
    #     .mark_line()
    #     .encode(
    #         x=alt.X("times:Q", title=x_title, scale=alt.Scale(type=x_scale)),
    #         y=alt.Y("mean:Q", title=y_title, scale=alt.Scale(type=y_scale)),
    #         tooltip=[
    #             alt.Tooltip("times", format=".2f"),
    #             alt.Tooltip("mean", format=".2f"),
    #         ],
    #     )
    #     .properties(width=600, height=600)
    #     .interactive()


def spatial_density(filename: Path, *, data: pd.DataFrame):
    """
    Plots Probability Density vs. Radial Distance from Global CoM for each residue.
    """
    # Flatten from wide format to long format
    long_df = data.melt(id_vars=["distance"], var_name="Residue", value_name="Prob")

    chart = (
        alt.Chart(long_df)
        .mark_line()
        .encode(
            x=alt.X("distance:Q", title="Distance from Global CoM / Å"),
            y=alt.Y(
                "Prob:Q",
                title="Probability Density P(r)",
            ),
            color=alt.Color("Residue:N", title="Residue Name"),
            tooltip=[
                alt.Tooltip("Residue:N", title="Residue"),
                alt.Tooltip("distance:Q", format=".2f", title="Distance (Å)"),
                alt.Tooltip("Prob:Q", format=".4f", title="Probability P(r)"),
            ],
        )
        .properties(
            width=850,
            height=550,
            title="Averaged Spatial Probability Profile of Residues from System CoM",
        )
        .interactive()
    )

    chart.save(filename.with_suffix(".html"))
