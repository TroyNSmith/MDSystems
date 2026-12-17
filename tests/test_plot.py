"""Plotting results onto matplotlib Axes."""

import builtins
import importlib
import subprocess
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

from mdsystems import plot, ureg
from mdsystems._space import RadialDensityProfile
from mdsystems._structure import RDF, IntramolecularDistances

mpl.use("Agg")

R = np.array([0.5, 1.5, 2.5])


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture
def rdf_result() -> RDF:
    return RDF(
        r=R * ureg.angstrom, counts=np.array([0, 3, 5]), g=np.array([0.0, 1.2, 0.9])
    )


@pytest.fixture
def distances_result() -> IntramolecularDistances:
    return IntramolecularDistances(
        r=R * ureg.angstrom,
        counts=np.array([1, 2, 1]),
        density=np.array([0.25, 0.5, 0.25]) / ureg.angstrom,
    )


def test_rdf_plots_g_against_r_in_angstrom_by_default(rdf_result):
    ax = plot.rdf(rdf_result)

    (line,) = ax.get_lines()
    np.testing.assert_allclose(np.asarray(line.get_xdata(), dtype=float), R)
    np.testing.assert_allclose(np.asarray(line.get_ydata(), dtype=float), rdf_result.g)
    assert ax.get_xlabel() == "r / Å"
    assert ax.get_ylabel() == "g(r)"


def test_rdf_converts_r_to_the_requested_unit(rdf_result):
    ax = plot.rdf(rdf_result, r_unit="nm")

    (line,) = ax.get_lines()
    np.testing.assert_allclose(np.asarray(line.get_xdata(), dtype=float), R / 10)
    np.testing.assert_allclose(np.asarray(line.get_ydata(), dtype=float), rdf_result.g)
    assert ax.get_xlabel() == "r / nm"


def test_intramolecular_distances_plots_density_in_the_inverse_r_unit(distances_result):
    ax = plot.intramolecular_distances(distances_result, r_unit=ureg.nm)

    (line,) = ax.get_lines()
    np.testing.assert_allclose(np.asarray(line.get_xdata(), dtype=float), R / 10)
    np.testing.assert_allclose(
        np.asarray(line.get_ydata(), dtype=float), [2.5, 5.0, 2.5]
    )
    assert ax.get_xlabel() == "r / nm"
    assert ax.get_ylabel() == "probability density / nm⁻¹"


def test_draws_on_a_given_axes_and_passes_styling_through(rdf_result):
    _, ax = plt.subplots()
    plot.rdf(rdf_result, ax=ax, label="bulk", color="red")
    returned = plot.rdf(rdf_result, ax=ax, label="pore")

    assert returned is ax
    assert [line.get_label() for line in ax.get_lines()] == ["bulk", "pore"]
    assert ax.get_lines()[0].get_color() == "red"
    assert ax.get_legend() is None


def test_makes_a_new_figure_when_no_axes_is_given(rdf_result):
    first = plot.rdf(rdf_result)
    second = plot.rdf(rdf_result)

    assert first.figure is not second.figure


def test_refuses_an_r_unit_that_is_not_a_length(rdf_result):
    with pytest.raises(TypeError, match="length"):
        plot.rdf(rdf_result, r_unit="ps")


def test_mdsystems_does_not_import_plot():
    code = "import sys, mdsystems; print('matplotlib' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


def test_import_without_matplotlib_names_the_extra(monkeypatch):
    real_import = builtins.__import__

    def no_matplotlib(name, *args, **kwargs):
        if name == "matplotlib" or name.startswith("matplotlib."):
            raise ModuleNotFoundError(name=name)
        return real_import(name, *args, **kwargs)

    for name in [
        n
        for n in sys.modules
        if n.startswith(("matplotlib", "mdsystems.plot", "mdsystems._plot"))
    ]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(builtins, "__import__", no_matplotlib)

    with pytest.raises(ImportError, match=r"mdsystems\[plot\]"):
        importlib.import_module("mdsystems.plot")


def test_radial_density_plots_density_in_the_inverse_cube_of_the_r_unit():
    result = RadialDensityProfile(
        r=R * ureg.angstrom,
        counts=np.array([1, 2, 1]),
        density=np.array([0.001, 0.002, 0.003]) / ureg.angstrom**3,
    )

    ax = plot.radial_density(result, r_unit="nm")

    (line,) = ax.get_lines()
    np.testing.assert_allclose(np.asarray(line.get_xdata(), dtype=float), R / 10)
    np.testing.assert_allclose(
        np.asarray(line.get_ydata(), dtype=float), [1.0, 2.0, 3.0]
    )
    assert ax.get_xlabel() == "r / nm"
    assert ax.get_ylabel() == "number density / nm⁻³"
