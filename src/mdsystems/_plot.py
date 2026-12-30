"""Plotting results onto matplotlib Axes; imported only by ``mdsystems.plot``."""

from typing import Any

import matplotlib.pyplot as plt
import pint
from matplotlib.axes import Axes

from ._space import RadialDensityProfile
from ._structure import RDF, IntramolecularDistances
from ._units import ANGSTROM, ureg


def rdf(
    result: RDF,
    *,
    ax: Axes | None = None,
    r_unit: str | pint.Unit = ANGSTROM,
    **kwargs: Any,
) -> Axes:
    """Plot g(r) of an RDF against r.

    No line is drawn at g = 1: in a pore g(r) does not settle there.

    Parameters
    ----------
    result
        The RDF, as returned by :func:`mdsystems.rdf`.
    ax
        Axes to draw on. Defaults to the Axes of a new figure.
    r_unit
        Length unit for r, such as ``"nm"``. The x label names it.
    **kwargs
        Passed to :meth:`matplotlib.axes.Axes.plot`, such as ``label`` or ``color``.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes drawn on, with both axis labels set and nothing else changed.
    """
    unit = _length_unit(r_unit)
    ax = _axes(ax)
    ax.plot(result.r.m_as(unit), result.g, **kwargs)
    ax.set_xlabel(f"r / {_symbol(unit)}")
    ax.set_ylabel("g(r)")
    return ax


def intramolecular_distances(
    result: IntramolecularDistances,
    *,
    ax: Axes | None = None,
    r_unit: str | pint.Unit = ANGSTROM,
    **kwargs: Any,
) -> Axes:
    """Plot the probability density of an intramolecular distance distribution against r.

    Parameters
    ----------
    result
        The distribution, as returned by :func:`mdsystems.intramolecular_distances`.
    ax
        Axes to draw on. Defaults to the Axes of a new figure.
    r_unit
        Length unit for r, such as ``"nm"``. The density is drawn in its inverse,
        and both labels name their unit.
    **kwargs
        Passed to :meth:`matplotlib.axes.Axes.plot`, such as ``label`` or ``color``.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes drawn on, with both axis labels set and nothing else changed.
    """
    unit = _length_unit(r_unit)
    ax = _axes(ax)
    ax.plot(result.r.m_as(unit), result.density.m_as(1 / unit), **kwargs)
    symbol = _symbol(unit)
    ax.set_xlabel(f"r / {symbol}")
    ax.set_ylabel(f"probability density / {symbol}⁻¹")
    return ax


def radial_density(
    result: RadialDensityProfile,
    *,
    ax: Axes | None = None,
    r_unit: str | pint.Unit = ANGSTROM,
    **kwargs: Any,
) -> Axes:
    """Plot a radial density profile against distance from the pore axis.

    Parameters
    ----------
    result
        The profile, as returned by :func:`mdsystems.radial_density`.
    ax
        Axes to draw on. Defaults to the Axes of a new figure.
    r_unit
        Length unit for r, such as ``"nm"``. The density is drawn in its inverse
        cube, and both labels name their unit.
    **kwargs
        Passed to :meth:`matplotlib.axes.Axes.plot`, such as ``label`` or ``color``.

    Returns
    -------
    matplotlib.axes.Axes
        The Axes drawn on, with both axis labels set and nothing else changed.
    """
    unit = _length_unit(r_unit)
    ax = _axes(ax)
    ax.plot(result.r.m_as(unit), result.density.m_as(unit**-3), **kwargs)
    symbol = _symbol(unit)
    ax.set_xlabel(f"r / {symbol}")
    ax.set_ylabel(f"number density / {symbol}⁻³")
    return ax


def _length_unit(r_unit: str | pint.Unit) -> pint.Unit:
    unit = ureg.Unit(r_unit)
    if not unit.is_compatible_with(ANGSTROM):
        msg = f"r_unit = {r_unit!r} is not a length."
        raise TypeError(msg)
    return unit


def _symbol(unit: pint.Unit) -> str:
    return f"{unit:~P}"


def _axes(ax: Axes | None) -> Axes:
    if ax is not None:
        return ax
    _, new = plt.subplots()
    return new
