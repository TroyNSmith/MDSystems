"""Plotting results with matplotlib, which the ``plot`` extra installs.

Each function draws one kind of result onto a matplotlib Axes, sets both axis
labels and returns the Axes. Nothing else is touched: no legend, title or
style, and no ``show`` or ``savefig``.
"""

try:
    from ._plot import intramolecular_distances, radial_density, rdf
except ModuleNotFoundError as error:
    if error.name is None or not error.name.startswith("matplotlib"):
        raise
    msg = "mdsystems.plot needs matplotlib: install it with `pip install mdsystems[plot]`."
    raise ImportError(msg) from error

__all__ = ["intramolecular_distances", "radial_density", "rdf"]
