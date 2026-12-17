"""Units: Pint Quantities at the public API, plain Å and ps inside (ADR 0002)."""

import numpy as np
import pint

ureg = pint.get_application_registry()
"""Pint's application registry, so Quantities from a caller's own Pint setup combine with ours."""

Quantity = pint.Quantity

ANGSTROM = ureg.angstrom
PICOSECOND = ureg.picosecond


def magnitude(value: object, unit: pint.Unit, name: str) -> float:
    """``value`` as a plain float in ``unit``, refusing bare numbers and the wrong dimension."""
    if not isinstance(value, Quantity):
        msg = (
            f"{name} must be a Pint Quantity, such as {value!r} * mdsystems.ureg.{unit}; "
            "bare numbers are refused because their unit is ambiguous."
        )
        raise TypeError(msg)
    if not value.check(unit):
        msg = f"{name} = {value} is not a {unit.dimensionality}, as {unit} is."
        raise TypeError(msg)
    return float(value.m_as(unit))


def quantity(values: np.ndarray, unit: pint.Unit) -> pint.Quantity:
    """Wrap plain values in the internal unit for a result."""
    return Quantity(values, unit)
