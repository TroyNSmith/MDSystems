"""Custom types and enums for MDSystems."""

from enum import Enum


class Axis(Enum):
    """Enum for specifying spatial axes in calculations and plotting."""

    ALL = "all"
    X = "x"
    Y = "y"
    Z = "z"
    XY = "xy"
    XZ = "xz"
    YZ = "yz"
