"""Primary API."""

# For relative imports to work in Python 3.6
import os
import sys

sys.path.append(os.path.dirname(os.path.realpath(__file__)))

from . import analysis, mda, types, utils

__all__ = ["analysis", "mda", "types", "utils"]
