"""The public API is exactly ``__all__``, in mdsystems and in every public submodule."""

import pkgutil
from importlib import import_module
from types import ModuleType

import pytest

import mdsystems


def _public_modules() -> list[str]:
    names = [mdsystems.__name__]
    for info in pkgutil.walk_packages(mdsystems.__path__, f"{mdsystems.__name__}."):
        if not any(part.startswith("_") for part in info.name.split(".")):
            names.append(info.name)
    return names


@pytest.mark.parametrize("name", _public_modules())
def test_public_names_are_exactly_all(name: str) -> None:
    module = import_module(name)
    public = {
        attr
        for attr, value in vars(module).items()
        if not attr.startswith("_")
        and not (
            isinstance(value, ModuleType)
            and (
                not value.__name__.startswith(f"{mdsystems.__name__}.")
                # A public submodule, such as mdsystems.plot once imported, is checked on its own
                or value.__name__ in _public_modules()
            )
        )
    }
    assert public == set(module.__all__)
