"""``fg`` command line (DD Table 3.1). Every command is a thin wrapper over the packages
below it; nothing here holds logic of its own."""

from .main import main

__all__ = ["main"]
