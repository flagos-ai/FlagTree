"""FlagPrism debugger and profiler components bundled with FlagTree."""

# FlagPrism: expose the host package namespace used by the external components.
from triton import __version__

# flagtree: the FlagTree release, independent of the Triton line in __version__.
from flagtree._version import __flagtree_version__

__all__ = ["__version__", "__flagtree_version__"]
