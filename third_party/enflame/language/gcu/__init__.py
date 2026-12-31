"""Entry point of ``triton.language.extra.gcu`` for the GCU backend.

Exports two things:

- ``libdevice``: the Python bindings of the GCU devicelib (``__ef_*``
  symbols).  ``triton/backends/enflame/backend.py`` imports it with
  ``from triton.language.extra.gcu import libdevice``.
- ``globaltimer`` / ``num_threads`` / ``num_warps``: CUDA-compatible
  device-side APIs, so callers of ``tl.extra.cuda.*`` have an equivalent
  implementation on GCU.

setup.py packages this directory as ``triton.language.extra.gcu`` through the
``backend.language_dir`` hook, and ``triton/language/extra/__init__.py``
auto-imports it as a subpackage -- hence the ``__init__.py`` here.
"""

from . import libdevice

from .utils import globaltimer, num_threads, num_warps

__all__ = [
    "libdevice",
    "globaltimer",
    "num_threads",
    "num_warps",
]
