"""C-like frontend entry point."""
from .runtime import Backend, ClikeFunction, clike, get_backend, register_backend

__all__ = ["Backend", "ClikeFunction", "clike", "get_backend", "register_backend"]
