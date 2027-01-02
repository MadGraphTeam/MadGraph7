# SPDX-License-Identifier: 0BSD
from __future__ import annotations

from collections.abc import Iterable


class PyAmpliColError(Exception):
    """Base class for stable pyAmpliCol errors."""


class ConfigurationError(PyAmpliColError, ValueError):
    """Raised when configuration input violates schema version 1."""

    def __init__(self, message: str | Iterable[str]) -> None:
        messages = (message,) if isinstance(message, str) else tuple(message)
        if not messages:
            messages = ("invalid configuration",)
        if not all(isinstance(entry, str) and entry for entry in messages):
            raise TypeError("configuration error messages must be non-empty strings")
        self.messages = messages
        rendered = messages[0]
        if len(messages) > 1:
            rendered = f"{len(messages)} configuration errors:\n" + "\n".join(
                f"- {entry}" for entry in messages
            )
        super().__init__(rendered)


class SymbolTableError(PyAmpliColError):
    """This process's Symbolica symbol table cannot hold pyAmpliCol's aligned
    symbol blocks (the scalar predicates and the canonical symbols, whose
    ids must be consecutive from a multiple of 2^16 so that generated
    records do not depend on the process history).

    Raised, never a wrong value, when a stored Symbolica state or expression
    naming those symbols was loaded with Symbolica directly before
    pyAmpliCol reserved them, when another thread created Symbolica symbols
    during the one-time reservation, or when a pool cannot grow past a name
    a load put out of place. The message names the cause; a fresh process
    is needed (``pyamplicol.reserve_symbols()`` reserves the blocks early).
    """


class SymbolTableForkError(SymbolTableError):
    """This process was forked while another thread of its parent was
    reserving pyAmpliCol's aligned symbol blocks: its symbol table holds
    part of them."""


__all__ = [
    "ConfigurationError",
    "PyAmpliColError",
    "SymbolTableError",
    "SymbolTableForkError",
]
