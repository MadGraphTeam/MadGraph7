# SPDX-License-Identifier: 0BSD
"""Symbolica normal forms that do not depend on the process history.

Symbolica numbers symbols in creation order and orders the terms of a sum,
the factors of a product and the arguments of a symmetric or antisymmetric
function by the packed little-endian bytes of the symbols' ids
(``AtomView::cmp``; one byte below 256). The normal form of an expression,
and every result an order-sensitive operation derives from it (the printed
string, a Horner scheme, ``collect_factors``, the rounding of a binary64
evaluation), therefore depends on the absolute ids of its symbols: on every
symbol the interpreter created before (an earlier model compile, a tree
evaluation, a generation). The same model compiled in two processes gave
``f(c1,c2,c3)`` in one and ``f(c2,c3,c1)`` in the other.

``to_canonical_string`` prints an expression independently of the ids, but a
string in the plain format, a structural operation or an evaluation needs a
normal form. The functions here build it on canonical symbols: the
expression's symbols are renamed, in the (natural) order of their canonical
names, to the canonical symbols ``pyamplicol_canonical::c<k>``, whose ids are
allocated in whole blocks of 2^16 starting at a multiple of 2^16 (unrelated
padding symbols fill the gap), so that symbol ``k`` sorts by ``k``'s own
bytes in every process. The renaming goes through the id-independent
canonical string, so the canonical expression, and every result computed
from it, is the same in every process; it is exact (values do not change
beyond the rounding of a reordered evaluation).

The symbols a caller keeps (``keep``) are not renamed: Symbolica's and
Spenso's built-in heads, registered when Symbolica is imported, have the same
ids in every process.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

from . import reservation as _reservation

CANONICAL_NAMESPACE = "pyamplicol_canonical"
# Tensor heads (``spenso::tensor`` tag), for tensor networks on canonical
# symbols (``CanonicalRenaming(tensor_heads=...)``).
CANONICAL_TENSOR_NAMESPACE = "pyamplicol_canonical_tensor"
_BLOCK = 1 << 16
# The pools of the allocator (``reservation``; the same objects), its token
# and block check.
_POOL: list[Any] = _reservation.CANONICAL_POOL
_TENSOR_POOL: list[Any] = _reservation.TENSOR_POOL
_token = _reservation.canonical_token
_check_block = _reservation.check_canonical_block
_POOL_TOKEN = re.compile(
    rf"(?<![\w:])({CANONICAL_NAMESPACE}|{CANONICAL_TENSOR_NAMESPACE})"
    r"::(?:\{[^{}]*\}::)?c([0-9]+)(?!\w)"
)
_NATURAL = re.compile(r"([0-9]+)")
# A binary64 literal of a canonical string (symbol names have no dots).
_FLOAT = re.compile(r"[0-9]\.[0-9]")
_TENSOR_TAG = "{spenso::tensor}"
# A symbol of a canonical string: ``namespace(::namespace)*::{attributes}::name``,
# or a bare built-in name (``conj``). Any other word it matches (the imaginary
# unit) is in no renaming and stays as it is.
_SYMBOL_TOKEN = re.compile(
    r"(?<![\w:])(?:(?:[^\W\d]\w*::)+\{[^{}]*\}::)?[^\W\d]\w*(?!\w)"
)


def canonical_symbols(count: int) -> list[Any]:
    """The first ``count`` canonical symbols, ordered alike in every process
    (module docstring). Each new block is checked
    (``reservation.check_canonical_block``), so a misaligned block or a
    Symbolica whose order no longer follows the id bytes raises instead of
    silently making records depend on the process history again. Block 0 is
    reserved with the other aligned blocks before any load
    (``reservation``); later blocks are grown by ``reservation.grow`` under
    its claim."""

    _reservation.refuse_other_thread("pyAmpliCol's canonical symbols")
    if len(_POOL) >= count:
        return _POOL[:count]
    _reservation.reserve()
    if len(_POOL) < count:
        _reservation.grow(_reservation.CANONICAL_NAMESPACE, count)
    return _POOL[:count]


def canonical_tensor_names(count: int) -> list[Any]:
    """The first ``count`` canonical tensor heads (Spenso ``TensorName``
    symbols, tagged ``spenso::tensor``), allocated like ``canonical_symbols``.

    Symbol ``k`` of either pool sorts by ``k``'s own bytes; a renaming gives
    every symbol a distinct ``k`` across both pools (``CanonicalRenaming``),
    so the two pools never tie. Within the first block only: beyond it two
    pools' blocks would order by their (history-dependent) positions."""

    if count > _BLOCK:
        # The canonical tensor heads are one aligned block: beyond it a
        # renaming's order would depend on the block positions (above).
        raise ValueError(
            f"a canonical renaming with tensor heads has {count} symbols; its "
            f"tensor heads share one aligned block of {_BLOCK} canonical symbols"
        )
    _reservation.refuse_other_thread("pyAmpliCol's canonical tensor heads")
    _reservation.reserve()
    return _TENSOR_POOL[:count]


def _natural_key(token: str) -> tuple[object, ...]:
    parts = _NATURAL.split(token)
    return (
        tuple(
            (0, int(part)) if index % 2 else (1, part)
            for index, part in enumerate(parts)
        ),
        token,
    )


class CanonicalRenaming:
    """The canonical renaming of a set of symbols: each renamed symbol, in
    the natural order of the canonical names, gets the canonical symbol of
    its index ``k`` (a tensor head, ``tensor_heads``, the canonical tensor
    head ``k``). Every other symbol of a renamed text keeps its name."""

    def __init__(
        self,
        renamed: Iterable[Any],
        *,
        tensor_heads: Iterable[Any] = (),
    ) -> None:
        tokens = {symbol.to_canonical_string(): symbol for symbol in renamed}
        heads = {symbol.to_canonical_string() for symbol in tensor_heads}
        unknown = heads - tokens.keys()
        if unknown:
            raise ValueError(f"tensor heads not renamed: {sorted(unknown)}")
        for token in heads:
            if f"::{_TENSOR_TAG}::" not in token:
                raise ValueError(f"not a plain Spenso tensor head: {token}")
        for token in tokens:
            if not _SYMBOL_TOKEN.fullmatch(token):
                raise ValueError(f"unexpected canonical symbol token: {token}")
        self.renamed = sorted(tokens, key=_natural_key)
        self.index = {token: k for k, token in enumerate(self.renamed)}
        self.symbols = [tokens[token] for token in self.renamed]
        count = len(self.renamed)
        self.pool = canonical_symbols(count)
        tensors = canonical_tensor_names(count) if heads else []
        self.canonical_symbols = [
            tensors[k] if token in heads else self.pool[k]
            for k, token in enumerate(self.renamed)
        ]
        self._tensor = [token in heads for token in self.renamed]
        self._targets = {
            token: _token(k, tensor=tensor)
            for k, (token, tensor) in enumerate(
                zip(self.renamed, self._tensor, strict=True)
            )
        }

    def to_canonical(self, text: str) -> str:
        """A canonical string with the renamed symbols' canonical tokens.

        Every symbol of a canonical string is written in full
        (``namespace::{attributes}::name``), so each token is replaced or
        kept whole."""

        if not self._targets:
            return text
        targets = self._targets
        return _SYMBOL_TOKEN.sub(
            lambda match: targets.get(match.group(0), match.group(0)), text
        )

    def from_canonical(self, text: str, tokens: list[str] | None = None) -> str:
        """``text`` with canonical symbol ``k`` written as ``tokens[k]`` (by
        default the renamed symbol's canonical token)."""

        names = self.renamed if tokens is None else tokens
        return _POOL_TOKEN.sub(lambda match: names[int(match.group(2))], text)

    def canonical(self, expression: Any) -> Any:
        """``expression`` on the canonical symbols."""

        from symbolica import E

        return E(self.to_canonical(expression.to_canonical_string()))

    def symbol(self, original: Any) -> Any:
        """The canonical symbol of a renamed symbol."""

        return self.canonical_symbols[self.index[original.to_canonical_string()]]

    def name(self, original: Any) -> str:
        """The qualified name of a renamed symbol's canonical symbol (for a
        tensor head, the name of its ``TensorName``)."""

        k = self.index[original.to_canonical_string()]
        namespace = (
            CANONICAL_TENSOR_NAMESPACE if self._tensor[k] else CANONICAL_NAMESPACE
        )
        return f"{namespace}::c{k}"

    def restore(self, expression: Any) -> Any:
        """A canonical-symbol expression back on the original symbols."""

        from symbolica import E

        return E(self.from_canonical(expression.to_canonical_string()))


def _renaming(expression: Any, keep: Callable[[Any], bool] | None) -> CanonicalRenaming:
    every = expression.get_all_symbols(True)
    if keep is None:
        return CanonicalRenaming(every)
    return CanonicalRenaming(symbol for symbol in every if not keep(symbol))


def canonical_expression(
    expression: Any,
    *,
    keep: Callable[[Any], bool] | None = None,
    exact: bool = True,
) -> tuple[Any, CanonicalRenaming]:
    """``expression`` on canonical symbols (all of its symbols but ``keep``'s)
    and the renaming, for ``restore``.

    The renaming goes through the canonical string, which prints a binary64
    coefficient to 15 digits: ``exact`` refuses one rather than round it."""

    from symbolica import E

    text = expression.to_canonical_string()
    if exact and _FLOAT.search(text):
        raise ValueError(
            "an expression with binary64 coefficients cannot be put in canonical "
            f"order exactly; write them as rationals: {text[:200]}"
        )
    renaming = _renaming(expression, keep)
    return E(renaming.to_canonical(text)), renaming


def restore(expression: Any, renaming: CanonicalRenaming) -> Any:
    """A canonical-symbol expression back on the original symbols."""

    return renaming.restore(expression)


def canonical_plain(expression: Any) -> str:
    """``expression.format_plain()`` in an order independent of the process
    history: the plain string of the expression's normal form on canonical
    symbols, with the original symbols' plain names. It parses back to
    ``expression``."""

    # A binary64 coefficient prints as ``format_plain`` prints it.
    canonical, renaming = canonical_expression(expression, exact=False)
    plain = [symbol.format_plain() for symbol in renaming.symbols]
    return renaming.from_canonical(canonical.format_plain(), plain)


def canonical_apply(
    operation: Callable[[Any], Any],
    expression: Any,
    *,
    keep: Callable[[Any], bool] | None = None,
    memo: dict[str, Any] | None = None,
) -> Any:
    """``operation(expression)`` computed on canonical symbols (all of the
    expression's symbols but ``keep``'s) and returned on the original ones:
    an order-sensitive operation (``collect_horner``, ``collect_factors``)
    gives the same structure in every process.

    ``memo`` (owned by the caller, one per ``operation`` and ``keep``) keeps
    the operation's results by the canonical text of their argument: the
    result on canonical symbols is a function of that text, so expressions
    equal up to a renaming of their symbols in the same natural order share
    one operation."""

    from symbolica import E

    if memo is None:
        canonical, renaming = canonical_expression(expression, keep=keep)
        return restore(operation(canonical), renaming)
    text = expression.to_canonical_string()
    if _FLOAT.search(text):
        raise ValueError(
            "an expression with binary64 coefficients cannot be put in canonical "
            f"order exactly; write them as rationals: {text[:200]}"
        )
    renaming = _renaming(expression, keep)
    renamed = renaming.to_canonical(text)
    result = memo.get(renamed)
    if result is None:
        result = memo[renamed] = operation(E(renamed))
    return restore(result, renaming)


__all__ = [
    "CANONICAL_NAMESPACE",
    "CANONICAL_TENSOR_NAMESPACE",
    "CanonicalRenaming",
    "canonical_apply",
    "canonical_expression",
    "canonical_plain",
    "canonical_symbols",
    "canonical_tensor_names",
    "restore",
]
