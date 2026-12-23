"""
Seeded simulation (Phase 2): makes every simulated result repeatable.

Without a seed, `draw` is just `random.random()`, exactly as before. Inside `with seeded(n):` the
number depends only on (seed, kind, case id, action, how many times that exact draw was made in
this run). So:
- the same seed gives the same results, on any machine;
- the order the cases run in does not matter, because one case never uses another case's dice;
- two strategies run on the same case get the same luck for the same action (a fair comparison);
- the global `random` numbers are never touched.

Discount codes do NOT use this module. They come from the `secrets` module (messages.py), so a seed
can never make a code guessable.

Not thread-safe: one seeded run at a time.
"""
import hashlib
import random
from collections.abc import Iterator
from contextlib import contextmanager

_seed: int | None = None
_counts: dict[tuple[str, str, str], int] = {}


def current_seed() -> int | None:
    return _seed


@contextmanager
def seeded(seed: int) -> Iterator[None]:
    """Run a block with a seed. A new block starts every count over; the old seed is put back after."""
    global _seed, _counts
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be a whole number")
    previous = (_seed, _counts)
    _seed, _counts = seed, {}
    try:
        yield
    finally:
        _seed, _counts = previous


def draw(kind: str, case_id: object, action: str) -> float:
    """A number from 0 up to (not including) 1. `kind` is "payment" or "checkout"."""
    if _seed is None:
        return random.random()
    key = (kind, str(case_id), action)
    n = _counts.get(key, 0)
    _counts[key] = n + 1
    digest = hashlib.sha256(f"{_seed}|{kind}|{key[1]}|{action}|{n}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64
