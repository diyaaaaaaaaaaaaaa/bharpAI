"""
The few statistics the evaluation report needs, written out so each one can be checked by hand.

Intervals use the normal approximation (mean +/- 1.96 standard errors). That is only sound with
enough batches, so fewer than MIN_BATCHES is an error rather than a quietly wrong interval.
"""
import math
from collections.abc import Sequence
from statistics import NormalDist

CONFIDENCE = 0.95
Z_975 = NormalDist().inv_cdf(0.975)     # 1.959964: the multiplier for a 95% interval
MIN_BATCHES = 30


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("no values")
    return math.fsum(values) / len(values)


def sample_sd(values: Sequence[float]) -> float:
    """Sample standard deviation (divides by n - 1)."""
    if len(values) < 2:
        raise ValueError("a standard deviation needs at least two values")
    centre = mean(values)
    return math.sqrt(math.fsum((v - centre) ** 2 for v in values) / (len(values) - 1))


def percentile(values: Sequence[float], q: float) -> float:
    """The q-th percentile (0-100) with linear interpolation between neighbours (the usual default)."""
    if not values:
        raise ValueError("no values")
    if not 0 <= q <= 100:
        raise ValueError("q must be between 0 and 100")
    ordered = sorted(values)
    position = (len(ordered) - 1) * q / 100
    below = math.floor(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (ordered[above] - ordered[below]) * (position - below)


def _check_enough(count: int) -> None:
    if count < MIN_BATCHES:
        raise ValueError(f"need at least {MIN_BATCHES} batches for a normal interval, got {count}")


def mean_ci(values: Sequence[float]) -> tuple[float, float, float]:
    """(mean, low, high): the 95% interval for the mean of the values."""
    _check_enough(len(values))
    centre = mean(values)
    half = Z_975 * sample_sd(values) / math.sqrt(len(values))
    return centre, centre - half, centre + half


def ratio_ci(ys: Sequence[float], ns: Sequence[float]) -> tuple[float, float, float]:
    """
    (rate, low, high) for total y / total n over batches of different sizes (such as the cases of
    one failure cause, which differ from batch to batch). The batch is the unit that varies, so the
    spread comes from the batches: residual e = y - rate * n, variance = sum(e^2) / (N - 1) / (N * mean_n^2).
    With equal batch sizes this is exactly mean_ci of the batch rates.
    """
    if len(ys) != len(ns):
        raise ValueError("ys and ns must be the same length")
    _check_enough(len(ys))
    total_n = math.fsum(ns)
    if total_n <= 0:
        raise ValueError("no cases")
    rate = math.fsum(ys) / total_n
    count = len(ys)
    squares = math.fsum((y - rate * n) ** 2 for y, n in zip(ys, ns, strict=True))
    mean_n = total_n / count
    half = Z_975 * math.sqrt(squares / (count - 1) / (count * mean_n**2))
    return rate, rate - half, rate + half


def paired_diff_ci(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    """(mean difference a - b, low, high), pairing batch i of a with batch i of b."""
    if len(a) != len(b):
        raise ValueError("a and b must be the same length")
    return mean_ci([x - y for x, y in zip(a, b, strict=True)])
