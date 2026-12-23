"""
Phase 2, step A3: the interval code, checked against values worked out by hand
(and, for the 95% coverage, against a simulation whose true answer is known).
"""
import math
import random
from statistics import NormalDist

import pytest

import stats

DATA = [2, 4, 4, 4, 5, 5, 7, 9]        # mean 5, sum of squares 32, so sample variance 32/7


def test_the_95_percent_multiplier_is_the_normal_one():
    assert stats.Z_975 == pytest.approx(1.959964, abs=1e-6)
    assert stats.Z_975 == pytest.approx(NormalDist().inv_cdf(0.975), abs=1e-12)


def test_mean_and_sample_sd_known_values():
    assert stats.mean(DATA) == 5
    assert stats.sample_sd(DATA) == pytest.approx(math.sqrt(32 / 7), abs=1e-12)    # 2.1380899...
    assert stats.sample_sd(DATA) == pytest.approx(2.138089935, abs=1e-8)


def test_the_sd_of_one_value_is_not_made_up():
    with pytest.raises(ValueError):
        stats.sample_sd([3.0])


@pytest.mark.parametrize("values, q, want", [
    ([1, 2, 3, 4], 50, 2.5),
    ([1, 2, 3, 4], 0, 1),
    ([1, 2, 3, 4], 100, 4),
    (list(range(101)), 2.5, 2.5),
    (list(range(101)), 97.5, 97.5),
    ([4, 1, 3, 2], 25, 1.75),                  # the input need not be sorted
    ([10], 37, 10),
])
def test_percentile_matches_the_usual_linear_rule(values, q, want):
    assert stats.percentile(values, q) == pytest.approx(want)


def test_percentile_rejects_nonsense():
    for bad in (-1, 101):
        with pytest.raises(ValueError):
            stats.percentile([1, 2, 3], bad)
    with pytest.raises(ValueError):
        stats.percentile([], 50)


def test_mean_ci_known_value():
    # 40 values: twenty 0.2 and twenty 0.4. mean 0.3, sample sd sqrt(40 * 0.01 / 39), se = sd / sqrt(40)
    values = [0.2] * 20 + [0.4] * 20
    centre, low, high = stats.mean_ci(values)
    sd = math.sqrt(40 * 0.01 / 39)
    half = 1.959964 * sd / math.sqrt(40)
    assert centre == pytest.approx(0.3)
    assert high - centre == pytest.approx(half, abs=1e-6)
    assert centre - low == pytest.approx(half, abs=1e-6)
    assert half == pytest.approx(0.031385, abs=1e-5)          # the hand figure


def test_mean_ci_of_identical_values_has_no_width():
    assert stats.mean_ci([0.5] * 50) == (0.5, 0.5, 0.5)


def test_too_few_values_for_a_normal_interval_is_an_error_not_a_guess():
    with pytest.raises(ValueError):
        stats.mean_ci([1.0] * 29)
    with pytest.raises(ValueError):
        stats.ratio_ci([1] * 29, [10] * 29)
    with pytest.raises(ValueError):
        stats.paired_diff_ci([1.0] * 29, [0.0] * 29)


def test_a_95_percent_interval_covers_the_true_mean_about_95_percent_of_the_time():
    rng = random.Random(12345)
    covered = 0
    trials = 2000
    for _ in range(trials):
        sample = [rng.random() for _ in range(100)]        # true mean 0.5
        _, low, high = stats.mean_ci(sample)
        covered += low <= 0.5 <= high
    assert 0.93 <= covered / trials <= 0.97                # 4 standard errors either side of 0.95


def test_ratio_ci_with_equal_sizes_is_the_mean_interval():
    ys = [3, 5, 2, 6, 4, 4, 1, 7, 5, 3] * 4
    ns = [10] * 40
    r, low, high = stats.ratio_ci(ys, ns)
    c, mlow, mhigh = stats.mean_ci([y / 10 for y in ys])
    assert (r, low, high) == pytest.approx((c, mlow, mhigh))


def test_ratio_ci_when_every_batch_has_the_same_rate_has_no_width():
    ys = [3] * 20 + [6] * 20
    ns = [10] * 20 + [20] * 20
    r, low, high = stats.ratio_ci(ys, ns)
    assert (r, low, high) == pytest.approx((0.3, 0.3, 0.3), abs=1e-12)


def test_ratio_ci_pools_unequal_batches():
    ys = [1] * 20 + [9] * 20
    ns = [10] * 20 + [20] * 20
    r, _, _ = stats.ratio_ci(ys, ns)
    assert r == pytest.approx((20 + 180) / (200 + 400))      # total / total, not the mean of the rates


def test_ratio_ci_hand_value_for_unequal_batches():
    # r = 200 / 600 = 1/3. Residuals e = y - r*n: group A (n=10, y=2): -4/3; group B (n=20, y=8): +4/3.
    # sum of e^2 = 40 * 16/9 = 71.11; variance of r = sum e^2 / (N-1) / (N * mean_n^2) = 1.8234 / 9000
    ys = [2] * 20 + [8] * 20
    ns = [10] * 20 + [20] * 20
    r, low, high = stats.ratio_ci(ys, ns)
    half = 1.959964 * math.sqrt((40 * 16 / 9) / 39 / (40 * 15**2))
    assert r == pytest.approx(1 / 3)
    assert half == pytest.approx(0.027897, abs=1e-6)         # the hand figure
    assert high - r == pytest.approx(half, abs=1e-6) and r - low == pytest.approx(half, abs=1e-6)


def test_paired_difference_known_values():
    base = [0.50, 0.40, 0.55, 0.45] * 10
    # exactly 0.05 better in every batch: the difference is certain, so the interval has no width
    assert stats.paired_diff_ci([b + 0.05 for b in base], base) == pytest.approx((0.05, 0.05, 0.05), abs=1e-12)
    # differences alternate +0.04 / +0.06: mean 0.05, sample sd sqrt(40 * 0.0001 / 39), n = 40
    better = [b + (0.04 if i % 2 == 0 else 0.06) for i, b in enumerate(base)]
    centre, low, high = stats.paired_diff_ci(better, base)
    half = 1.959964 * math.sqrt(40 * 0.0001 / 39) / math.sqrt(40)
    assert centre == pytest.approx(0.05)
    assert (high - centre, centre - low) == pytest.approx((half, half), abs=1e-6)


def test_paired_difference_is_better_than_two_separate_intervals_when_batches_move_together():
    rng = random.Random(7)
    base = [rng.uniform(0.3, 0.7) for _ in range(200)]           # batches vary a lot
    other = [b + 0.05 + rng.uniform(-0.01, 0.01) for b in base]  # but the gap is steady
    _, low, high = stats.paired_diff_ci(other, base)
    _, blow, bhigh = stats.mean_ci(base)
    assert (high - low) < (bhigh - blow) / 5


def test_paired_difference_needs_equal_lengths():
    with pytest.raises(ValueError):
        stats.paired_diff_ci([0.1] * 40, [0.1] * 39)
