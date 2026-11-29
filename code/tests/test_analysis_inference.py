"""soup_analysis.inference: bootstrap, permutation test and draws (A0.7), against slow independent references."""

import numpy as np
import pytest
from analysis_support import SIZES, pair_data, role_data

from soup_analysis import inference, measures
from soup_analysis.schema import FAMILIES, PRIMARY_FAMILIES


def two_arm_data(x, y, full):
    """x, y: {family: array (builds, n)}; full: {family: array (n,)}."""
    return role_data({("Full", 0): full, ("X", 50): x, ("Y", 50): y})


def ones(builds, n):
    return np.ones((builds, n), dtype=np.uint8)


def reference_primary(x, y, full):
    """Slow oracle: the primary measure difference of two arms on given arrays, through the package's own measures."""
    data = role_data({("Full", 0): full, ("X", 50): x, ("Y", 50): y})
    return float(np.mean(measures.primary_per_build(data, "X", 50) - measures.primary_per_build(data, "Y", 50)))


# ---- the draws of resamples and permutations --------------------------------------------------------------------


def test_resample_indices_are_seeded_and_have_one_matrix_per_family():
    a = inference.resample_indices([5, 7], 11, seed=0)
    b = inference.resample_indices([5, 7], 11, seed=0)
    c = inference.resample_indices([5, 7], 11, seed=1)
    assert [m.shape for m in a] == [(11, 5), (11, 7)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[0], c[0])
    assert a[0].min() >= 0 and a[0].max() < 5 and a[1].max() < 7


def test_the_draw_scheme_is_one_generator_per_call_families_in_order():
    """The scheme is part of what "seed 0" means: changing it silently changes every reported interval."""
    rng = np.random.default_rng(0)
    expected = [rng.integers(0, 5, size=(4, 5)), rng.integers(0, 7, size=(4, 7))]
    got = inference.resample_indices([5, 7], 4, seed=0)
    assert all(np.array_equal(a, b) for a, b in zip(expected, got, strict=True))
    rng = np.random.default_rng(0)
    bits = [rng.integers(0, 2, size=(6, 5), dtype=np.int8), rng.integers(0, 2, size=(6, 7), dtype=np.int8)]
    signs = inference.sign_matrices((5, 7), 6, seed=0)
    assert all(np.array_equal(2 * b - 1, s) for b, s in zip(bits, signs, strict=True))


def test_first_families_get_the_same_resamples_whether_or_not_later_families_are_drawn():
    three = inference.resample_indices([100, 200, 150], 50, seed=0)
    five = inference.resample_indices([100, 200, 150, 100, 100], 50, seed=0)
    for k in range(3):
        assert np.array_equal(three[k], five[k])


def test_resample_counts_are_the_counts_of_the_indices():
    indices = inference.resample_indices([6, 4], 20, seed=0)
    counts = inference.resample_counts((6, 4), 20, seed=0)
    for k, n in enumerate((6, 4)):
        expected = np.stack([np.bincount(row, minlength=n) for row in indices[k]])
        assert np.array_equal(counts[k], expected)
        assert (counts[k].sum(axis=1) == n).all()


def test_sign_matrices_are_plus_or_minus_one_seeded_and_cover_each_family():
    a = inference.sign_matrices((5, 7), 30, seed=0)
    b = inference.sign_matrices((5, 7), 30, seed=0)
    assert [m.shape for m in a] == [(30, 5), (30, 7)]
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert set(np.unique(np.concatenate([m.ravel() for m in a]))) == {-1.0, 1.0}
    assert not np.array_equal(a[0], inference.sign_matrices((5, 7), 30, seed=1)[0])


def test_defaults_are_the_protocol_values():
    assert inference.N_BOOT == 10_000 and inference.N_PERM == 10_000 and inference.SEED == 0
    assert inference.ALPHA == 0.05 and inference.MEANINGFUL_POINTS == 2.0


# ---- bootstrap: against a slow reference ------------------------------------------------------------------------


def test_bootstrap_differences_equal_a_slow_resample_by_resample_reference():
    data = pair_data(3, prob_first=0.75, prob_second=0.65, sizes={"summary": 12, "math": 20, "code": 15}, builds=3)
    n_boot = 60
    sample = inference.bootstrap_differences(data, 50, "S4-avg", "P-REAP", n_boot=n_boot, seed=0)
    idx = inference.resample_indices([12, 20, 15], n_boot, seed=0)
    for b in range(n_boot):
        x = {f: data.arm("S4-avg", 50)[f][:, idx[k][b]] for k, f in enumerate(PRIMARY_FAMILIES)}
        y = {f: data.arm("P-REAP", 50)[f][:, idx[k][b]] for k, f in enumerate(PRIMARY_FAMILIES)}
        full = {f: data.full(f)[idx[k][b]] for k, f in enumerate(PRIMARY_FAMILIES)}
        if min(full[f].mean() for f in PRIMARY_FAMILIES) == 0:
            assert not sample.valid[b]
            continue
        assert sample.valid[b]
        assert sample.delta[b] == pytest.approx(reference_primary(x, y, full), abs=1e-9)


def test_full_is_recomputed_on_every_resample():
    """An arm that scores exactly as Full keeps 100 in every resample, only if Full is recomputed on the resample."""
    data = pair_data(5, sizes={"summary": 30, "math": 40, "code": 25})
    full = {f: data.full(f).reshape(1, -1) for f in PRIMARY_FAMILIES}
    copy = {f: np.repeat(full[f], 5, axis=0) for f in PRIMARY_FAMILIES}
    data = role_data({("Full", 0): full, ("X", 50): copy, ("Y", 50): data.arm("S4-avg", 50)})
    result = inference.arm_intervals(data, "X", 50, n_boot=200, seed=0)
    assert result["primary"]["ci95"] == pytest.approx((100.0, 100.0), abs=1e-9)
    for family in PRIMARY_FAMILIES:
        assert result["families"][family]["kept_ci95"] == pytest.approx((100.0, 100.0), abs=1e-9)
        assert result["families"][family]["score_ci95"][0] < result["families"][family]["score_ci95"][1]


def test_the_comparison_of_an_arm_that_equals_full_recomputes_full_too():
    data = pair_data(6, sizes={"summary": 30, "math": 40, "code": 25})
    full = {f: data.full(f).reshape(1, -1) for f in PRIMARY_FAMILIES}
    copy = {f: np.repeat(full[f], 5, axis=0) for f in PRIMARY_FAMILIES}
    other = data.arm("S4-avg", 50)
    data = role_data({("Full", 0): full, ("X", 50): copy, ("Y", 50): other})
    sample = inference.bootstrap_differences(data, 50, "X", "Y", n_boot=100, seed=0)
    idx = inference.resample_indices([30, 40, 25], 100, seed=0)
    for b in range(100):
        full_b = {f: data.full(f)[idx[k][b]] for k, f in enumerate(PRIMARY_FAMILIES)}
        y_b = {f: other[f][:, idx[k][b]] for k, f in enumerate(PRIMARY_FAMILIES)}
        kept_y = np.mean(
            [100 * other[f][:, idx[k][b]].mean(axis=1) / full_b[f].mean() for k, f in enumerate(PRIMARY_FAMILIES)],
            axis=0,
        )
        assert sample.delta[b] == pytest.approx(100.0 - kept_y.mean(), abs=1e-9), (b, y_b)


def test_the_same_indices_serve_both_arms():
    """Two arms with identical scores differ by exactly zero in every resample: independent draws per arm would not."""
    data = pair_data(7)
    same = data.arm("S4-avg", 50)
    data = role_data({("Full", 0): {f: data.full(f) for f in PRIMARY_FAMILIES}, ("X", 50): same, ("Y", 50): same})
    sample = inference.bootstrap_differences(data, 50, "X", "Y", n_boot=300, seed=0)
    assert np.all(sample.delta[sample.valid] == 0.0)
    comparison = inference.compare(data, 50, "X", "Y", n_boot=300)
    assert comparison.ci95 == (0.0, 0.0) and comparison.lower_bound_95 == 0.0


def test_the_same_indices_serve_all_five_builds():
    """Five identical builds give exactly the interval of one build: independent draws per build would narrow it."""
    one = pair_data(8, builds=1)

    def spread(builds):
        arms = {("Full", 0): {f: one.full(f) for f in PRIMARY_FAMILIES}}
        for key in (("X", 50), ("Y", 50)):
            source = one.arm("S4-avg" if key[0] == "X" else "P-REAP", 50)
            arms[key] = {f: np.repeat(source[f], builds, axis=0) for f in PRIMARY_FAMILIES}
        return inference.compare(role_data(arms), 50, "X", "Y", n_boot=400)

    c1, c5 = spread(1), spread(5)
    assert c1.ci95 == pytest.approx(c5.ci95, abs=1e-9)
    assert c1.lower_bound_95 == pytest.approx(c5.lower_bound_95, abs=1e-9)
    assert c1.ci95[1] - c1.ci95[0] > 0


def test_a_constant_gap_gives_a_degenerate_interval_by_hand():
    full = {f: np.ones(10, dtype=np.uint8) for f in PRIMARY_FAMILIES}
    x = {f: ones(5, 10) for f in PRIMARY_FAMILIES}  # kept 100
    y = {f: np.zeros((5, 10), dtype=np.uint8) for f in PRIMARY_FAMILIES}  # kept 0
    comparison = inference.compare(two_arm_data(x, y, full), 50, "X", "Y", n_boot=100, n_perm=100)
    assert comparison.delta == 100.0
    assert comparison.ci95 == (100.0, 100.0) and comparison.lower_bound_95 == 100.0
    assert comparison.n_ahead == 5 and comparison.n_tied == 0 and comparison.n_behind == 0
    assert comparison.parts["sampled"]["delta"] == 100.0 and comparison.parts["not_sampled"]["delta"] == 100.0


def test_interval_and_lower_bound_are_the_percentiles_of_the_valid_resamples():
    data = pair_data(9, prob_first=0.8, prob_second=0.6)
    sample = inference.bootstrap_differences(data, 50, "S4-avg", "P-REAP", n_boot=500, seed=0)
    comparison = inference.compare(data, 50, "S4-avg", "P-REAP", n_boot=500)
    valid = sample.delta[sample.valid]
    assert comparison.ci95 == pytest.approx((np.percentile(valid, 2.5), np.percentile(valid, 97.5)))
    assert comparison.lower_bound_95 == pytest.approx(np.percentile(valid, 5.0))
    assert comparison.ci95[0] < comparison.lower_bound_95 < comparison.delta < comparison.ci95[1]


def test_the_statistic_is_the_mean_over_builds_of_the_primary_difference():
    data = pair_data(10, prob_first=0.8, prob_second=0.6)
    comparison = inference.compare(data, 50, "S4-avg", "P-REAP", n_boot=50)
    by_build = measures.primary_per_build(data, "S4-avg", 50) - measures.primary_per_build(data, "P-REAP", 50)
    assert comparison.delta == pytest.approx(by_build.mean())
    assert comparison.by_build == pytest.approx(by_build.tolist())
    assert comparison.range == (by_build.min(), by_build.max())


def test_family_and_part_intervals_use_the_same_resamples():
    data = pair_data(11, prob_first=0.8, prob_second=0.6)
    comparison = inference.compare(data, 50, "S4-avg", "P-REAP", n_boot=300)
    sample = inference.bootstrap_differences(data, 50, "S4-avg", "P-REAP", n_boot=300, seed=0)
    v = sample.valid
    assert comparison.parts["not_sampled"]["ci95"] == pytest.approx(
        tuple(np.percentile(sample.kept_delta["summary"][v], [2.5, 97.5]))
    )
    sampled = (sample.kept_delta["math"] + sample.kept_delta["code"]) / 2
    assert comparison.parts["sampled"]["ci95"] == pytest.approx(tuple(np.percentile(sampled[v], [2.5, 97.5])))
    assert set(comparison.families) == set(PRIMARY_FAMILIES)
    assert (
        sample.kept_delta["summary"][v] + sample.kept_delta["math"][v] + sample.kept_delta["code"][v]
    ) / 3 == pytest.approx(sample.delta[v])


def test_secondary_families_get_per_family_rows_without_entering_the_primary_measure():
    sizes = {**SIZES, "short_qa": 40, "classification": 30}
    data = pair_data(12, prob_first=0.8, prob_second=0.6, sizes=sizes)
    comparison = inference.compare(data, 50, "S4-avg", "P-REAP", n_boot=100)
    assert set(comparison.families) == set(FAMILIES)
    reduced = role_data({key: {f: arrays[f] for f in PRIMARY_FAMILIES} for key, arrays in data.scores.items()})
    again = inference.compare(reduced, 50, "S4-avg", "P-REAP", n_boot=100)
    # the first three families get the same resamples in both runs, so the primary interval does not move
    assert comparison.ci95 == pytest.approx(again.ci95) and comparison.delta == pytest.approx(again.delta)
    assert comparison.lower_bound_95 == pytest.approx(again.lower_bound_95)


# ---- a Full score of zero in a resample -----------------------------------------------------------------------


def test_a_full_score_of_zero_in_a_resample_is_counted_not_crashed_and_excluded():
    # Full scores 1 of 5 summary items: a resample of five items misses it with probability (4/5)^5 = 0.328.
    full = {
        "summary": np.array([1, 0, 0, 0, 0], np.uint8),
        "math": np.array([1] * 5, np.uint8),
        "code": np.array([1] * 5, np.uint8),
    }
    x = {f: ones(2, 5) for f in PRIMARY_FAMILIES}
    y = {f: ones(2, 5) for f in PRIMARY_FAMILIES}
    y["summary"][:, 0] = 0
    data = two_arm_data(x, y, full)
    comparison = inference.compare(data, 50, "X", "Y", n_boot=2000)
    assert comparison.n_boot == 2000
    assert comparison.n_full_zero + comparison.n_boot_used == 2000
    assert comparison.n_full_zero / 2000 == pytest.approx(0.8**5, abs=0.04)
    assert np.isfinite(comparison.ci95).all() and np.isfinite(comparison.lower_bound_95)
    sample = inference.bootstrap_differences(data, 50, "X", "Y", n_boot=2000, seed=0)
    assert not sample.valid.all() and int((~sample.valid).sum()) == comparison.n_full_zero
    assert np.isfinite(sample.delta[sample.valid]).all()


def test_a_full_score_of_zero_on_the_original_items_is_an_error():
    full = {f: np.zeros(5, np.uint8) for f in PRIMARY_FAMILIES}
    x = {f: ones(2, 5) for f in PRIMARY_FAMILIES}
    with pytest.raises(ValueError, match="Full score of zero"):
        inference.compare(two_arm_data(x, x, full), 50, "X", "Y", n_boot=10)


def test_no_usable_resample_is_an_error(monkeypatch):
    data = pair_data(13)
    real = inference.bootstrap_differences(data, 50, "S4-avg", "P-REAP", n_boot=20, seed=0)
    monkeypatch.setattr(
        inference,
        "bootstrap_differences",
        lambda *a, **k: inference.BootstrapSample(
            delta=real.delta, valid=np.zeros(20, dtype=bool), kept_delta=real.kept_delta, score_delta=real.score_delta
        ),
    )
    with pytest.raises(ValueError, match="no usable resample"):
        inference.compare(data, 50, "S4-avg", "P-REAP", n_boot=20)


# ---- draws: described, not tested ---------------------------------------------------------------------------------


def test_draws_are_described_by_values_range_and_the_count_ahead():
    values = [1.0, -2.0, 3.0, 0.0, 4.0]
    description = inference.describe_draws(values)
    assert description == {"values": values, "min": -2.0, "max": 4.0, "n_ahead": 3, "n_tied": 1, "n_behind": 1}


def test_a_tie_is_not_ahead():
    assert inference.describe_draws([0.0] * 5)["n_ahead"] == 0
    assert inference.describe_draws([1e-12, 0.0, 0.0, 0.0, 0.0])["n_ahead"] == 0  # float noise is a tie
    assert inference.describe_draws([1e-6, 0.0, 0.0, 0.0, 0.0])["n_ahead"] == 1


def test_comparisons_need_the_same_number_of_builds_and_both_arms():
    data = role_data(
        {
            ("Full", 0): {f: np.ones(5, np.uint8) for f in PRIMARY_FAMILIES},
            ("X", 50): {f: ones(5, 5) for f in PRIMARY_FAMILIES},
            ("Y", 50): {f: ones(1, 5) for f in PRIMARY_FAMILIES},
        }
    )
    with pytest.raises(ValueError, match="builds"):
        inference.compare(data, 50, "X", "Y", n_boot=10)
    with pytest.raises(KeyError, match="Z"):
        inference.compare(data, 50, "X", "Z", n_boot=10)


def test_compare_needs_summary_math_and_code():
    data = role_data(
        {
            ("Full", 0): {"summary": np.ones(5, np.uint8), "math": np.ones(5, np.uint8)},
            ("X", 50): {"summary": ones(5, 5), "math": ones(5, 5)},
            ("Y", 50): {"summary": ones(5, 5), "math": ones(5, 5)},
        }
    )
    with pytest.raises(ValueError, match="summary, math and code"):
        inference.compare(data, 50, "X", "Y", n_boot=10)


# ---- permutation test ---------------------------------------------------------------------------------------------


def swapped_reference_p(data, first, second, rate, n_perm, seed):
    """Slow oracle: swap the two arms' outputs item by item, the same way in all builds, never touching Full."""
    sizes = tuple(data.n_items(f) for f in PRIMARY_FAMILIES)
    signs = inference.sign_matrices(sizes, n_perm, seed)

    def statistic(x, y):
        rd = role_data({("Full", 0): {f: data.full(f) for f in PRIMARY_FAMILIES}, ("X", rate): x, ("Y", rate): y})
        return float(np.mean(measures.primary_per_build(rd, "X", rate) - measures.primary_per_build(rd, "Y", rate)))

    x0 = {f: data.arm(first, rate)[f] for f in PRIMARY_FAMILIES}
    y0 = {f: data.arm(second, rate)[f] for f in PRIMARY_FAMILIES}
    observed = statistic(x0, y0)
    at_least = 0
    for p in range(n_perm):
        x, y = {}, {}
        for k, f in enumerate(PRIMARY_FAMILIES):
            swap = signs[k][p] < 0  # (items,), True: swap this item in every build
            x[f] = np.where(swap[None, :], y0[f], x0[f])
            y[f] = np.where(swap[None, :], x0[f], y0[f])
        if statistic(x, y) >= observed - 1e-9:
            at_least += 1
    return observed, (1 + at_least) / (1 + n_perm), at_least


def test_permutation_test_equals_the_slow_swap_and_recompute_reference():
    data = pair_data(21, prob_first=0.75, prob_second=0.65, sizes={"summary": 14, "math": 22, "code": 17}, builds=4)
    result = inference.permutation_test(data, 50, "S4-avg", "P-REAP", n_perm=150, seed=0)
    observed, p_value, at_least = swapped_reference_p(data, "S4-avg", "P-REAP", 50, 150, 0)
    assert result.statistic == pytest.approx(observed, abs=1e-9)
    assert result.n_at_least == at_least
    assert result.p_value == pytest.approx(p_value)
    assert result.n_perm == 150


def test_permutation_reference_agreement_over_several_datasets():
    for seed in range(5):
        data = pair_data(
            30 + seed,
            prob_first=0.7 + 0.02 * seed,
            prob_second=0.7,
            sizes={"summary": 9, "math": 11, "code": 8},
            builds=5,
        )
        result = inference.permutation_test(data, 50, "S4-avg", "P-REAP", n_perm=80, seed=0)
        _, p_value, _ = swapped_reference_p(data, "S4-avg", "P-REAP", 50, 80, 0)
        assert result.p_value == pytest.approx(p_value)


def test_p_value_has_the_observed_arrangement_counted_once():
    full = {f: np.ones(10, np.uint8) for f in PRIMARY_FAMILIES}
    same = {f: ones(5, 10) for f in PRIMARY_FAMILIES}
    result = inference.permutation_test(two_arm_data(same, same, full), 50, "X", "Y", n_perm=99, seed=0)
    assert result.p_value == 1.0 and result.n_at_least == 99  # identical arms: every permutation is as extreme
    zeros = {f: np.zeros((5, 10), np.uint8) for f in PRIMARY_FAMILIES}
    strong = inference.permutation_test(two_arm_data(same, zeros, full), 50, "X", "Y", n_perm=99, seed=0)
    assert strong.p_value == pytest.approx(1 / 100) and strong.n_at_least == 0


def test_the_test_is_one_sided_in_the_direction_of_the_first_arm():
    data = pair_data(22, prob_first=0.85, prob_second=0.55)
    ahead = inference.permutation_test(data, 50, "S4-avg", "P-REAP", n_perm=1000, seed=0)
    behind = inference.permutation_test(data, 50, "P-REAP", "S4-avg", n_perm=1000, seed=0)
    assert ahead.p_value < 0.01
    assert behind.p_value > 0.99
    assert ahead.statistic == pytest.approx(-behind.statistic)


def test_a_large_effect_rejects():
    strong = pair_data(23, prob_first=0.85, prob_second=0.6)
    assert inference.permutation_test(strong, 50, "S4-avg", "P-REAP", n_perm=2000, seed=0).p_value < 0.001


def test_permutation_is_deterministic_and_the_seed_matters():
    data = pair_data(24, prob_first=0.7, prob_second=0.7)
    a = inference.permutation_test(data, 50, "S4-avg", "P-REAP", n_perm=500, seed=0)
    b = inference.permutation_test(data, 50, "S4-avg", "P-REAP", n_perm=500, seed=0)
    c = inference.permutation_test(data, 50, "S4-avg", "P-REAP", n_perm=500, seed=1)
    assert a == b
    assert a.statistic == c.statistic and a.n_at_least != c.n_at_least


def test_p_values_are_close_to_uniform_under_the_null():
    """Arms drawn from one distribution with a shared item difficulty: P(p <= q) stays at or under q."""
    n = 400
    p_values = np.array(
        [
            inference.permutation_test(
                pair_data(1000 + s, sizes={"summary": 30, "math": 60, "code": 40}),
                50,
                "S4-avg",
                "P-REAP",
                n_perm=400,
                seed=0,
            ).p_value
            for s in range(n)
        ]
    )
    for q in (0.05, 0.25, 0.5, 0.75):
        rate = float((p_values <= q).mean())
        sd = np.sqrt(q * (1 - q) / n)
        assert rate <= q + 3 * sd, (q, rate)  # valid: never above the level
        assert rate >= q - 5 * sd, (q, rate)  # and not wildly conservative
    assert 0.35 < p_values.mean() < 0.65


def test_permutation_swaps_never_touch_full():
    """Full scores 100 on every item: whatever the swaps, the statistic is a function of the arms alone."""
    full_all = {f: np.ones(20, np.uint8) for f in PRIMARY_FAMILIES}
    rng = np.random.default_rng(0)
    x = {f: rng.integers(0, 2, (5, 20)).astype(np.uint8) for f in PRIMARY_FAMILIES}
    y = {f: rng.integers(0, 2, (5, 20)).astype(np.uint8) for f in PRIMARY_FAMILIES}
    data = two_arm_data(x, y, full_all)
    result = inference.permutation_test(data, 50, "X", "Y", n_perm=200, seed=0)
    assert result.statistic == pytest.approx(reference_primary(x, y, full_all))
    # the weights of the three families depend on Full: change Full of one family, the statistic follows it
    half = {**full_all, "math": np.array([1, 0] * 10, np.uint8)}
    result_half = inference.permutation_test(two_arm_data(x, y, half), 50, "X", "Y", n_perm=200, seed=0)
    assert result_half.statistic == pytest.approx(reference_primary(x, y, half))
    assert result_half.statistic != pytest.approx(result.statistic)


# ---- one arm -------------------------------------------------------------------------------------


def test_arm_intervals_cover_every_family_and_the_primary_measure():
    data = pair_data(40, sizes={**SIZES, "short_qa": 30, "classification": 20})
    result = inference.arm_intervals(data, "S4-avg", 50, n_boot=300, seed=0)
    assert set(result["families"]) == set(FAMILIES)
    score = result["families"]["math"]
    assert score["score_ci95"][0] <= score["score"] <= score["score_ci95"][1]
    assert result["primary"]["ci95"][0] <= result["primary"]["value"] <= result["primary"]["ci95"][1]
    assert result["primary"]["value"] == pytest.approx(measures.primary_measure(data, "S4-avg", 50))
    assert len(result["primary"]["by_build"]) == 5
    assert result["n_full_zero"] == 0


def test_bootstrap_interval_covers_the_true_difference_about_95_percent_of_the_time():
    """True difference 0 (same distribution): the 95% interval holds 0 in at least 88% of 150 simulated studies."""
    covered = 0
    n = 150
    for s in range(n):
        data = pair_data(5000 + s, sizes={"summary": 60, "math": 100, "code": 80})
        c = inference.compare(data, 50, "S4-avg", "P-REAP", n_boot=200)
        covered += c.ci95[0] <= 0.0 <= c.ci95[1]
    assert covered / n >= 0.88


def test_sign_matrices_of_different_families_and_items_are_independent():
    first, second = inference.sign_matrices((50, 50), 4000, seed=0)
    assert abs(np.corrcoef(first[:, 0], second[:, 0])[0, 1]) < 0.1  # one stream, not one copy of it per family
    assert abs(np.corrcoef(first[:, 0], first[:, 1])[0, 1]) < 0.1
    assert abs(first.mean()) < 0.02  # swaps and keeps are equally likely
