"""G5.1 — cost estimates from the performance baseline."""

from __future__ import annotations

from rdkitai.engine.cost import estimate_seconds


def test_linear_estimate_for_a_descriptor():
    small = estimate_seconds("compute_mw", 1000)
    large = estimate_seconds("compute_mw", 100_000)
    assert small is not None and small > 0
    assert large > small


def test_more_jobs_reduces_the_estimate():
    one = estimate_seconds("compute_mw", 10_000, n_jobs=1)
    many = estimate_seconds("compute_mw", 10_000, n_jobs=4)
    assert one is not None and many is not None
    assert many <= one


def test_pairwise_ops_grow_faster_than_linear():
    small = estimate_seconds("cluster_butina", 1000)
    large = estimate_seconds("cluster_butina", 4000)
    assert small is not None and large is not None
    # Quadratic growth: quadrupling rows should more than quadruple the estimate.
    assert large > 4 * small


def test_docking_embed_is_more_expensive():
    plain = estimate_seconds("assess_docking_readiness", 1000)
    embed = estimate_seconds("assess_docking_readiness", 1000, params={"embed": True})
    assert plain is not None and embed is not None
    assert embed > plain


def test_unknown_op_has_no_estimate():
    assert estimate_seconds("filter_lipinski", 1000) is None
    assert estimate_seconds("not_an_op", 1000) is None


def test_zero_rows_cost_nothing():
    assert estimate_seconds("compute_mw", 0) == 0.0


def test_fingerprint_and_similarity_have_estimates():
    assert estimate_seconds("compute_fingerprint", 1000) is not None
    assert estimate_seconds("filter_similarity", 1000) is not None
