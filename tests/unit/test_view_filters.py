"""G4.1 — shared filter mask functions (plan-gui)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from rdkitai.engine.view_filters import (
    FilterSpec,
    FilterSpecError,
    category_mask,
    keys_mask,
    numeric_range_mask,
    similarity_mask,
    substructure_mask,
    text_mask,
)


@st.composite
def _random_values(draw):
    """Random scalar-ish values including None, NaN, numbers and strings."""
    return draw(
        st.lists(
            st.one_of(
                st.none(),
                st.floats(allow_nan=True, allow_infinity=False),
                st.integers(-5, 5),
                st.text(alphabet="abc", max_size=3),
            ),
            min_size=0,
            max_size=20,
        )
    )


# ---------------------------------------------------------------------------
# numeric_range_mask
# ---------------------------------------------------------------------------
@given(values=st.lists(st.floats(allow_nan=True, allow_infinity=False), min_size=0, max_size=25))
@settings(max_examples=100, deadline=None)
def test_numeric_range_mask_matches_reference(values):
    lo, hi = -1.0, 1.0
    mask = numeric_range_mask(values, lo, hi)
    series = pd.to_numeric(pd.Series(values), errors="coerce")
    expected = (series >= lo) & (series <= hi)
    assert mask.tolist() == expected.astype(bool).tolist()


@given(values=st.lists(st.floats(allow_nan=True), min_size=1, max_size=20))
@settings(max_examples=50, deadline=None)
def test_numeric_range_invert_and_missing_are_orthogonal(values):
    lo, hi = 0.0, 1.0
    series = pd.to_numeric(pd.Series(values), errors="coerce")
    in_range = (series >= lo) & (series <= hi)

    normal = numeric_range_mask(values, lo, hi)
    assert normal.tolist() == in_range.astype(bool).tolist()

    inverted = numeric_range_mask(values, lo, hi, invert=True)
    expected_inverted = (~in_range) & series.notna()
    assert inverted.tolist() == expected_inverted.astype(bool).tolist()

    keep = numeric_range_mask(values, lo, hi, keep_missing=True)
    expected_keep = in_range | series.isna()
    assert keep.tolist() == expected_keep.astype(bool).tolist()

    # Invert never changes the missing-value policy.
    both = numeric_range_mask(values, lo, hi, invert=True, keep_missing=True)
    expected_both = (~in_range) | series.isna()
    assert both.tolist() == expected_both.astype(bool).tolist()


# ---------------------------------------------------------------------------
# category_mask / keys_mask
# ---------------------------------------------------------------------------
@given(values=_random_values(), allowed=st.sets(st.integers(-5, 5), max_size=6))
@settings(max_examples=50, deadline=None)
def test_category_mask_matches_set_membership(values, allowed):
    mask = category_mask(values, allowed)
    expected = [v in allowed for v in values]
    assert mask.tolist() == expected


def test_category_mask_invert_keeps_missing():
    values = ["a", "b", None, np.nan, "c"]
    mask = category_mask(values, {"a"}, invert=True)
    # "a" is in the set -> removed; missing values are not in the set -> kept.
    assert mask.tolist() == [False, True, True, True, True]


def test_keys_mask():
    values = [1, 2, 3, None, 2]
    assert keys_mask(values, {2, 3}).tolist() == [False, True, True, False, True]


# ---------------------------------------------------------------------------
# text_mask
# ---------------------------------------------------------------------------
@given(values=st.lists(st.text(alphabet="abcABC", max_size=6), min_size=0, max_size=20))
@settings(max_examples=50, deadline=None)
def test_text_contains_is_case_insensitive_by_default(values):
    mask = text_mask(values, "ab", mode="contains")
    expected = ["ab" in str(v).lower() for v in values]
    assert mask.tolist() == expected


def test_text_exact_and_case():
    values = ["Foo", "foo", "FOO", None]
    assert text_mask(values, "foo", mode="exact").tolist() == [True, True, True, False]
    assert text_mask(values, "foo", mode="exact", case=True).tolist() == [
        False,
        True,
        False,
        False,
    ]


def test_text_regex_and_invalid_pattern():
    values = ["a1", "b2", "a3", None]
    assert text_mask(values, r"^a\d$", mode="regex").tolist() == [
        True,
        False,
        True,
        False,
    ]
    try:
        text_mask(values, "(", mode="regex")
    except FilterSpecError:
        pass
    else:
        raise AssertionError("invalid regex must raise FilterSpecError")


def test_text_invert_keeps_missing():
    values = ["alpha", None, "beta"]
    assert text_mask(values, "alpha", mode="exact", invert=True).tolist() == [
        False,
        True,
        True,
    ]


# ---------------------------------------------------------------------------
# substructure / similarity
# ---------------------------------------------------------------------------
def test_substructure_mask_and_invert():
    smiles = ["c1ccccc1", "CCO", "not_a_smiles", None]
    assert substructure_mask(smiles, "c1ccccc1").tolist() == [True, False, False, False]
    assert substructure_mask(smiles, "c1ccccc1", invert=True).tolist() == [
        False,
        True,
        True,
        True,
    ]


def test_invalid_smarts_raises():
    try:
        substructure_mask(["CCO"], "not[valid")
    except FilterSpecError:
        pass
    else:
        raise AssertionError("invalid SMARTS must raise FilterSpecError")


def test_similarity_mask_threshold_and_identity():
    smiles = ["CCO", "CCO", "CCN", "c1ccccc1"]
    spec = {"preset": "ECFP4-2048"}
    mask = similarity_mask(smiles, "CCO", 1.0, spec)
    assert mask.tolist() == [True, True, False, False]
    # Unparseable rows are always below the threshold.
    mixed = similarity_mask(smiles + ["not_a_smiles"], "CCO", 0.0, spec)
    assert mixed.tolist() == [True, True, True, True, False]


# ---------------------------------------------------------------------------
# FilterSpec.to_op
# ---------------------------------------------------------------------------
def test_filter_spec_to_op_mapping():
    assert FilterSpec("numeric_range", "MW", {"min": 0, "max": 500}).to_op() == (
        "filter_numeric_range",
        {"column": "MW", "min": 0, "max": 500},
    )
    assert FilterSpec("numeric_range", "MW", {"min": 0}, invert=True).to_op() == (
        "filter_numeric_range",
        {"column": "MW", "min": 0, "invert": True},
    )
    assert FilterSpec("category", "Group", {"values": ["a"]}, invert=True).to_op() == (
        "filter_category",
        {"column": "Group", "values": ["a"], "invert": True},
    )
    assert FilterSpec("text", "Name", {"pattern": "x", "mode": "contains"}).to_op() == (
        "filter_text",
        {"column": "Name", "pattern": "x", "mode": "contains"},
    )
    assert FilterSpec("keys", "ID", {"values": [1, 2]}).to_op() == (
        "filter_keys",
        {"column": "ID", "values": [1, 2]},
    )
    assert FilterSpec("substructure", None, {"smarts": "c1ccccc1"}).to_op() == (
        "filter_substructure",
        {"smarts": "c1ccccc1"},
    )
    assert FilterSpec("similarity", None, {"query": "CCO", "threshold": 0.7}).to_op() == (
        "filter_similarity",
        {"query": "CCO", "threshold": 0.7},
    )


def test_filter_spec_to_op_fails_closed():
    for kind, column, params in (
        ("substructure", None, {"smarts": "c1ccccc1"}),
        ("similarity", None, {"query": "CCO"}),
        ("keys", "ID", {"values": [1]}),
    ):
        try:
            FilterSpec(kind, column, params, invert=True).to_op()
        except FilterSpecError:
            continue
        raise AssertionError(f"{kind} with invert must fail closed")
    try:
        FilterSpec("category", None, {"values": ["a"]}).to_op()
    except FilterSpecError:
        pass
    else:
        raise AssertionError("category without a column must fail closed")
