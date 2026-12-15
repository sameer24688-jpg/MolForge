"""G4.4 / G-I2 — committing live filters reproduces the visible rows.

The invariant under test: for any stack of filter specs, the AND of the live
masks (computed by the shared ``view_filters`` functions) selects exactly the
rows that the committed ``filter_*`` ops keep. Disabled and empty filters are
modelled as "not present" (the panel only commits active filters).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rdkitai.engine import REGISTRY
from rdkitai.engine.dataset import Dataset
from rdkitai.engine.view_filters import (
    FilterSpec,
    category_mask,
    keys_mask,
    numeric_range_mask,
    similarity_mask,
    substructure_mask,
    text_mask,
)

_SMILES = [
    "CCO",
    "CC(=O)O",
    "c1ccncc1",
    "c1ccccc1O",
    "CCN",
    "CCCC",
    "CN",
    "c1ccccc1",
]

_MW = ["46.07", "60.05", "79.10", "94.11", "45.08", "58.12", None, "78.11"]
_GROUP = ["alcohol", "acid", "base", "alcohol", "amine", "alkane", None, "aromatic"]
_NAME = ["ethanol", "acetic", "pyridine", "phenol", "ethylamine", "butane", None, "benzene"]


def _dataset() -> Dataset:
    return Dataset(
        pd.DataFrame(
            {"SMILES": _SMILES, "MW": _MW, "Group": _GROUP, "Name": _NAME}
        ),
        smiles_col="SMILES",
    )


def _mask_for(spec: FilterSpec, ds: Dataset) -> np.ndarray:
    kind = spec.kind
    params = spec.params
    invert = spec.invert
    if kind == "numeric_range":
        return numeric_range_mask(
            ds.column(spec.column),
            params.get("min"),
            params.get("max"),
            invert=invert,
            keep_missing=params.get("keep_missing", False),
        )
    if kind == "category":
        return category_mask(ds.column(spec.column), set(params["values"]), invert=invert)
    if kind == "text":
        return text_mask(
            ds.column(spec.column),
            params["pattern"],
            mode=params.get("mode", "contains"),
            case=params.get("case", False),
            invert=invert,
        )
    if kind == "keys":
        return keys_mask(ds.column(spec.column), set(params["values"]))
    if kind == "substructure":
        return substructure_mask(ds.smiles_list(), params["smarts"], invert=invert)
    if kind == "similarity":
        return similarity_mask(
            ds.smiles_list(),
            params["query"],
            params["threshold"],
            {"preset": "ECFP4-2048"},
            invert=invert,
        )
    raise AssertionError(f"unknown filter kind {kind!r}")


def _apply_commit(ds: Dataset, specs: list[FilterSpec]) -> Dataset:
    out = ds.copy()
    for spec in specs:
        op, params = spec.to_op()
        REGISTRY.execute(op, out, params, atomic=False)
    return out


@st.composite
def _numeric_spec(draw):
    lo = draw(st.one_of(st.none(), st.floats(40, 90)))
    hi = draw(st.one_of(st.none(), st.floats(40, 90)))
    if lo is None and hi is None:
        # A committed numeric filter needs at least one bound; the panel's
        # slider always supplies both (it fills the column's data range).
        lo = draw(st.floats(40, 90))
    if lo is not None and hi is not None and lo > hi:
        lo, hi = hi, lo
    keep_missing = draw(st.booleans())
    return FilterSpec(
        "numeric_range", "MW", {"min": lo, "max": hi, "keep_missing": keep_missing},
        invert=draw(st.booleans()),
    )


@st.composite
def _category_spec(draw):
    values = draw(
        st.lists(st.sampled_from(["alcohol", "acid", "base", "amine", "alkane", "aromatic"]),
                 min_size=1, max_size=3, unique=True)
    )
    return FilterSpec("category", "Group", {"values": values}, invert=draw(st.booleans()))


@st.composite
def _text_spec(draw):
    pattern = draw(st.sampled_from(["eth", "a", "e$", "P", "x"]))
    mode = draw(st.sampled_from(["contains", "exact", "regex"]))
    return FilterSpec(
        "text", "Name", {"pattern": pattern, "mode": mode, "case": draw(st.booleans())},
        invert=draw(st.booleans()),
    )


@st.composite
def _keys_spec(draw):
    values = draw(
        st.lists(st.sampled_from(["ethanol", "acetic", "pyridine", "phenol"]),
                 min_size=1, max_size=2, unique=True)
    )
    return FilterSpec("keys", "Name", {"values": values})


@st.composite
def _substructure_spec(draw):
    smarts = draw(st.sampled_from(["c1ccccc1", "[OX2H]", "C=O", "N"]))
    return FilterSpec("substructure", None, {"smarts": smarts})


@st.composite
def _similarity_spec(draw):
    query = draw(st.sampled_from(["CCO", "c1ccccc1", "CC(=O)O"]))
    threshold = draw(st.floats(0.3, 1.0))
    return FilterSpec("similarity", None, {"query": query, "threshold": threshold})


@st.composite
def _filter_stack(draw):
    makers = [
        _numeric_spec,
        _category_spec,
        _text_spec,
        _keys_spec,
        _substructure_spec,
        _similarity_spec,
    ]
    chosen = draw(
        st.lists(
            st.sampled_from(range(len(makers))),
            min_size=1,
            max_size=4,
            unique=True,
        )
    )
    return [draw(makers[index]()) for index in chosen]


@given(specs=_filter_stack())
@settings(max_examples=60, deadline=None)
def test_committed_filters_reproduce_the_visible_mask(specs):
    ds = _dataset()
    combined = np.ones(len(ds), dtype=bool)
    for spec in specs:
        combined &= _mask_for(spec, ds)

    committed = _apply_commit(ds, specs)
    expected = [ds.smiles_list()[i] for i in np.flatnonzero(combined)]
    assert committed.smiles_list() == expected


def test_committed_ops_match_a_hand_built_example():
    ds = _dataset()
    specs = [
        FilterSpec("numeric_range", "MW", {"min": 40, "max": 80}),
        FilterSpec("category", "Group", {"values": ["alcohol", "acid"]}),
        FilterSpec("substructure", None, {"smarts": "C=O"}),
    ]
    combined = np.ones(len(ds), dtype=bool)
    for spec in specs:
        combined &= _mask_for(spec, ds)
    committed = _apply_commit(ds, specs)
    assert committed.smiles_list() == [ds.smiles_list()[i] for i in np.flatnonzero(combined)]
    # Three committed steps must all be recorded.
    assert len(committed.history) == 3


def test_inverted_structure_filter_fails_closed():
    from rdkitai.engine.view_filters import FilterSpecError

    with pytest.raises(FilterSpecError):
        FilterSpec("substructure", None, {"smarts": "c1ccccc1"}, invert=True).to_op()
    with pytest.raises(FilterSpecError):
        FilterSpec("keys", "Name", {"values": ["ethanol"]}, invert=True).to_op()
