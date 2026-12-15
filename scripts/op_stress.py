"""Crash-hunting harness: every registered op against hostile datasets.

Not a pytest module: it is a standalone sweep used during review to find
operations that raise something other than a clean ``ValueError`` /
``ParamValidationError``, or that leave the caller's dataset mutated after a
failure (I14).

Usage::

    .venv\\Scripts\\python.exe scripts/op_stress.py
"""

from __future__ import annotations

import faulthandler
import sys
import traceback
from typing import Any

import pandas as pd

faulthandler.enable()

from rdkitai.engine.dataset import Dataset  # noqa: E402
from rdkitai.engine.registry import REGISTRY, ParamValidationError  # noqa: E402

#: Exceptions an op is allowed to raise for bad input: they reach the UI as a
#: message box, not a traceback.
CLEAN = (ValueError, KeyError, NotImplementedError)

NASTY_SMILES: list[str] = [
    "CCO",
    "c1ccccc1C(=O)N[C@@H](C)C(=O)O",
    "",  # empty
    "not-a-smiles",
    "[Na+].[Cl-]",
    "C" * 400,  # long chain
    "C1CC1" * 60,  # many rings
    "[CH2]",  # radical
    "[U]",  # exotic element
    "C/C=C/C=C\\C",
    "c1ccc2c(c1)ccc1c2ccc2c1ccc1c2cccc1",  # fused aromatics
    None,  # missing value
    "O=S(=O)([O-])[O-].[Mg+2]",
    "CC(C)(C)OC(=O)N1CCN(CC1)c1ccccc1",
]


def _store_backed(frame: pd.DataFrame) -> Dataset:
    """An out-of-core dataset with tiny chunks so every chunk boundary is hit."""
    from rdkitai.engine.store import ChunkStore

    return Dataset.from_store(ChunkStore.from_frame(frame, chunk_rows=3))


def make_datasets() -> dict[str, Dataset]:
    """Datasets that an op must survive: empty, single, nasty, odd columns."""
    out: dict[str, Dataset] = {}
    out["nasty"] = Dataset(
        pd.DataFrame(
            {
                "SMILES": NASTY_SMILES,
                "Name": [f"cmpd {i}" for i in range(len(NASTY_SMILES))],
                "MW": [None] * len(NASTY_SMILES),
            }
        )
    )
    out["empty"] = Dataset(pd.DataFrame({"SMILES": [], "Name": []}))
    out["single"] = Dataset(pd.DataFrame({"SMILES": ["CCO"], "Name": ["ethanol"]}))
    out["all_invalid"] = Dataset(
        pd.DataFrame({"SMILES": ["zzz", "???", ""], "Name": ["a", "b", "c"]})
    )
    out["out_of_core"] = _store_backed(
        pd.DataFrame(
            {
                "SMILES": NASTY_SMILES,
                "Name": [f"cmpd {i}" for i in range(len(NASTY_SMILES))],
            }
        )
    )
    out["weird_cols"] = Dataset(
        pd.DataFrame(
            {
                "SMILES": ["CCO", "c1ccccc1"],
                "Name": ["a", "b"],
                "MW": ["not a number", None],
                "Compound_Grade": ["Z", None],
                "Docking_Score": ["abc", None],
                "DockingWeight": ["x", None],
                "CNS_MPO": [None, "oops"],
                "BBB_Score": ["", None],
                "SA_Score": ["high", None],
                "Structural_Alerts": [None, 3],
            }
        )
    )
    return out


#: Required params (and a few interesting optional ones) per op.
PARAMS: dict[str, dict[str, Any]] = {
    "filter_similarity": {"query": "CCO", "threshold": 0.1},
    "similarity_search": {"query": "CCO"},
    "filter_substructure": {"smarts": "c1ccccc1"},
    "substructure_match": {"smarts": "c1ccccc1"},
    "mcs": {"query": "CCO"},
    "rgroup_decompose": {"core_smarts": "c1ccccc1"},
    "rename_column": {"old": "Name", "new": "Name2"},
    "drop_columns": {"columns": ["Name"]},
    "sort": {"columns": ["SMILES"]},
    "add_constant_column": {"column": "K", "value": 1},
    "diversity_pick": {"n": 3},
    "filter_numeric_range": {"column": "MW", "min": 0.0},
}

#: Extra hostile parameter sets run on the "nasty" dataset only.
BAD_PARAMS: dict[str, list[dict[str, Any]]] = {
    "filter_similarity": [{"query": "not-a-smiles"}, {"query": ""}],
    "similarity_search": [{"query": "???"}],
    "filter_substructure": [{"smarts": "c1ccccc1(("}, {"smarts": ""}],
    "substructure_match": [{"smarts": "[["}],
    "mcs": [{"query": "###"}],
    "rgroup_decompose": [{"core_smarts": "@@@"}],
    "rename_column": [{"old": "nope", "new": "x"}, {"old": "SMILES", "new": ""}],
    "drop_columns": [{"columns": ["SMILES"]}, {"columns": ["missing"]}],
    "sort": [{"columns": ["missing"]}],
    "filter_numeric_range": [{"column": "missing", "min": 1.0}],
    "compute_logd": [{"pH": 99.0}, {"pka_source": "column", "pka_column": "nope"}],
    "compute_scaffold_variant": [{"scaffold_type": "nonsense"}],
    "flag_structural_alerts": [{"rule_sets": ["nope"]}],
    "import_docking_scores": [{}, {"path": "no/such/file.csv"}],
    "dedupe": [{"key": "nonsense"}],
    "summarize_scaffold_series": [{"id_column": "missing"}],
    "cluster_butina": [{"cutoff": 0.0}, {"cutoff": 1.0}],
    "diversity_pick": [{"n": 10_000}, {"n": 1}],
}


def snapshot(ds: Dataset) -> tuple[int, tuple[str, ...], int]:
    return (len(ds), tuple(ds.columns), len(ds.history))


def run_case(name: str, ds_name: str, ds: Dataset, params: dict[str, Any]) -> str | None:
    """Run one op; return a problem description or ``None`` when acceptable."""
    before = snapshot(ds)
    try:
        REGISTRY.execute(name, ds, params)
    except ParamValidationError:
        pass
    except CLEAN as exc:
        if not str(exc).strip():
            return f"{name}[{ds_name}] {params}: empty message on {type(exc).__name__}"
    except BaseException as exc:  # noqa: BLE001 — that is the point of the sweep
        return (
            f"{name}[{ds_name}] {params}: {type(exc).__name__}: {exc}\n"
            + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)[-4:])
        )
    else:
        return None
    after = snapshot(ds)
    if after != before:
        return f"{name}[{ds_name}] {params}: dataset mutated after failure {before} -> {after}"
    return None


def main() -> int:
    problems: list[str] = []
    n = 0
    for op_name in REGISTRY.names():
        base = PARAMS.get(op_name, {})
        for ds_name, template in make_datasets().items():
            cases = [base]
            if ds_name == "nasty":
                cases = cases + [
                    {**base, **bad} for bad in BAD_PARAMS.get(op_name, [])
                ]
            for params in cases:
                ds = template._transaction_clone()
                n += 1
                problem = run_case(op_name, ds_name, ds, params)
                if problem:
                    problems.append(problem)
    print(f"ran {n} cases over {len(REGISTRY.names())} ops")
    for problem in problems:
        print("-" * 70)
        print(problem)
    print(f"\n{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
