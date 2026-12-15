"""ChemDraw I/O: native CDXML read/write, binary CDX via the Convertia bridge.

CDXML is read and written directly through RDKit. CDX (binary) requires
OpenBabel and is routed through the optional Convertia adapter.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path

from rdkitai.engine.dataset import Dataset
from rdkitai.engine.io_molecular import ParseFailure, ReadResult

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# OpenBabel detection (for .cdx support)
# ---------------------------------------------------------------------------
_OPENBABEL_AVAILABLE: bool | None = None


def _check_openbabel() -> bool:
    """Detect whether OpenBabel is importable."""
    global _OPENBABEL_AVAILABLE
    if _OPENBABEL_AVAILABLE is None:
        try:
            import openbabel  # noqa: F401

            _OPENBABEL_AVAILABLE = True
        except ImportError:
            _OPENBABEL_AVAILABLE = False
            logger.info("OpenBabel not available — .cdx support disabled")
    return _OPENBABEL_AVAILABLE


# ---------------------------------------------------------------------------
# Read CDXML (native RDKit)
# ---------------------------------------------------------------------------
def read_cdxml(path: str | Path) -> ReadResult:
    """Read a CDXML file with RDKit's native CDXML parser."""
    path = Path(path)
    import pandas as pd
    from rdkit import Chem

    smiles_list: list[str] = []
    failures: list[ParseFailure] = []
    n_attempted = 0

    try:
        parsed = list(Chem.MolsFromCDXMLFile(str(path)))
    except Exception as e:  # noqa: BLE001 — report every failure, never raise
        return ReadResult(
            dataset=Dataset(pd.DataFrame()),
            failures=[ParseFailure(line=0, reason=f"CDXML parse error: {e}")],
            n_attempted=0,
        )

    for idx, mol in enumerate(parsed, start=1):
        n_attempted = idx
        if mol is None:
            failures.append(ParseFailure(line=idx, reason="CDXML fragment parse failed"))
            continue
        try:
            smi = Chem.MolToSmiles(mol, canonical=True)
        except Exception:  # noqa: BLE001
            failures.append(ParseFailure(line=idx, reason="MolToSmiles failed"))
            continue
        smiles_list.append(smi)

    if not smiles_list:
        return ReadResult(
            dataset=Dataset(pd.DataFrame()),
            failures=failures or [ParseFailure(line=0, reason="CDXML produced no data")],
            n_attempted=n_attempted,
        )

    ds = Dataset(pd.DataFrame({"SMILES": smiles_list}), smiles_col="SMILES")
    ds.set_provenance(source=str(path), format="CDXML")
    return ReadResult(dataset=ds, failures=failures, n_attempted=n_attempted)


# ---------------------------------------------------------------------------
# Write CDXML (native RDKit)
# ---------------------------------------------------------------------------
def write_cdxml(dataset: Dataset, path: str | Path) -> int:
    """Write a dataset to CDXML with RDKit's native CDXML writer.

    Multiple molecules are merged into one CDXML document (one ``<fragment>``
    per molecule inside a single ``<page>``).
    """
    path = Path(path)
    from rdkit import Chem

    mols = [m for m in dataset.mols if m is not None]
    tmp = path.with_suffix(path.suffix + ".tmp")
    written = 0
    try:
        if len(mols) == 1:
            tmp.write_text(Chem.MolToCDXMLBlock(mols[0]), encoding="utf-8")
        elif len(mols) > 1:
            docs = [ET.fromstring(Chem.MolToCDXMLBlock(m)) for m in mols]
            root = docs[0]
            page = root.find("page")
            for doc in docs[1:]:
                for frag in doc.findall("page/fragment"):
                    page.append(frag)
            ET.ElementTree(root).write(str(tmp), encoding="utf-8", xml_declaration=True)
        else:
            tmp.write_text("", encoding="utf-8")
        written = len(mols)
        tmp.replace(path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return written


# ---------------------------------------------------------------------------
# Read CDX (binary — requires OpenBabel + Convertia)
# ---------------------------------------------------------------------------
def read_cdx(path: str | Path) -> ReadResult:
    """Read a binary CDX file.

    Requires OpenBabel. If unavailable, returns a clear error. If OpenBabel is
    present but the Convertia bridge is missing, raises ``RuntimeError`` naming
    the fix.
    """
    path = Path(path)

    if not _check_openbabel():
        import pandas as pd

        return ReadResult(
            dataset=Dataset(pd.DataFrame()),
            failures=[
                ParseFailure(
                    line=0,
                    reason=(
                        "CDX (binary) requires OpenBabel which is not installed. "
                        "Install openbabel or convert to CDXML externally."
                    ),
                )
            ],
            n_attempted=0,
        )

    from rdkitai.core.paths import require_convertia

    require_convertia()  # raises RuntimeError naming the fix if Convertia is missing
    from sdf_csv_converter.cdx_parser import parse_cdx_or_cdxml

    rows: list[dict] = []
    try:
        for struct in parse_cdx_or_cdxml(str(path)):
            row = {"SMILES": struct.smiles or ""}
            if struct.compound_id:
                row["CompoundID"] = struct.compound_id
            if struct.fragment_id:
                row["FragmentID"] = struct.fragment_id
            rows.append(row)
    except Exception as e:  # noqa: BLE001
        import pandas as pd

        return ReadResult(
            dataset=Dataset(pd.DataFrame()),
            failures=[ParseFailure(line=0, reason=f"CDX parse error: {e}")],
            n_attempted=0,
        )

    import pandas as pd

    if not rows:
        return ReadResult(
            dataset=Dataset(pd.DataFrame()),
            failures=[ParseFailure(line=0, reason="CDX produced no data")],
            n_attempted=0,
        )
    df = pd.DataFrame(rows)
    ds = Dataset(df, smiles_col="SMILES")
    ds.set_provenance(source=str(path), format="CDX")
    return ReadResult(dataset=ds, n_attempted=len(df))
