"""Screening scorecard — locally computable medchem scores and a compound grade.

Everything here is deterministic and offline: RDKit descriptors plus the
published rule tables below. There is deliberately **no** machine-learned
ADMET model, so a scorecard value can be recomputed from the structure alone,
on any machine, forever — the same guarantee the rest of the engine makes.

Score definitions
-----------------
``SA_Score``
    Ertl & Schuffenhauer synthetic accessibility (``J. Cheminform. 2009, 1, 8``),
    read from the copy RDKit ships in ``Contrib/SA_Score``. 1 = easy, 10 = hard.
``CNS_MPO``
    Wager et al. CNS-MPO desirability sum (``ACS Chem. Neurosci. 2010, 1, 435``),
    0-6, favourable at >= 4. Six desirabilities: cLogP, cLogD, MW, TPSA, HBD,
    and the most basic pKa (absent basic centre = fully desirable).
``BBB_Score``
    Gupta et al. BBB score (``J. Med. Chem. 2019, 62, 9824``), 0-6, favourable
    at >= 4. Piecewise/polynomial terms in aromatic ring count, heavy atoms,
    MW/H-bonding balance, TPSA and pKa.
``CNS_Profile``
    ``CNS+`` only when *both* thresholds pass, else ``CNS-``.
``ChemClass`` / ``DockingWeight``
    Ro5 / bRo5 / PROTAC / NP_like / Other, plus the docking confidence weight
    that class implies (a PROTAC pose means less than a Ro5 pose).
``Solubility_Class``
    Delaney ESOL tier derived from the closed-form ESOL equation.
``Compound_Grade`` / ``Grade_Rationale``
    A-D multi-criteria grade whose every penalty and gate is written out in
    :data:`GRADE_RULES` and reproduced verbatim in the rationale column.

All pKa values come from :mod:`rdkitai.engine.logd`, so logD and the CNS scores
can never disagree about where a molecule ionises.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

#: Wager 2010: MPO >= 4 is the CNS-favourable threshold.
CNS_MPO_THRESHOLD = 4.0
#: Gupta 2019: BBB score >= 4 suggests a CNS drug.
BBB_SCORE_THRESHOLD = 4.0
#: Ertl 2009: above this the route is usually not worth attempting.
SA_SCORE_HARD_THRESHOLD = 6.0
#: Delaney ESOL tiers, inclusive at the boundaries (-4 and -6).
SOLUBILITY_HIGH_MIN = -4.0
SOLUBILITY_MODERATE_MIN = -6.0

#: Chemical classes, most specific first (order is the classification precedence).
CHEM_CLASSES: tuple[str, ...] = ("PROTAC", "NP_like", "Ro5", "bRo5", "Other")
#: Docking confidence weight per class: how much a pose should move the ranking.
DOCKING_WEIGHTS: dict[str, float] = {
    "Ro5": 1.0,
    "bRo5": 0.8,
    "NP_like": 0.7,
    "Other": 0.5,
    "PROTAC": 0.4,
}

_MACROCYCLE_MIN_RING_SIZE = 12
#: sp3/stereo richness only means "natural product" in a molecule big enough
#: for the ratio to be informative; ethanol is sp3-rich but is not an NP.
_NP_MIN_HEAVY_ATOMS = 12
_NP_FSP3_MIN = 0.55
_NP_MIN_STEREO_CENTERS = 2
_PROTAC_MIN_MW = 700.0
_PROTAC_MIN_TPSA = 120.0
_PROTAC_MIN_RINGS = 3
_PROTAC_MIN_ROT_BONDS = 8

#: Grade letters, best first. The letter is the first character of the grade.
GRADE_ORDER: dict[str, int] = {"A": 0, "B": 1, "C": 2, "D": 3}
GRADE_LABELS: dict[str, str] = {
    "A": "A — Optimal",
    "B": "B — Acceptable",
    "C": "C — Borderline",
    "D": "D — Reject",
}

#: Every penalty and gate the grade applies, in words, for the rationale column.
GRADE_RULES: tuple[str, ...] = (
    "structural alerts (+2)",
    "poor ESOL solubility (+1)",
    "SA_Score > 6 (+1)",
    "no Lipinski pass (B/C boundary)",
    "logP > 6 auto-rejects (D)",
    "penalties >= 4 rejects (D), >= 2 is C",
)


# ---------------------------------------------------------------------------
# Synthetic accessibility (Ertl & Schuffenhauer)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _sa_scorer() -> Any:
    """Load RDKit's bundled ``sascorer`` module without touching ``sys.path``.

    The fragment-score table it needs (``fpscores.pkl.gz``) sits next to the
    module, so loading by file path keeps the import self-contained. A build
    that lacks the Contrib tree raises here rather than silently reporting
    ``None`` for every row.
    """
    import importlib.util
    import os

    from rdkit import RDConfig

    path = os.path.join(RDConfig.RDContribDir, "SA_Score", "sascorer.py")
    if not os.path.isfile(path):
        raise RuntimeError(
            f"RDKit SA_Score contrib module is missing ({path}); "
            "reinstall RDKit with the Contrib tree"
        )
    spec = importlib.util.spec_from_file_location("_rdkitai_sascorer", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load SA_Score module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sa_score(mol) -> float | None:
    """Ertl synthetic accessibility for one molecule (1 easy - 10 hard)."""
    if mol is None:
        return None
    try:
        return float(_sa_scorer().calculateScore(mol))
    except Exception:  # noqa: BLE001 — a failed score is a missing value, never a crash
        return None


# ---------------------------------------------------------------------------
# CNS-MPO desirability transforms (Wager 2010)
# ---------------------------------------------------------------------------
def mono_decreasing(value: float | None, good_max: float, bad_min: float) -> float | None:
    """Desirability 1.0 at ``<= good_max``, 0.0 at ``>= bad_min``, linear between."""
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if math.isnan(x):
        return None
    if x <= good_max:
        return 1.0
    if x >= bad_min:
        return 0.0
    return (bad_min - x) / (bad_min - good_max)


def hump(
    value: float | None,
    rise_start: float,
    plateau_lo: float,
    plateau_hi: float,
    fall_end: float,
) -> float | None:
    """Hump desirability: 0 outside ``[rise_start, fall_end]``, 1.0 on the plateau."""
    try:
        x = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if math.isnan(x):
        return None
    if x <= rise_start or x > fall_end:
        return 0.0
    if x <= plateau_lo:
        return (x - rise_start) / (plateau_lo - rise_start)
    if x <= plateau_hi:
        return 1.0
    return (fall_end - x) / (fall_end - plateau_hi)


def cns_mpo(
    clogp: float | None,
    clogd: float | None,
    mw: float | None,
    tpsa: float | None,
    hbd: float | None,
    pka_basic: float | None,
) -> float | None:
    """CNS-MPO desirability sum (0-6); ``None`` if any required input is missing."""
    parts = [
        mono_decreasing(clogp, 3.0, 5.0),
        mono_decreasing(clogd, 2.0, 4.0),
        mono_decreasing(mw, 360.0, 500.0),
        hump(tpsa, 20.0, 40.0, 90.0, 120.0),
        mono_decreasing(hbd, 0.5, 3.5),
        # A molecule with no basic centre has no pKa to penalise: fully desirable.
        1.0 if pka_basic is None else mono_decreasing(pka_basic, 8.0, 10.0),
    ]
    if any(part is None for part in parts):
        return None
    return round(float(sum(parts)), 4)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# BBB score (Gupta 2019)
# ---------------------------------------------------------------------------
def _gupta_aromatic_rings(count: float) -> float:
    table = {0: 0.336367, 1: 0.816016, 2: 1.0, 3: 0.691115, 4: 0.199399}
    return table.get(int(count), 0.0)


def _gupta_heavy_atoms(ha: float) -> float:
    if 5 < ha <= 45:
        return (0.0000443 * ha**3 - 0.004556 * ha**2 + 0.12775 * ha - 0.463) / 0.624231
    return 0.0


def _gupta_mw_hbn(ratio: float) -> float:
    if 0.05 < ratio <= 0.45:
        return (26.733 * ratio**3 - 31.495 * ratio**2 + 9.5202 * ratio - 0.1358) / 0.72258
    return 0.0


def _gupta_tpsa(tpsa: float) -> float:
    if 0 < tpsa <= 120:
        return (-0.0067 * tpsa + 0.9598) / 0.9598
    return 0.0


def _gupta_pka(pka: float | None) -> float:
    """Gupta's pKa term; a molecule with no measurable pKa contributes nothing."""
    if pka is None:
        return 0.0
    try:
        value = float(pka)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(value) or not 3 < value <= 11:
        return 0.0
    return (
        0.00045068 * value**4
        - 0.016331 * value**3
        + 0.18618 * value**2
        - 0.71043 * value
        + 0.8579
    ) / 0.597488


def bbb_score(
    aromatic_rings: float | None,
    heavy_atoms: float | None,
    mw_hbn_ratio: float | None,
    tpsa: float | None,
    pka: float | None,
) -> float | None:
    """Gupta BBB score (0-6); ``None`` when a structural input is unavailable."""
    for required in (aromatic_rings, heavy_atoms, mw_hbn_ratio, tpsa):
        if required is None:
            return None
        try:
            if math.isnan(float(required)):
                return None
        except (TypeError, ValueError):
            return None
    return round(
        float(
            _gupta_aromatic_rings(float(aromatic_rings))
            + _gupta_heavy_atoms(float(heavy_atoms))
            + 1.5 * _gupta_mw_hbn(float(mw_hbn_ratio))
            + 2.0 * _gupta_tpsa(float(tpsa))
            + 0.5 * _gupta_pka(pka)
        ),
        4,
    )


# ---------------------------------------------------------------------------
# Ionisation inputs shared with logD
# ---------------------------------------------------------------------------
def reference_pka(mol) -> tuple[float | None, float | None]:
    """Return ``(most_basic_pKa, most_acidic_pKa)`` from the shared logD rules."""
    from rdkitai.engine.logd import ionizable_sites

    if mol is None:
        return (None, None)
    try:
        sites = ionizable_sites(mol)
    except Exception:  # noqa: BLE001 — an unusable molecule simply has no pKa
        return (None, None)
    bases = [pka for kind, pka in sites if kind == "base"]
    acids = [pka for kind, pka in sites if kind == "acid"]
    return (max(bases) if bases else None, min(acids) if acids else None)


# ---------------------------------------------------------------------------
# Delaney ESOL
# ---------------------------------------------------------------------------
def esol_logs(clogp: float, mw: float, rotatable_bonds: float, aromatic_rings: float) -> float:
    """Delaney ESOL estimated aqueous logS (``J. Chem. Inf. Comput. Sci. 2004``)."""
    return 0.16 - 0.63 * clogp - 0.0062 * mw + 0.066 * rotatable_bonds - 0.74 * aromatic_rings


def solubility_class(logs: float | None) -> str:
    """Delaney ESOL tier; an unusable value is reported as ``Poor``, never guessed."""
    try:
        value = float(logs)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "Poor"
    if math.isnan(value):
        return "Poor"
    if value >= SOLUBILITY_HIGH_MIN:
        return "High"
    if value >= SOLUBILITY_MODERATE_MIN:
        return "Moderate"
    return "Poor"


# ---------------------------------------------------------------------------
# Chemical class + docking weight
# ---------------------------------------------------------------------------
def _has_macrocycle(mol, min_size: int = _MACROCYCLE_MIN_RING_SIZE) -> bool:
    try:
        return any(len(ring) >= min_size for ring in mol.GetRingInfo().AtomRings())
    except Exception:  # noqa: BLE001
        return False


def _has_spiro_center(mol) -> bool:
    from rdkit.Chem import rdMolDescriptors

    try:
        return bool(rdMolDescriptors.GetSpiroAtomIndices(mol))
    except Exception:  # noqa: BLE001
        return False


def is_protac_like(
    mol,
    mw: float,
    tpsa: float,
    ring_count: float,
    rot_bonds: float,
) -> bool:
    """Large, polar, many-ring, flexible — and *not* a macrocycle."""
    if mw <= _PROTAC_MIN_MW or tpsa < _PROTAC_MIN_TPSA:
        return False
    if mol is not None and _has_macrocycle(mol):
        return False
    return ring_count >= _PROTAC_MIN_RINGS and rot_bonds >= _PROTAC_MIN_ROT_BONDS


def is_np_like(mol, fsp3: float, stereo_centers: float, heavy_atoms: float) -> bool:
    """Natural-product-like: macrocyclic, spiro, sp3-rich, or stereo-rich.

    The sp3/stereo tests only apply above :data:`_NP_MIN_HEAVY_ATOMS`, because
    every small aliphatic (ethanol, propanol) is sp3-rich by construction.
    """
    if mol is not None and (_has_macrocycle(mol) or _has_spiro_center(mol)):
        return True
    if heavy_atoms < _NP_MIN_HEAVY_ATOMS:
        return False
    return fsp3 >= _NP_FSP3_MIN or stereo_centers >= _NP_MIN_STEREO_CENTERS


def is_ro5(mw: float, logp: float, hbd: float, hba: float) -> bool:
    return mw <= 500 and logp <= 5 and hbd <= 5 and hba <= 10


def is_bro5(mw: float, logp: float, hbd: float, hba: float) -> bool:
    return 500 < mw <= 900 and logp <= 10 and hbd <= 10 and hba <= 15


def chem_class(
    mol,
    *,
    mw: float | None,
    logp: float | None,
    hbd: float | None,
    hba: float | None,
    tpsa: float | None,
    fsp3: float | None,
    rings: float | None,
    rot_bonds: float | None,
    stereo_centers: float | None,
    heavy_atoms: float | None = None,
) -> str:
    """Classify a molecule; missing descriptors fall back to ``Other``."""
    values = (mw, logp, hbd, hba, tpsa, fsp3, rings, rot_bonds, stereo_centers)
    if any(value is None for value in values):
        return "Other"
    assert mw is not None and tpsa is not None and rings is not None
    assert rot_bonds is not None and fsp3 is not None and stereo_centers is not None
    assert logp is not None and hbd is not None and hba is not None
    if heavy_atoms is None and mol is not None:
        heavy_atoms = float(mol.GetNumHeavyAtoms())
    if is_protac_like(mol, mw, tpsa, rings, rot_bonds):
        return "PROTAC"
    if is_np_like(mol, fsp3, stereo_centers, float(heavy_atoms or 0)):
        return "NP_like"
    if is_ro5(mw, logp, hbd, hba):
        return "Ro5"
    if is_bro5(mw, logp, hbd, hba):
        return "bRo5"
    return "Other"


def docking_weight(chem_class_name: str) -> float:
    """Docking confidence weight for a class (unknown classes are low-confidence)."""
    return DOCKING_WEIGHTS.get(chem_class_name, 0.5)


# ---------------------------------------------------------------------------
# Compound grade
# ---------------------------------------------------------------------------
def grade_penalties(
    *,
    structural_alerts: str,
    solubility: str,
    sa_score_value: float | None,
) -> list[tuple[int, str]]:
    """The single source of truth for grade penalties: ``[(points, reason), ...]``."""
    penalties: list[tuple[int, str]] = []
    alerts = (structural_alerts or "").strip()
    if alerts:
        penalties.append((2, f"structural alerts: {alerts}"))
    if solubility == "Poor":
        penalties.append((1, "poor aqueous solubility (ESOL)"))
    if sa_score_value is not None and sa_score_value > SA_SCORE_HARD_THRESHOLD:
        penalties.append(
            (1, f"hard synthesis SA_Score={sa_score_value:.2f}>{SA_SCORE_HARD_THRESHOLD:g}")
        )
    return penalties


def grade_letter(
    *,
    penalties: int,
    logp: float | None,
    lipinski_pass: bool,
) -> str:
    """Map total penalty points onto an A-D letter (see :data:`GRADE_RULES`)."""
    if penalties >= 4 or (logp is not None and logp > 6.0):
        return "D"
    if penalties >= 2:
        return "C"
    if penalties == 1:
        return "B" if lipinski_pass else "C"
    return "A" if lipinski_pass else "C"


def grade_rationale(
    *,
    penalties: list[tuple[int, str]],
    logp: float | None,
    lipinski_pass: bool,
) -> tuple[str, str]:
    """Return ``(letter, rationale)`` using the same logic :func:`grade_letter` uses."""
    total = sum(points for points, _ in penalties)
    letter = grade_letter(penalties=total, logp=logp, lipinski_pass=lipinski_pass)
    parts = [f"Total penalties={total} -> {letter}"]
    if logp is not None and logp > 6.0:
        parts.append(f"logP={logp:.2f}>6")
    if not lipinski_pass:
        parts.append("Lipinski not passed")
    parts.extend(f"{reason} (+{points})" for points, reason in penalties)
    if len(parts) == 1:
        parts.append("no penalties")
    return letter, "; ".join(parts)


def grade_label(letter: str) -> str:
    """Human label for a grade letter (``A`` -> ``A — Optimal``)."""
    return GRADE_LABELS.get(letter, letter)
