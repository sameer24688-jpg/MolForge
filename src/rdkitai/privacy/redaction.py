"""Structural-data detectors for privacy enforcement.

Every function in this module answers: "does *text* contain structural
information that must not leave the machine under STRICT tier?"

Zero false negatives are permitted on molecular identifiers.
"""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# SMILES detection
# ---------------------------------------------------------------------------
_SMILES_ATOMS = set("HBCNOPSFIKVYUWbcnops")  # all single-char element symbols + aromatics
#: Two-character element symbols. Without them a bare token like ``ClCCl`` or
#: ``BrCCBr`` tokenised to "unknown letter" and slipped through the detector.
_ELEMENTS_TWO = frozenset(
    {
        "He", "Li", "Be", "Ne", "Na", "Mg", "Al", "Si", "Cl", "Ar",
        "Ca", "Sc", "Ti", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Zr", "Nb",
        "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb",
        "Te", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Sm", "Eu",
        "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta",
        "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po",
        "At", "Rn",
    }
)
_SMILES_PATTERN = re.compile(
    r"([A-Za-z0-9\[\]%=#@+\-\.\\/\(\)]{3,})",
)

#: Aromatic two-letter symbols (``[se]``, ``[as]``, ``[te]``) are lowercase.
_AROMATIC_TWO = frozenset({"se", "as", "te"})

#: Characters that only appear in structure notation (bonds, rings, charges).
_STRUCTURAL_CHARS = frozenset("=#@\\/()123456789%[]")

#: Common med-chem abbreviations that happen to spell out element symbols.
#: Without these, "CNS" (C-N-S) and "BBB" (B-B-B) are indistinguishable from
#: ethanol (C-C-O) and would block every prompt containing them.
_FALSE_POSITIVE_SMILES = {
    "pH",
    "pH=",
    "nM",
    "uM",
    "mM",
    "MW",
    "tPSA",
    "logP",
    "LogP",
    "cLogP",
    "SlogP",
    "CSV",
    "SDF",
    "CDX",
    "TSV",
    "CAS",
    "PSA",
    "CNS",
    "BBB",
    "CYP",
    "PNS",
    "SSRI",
    "SNRI",
    # Assay read-outs: "IC50" tokenises as I-C + digits, i.e. a two-carbon
    # skeleton, and appears in almost every med-chem prompt.
    "IC50",
    "pIC50",
    "IC90",
    "EC50",
    "pEC50",
    "CC50",
    "GI50",
    "TC50",
    "LD50",
}


def _element_tokens(text: str) -> list[str] | None:
    """Split *text* into element symbols (greedy, two-letter first).

    Returns ``None`` as soon as a character cannot belong to an element symbol,
    so ordinary words are rejected instead of being guessed at.
    """
    tokens: list[str] = []
    i = 0
    while i < len(text):
        pair = text[i : i + 2]
        if pair in _ELEMENTS_TWO or pair in _AROMATIC_TWO:
            tokens.append(pair)
            i += 2
            continue
        char = text[i]
        if char in _SMILES_ATOMS or char in "123456789":
            tokens.append(char)
            i += 1
            continue
        return None
    return tokens


def contains_smiles(text: str) -> bool:
    """Return ``True`` if *text* likely contains a SMILES string."""
    for match in _SMILES_PATTERN.finditer(text):
        candidate = match.group(1)
        if candidate in _FALSE_POSITIVE_SMILES:
            continue
        # Must contain at least two atoms from the SMILES element set
        atom_count = sum(1 for c in candidate if c in _SMILES_ATOMS)
        if atom_count < 2:
            continue
        # Carbon and element identity come from the letters only: "=", "(" and
        # the ring digits are not element symbols. Reading carbon off the raw
        # string made "SnCl4" look carbon-bearing (the C of "Cl").
        letters = "".join(char for char in candidate if char.isalpha())
        letter_tokens = _element_tokens(letters) if letters else None
        has_carbon = letter_tokens is not None and any(
            token in ("C", "c") for token in letter_tokens
        )
        has_structural = any(c in _STRUCTURAL_CHARS for c in candidate)
        if has_structural:
            is_pure = all(
                c in _SMILES_ATOMS or c in _STRUCTURAL_CHARS for c in candidate
            )
            if is_pure or (has_carbon and letter_tokens is not None):
                return True
            continue
        # Bare token without structural chars: require a dense all-caps run of
        # atom symbols (e.g. "CCO", "CN(C)C") so English words are not caught.
        # Halogenated skeletons ("ClCCl", "BrCCBr", "CCl") have a two-letter
        # element symbol, so the all-caps test alone would miss them.
        tokens = _element_tokens(candidate)
        if tokens is None or not has_carbon:
            continue
        if any(len(token) == 2 for token in tokens):
            return True
        is_atomlike = all(c in _SMILES_ATOMS or c in "123456789" for c in candidate)
        if is_atomlike and atom_count >= 3 and len(candidate) >= 3 and candidate.isupper():
            return True
    return False


# ---------------------------------------------------------------------------
# InChI / InChIKey detection
# ---------------------------------------------------------------------------
_INCHI_PATTERN = re.compile(r"InChI=\d+S?/[A-Za-z0-9\.\+\-/\(\)]{5,}", re.IGNORECASE)
_INCHIKEY_PATTERN = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")


def contains_inchi(text: str) -> bool:
    """Return ``True`` if *text* contains an InChI string."""
    return bool(_INCHI_PATTERN.search(text))


def contains_inchikey(text: str) -> bool:
    """Return ``True`` if *text* contains an InChIKey."""
    return bool(_INCHIKEY_PATTERN.search(text))


# ---------------------------------------------------------------------------
# Molblock / SDF detection
# ---------------------------------------------------------------------------
_MOLBLOCK_V2000 = re.compile(r"V2000")
_MOLBLOCK_V3000 = re.compile(r"V3000")
_SDF_DELIMITER = re.compile(r"\$\$\$\$")


def contains_molblock(text: str) -> bool:
    """Return ``True`` if *text* contains an MDL molblock (V2000/V3000)."""
    return bool(_MOLBLOCK_V2000.search(text) or _MOLBLOCK_V3000.search(text))


def contains_sdf(text: str) -> bool:
    """Return ``True`` if *text* contains SDF content."""
    return bool(_SDF_DELIMITER.search(text)) or contains_molblock(text)


# ---------------------------------------------------------------------------
# CDXML detection
# ---------------------------------------------------------------------------
_CDXML_TAG = re.compile(r"<CDXML", re.IGNORECASE)


def contains_cdxml(text: str) -> bool:
    """Return ``True`` if *text* contains CDXML content."""
    return bool(_CDXML_TAG.search(text))


# ---------------------------------------------------------------------------
# SVG detection (structural in text form)
# ---------------------------------------------------------------------------
_SVG_PATTERN = re.compile(r"<svg[^>]*>", re.IGNORECASE)


def contains_svg(text: str) -> bool:
    """Return ``True`` if *text* contains SVG content."""
    return bool(_SVG_PATTERN.search(text))


# ---------------------------------------------------------------------------
# Base64 image detection
# ---------------------------------------------------------------------------
_BASE64_IMAGE = re.compile(r"data:image/[^;]+;base64,[A-Za-z0-9+/=]{20,}")


def contains_base64_image(text: str) -> bool:
    """Return ``True`` if *text* contains a base64-embedded image."""
    return bool(_BASE64_IMAGE.search(text))


# ---------------------------------------------------------------------------
# Composite detector
# ---------------------------------------------------------------------------
def contains_any_structure(text: str) -> bool:
    """Return ``True`` if any structural data is detected in *text*."""
    detectors = [
        contains_smiles,
        contains_inchi,
        contains_inchikey,
        contains_molblock,
        contains_sdf,
        contains_cdxml,
        contains_svg,
        contains_base64_image,
    ]
    return any(d(text) for d in detectors)


# ---------------------------------------------------------------------------
# Murcko scaffold (Redacted tier)
# ---------------------------------------------------------------------------
def murcko_scaffold(smiles: str) -> str | None:
    """Return the Murcko scaffold SMILES for *smiles*, or None on failure."""
    if not smiles or not smiles.strip():
        return None
    try:
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold is None or scaffold.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(scaffold)
    except Exception:  # pragma: no cover — defensive, hard to trigger via SMILES
        return None


def find_structural_hits(text: str) -> list[tuple[str, int, int]]:
    """Return (detector_name, start, end) for every structural hit in *text*."""
    hits: list[tuple[str, int, int]] = []
    detectors_and_patterns: list[tuple[str, object, object]] = [
        ("smiles", contains_smiles, _SMILES_PATTERN),
        ("inchi", contains_inchi, _INCHI_PATTERN),
        ("inchikey", contains_inchikey, _INCHIKEY_PATTERN),
        ("molblock", contains_molblock, _MOLBLOCK_V2000),
        ("cdxml", contains_cdxml, _CDXML_TAG),
        ("svg", contains_svg, _SVG_PATTERN),
        ("base64_image", contains_base64_image, _BASE64_IMAGE),
    ]
    for name, detector, pattern in detectors_and_patterns:
        if detector(text):
            for m in pattern.finditer(text):
                hits.append((name, m.start(), m.end()))
    return hits
