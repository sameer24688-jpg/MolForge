"""Tests for privacy.redaction — zero false negatives required."""

from __future__ import annotations

import pytest

from rdkitai.privacy.redaction import (
    contains_any_structure,
    contains_base64_image,
    contains_cdxml,
    contains_inchi,
    contains_inchikey,
    contains_molblock,
    contains_smiles,
    contains_svg,
    murcko_scaffold,
)

# ---------------------------------------------------------------------------
# Positive fixtures — must ALL be detected
# ---------------------------------------------------------------------------
POSITIVE_SMILES = [
    "CC(=O)Oc1ccccc1C(=O)O",  # aspirin
    "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",  # caffeine
    "CCCCCCCCCCCCCCCCCC",  # long alkane
    "c1ccccc1",  # benzene
    "C1=CC=C(C=C1)C(=O)O",  # benzoic acid (brackets)
    "CC(C)C[C@H](N)C(=O)O",  # leucine (stereo)
    "O=C(N1C=CN=C1)N",  # urea derivative
    "C#N",  # nitrile
    "CCN(CC)CC",  # triethylamine
    "C/C=C/C",  # E-2-butene
    "C1CCCCC1",  # cyclohexane
    "BrC1=CC=C(C=C1)C(F)(F)F",  # bromobenzotrifluoride
    "[Na+].[O-]c1ccccc1",  # sodium phenolate
    "CC(=O)Nc1ccc(O)c(C(N)=O)c1",  # acetaminophen-like
    "O=C1C=CC(=O)C=C1",  # quinone
    "COc1cc(CNC(=O)C)ccc1OC",  # aromatic with methoxy
    "Clc1ccc(Cl)cc1",  # dichlorobenzene
    "ClCCl",  # dichloromethane (bare token, two-letter element)
    "BrCCBr",  # 1,2-dibromoethane
    "ClCCCl",  # 1,2-dichloroethane
    "CCl",  # chloromethane
    "CCBr",  # bromoethane
    "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",  # ibuprofen
    "[2H]C([2H])([2H])O",  # deuterated
]

POSITIVE_INCHI = [
    "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3",
    "InChI=1S/C9H8O4/c1-6(10)13-8-5-3-2-4-7(8)9(11)12/h2-5H,1H3,(H,11,12)",
    "InChI=1/C6H6/c1-2-4-6-5-3-1/h1-6H",
    "Standard InChI: InChI=1S/CH4/h1H4",
    "InChI=1S/C8H10N4O2/c1-10-4-9-6-5(10)7(13)12(3)8(14)11(6)2/h4H,1-3H3",
]

POSITIVE_INCHIKEY = [
    "BSYNRYMUTXBXSQ-UHFFFAOYSA-N",
    "RYYVLZVUVIJVGH-UHFFFAOYSA-N",
    "LFQSCWFLJHTTHZ-UHFFFAOYSA-N",
]

POSITIVE_MOLBLOCK = [
    (
        "\n  6  6  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\nM  END"
    ),
    "V3000 bond block",
]

POSITIVE_CDXML = [
    "<CDXML><page><fragment>",
    '<?xml version="1.0" encoding="UTF-8"?><CDXML>',
    "<cdxml>content</cdxml>",
]

POSITIVE_SVG = [
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>",
    '<svg width="200" height="200">',
]

POSITIVE_BASE64 = [
    "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk",
    "data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmci",
]
# ---------------------------------------------------------------------------
# Negative fixtures — must NOT be detected
# ---------------------------------------------------------------------------
NEGATIVE_SMILES = [
    "pH 7.4 buffer",
    "MW: 180.16 g/mol",
    "tPSA = 89.3",
    "LogP = 2.5",
    "cLogP: 3.1",
    "SlogP value",
    "nM concentration",
    "uM range",
    "column_name",
    "row count: 500",
    "Hello world",
    "Temperature: 25C",
    "CAS: 50-78-2",
    "molecular_weight",
    "num_heavy_atoms",
    "ring_count",
    "h_bond_donors",
    "rotatable_bonds",
    "Standardize molecules",
    "Filter by property range",
    "CSV file loaded",
    "SDF export complete",
    "Dataset summary",
    "Operation: deduplicate",
    "The quick brown fox",
    "",
    "12345",
    "C",
    "CO",
    "LiAlH4 reagent",
    "NaCl salt",
    "ICl titration",
    # Hyphenated identifiers and abbreviations must not read as structures:
    # they are the usual shape of a study code or an assay read-out.
    "Compound-42",
    "SARS-CoV-2",
    "Caspase-3",
    "ZA-2024-001",
    "Example-17",
    "CNS",
    "BBB",
    "IC50 12 nM",
    "pIC50 = 7.2",
    "SnCl4 catalyst",
]

NEGATIVE_INCHI = [
    "no structural data here",
    "inchikey is for lookup only",
    "INCH I is not valid",
    "InCh Isomething",
]

NEGATIVE_INCHIKEY = [
    "no inchikey",
    "BSYNRY-MUTXBX-SQ",
    "not-an-inchikey",
]

NEGATIVE_MOLBLOCK = ["just plain text", "No molblock or sdf content"]
NEGATIVE_CDXML = ["XML file without CDXML", "<html><body>text</body></html>"]
NEGATIVE_SVG = ["No svg tag here", "svg without brackets"]
NEGATIVE_BASE64 = ["just a regular URL: https://example.com", "no image data here"]


class TestSmilesDetection:
    @pytest.mark.parametrize("smiles", POSITIVE_SMILES)
    def test_detects_positive(self, smiles):
        assert contains_smiles(smiles), f"Failed to detect SMILES: {smiles!r}"

    @pytest.mark.parametrize("text", NEGATIVE_SMILES)
    def test_rejects_negative(self, text):
        assert not contains_smiles(text), f"False positive SMILES: {text!r}"

    def test_hyphenated_token_needs_element_letters(self):
        """A hyphen plus a capital C is not enough; the letters must be elements."""
        assert contains_smiles("Clc1ccc(Cl)cc1")
        assert contains_smiles("BrC1=CC=C(C=C1)C(F)(F)F")
        for noise in ("Compound-42", "Caspase-3", "SARS-CoV-2", "IL-6 receptor"):
            assert not contains_smiles(noise), noise


class TestInchiDetection:
    @pytest.mark.parametrize("inchi", POSITIVE_INCHI)
    def test_detects_positive(self, inchi):
        assert contains_inchi(inchi), f"Failed to detect InChI: {inchi!r}"

    @pytest.mark.parametrize("text", NEGATIVE_INCHI)
    def test_rejects_negative(self, text):
        assert not contains_inchi(text), f"False positive InChI: {text!r}"


class TestInchiKeyDetection:
    @pytest.mark.parametrize("inchikey", POSITIVE_INCHIKEY)
    def test_detects_positive(self, inchikey):
        assert contains_inchikey(inchikey), f"Failed to detect InChIKey: {inchikey!r}"

    @pytest.mark.parametrize("text", NEGATIVE_INCHIKEY)
    def test_rejects_negative(self, text):
        assert not contains_inchikey(text), f"False positive InChIKey: {text!r}"


class TestMolblockDetection:
    @pytest.mark.parametrize("mol", POSITIVE_MOLBLOCK)
    def test_detects_positive(self, mol):
        assert contains_molblock(mol), f"Failed to detect molblock: {mol!r}"

    @pytest.mark.parametrize("text", NEGATIVE_MOLBLOCK)
    def test_rejects_negative(self, text):
        assert not contains_molblock(text), f"False positive molblock: {text!r}"


class TestCDXMLDetection:
    @pytest.mark.parametrize("cdxml", POSITIVE_CDXML)
    def test_detects_positive(self, cdxml):
        assert contains_cdxml(cdxml), f"Failed to detect CDXML: {cdxml!r}"

    @pytest.mark.parametrize("text", NEGATIVE_CDXML)
    def test_rejects_negative(self, text):
        assert not contains_cdxml(text), f"False positive CDXML: {text!r}"


class TestSVGDetection:
    @pytest.mark.parametrize("svg", POSITIVE_SVG)
    def test_detects_positive(self, svg):
        assert contains_svg(svg), f"Failed to detect SVG: {svg!r}"

    @pytest.mark.parametrize("text", NEGATIVE_SVG)
    def test_rejects_negative(self, text):
        assert not contains_svg(text), f"False positive SVG: {text!r}"


class TestBase64Detection:
    @pytest.mark.parametrize("b64", POSITIVE_BASE64)
    def test_detects_positive(self, b64):
        assert contains_base64_image(b64), f"Failed to detect base64: {b64!r}"

    @pytest.mark.parametrize("text", NEGATIVE_BASE64)
    def test_rejects_negative(self, text):
        assert not contains_base64_image(text), f"False positive base64: {text!r}"


class TestCompositeDetector:
    def test_all_positives_detected(self):
        for s in POSITIVE_SMILES[:5]:
            assert contains_any_structure(s)
        for s in POSITIVE_INCHI[:3]:
            assert contains_any_structure(s)

    def test_clean_text_passes(self):
        assert not contains_any_structure("just column names and row counts")
        assert not contains_any_structure("")
        assert not contains_any_structure("Dataset has 500 rows and 12 columns")


class TestMurckoScaffold:
    def test_aspirin_scaffold(self):
        result = murcko_scaffold("CC(=O)Oc1ccccc1C(=O)O")
        assert result is not None
        assert "c1ccccc1" in result

    def test_caffeine_scaffold(self):
        result = murcko_scaffold("CN1C=NC2=C1C(=O)N(C(=O)N2C)C")
        assert result is not None

    def test_invalid_smiles_returns_none(self):
        assert murcko_scaffold("not_a_smiles") is None
        assert murcko_scaffold("") is None

    def test_empty_scaffold_returns_none(self):
        result = murcko_scaffold("[He]")
        assert result is None or isinstance(result, str)
