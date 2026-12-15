"""Hard standardization: counterion removal, neutralization, mixture flagging.

The order is pinned against RDKit 2026.09.1 and covered by the salt table in
``tests/regression/test_salts.py``:

1. snapshot fragment composition (organic = contains carbon),
2. ``Cleanup`` (remove Hs, optional organometallic disconnect, normalize,
   reionize),
3. ``SaltRemover.StripMol(..., dontRemoveEverything=True)``,
4. ``LargestFragmentChooser(preferOrganic=True)``,
5. no-organic guard — never emit a bare ``[Ca+2]`` record,
6. ``Uncharger().uncharge()`` (``NeutralizeCharges`` does not exist in this
   RDKit build).

A molecule whose fragments contain no carbon is marked ``inorganic_only`` and
left unchanged (counted as a failure, never silently emitted). When salt
stripping drops a *neutral* organic component, the row is flagged
``mixture:N`` so the removal is never silent.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.SaltRemover import SaltRemover

MAX_RECORDED_FRAGMENTS = 3


@dataclass
class StandardizeResult:
    """Outcome of standardizing one molecule."""

    mol: Any | None
    smiles: str
    flag: str = ""
    removed_fragments: list[str] = field(default_factory=list)
    removed_count: int = 0
    failed: bool = False
    changed: bool = False


def _has_carbon(mol) -> bool:
    return any(a.GetAtomicNum() == 6 for a in mol.GetAtoms())


def _net_charge(mol) -> int:
    return Chem.GetFormalCharge(mol)


def _fragment_smiles(mol) -> list[str]:
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    return [Chem.MolToSmiles(f, canonical=True) for f in frags]


def _removed_fragments(before: list[str], after: list[str]) -> list[str]:
    """Return fragment SMILES present in *before* but absent from *after*."""
    after_set = set(after)
    removed: list[str] = []
    for smi in before:
        if smi not in after_set:
            removed.append(smi)
    return removed


def _record_removed(removed_mols: list, min_fragment_heavy_atoms: int) -> list[str]:
    """Choose up to MAX_RECORDED_FRAGMENTS SMILES to record.

    Priority: neutral organic components (silently-dropped API candidates)
    first, then charged organics, then single-atom counterions — so even
    ``[Na+]`` is named when there is spare capacity.
    """
    neutral_organic: list[str] = []
    charged_organic: list[str] = []
    ions: list[str] = []
    for mol in removed_mols:
        smi = Chem.MolToSmiles(mol, canonical=True)
        if _has_carbon(mol):
            (neutral_organic if _net_charge(mol) == 0 else charged_organic).append(smi)
        else:
            ions.append(smi)
    return (neutral_organic + charged_organic + ions)[:MAX_RECORDED_FRAGMENTS]


def _build_salt_remover(salt_list: list[str] | None) -> SaltRemover:
    if salt_list:
        # A user-supplied list replaces the default salt definitions outright.
        return SaltRemover(defnData="\n".join(salt_list))
    return SaltRemover()


def standardize(
    mol,
    *,
    remove_counterions: bool = True,
    neutralize: bool = True,
    prefer_organic: bool = True,
    salt_list: list[str] | None = None,
    min_fragment_heavy_atoms: int = 6,
    keep_salts: bool = False,
    disconnect_organometallics: bool = False,
) -> StandardizeResult:
    """Standardize one molecule per the pinned order above."""
    if mol is None:
        return StandardizeResult(
            mol=None, smiles="", flag="unparseable", failed=True
        )

    original = Chem.Mol(mol)
    original_smiles = Chem.MolToSmiles(original, canonical=True)
    original_frags = Chem.GetMolFrags(original, asMols=True, sanitizeFrags=True)

    # Step 1/5 — snapshot + no-organic guard.
    organic_frags = [f for f in original_frags if _has_carbon(f)]
    if not organic_frags:
        return StandardizeResult(
            mol=original,
            smiles=original_smiles,
            flag="inorganic_only",
            failed=True,
            changed=False,
        )

    # Step 2 — cleanup.
    cleaned = Chem.RemoveHs(original)
    if disconnect_organometallics:
        cleaned = rdMolStandardize.DisconnectOrganometallics(cleaned)
    params = rdMolStandardize.CleanupParameters()
    params.preferOrganic = prefer_organic
    params.maxTautomers = 0
    cleaned = rdMolStandardize.Cleanup(cleaned, params)

    # Step 3/4 — counterion removal + largest-fragment guard.
    # Removed components are accumulated across BOTH steps so no loss is silent:
    # SaltRemover ditches counterions; LargestFragmentChooser then drops any
    # remaining smaller fragments (e.g. the second API of a co-crystal or a
    # neutral solvent). Every loss is counted and (up to the cap) named.
    removed_mols: list = []
    removed_count = 0
    parent = cleaned
    do_strip = remove_counterions and not keep_salts
    if do_strip:
        before_frags = _fragment_smiles(cleaned)
        remover = _build_salt_remover(salt_list)
        stripped = remover.StripMol(cleaned, dontRemoveEverything=True)
        if stripped is not None:
            after_frags = _fragment_smiles(stripped)
            removed_smiles = _removed_fragments(before_frags, after_frags)
            if len(after_frags) > 1:
                parent = rdMolStandardize.LargestFragmentChooser(
                    preferOrganic=prefer_organic
                ).choose(stripped)
                removed_smiles += _removed_fragments(after_frags, _fragment_smiles(parent))
            else:
                parent = stripped
            removed_count = len(set(removed_smiles))
            removed_mols = [
                m for s in sorted(set(removed_smiles))
                if (m := Chem.MolFromSmiles(s)) is not None
            ]

    # Step 6 — neutralization (Uncharger is the only correct API here).
    final = parent
    if neutralize and parent is not None:
        final = rdMolStandardize.Uncharger().uncharge(parent)

    final_smiles = Chem.MolToSmiles(final, canonical=True) if final is not None else original_smiles

    removed_fragments = _record_removed(removed_mols, min_fragment_heavy_atoms)

    # Mixture flag: salt stripping silently dropped a neutral organic component.
    flag = ""
    if any(_has_carbon(m) and _net_charge(m) == 0 for m in removed_mols):
        flag = f"mixture:{len(organic_frags)}"

    return StandardizeResult(
        mol=final,
        smiles=final_smiles,
        flag=flag,
        removed_fragments=removed_fragments,
        removed_count=removed_count,
        failed=False,
        changed=final_smiles != original_smiles,
    )
