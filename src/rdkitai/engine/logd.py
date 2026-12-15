"""Rule-based logD(pH) — a triage estimate, never a measured value.

logD(pH) is computed by enumerating ionization microstates:

    logD = log10( sum_i  f_i(pH) * 10^logP_i )

where ``f_i`` follows Henderson-Hasselbalch and an ionized microstate has
``logP_i = logP_neutral - n_ions * ion_logp_penalty`` (``None`` penalty
reproduces the closed-form "ions do not partition" approximation).

The pKa rules are illustrative SMARTS -> pKa values (see ``PKA_RULES``).
Rules are consulted in order and an atom is claimed by the first rule that
matches it; amidine/guanidine/biguanide rules claim their whole group so one
functional group contributes one site (a biguanide is not two amidines).
A permanently charged species (quaternary N, N-methylpyridinium, sulfonium,
phosphonium, sulfonate with no acidic H) returns ``None`` with flag
``permanent_charge``; more than ``max_ionizable_sites`` returns ``None`` with
flag ``too_many_sites``. The default ``ion_logp_penalty=None`` is the standard
neutral-only approximation (ionised microstates do not partition); pass a
number to model ion partitioning, at the cost of an empirical correction.

Ampholytes (a molecule with both an acidic and a basic site) whose neutral
microstate is negligible at the requested pH return a finite but
low-confidence value flagged ``zwitterion_dominant``.
"""

from __future__ import annotations

import math

from rdkit import Chem

#: (kind, SMARTS, pKa) — kind is "acid" (HA -> A-) or "base" (B + H+ -> BH+).
#:
#: Order matters: the first rule to match an atom wins (rules are deduplicated
#: by atom). Specific environments must therefore come before the generic
#: amine rules, or a benzamidine is scored as a plain amine.
PKA_RULES: list[tuple[str, str, float]] = [
    ("acid", "[SX4](=O)(=O)[OX2H1]", 1.0),  # sulfonic acid
    ("acid", "[PX4](=O)([OX2H1])([OX2H1])", 2.1),  # phosphonic (first pKa)
    ("acid", "[CX3](=O)[OX2H1]", 4.5),  # carboxylic acid
    ("acid", "c1[nH]nnn1", 4.9),  # tetrazole
    # 4-hydroxycoumarin (warfarin, acenocoumarol): the C3 proton of the enol is
    # acidic (pKa ~4.8) and was previously invisible, leaving warfarin at logD
    # == logP, ~2.5 log units too high.
    ("acid", "[OX2H1][cX3]1[cX3][cX3](=[OX1])[oX2]c2ccccc12", 4.8),
    ("acid", "[SX4](=O)(=O)[NX3H1]", 9.5),  # sulfonamide
    ("acid", "[OX2H1][cX3]", 10.0),  # phenol
    # Amidine / guanidine before the amine rules: these nitrogens sit on an
    # sp2 carbon carrying =N and are far more basic than an alkyl amine. The
    # group patterns are matched whole (see _GROUP_SMARTS) so one functional
    # group contributes one site instead of one site per nitrogen. A biguanide
    # is matched first: its two amidine centres share a nitrogen and would
    # otherwise be counted twice.
    (
        "base",
        "[NX3;H0,H1;!$(NC=O)][CX3](=[NX2])[NX3;H0,H1][CX3](=[NX2])[NX3]",
        12.4,
    ),  # biguanide (metformin, phenformin)
    (
        "base",
        "[NX3;H0;!$(NC=O);!$(Nc)][CX3](=[NX2])[NX3;H1,H2]",
        12.5,
    ),  # N-substituted amidine/guanidine
    ("base", "[NX3;H2,H1][CX3](=[NX2])[NX3;H2,H1]", 13.6),  # guanidine
    ("base", "[NX3;H1,H2;!$(NC=O)][CX3](=[NX2])", 12.5),  # amidine
    ("base", "[nX2;H0]1ccccc1", 5.2),  # pyridine-type N
    ("base", "[nX2;H0]1cncc1", 7.0),  # imidazole-type N
    # An N bonded to an amidine/guanidine carbon belongs to that group, not here.
    (
        "base",
        "[NX3;H2,H1;!$(NC=O);!$(Nc);!$(n);!$(N[CX3]=[NX2])][#6]",
        9.8,
    ),  # primary/secondary amine
    # Tertiary aliphatic amine (morpholine, piperidine, triethylamine, and the
    # N-methyl nitrogen of most CNS drugs). The primary/secondary rule above
    # requires an N-H, so without this line every tertiary amine was treated as
    # neutral and logD7.4 came out as logP, ~1-2.5 log units too high. An N on
    # an amidine/guanidine carbon belongs to that group, not to this rule.
    (
        "base",
        "[NX3;H0;!$([N+]);!$(NC=O);!$(NC=S);!$(Nc);!$(NS(=O)=O);"
        "!$(N[#7,#8,#16]);!$(N[CX3]=[NX2])][#6]",
        9.5,
    ),
    ("base", "[NX3;H2,H1][cX3]", 4.6),  # aniline
]

#: The imidazole rule, and the lower pKa a fused purine-2,6-dione gives it.
_IMIDAZOLE_SMARTS = "[nX2;H0]1cncc1"
_PURINE_DIONE_IMIDAZOLE_PKA = 1.0

#: Rules describing one multi-atom functional group. Every atom in the match is
#: consumed, so a biguanide's second centre cannot be counted again and the
#: amine rules cannot re-score the same nitrogen.
_GROUP_SMARTS = frozenset(
    {
        "[NX3;H0,H1;!$(NC=O)][CX3](=[NX2])[NX3;H0,H1][CX3](=[NX2])[NX3]",
        "[NX3;H0;!$(NC=O);!$(Nc)][CX3](=[NX2])[NX3;H1,H2]",
        "[NX3;H2,H1][CX3](=[NX2])[NX3;H2,H1]",
        "[NX3;H1,H2;!$(NC=O)][CX3](=[NX2])",
    }
)

_QUATERNARY_N = Chem.MolFromSmarts("[N+;H0;v4;!$([N+]~[O-])]")
_AROMATIC_N_CATION = Chem.MolFromSmarts("[n+;H0;!$([n+]~[O-])]")
_SULFONIUM = Chem.MolFromSmarts("[S+;H0]")
_PHOSPHONIUM = Chem.MolFromSmarts("[P+;H0]")
_SULFONATE_ANION = Chem.MolFromSmarts("[SX4](=O)(=O)[O-]")
_SULFONIC_ACID = Chem.MolFromSmarts("[SX4](=O)(=O)[OX2H1]")


def _site_atom_ids(mol, smarts) -> list[int]:
    pattern = Chem.MolFromSmarts(smarts)
    if pattern is None:
        return []
    out: list[int] = []
    for match in mol.GetSubstructMatches(pattern):
        out.append(match[0])
    return out


def _atom_bears_exocyclic_carbonyl(mol, atom_id: int, ring: set[int]) -> bool:
    for bond in mol.GetAtomWithIdx(atom_id).GetBonds():
        other = bond.GetOtherAtom(mol.GetAtomWithIdx(atom_id))
        if other.GetSymbol() != "O" or other.GetIdx() in ring:
            continue
        if bond.GetBondTypeAsDouble() == 2.0:
            return True
    return False


def _imidazole_ring_is_carbonyl_flanked(mol, nitrogen_id: int) -> bool:
    """True when the imidazole ring is fused to a carbonyl-bearing ring.

    Caffeine, theophylline and theobromine are purine-2,6-diones: the imine
    nitrogen is an imidazole nitrogen geometrically, but the fused dione pulls
    its pKa down to ~0.6-1.0. Scoring it at 7.0 ionised caffeine at pH 7.4
    (logD7.4 -1.17 instead of ~logP).
    """
    rings = mol.GetRingInfo().AtomRings()
    for ring in rings:
        if nitrogen_id not in ring or len(ring) != 5:
            continue
        ring_set = set(ring)
        for partner in rings:
            if partner is ring or len(set(partner) & ring_set) < 2:
                continue
            if any(_atom_bears_exocyclic_carbonyl(mol, idx, set(partner)) for idx in partner):
                return True
    return False


def ionizable_sites(mol) -> list[tuple[str, float]]:
    """Return [(kind, pKa), ...] for one molecule (deduplicated by atom/group)."""
    seen: set[int] = set()
    sites: list[tuple[str, float]] = []
    for kind, smarts, pka in PKA_RULES:
        pattern = Chem.MolFromSmarts(smarts)
        if pattern is None:
            continue
        is_group = smarts in _GROUP_SMARTS
        for match in mol.GetSubstructMatches(pattern):
            atom_id = match[0]
            if any(index in seen for index in (match if is_group else (atom_id,))):
                continue
            seen.update(match if is_group else (atom_id,))
            if smarts == _IMIDAZOLE_SMARTS and _imidazole_ring_is_carbonyl_flanked(
                mol, atom_id
            ):
                pka = _PURINE_DIONE_IMIDAZOLE_PKA
            sites.append((kind, pka))
    return sites


def has_permanent_charge(mol) -> bool:
    """True for permanently charged species that logD cannot treat.

    N-oxide / nitro ``N+`` is excluded: those are dipolar (neutral) and their
    oxygen carries the balancing negative charge, so they are not permanent
    cations. Excludes ``[n+]``-pyridinium only when it is a true N-cation.
    """
    if mol.HasSubstructMatch(_QUATERNARY_N):
        return True
    if mol.HasSubstructMatch(_AROMATIC_N_CATION):
        return True
    if mol.HasSubstructMatch(_SULFONIUM):
        return True
    if mol.HasSubstructMatch(_PHOSPHONIUM):
        return True
    return mol.HasSubstructMatch(_SULFONATE_ANION) and not mol.HasSubstructMatch(_SULFONIC_ACID)


def logp_neutral(mol) -> float:
    from rdkit.Chem import Descriptors

    return float(Descriptors.MolLogP(mol))


def microstate_logd(
    logp: float,
    sites: list[tuple[str, float]],
    ph: float,
    penalty: float | None,
) -> float:
    """Compute logD at *ph* over the 2^n ionization microstates."""
    n = len(sites)
    total_weight = 0.0
    weighted_partition = 0.0
    for mask in range(1 << n):
        weight = 1.0
        n_ions = 0
        for i, (kind, pka) in enumerate(sites):
            deprotonated = bool(mask & (1 << i))
            if kind == "acid":
                if deprotonated:
                    weight *= 10.0 ** (ph - pka)
                    n_ions += 1
            else:  # base
                if not deprotonated:  # protonated -> ionized
                    weight *= 10.0 ** (pka - ph)
                    n_ions += 1
        total_weight += weight
        if n_ions == 0:
            weighted_partition += weight * 10.0**logp
        elif penalty is not None:
            weighted_partition += weight * 10.0 ** (logp - n_ions * penalty)
        # penalty is None -> ionized microstates do not partition (closed form)
    if total_weight == 0:
        return logp
    return math.log10(weighted_partition) - math.log10(total_weight)


def _neutral_fraction(sites: list[tuple[str, float]], ph: float) -> float:
    """Boltzmann fraction of the fully neutral microstate at *ph*."""
    n = len(sites)
    total = 0.0
    for mask in range(1 << n):
        weight = 1.0
        for i, (kind, pka) in enumerate(sites):
            deprotonated = bool(mask & (1 << i))
            if kind == "acid":
                if deprotonated:
                    weight *= 10.0 ** (ph - pka)
            elif not deprotonated:  # base, protonated -> ionized
                weight *= 10.0 ** (pka - ph)
        total += weight
    return 1.0 / total if total else 0.0


def compute_logd(
    mol,
    ph: float,
    *,
    pka_value: float | None = None,
    ion_logp_penalty: float | None = None,
    max_ionizable_sites: int = 4,
) -> tuple[float | None, str]:
    """Return ``(logD, flag)`` for one molecule at *ph*.

    ``pka_value`` (from a user column) replaces the rule-detected pKa when
    provided. ``flag`` is ``""`` on success, or ``permanent_charge`` /
    ``too_many_sites`` / ``missing_pka`` / ``no_ionizable_site`` when the value
    is ``None``, or ``zwitterion_dominant`` as a low-confidence warning.
    """
    if mol is None:
        return None, "unparseable"
    if pka_value is not None and math.isnan(float(pka_value)):
        return None, "missing_pka"
    if has_permanent_charge(mol):
        return None, "permanent_charge"
    sites = ionizable_sites(mol)
    if pka_value is not None:
        if not sites:
            return None, "no_ionizable_site"
        kind = sites[0][0]
        sites = [(kind, pka_value)]
    if len(sites) > max_ionizable_sites:
        return None, "too_many_sites"
    if not sites:
        return logp_neutral(mol), ""
    value = microstate_logd(logp_neutral(mol), sites, ph, ion_logp_penalty)
    flag = ""
    if {kind for kind, _ in sites} == {"acid", "base"} and _neutral_fraction(sites, ph) < 1e-4:
        # Ampholyte: when the neutral microstate is negligible at this pH, the
        # value is finite but low-confidence (zwitterion-dominated).
        flag = "zwitterion_dominant"
    return value, flag
