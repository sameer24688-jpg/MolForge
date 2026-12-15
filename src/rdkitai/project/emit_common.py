"""Shared pieces for the standalone-script emitters.

``pipeline.py`` must reproduce the engine exactly while depending only on RDKit
and pandas. The pieces every emitter needs — the error type and the serialized
logD helper block — live here so the descriptor, scorecard and search emitters
can share them without importing each other.
"""

from __future__ import annotations


class ExportError(ValueError):
    """Raised when an operation cannot be exported standalone."""


def merge_flag_lines(prefix: str = "_") -> list[str]:
    """Emitted helper: add a flag token without duplicating it."""
    return [
        f"    def {prefix}merge_flag(cur, new):",
        "        if not new:",
        "            return cur",
        "        parts = [p for p in cur.split(';') if p]",
        "        if new not in parts:",
        "            parts.append(new)",
        "        return ';'.join(parts)",
    ]


def logd_helper_lines(prefix: str = "_") -> list[str]:
    """Emitted logD machinery, matching ``rdkitai.engine.logd`` line for line.

    The pKa rule table is serialized from the engine module at export time, so
    the script can never drift from the code that produced the session. *prefix*
    namespaces the helpers so two blocks can coexist in one script.
    """
    from rdkitai.engine.logd import (
        _GROUP_SMARTS,
        _IMIDAZOLE_SMARTS,
        _PURINE_DIONE_IMIDAZOLE_PKA,
        PKA_RULES,
    )

    rules = ", ".join(
        f"({kind!r}, {smarts!r}, {pka!r})" for kind, smarts, pka in PKA_RULES
    )
    group_smarts = ", ".join(sorted(repr(smarts) for smarts in _GROUP_SMARTS))
    # Order matters: indices 0-3 are permanent cations, 4-5 the sulfonate pair.
    perm_smarts = ", ".join(
        repr(smarts)
        for smarts in (
            "[N+;H0;v4;!$([N+]~[O-])]",
            "[n+;H0;!$([n+]~[O-])]",
            "[S+;H0]",
            "[P+;H0]",
            "[SX4](=O)(=O)[O-]",
            "[SX4](=O)(=O)[OX2H1]",
        )
    )
    p = prefix
    return [
        f"    {p}PKA_RULES = [{rules}]",
        f"    {p}GROUP_SMARTS = frozenset({{{group_smarts}}})",
        f"    {p}PERM = [{perm_smarts}]",
        f"    {p}perm_mols = [Chem.MolFromSmarts(s) for s in {p}PERM]",
        f"    def {p}has_perm(m):",
        f"        if any(m.HasSubstructMatch(q) for q in {p}perm_mols[:4]):",
        "            return True",
        f"        return m.HasSubstructMatch({p}perm_mols[4]) and not "
        f"m.HasSubstructMatch({p}perm_mols[5])",
        f"    def {p}atom_bears_exocyclic_carbonyl(m, atom_id, ring):",
        "        for bond in m.GetAtomWithIdx(atom_id).GetBonds():",
        "            other = bond.GetOtherAtom(m.GetAtomWithIdx(atom_id))",
        "            if other.GetSymbol() != 'O' or other.GetIdx() in ring:",
        "                continue",
        "            if bond.GetBondTypeAsDouble() == 2.0:",
        "                return True",
        "        return False",
        f"    def {p}imidazole_carbonyl_flanked(m, nitrogen_id):",
        "        # Caffeine/theophylline are purine-2,6-diones: the imine nitrogen",
        "        # looks like an imidazole nitrogen but its pKa is ~1, not ~7.",
        "        rings = m.GetRingInfo().AtomRings()",
        "        for ring in rings:",
        "            if nitrogen_id not in ring or len(ring) != 5:",
        "                continue",
        "            ring_set = set(ring)",
        "            for partner in rings:",
        "                if partner is ring or len(set(partner) & ring_set) < 2:",
        "                    continue",
        f"                if any({p}atom_bears_exocyclic_carbonyl(m, idx, set(partner))"
        " for idx in partner):",
        "                    return True",
        "        return False",
        f"    def {p}sites(m):",
        "        seen = set()",
        "        out = []",
        f"        for kind, smarts, pka in {p}PKA_RULES:",
        "            pattern = Chem.MolFromSmarts(smarts)",
        "            if pattern is None:",
        "                continue",
        "            for match in m.GetSubstructMatches(pattern):",
        f"                is_group = smarts in {p}GROUP_SMARTS",
        "                claimed = match if is_group else (match[0],)",
        "                if any(index in seen for index in claimed):",
        "                    continue",
        "                seen.update(claimed)",
        f"                if (smarts == {_IMIDAZOLE_SMARTS!r}",
        f"                        and {p}imidazole_carbonyl_flanked(m, match[0])):",
        f"                    pka = {_PURINE_DIONE_IMIDAZOLE_PKA!r}",
        "                out.append((kind, pka))",
        "        return out",
        f"    def {p}logd(m, ph, penalty, max_sites):",
        "        if m is None:",
        "            return None, 'unparseable'",
        f"        if {p}has_perm(m):",
        "            return None, 'permanent_charge'",
        f"        sites = {p}sites(m)",
        "        if len(sites) > max_sites:",
        "            return None, 'too_many_sites'",
        "        logp = float(Descriptors.MolLogP(m))",
        "        if not sites:",
        "            return logp, ''",
        "        total = 0.0",
        "        part = 0.0",
        "        for mask in range(1 << len(sites)):",
        "            weight = 1.0",
        "            ions = 0",
        "            for i, (kind, pka) in enumerate(sites):",
        "                dep = bool(mask & (1 << i))",
        "                if kind == 'acid':",
        "                    if dep:",
        "                        weight *= 10.0 ** (ph - pka)",
        "                        ions += 1",
        "                elif not dep:",
        "                    weight *= 10.0 ** (pka - ph)",
        "                    ions += 1",
        "            total += weight",
        "            if ions == 0:",
        "                part += weight * 10.0 ** logp",
        "            elif penalty is not None:",
        "                part += weight * 10.0 ** (logp - ions * penalty)",
        "        value = math.log10(part) - math.log10(total) if total else logp",
        "        flag = ''",
        "        if {k for k, _ in sites} == {'acid', 'base'}:",
        "            neutral = 0.0",
        "            for mask in range(1 << len(sites)):",
        "                weight = 1.0",
        "                for i, (kind, pka) in enumerate(sites):",
        "                    dep = bool(mask & (1 << i))",
        "                    if kind == 'acid':",
        "                        if dep:",
        "                            weight *= 10.0 ** (ph - pka)",
        "                    elif not dep:",
        "                        weight *= 10.0 ** (pka - ph)",
        "                neutral += weight",
        "            if (1.0 / neutral if neutral else 0.0) < 1e-4:",
        "                flag = 'zwitterion_dominant'",
        "        return value, flag",
    ]
