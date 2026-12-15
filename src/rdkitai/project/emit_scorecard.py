"""Standalone emitters for the scorecard and docking operations.

Each function returns the indented Python that reproduces one engine operation
inside the generated ``pipeline.py``. The generated code depends only on RDKit
and pandas — the rule tables, thresholds and SMARTS it needs are serialized
from the engine at export time, so a printed pipeline can never quietly use
different chemistry from the session that produced it.
"""

from __future__ import annotations

from typing import Any

from rdkitai.project.emit_common import ExportError, logd_helper_lines

#: Emitted `print` line shared by every step.
_ROW_PRINT = '    print("op {name}: {{}} rows".format(len(df)))'


def _finish(name: str) -> str:
    return _ROW_PRINT.format(name=name)


# ---------------------------------------------------------------------------
# compute_sa_score
# ---------------------------------------------------------------------------
def emit_sa_score(name: str, params: dict[str, Any]) -> str:
    lines = [
        "    import os as _os",
        "    from rdkit import RDConfig as _RDConfig",
        "    _sa_dir = _os.path.join(_RDConfig.RDContribDir, 'SA_Score')",
        "    if _sa_dir not in sys.path:",
        "        sys.path.append(_sa_dir)",
        "    import sascorer as _sascorer",
        "    def _sa_score(m):",
        "        if m is None:",
        "            return None",
        "        try:",
        "            return float(_sascorer.calculateScore(m))",
        "        except Exception:",
        "            return None",
        "    df['SA_Score'] = [_sa_score(m) for m in mols]",
        _finish(name),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# compute_cns_mpo
# ---------------------------------------------------------------------------
def emit_cns_mpo(name: str, params: dict[str, Any]) -> str:
    ph = float(params.get("pH", 7.4))
    logd_column = f"LogD_pH{ph:g}"
    lines = [
        "    def _rdkitai_mono_decreasing(value, good_max, bad_min):",
        "        if value is None:",
        "            return None",
        "        x = float(value)",
        "        if x != x:",
        "            return None",
        "        if x <= good_max:",
        "            return 1.0",
        "        if x >= bad_min:",
        "            return 0.0",
        "        return (bad_min - x) / (bad_min - good_max)",
        "    def _rdkitai_hump(value, rise_start, plateau_lo, plateau_hi, fall_end):",
        "        if value is None:",
        "            return None",
        "        x = float(value)",
        "        if x != x:",
        "            return None",
        "        if x <= rise_start or x > fall_end:",
        "            return 0.0",
        "        if x <= plateau_lo:",
        "            return (x - rise_start) / (plateau_lo - rise_start)",
        "        if x <= plateau_hi:",
        "            return 1.0",
        "        return (fall_end - x) / (fall_end - plateau_hi)",
        "    def _rdkitai_cns_mpo(clogp, clogd, mw, tpsa, hbd, pka_basic):",
        "        parts = [",
        "            _rdkitai_mono_decreasing(clogp, 3.0, 5.0),",
        "            _rdkitai_mono_decreasing(clogd, 2.0, 4.0),",
        "            _rdkitai_mono_decreasing(mw, 360.0, 500.0),",
        "            _rdkitai_hump(tpsa, 20.0, 40.0, 90.0, 120.0),",
        "            _rdkitai_mono_decreasing(hbd, 0.5, 3.5),",
        "            1.0 if pka_basic is None"
        " else _rdkitai_mono_decreasing(pka_basic, 8.0, 10.0),",
        "        ]",
        "        if any(part is None for part in parts):",
        "            return None",
        "        return round(float(sum(parts)), 4)",
    ]
    lines += logd_helper_lines("_cns_")
    lines += [
        f"    _cns_logd_column = {logd_column!r}",
        "    _cns_logd_values = (",
        "        df[_cns_logd_column].tolist()",
        "        if _cns_logd_column in df.columns",
        "        else ["
        f"_cns_logd(m, {ph!r}, None, 4)[0] for m in mols]",
        "    )",
        "    _cns_scores = []",
        "    _cns_pass = []",
        "    for _i, _m in enumerate(mols):",
        "        if _m is None:",
        "            _cns_scores.append(None)",
        "            _cns_pass.append(None)",
        "            continue",
        "        _sites = _cns_sites(_m)",
        "        _bases = [pka for kind, pka in _sites if kind == 'base']",
        "        _basic = max(_bases) if _bases else None",
        "        _value = _rdkitai_cns_mpo(",
        "            float(Descriptors.MolLogP(_m)),",
        "            _cns_logd_values[_i],",
        "            float(Descriptors.MolWt(_m)),",
        "            float(rdMolDescriptors.CalcTPSA(_m)),",
        "            float(rdMolDescriptors.CalcNumHBD(_m)),",
        "            _basic,",
        "        )",
        "        _cns_scores.append(_value)",
        "        _cns_pass.append(None if _value is None else _value >= 4.0)",
        "    df['CNS_MPO'] = _cns_scores",
        "    df['CNS_MPO_Pass'] = _cns_pass",
        _finish(name),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# compute_bbb_score
# ---------------------------------------------------------------------------
def emit_bbb_score(name: str, params: dict[str, Any]) -> str:
    lines = [
        "    def _rdkitai_gupta_aromatic_rings(count):",
        "        table = {0: 0.336367, 1: 0.816016, 2: 1.0, 3: 0.691115, 4: 0.199399}",
        "        return table.get(int(count), 0.0)",
        "    def _rdkitai_gupta_heavy_atoms(ha):",
        "        if 5 < ha <= 45:",
        "            return (0.0000443 * ha ** 3 - 0.004556 * ha ** 2",
        "                    + 0.12775 * ha - 0.463) / 0.624231",
        "        return 0.0",
        "    def _rdkitai_gupta_mw_hbn(ratio):",
        "        if 0.05 < ratio <= 0.45:",
        "            return (26.733 * ratio ** 3 - 31.495 * ratio ** 2",
        "                    + 9.5202 * ratio - 0.1358) / 0.72258",
        "        return 0.0",
        "    def _rdkitai_gupta_tpsa(tpsa):",
        "        if 0 < tpsa <= 120:",
        "            return (-0.0067 * tpsa + 0.9598) / 0.9598",
        "        return 0.0",
        "    def _rdkitai_gupta_pka(pka):",
        "        if pka is None:",
        "            return 0.0",
        "        value = float(pka)",
        "        if value != value or not 3 < value <= 11:",
        "            return 0.0",
        "        return (0.00045068 * value ** 4 - 0.016331 * value ** 3",
        "                + 0.18618 * value ** 2 - 0.71043 * value + 0.8579) / 0.597488",
        "    def _rdkitai_bbb(aromatic, heavy, ratio, tpsa, pka):",
        "        if None in (aromatic, heavy, ratio, tpsa):",
        "            return None",
        "        return round(float(",
        "            _rdkitai_gupta_aromatic_rings(aromatic)",
        "            + _rdkitai_gupta_heavy_atoms(heavy)",
        "            + 1.5 * _rdkitai_gupta_mw_hbn(ratio)",
        "            + 2.0 * _rdkitai_gupta_tpsa(tpsa)",
        "            + 0.5 * _rdkitai_gupta_pka(pka)",
        "        ), 4)",
    ]
    lines += logd_helper_lines("_bbb_")
    lines += [
        "    _bbb_scores = []",
        "    for _m in mols:",
        "        if _m is None:",
        "            _bbb_scores.append(None)",
        "            continue",
        "        _mw = float(Descriptors.MolWt(_m))",
        "        _hbd = float(rdMolDescriptors.CalcNumHBD(_m))",
        "        _hba = float(rdMolDescriptors.CalcNumHBA(_m))",
        "        _ratio = (_hbd + _hba) / (_mw ** 0.5) if _mw > 0 else None",
        "        _sites = _bbb_sites(_m)",
        "        _bases = [pka for kind, pka in _sites if kind == 'base']",
        "        _acids = [pka for kind, pka in _sites if kind == 'acid']",
        "        _pka = max(_bases) if _bases else (min(_acids) if _acids else None)",
        "        _bbb_scores.append(_rdkitai_bbb(",
        "            float(rdMolDescriptors.CalcNumAromaticRings(_m)),",
        "            float(_m.GetNumHeavyAtoms()),",
        "            _ratio,",
        "            float(rdMolDescriptors.CalcTPSA(_m)),",
        "            _pka,",
        "        ))",
        "    df['BBB_Score'] = _bbb_scores",
        _finish(name),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# compute_cns_profile
# ---------------------------------------------------------------------------
def emit_cns_profile(name: str, params: dict[str, Any]) -> str:
    lines = [
        "    for _needed in ('CNS_MPO', 'BBB_Score'):",
        "        if _needed not in df.columns:",
        "            raise SystemExit(\"CNS_Profile needs \" + _needed)",
        "    _profiles = []",
        "    for _mpo, _bbb in zip(df['CNS_MPO'].tolist(), df['BBB_Score'].tolist()):",
        "        if _mpo is None or _bbb is None or _mpo != _mpo or _bbb != _bbb:",
        "            _profiles.append(None)",
        "            continue",
        "        _profiles.append('CNS+' if (float(_mpo) >= 4.0 and float(_bbb) >= 4.0)",
        "                         else 'CNS-')",
        "    df['CNS_Profile'] = _profiles",
        _finish(name),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# compute_chem_class
# ---------------------------------------------------------------------------
def emit_chem_class(name: str, params: dict[str, Any]) -> str:
    from rdkitai.engine.scorecard import DOCKING_WEIGHTS

    lines = [
        f"    _rdkitai_docking_weights = {DOCKING_WEIGHTS!r}",
        "    _cls_macrocycle = 12",
        "    _cls_np_min_heavy = 12",
        "    _cls_np_fsp3 = 0.55",
        "    _cls_np_stereo = 2",
        "    _cls_protac_mw = 700.0",
        "    _cls_protac_tpsa = 120.0",
        "    _cls_protac_rings = 3",
        "    _cls_protac_rot = 8",
        "    def _rdkitai_has_macrocycle(m):",
        "        try:",
        "            return any(len(r) >= _cls_macrocycle"
        " for r in m.GetRingInfo().AtomRings())",
        "        except Exception:",
        "            return False",
        "    def _rdkitai_has_spiro(m):",
        "        try:",
        "            return bool(rdMolDescriptors.GetSpiroAtomIndices(m))",
        "        except Exception:",
        "            return False",
        "    def _rdkitai_chem_class(m):",
        "        if m is None:",
        "            return None",
        "        _mw = float(Descriptors.MolWt(m))",
        "        _logp = float(Descriptors.MolLogP(m))",
        "        _hbd = float(rdMolDescriptors.CalcNumHBD(m))",
        "        _hba = float(rdMolDescriptors.CalcNumHBA(m))",
        "        _tpsa = float(rdMolDescriptors.CalcTPSA(m))",
        "        _fsp3 = float(rdMolDescriptors.CalcFractionCSP3(m))",
        "        _rings = float(rdMolDescriptors.CalcNumRings(m))",
        "        _rot = float(rdMolDescriptors.CalcNumRotatableBonds(m))",
        "        _stereo = float(rdMolDescriptors.CalcNumAtomStereoCenters(m))",
        "        _heavy = float(m.GetNumHeavyAtoms())",
        "        _proto = (",
        "            _mw > _cls_protac_mw",
        "            and _tpsa >= _cls_protac_tpsa",
        "            and not _rdkitai_has_macrocycle(m)",
        "            and _rings >= _cls_protac_rings",
        "            and _rot >= _cls_protac_rot",
        "        )",
        "        if _proto:",
        "            return 'PROTAC'",
        "        if _rdkitai_has_macrocycle(m) or _rdkitai_has_spiro(m):",
        "            return 'NP_like'",
        "        if _heavy >= _cls_np_min_heavy and (_fsp3 >= _cls_np_fsp3"
        " or _stereo >= _cls_np_stereo):",
        "            return 'NP_like'",
        "        if _mw <= 500 and _logp <= 5 and _hbd <= 5 and _hba <= 10:",
        "            return 'Ro5'",
        "        if 500 < _mw <= 900 and _logp <= 10 and _hbd <= 10 and _hba <= 15:",
        "            return 'bRo5'",
        "        return 'Other'",
        "    _classes = [_rdkitai_chem_class(m) for m in mols]",
        "    df['ChemClass'] = _classes",
        "    df['DockingWeight'] = [",
        "        None if label is None"
        " else _rdkitai_docking_weights.get(label, 0.5)",
        "        for label in _classes",
        "    ]",
        _finish(name),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# flag_structural_alerts / compute_compound_grade (shared alert helper)
# ---------------------------------------------------------------------------
def _alert_helper_lines(rule_sets: list[str]) -> list[str]:
    """Emit an ``_rdkitai_alerts(rule_set, mol)`` that matches the engine."""
    from rdkitai.engine.filters import PROPERTY_RULE_SETS, _load_smarts

    smarts: dict[str, list[str]] = {}
    for rule_set in rule_sets:
        if rule_set in PROPERTY_RULE_SETS:
            continue
        if rule_set == "pains":
            continue
        smarts[rule_set] = [pattern for _compiled, pattern in _load_smarts(rule_set)]

    lines = [
        f"    _rdkitai_smarts_rules = {smarts!r}",
        f"    _rdkitai_property_rules = {dict(PROPERTY_RULE_SETS)!r}",
        "    _rdkitai_smarts_compiled = {",
        "        name: [Chem.MolFromSmarts(s) for s in patterns]",
        "        for name, patterns in _rdkitai_smarts_rules.items()",
        "    }",
        "    from rdkit.Chem import FilterCatalog as _RDFilterCatalog",
        "    _rdkitai_pains_params = _RDFilterCatalog.FilterCatalogParams()",
        "    _rdkitai_pains_params.AddCatalog(",
        "        _RDFilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)",
        "    _RDKITAI_PAINS = _RDFilterCatalog.FilterCatalog(_rdkitai_pains_params)",
        "    def _rdkitai_pains(m):",
        "        try:",
        "            return [h.GetDescription() for h in _RDKITAI_PAINS.GetMatches(m)]",
        "        except Exception:",
        "            return []",
        "    def _rdkitai_property_alerts(name, m):",
        "        limits = _rdkitai_property_rules[name]",
        "        values = {",
        "            'MW': Descriptors.MolWt(m),",
        "            'LogP': Descriptors.MolLogP(m),",
        "            'HBD': float(rdMolDescriptors.CalcNumHBD(m)),",
        "            'HBA': float(rdMolDescriptors.CalcNumHBA(m)),",
        "            'RotBonds': float(rdMolDescriptors.CalcNumRotatableBonds(m)),",
        "            'TPSA': rdMolDescriptors.CalcTPSA(m),",
        "        }",
        "        out = []",
        "        for prop, limit in limits.items():",
        "            value = values.get(prop)",
        "            if value is not None and value > limit:",
        "                out.append('%s=%.1f>%g' % (prop, value, limit))",
        "        return out",
        "    def _rdkitai_alerts(name, m):",
        "        if m is None:",
        "            return []",
        "        if name == 'pains':",
        "            return _rdkitai_pains(m)",
        "        if name in _rdkitai_property_rules:",
        "            return _rdkitai_property_alerts(name, m)",
        "        return [s for s, p in zip(_rdkitai_smarts_rules[name],",
        "                                  _rdkitai_smarts_compiled[name])",
        "                if m.HasSubstructMatch(p)]",
    ]
    return lines


def emit_flag_alerts(name: str, params: dict[str, Any]) -> str:
    from rdkitai.engine.ops_scorecard import DEFAULT_ALERT_RULE_SETS

    rule_sets = list(params.get("rule_sets") or DEFAULT_ALERT_RULE_SETS)
    lines = _alert_helper_lines(rule_sets)
    lines += [
        f"    _alert_sets = {rule_sets!r}",
        "    _alerted = []",
        "    _alert_counts = []",
        "    _alert_reasons = []",
        "    for _m in mols:",
        "        if _m is None:",
        "            _alerted.append(None)",
        "            _alert_counts.append(None)",
        "            _alert_reasons.append(None)",
        "            continue",
        "        _names = []",
        "        _details = []",
        "        _total = 0",
        "        for _set in _alert_sets:",
        "            _hits = _rdkitai_alerts(_set, _m)",
        "            if not _hits:",
        "                continue",
        "            _names.append(_set)",
        "            _total += len(_hits)",
        "            _details.extend(_set + ':' + h for h in _hits)",
        "        _alerted.append(';'.join(_names))",
        "        _alert_counts.append(_total)",
        "        _alert_reasons.append(';'.join(_details))",
        "    df['Structural_Alerts'] = _alerted",
        "    df['Alert_Count'] = _alert_counts",
        "    df['Alert_Reasons'] = _alert_reasons",
        _finish(name),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# compute_compound_grade
# ---------------------------------------------------------------------------
def emit_compound_grade(name: str, params: dict[str, Any]) -> str:
    from rdkitai.engine.ops_scorecard import DEFAULT_ALERT_RULE_SETS
    from rdkitai.engine.scorecard import GRADE_LABELS

    rule_sets = list(params.get("rule_sets") or DEFAULT_ALERT_RULE_SETS)
    lines = _alert_helper_lines(rule_sets)
    lines += [
        "    import os as _os2",
        "    from rdkit import RDConfig as _RDConfig2",
        "    _sa_dir2 = _os2.path.join(_RDConfig2.RDContribDir, 'SA_Score')",
        "    if _sa_dir2 not in sys.path:",
        "        sys.path.append(_sa_dir2)",
        "    import sascorer as _sascorer2",
        f"    _grade_labels = {GRADE_LABELS!r}",
        f"    _grade_alert_sets = {rule_sets!r}",
        "    def _rdkitai_solubility_class(logs):",
        "        try:",
        "            value = float(logs)",
        "        except (TypeError, ValueError):",
        "            return 'Poor'",
        "        if value != value:",
        "            return 'Poor'",
        "        if value >= -4.0:",
        "            return 'High'",
        "        if value >= -6.0:",
        "            return 'Moderate'",
        "        return 'Poor'",
        "    def _rdkitai_grade_letter(penalties, logp, lipinski_pass):",
        "        if penalties >= 4 or (logp is not None and logp > 6.0):",
        "            return 'D'",
        "        if penalties >= 2:",
        "            return 'C'",
        "        if penalties == 1:",
        "            return 'B' if lipinski_pass else 'C'",
        "        return 'A' if lipinski_pass else 'C'",
        "    _grades = []",
        "    _rationales = []",
        "    for _m in mols:",
        "        if _m is None:",
        "            _grades.append(None)",
        "            _rationales.append(None)",
        "            continue",
        "        _logp = float(Descriptors.MolLogP(_m))",
        "        _mw = float(Descriptors.MolWt(_m))",
        "        _hbd = float(rdMolDescriptors.CalcNumHBD(_m))",
        "        _hba = float(rdMolDescriptors.CalcNumHBA(_m))",
        "        _rot = float(rdMolDescriptors.CalcNumRotatableBonds(_m))",
        "        _aro = float(rdMolDescriptors.CalcNumAromaticRings(_m))",
        "        if 'Structural_Alerts' in df.columns:",
        "            _row = df['Structural_Alerts']",
        "            _alerts_text = _row.iloc[len(_grades)]",
        "            _alerts_text = '' if _alerts_text is None"
        " or _alerts_text != _alerts_text else str(_alerts_text)",
        "        else:",
        "            _alerts_text = ';'.join(",
        "                s for s in _grade_alert_sets if _rdkitai_alerts(s, _m)",
        "            )",
        "        if 'SA_Score' in df.columns:",
        "            _sa_raw = df['SA_Score'].iloc[len(_grades)]",
        "            try:",
        "                _sa = None if _sa_raw is None"
        " or _sa_raw != _sa_raw else float(_sa_raw)",
        "            except (TypeError, ValueError):",
        "                _sa = None",
        "        else:",
        "            try:",
        "                _sa = float(_sascorer2.calculateScore(_m))",
        "            except Exception:",
        "                _sa = None",
        "        _logs = (0.16 - 0.63 * _logp - 0.0062 * _mw",
        "                 + 0.066 * _rot - 0.74 * _aro)",
        "        _sol = _rdkitai_solubility_class(_logs)",
        "        _lipinski = _mw <= 500 and _logp <= 5 and _hbd <= 5 and _hba <= 10",
        "        _penalties = []",
        "        if _alerts_text:",
        "            _penalties.append((2, 'structural alerts: ' + _alerts_text))",
        "        if _sol == 'Poor':",
        "            _penalties.append((1, 'poor aqueous solubility (ESOL)'))",
        "        if _sa is not None and _sa > 6.0:",
        "            _penalties.append((1, 'hard synthesis SA_Score=%.2f>6' % _sa))",
        "        _total = sum(p for p, _ in _penalties)",
        "        _letter = _rdkitai_grade_letter(_total, _logp, _lipinski)",
        "        _parts = ['Total penalties=%d -> %s' % (_total, _letter)]",
        "        if _logp > 6.0:",
        "            _parts.append('logP=%.2f>6' % _logp)",
        "        if not _lipinski:",
        "            _parts.append('Lipinski not passed')",
        "        _parts.extend('%s (+%d)' % (reason, points)"
        " for points, reason in _penalties)",
        "        if len(_parts) == 1:",
        "            _parts.append('no penalties')",
        "        _grades.append(_grade_labels.get(_letter, _letter))",
        "        _rationales.append('; '.join(_parts))",
        "    df['Compound_Grade'] = _grades",
        "    df['Grade_Rationale'] = _rationales",
        _finish(name),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# assess_docking_readiness
# ---------------------------------------------------------------------------
def emit_docking_readiness(name: str, params: dict[str, Any]) -> str:
    embed = bool(params.get("embed", False))
    seed = int(params.get("seed", 42))
    lines = [
        "    from rdkit.Chem import AllChem as _AllChem",
        "    def _rdkitai_undefined_stereo(m):",
        "        try:",
        "            found = Chem.FindMolChiralCenters(",
        "                m, includeUnassigned=True, useLegacyImplementation=False)",
        "        except Exception:",
        "            return 0",
        "        return sum(1 for _idx, label in found if label == '?')",
        "    _docking_ready = []",
        "    _docking_notes = []",
        "    _num_conformers = []",
    ]
    if embed:
        lines += [
            "    def _rdkitai_embed(m):",
            "        try:",
            "            work = _AllChem.AddHs(m)",
            "            _params = _AllChem.ETKDGv3()",
            f"            _params.randomSeed = {seed}",
            "            if _AllChem.EmbedMolecule(work, _params) != 0:",
            "                return (False, 0, 'ETKDG embed failed')",
            "        except Exception as exc:",
            "            return (False, 0, 'ETKDG embed failed: %s' % exc)",
            "        try:",
            "            _AllChem.MMFFOptimizeMolecule(work)",
            "        except Exception:",
            "            return (True, 1, 'MMFF optimisation skipped')",
            "        return (True, 1, '')",
        ]
    lines += [
        "    for _m in mols:",
        "        if _m is None:",
        "            _docking_ready.append(False)",
        "            _docking_notes.append('unparseable SMILES')",
        "            _num_conformers.append(None)",
        "            continue",
        "        _problems = []",
        "        if len(Chem.GetMolFrags(_m)) > 1:",
        "            _problems.append('mixture: strip salts first')",
        "        _heavy = _m.GetNumHeavyAtoms()",
        "        if _heavy < 3:",
        "            _problems.append('%d heavy atom(s) < 3' % _heavy)",
        "        _undefined = _rdkitai_undefined_stereo(_m)",
        "        if _undefined:",
        "            _problems.append('%d undefined stereocentre(s)' % _undefined)",
    ]
    if embed:
        lines += [
            "        if not _problems:",
            "            _ok, _count, _note = _rdkitai_embed(_m)",
            "            _num_conformers.append(_count)",
            "            if not _ok:",
            "                _problems.append(_note)",
            "            elif _note:",
            "                _problems.append(_note)",
            "        else:",
            "            _num_conformers.append(int(_m.GetNumConformers()))",
        ]
    else:
        lines += ["        _num_conformers.append(int(_m.GetNumConformers()))"]
    lines += [
        "        _docking_ready.append(not _problems)",
        "        _docking_notes.append('; '.join(_problems))",
        "    df['Docking_Ready'] = _docking_ready",
        "    df['Docking_Notes'] = _docking_notes",
        "    df['NumConformers'] = _num_conformers",
        _finish(name),
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# compute_composite_score
# ---------------------------------------------------------------------------
def emit_composite_score(name: str, params: dict[str, Any]) -> str:
    """The composite needs the docking column, which the SMILES input cannot carry."""
    raise ExportError(
        "compute_composite_score cannot be exported: it ranks on 'Docking_Score', "
        "which comes from a docking file rather than from the input structures. "
        "Re-import the docking scores into the replayed library, or append the "
        "Docking_Score column to the input first."
    )


def emit_import_docking(name: str, params: dict[str, Any]) -> str:
    """Docking scores come from a file, so a standalone replay cannot rebuild them."""
    raise ExportError(
        "import_docking_scores cannot be exported: the docking scores come from a "
        "file outside the library, so pipeline.py cannot recreate them. Re-import "
        "the docking file into the replayed library, or append the Docking_Score "
        "column to the input first."
    )


#: op name -> emitter.
EMITTERS = {
    "compute_sa_score": emit_sa_score,
    "compute_cns_mpo": emit_cns_mpo,
    "compute_bbb_score": emit_bbb_score,
    "compute_cns_profile": emit_cns_profile,
    "compute_chem_class": emit_chem_class,
    "flag_structural_alerts": emit_flag_alerts,
    "compute_compound_grade": emit_compound_grade,
    "assess_docking_readiness": emit_docking_readiness,
    "compute_composite_score": emit_composite_score,
    "import_docking_scores": emit_import_docking,
}


def emit_scorecard_step(name: str, params: dict[str, Any]) -> str | None:
    """Return the standalone snippet for *name*, or ``None`` if it is not ours."""
    emitter = EMITTERS.get(name)
    if emitter is None:
        return None
    return emitter(name, params)
