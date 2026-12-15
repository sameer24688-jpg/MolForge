"""G0.4 — GUI entry forces CPU-only device."""

from __future__ import annotations

from rdkitai.core.config import Config, force_cpu, resolve_gui_n_jobs


def test_force_cpu_coerces_cuda_and_auto():
    cfg = Config(device="cuda")
    notices = force_cpu(cfg)
    assert cfg.device == "cpu"
    assert notices and "cuda" in notices[0]

    cfg2 = Config(device="auto")
    notices2 = force_cpu(cfg2)
    assert cfg2.device == "cpu"
    assert notices2

    cfg3 = Config(device="cpu")
    assert force_cpu(cfg3) == []


def test_resolve_gui_n_jobs_auto_and_cap():
    cfg = Config(gui_n_jobs=0)
    assert resolve_gui_n_jobs(cfg) >= 1
    cfg.gui_n_jobs = 99_999
    assert resolve_gui_n_jobs(cfg) >= 1
