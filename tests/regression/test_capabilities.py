"""P7.2 — capability probe never raises and degrades safely."""

from __future__ import annotations

import pytest

from rdkitai.engine.fp import capabilities as caps


def test_probe_returns_a_capability_record():
    record = caps.probe()
    assert record.cpu_count >= 1
    assert record.backends["rdkit_cpu"] is True
    assert isinstance(record.cuda_available, bool)
    assert record.as_dict()["backends"]["rdkit_cpu"] is True


def test_cupy_absent_means_cuda_false_and_no_exception():
    record = caps.probe()
    if not record.cupy_available:
        assert record.cuda_available is False


def test_probe_never_raises_when_modules_are_missing():
    # Patch inside a context so the cached probe is refreshed against the real
    # environment afterwards (a leaked pessimistic cache would disable routing).
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(caps, "_module_available", lambda name: False)
        record = caps.probe(refresh=True)
        assert record.fpsim2_available is False
        assert record.cupy_available is False
        assert record.cuda_available is False
    caps.probe(refresh=True)


def test_resolve_device_cuda_falls_back_with_an_explicit_reason():
    record = caps.Capabilities(
        cpu_count=4,
        cupy_available=False,
        cuda_available=False,
        backends={"rdkit_cpu": True, "fpsim2_cpu": False, "fpsim2_cuda": False},
    )
    device, reason = caps.resolve_device("cuda", record)
    assert device == "cpu"
    assert reason and "fell back to CPU" in reason
    assert "cupy" in reason


def test_resolve_device_honours_cuda_when_available():
    record = caps.Capabilities(
        cpu_count=8,
        cupy_available=True,
        cuda_available=True,
        cuda_version="12060",
        backends={"rdkit_cpu": True, "fpsim2_cpu": True, "fpsim2_cuda": True},
    )
    assert caps.resolve_device("cuda", record) == ("cuda", None)
    assert caps.resolve_device("auto", record) == ("cuda", None)
    assert caps.resolve_device("cpu", record) == ("cpu", None)


def test_unknown_device_is_reported_not_raised():
    device, reason = caps.resolve_device("tpu")
    assert device == "cpu"
    assert reason and "unknown device" in reason
