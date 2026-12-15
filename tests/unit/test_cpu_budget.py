"""GR.7 — CPU budget never exceeds core count."""

from __future__ import annotations

from rdkitai.engine.executor import CpuBudget


def test_cpu_budget_reservations():
    budget = CpuBudget(total=2)
    assert budget.claim(2) is True
    assert budget.available == 0
    assert budget.claim(1) is False
    budget.release(2)
    assert budget.available == 2
