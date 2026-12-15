"""Doom-loop detector — stops repeated identical AI plans."""

from __future__ import annotations

import hashlib
from collections import deque
from typing import Any


class DoomLoopDetector:
    """Detect when the planner keeps proposing the same plan."""

    def __init__(self, threshold: int = 3, maxlen: int = 20) -> None:
        self.threshold = threshold
        self._seen: deque[str] = deque(maxlen=maxlen)

    @staticmethod
    def fingerprint(plan: dict[str, Any]) -> str:
        """A stable hash of the plan steps (order-sensitive)."""
        steps = plan.get("steps", [])
        canonical = [(step.get("op"), sorted((step.get("params") or {}).items())) for step in steps]
        blob = repr(canonical).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def check(self, plan: dict[str, Any]) -> bool:
        """Record a plan and return True if it is a repeated identical plan."""
        fp = self.fingerprint(plan)
        if self._seen.count(fp) >= self.threshold - 1:
            return True
        self._seen.append(fp)
        return False

    def clear(self) -> None:
        self._seen.clear()
