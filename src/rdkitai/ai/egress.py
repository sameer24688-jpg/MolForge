"""Process-wide count of bytes sent to any AI provider.

Lives in the ``ai`` layer (not the UI) so the network code and the UI can share
one counter without the engine importing a front-end module.
"""

from __future__ import annotations


class BytesCounter:
    """A tiny process-wide counter of bytes sent to any AI provider.

    Exists so the UI can show a live total even though the network layer lives
    in a different module. Never decrements.
    """

    def __init__(self) -> None:
        self._bytes = 0

    def add(self, n: int) -> None:
        self._bytes += max(0, n)

    @property
    def total(self) -> int:
        return self._bytes


#: Singleton used by the UI and the AI layer.
BYTES_SENT = BytesCounter()
