"""Elapsed-time display for calculation runs.

The calculation runs on Streamlit's script thread, so a server-side timer would
not update until the run had finished. The running clock therefore uses CSS
integer counters: the browser advances the display once per second while the
Python thread is busy. No JavaScript, package, or rerun loop is required.
"""

from __future__ import annotations


def format_elapsed(seconds: float) -> str:
    """Format a non-negative duration as ``HH:MM:SS``."""
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def running_timer_html() -> str:
    """Return a digital ``HH:MM:SS`` clock and a small animated flask."""
    return """
<div class="cmd-run-clock" role="timer"
     aria-label="Calculation running; elapsed time in hours, minutes and seconds">
  <svg class="cmd-flask" viewBox="0 0 48 48" aria-hidden="true" focusable="false">
    <path class="cmd-flask-glass"
          d="M18 5h12M21 5v13L9 38c-1 2 0 4 3 4h24c3 0 4-2 3-4L27 18V5"/>
    <path class="cmd-flask-liquid"
          d="M14 31c5-3 9 3 14 0s6 0 7 1l4 7c1 2 0 3-3 3H12c-3 0-4-1-3-3z"/>
    <circle class="cmd-bubble cmd-bubble-one" cx="20" cy="32" r="2"/>
    <circle class="cmd-bubble cmd-bubble-two" cx="28" cy="35" r="1.6"/>
    <circle class="cmd-bubble cmd-bubble-three" cx="24" cy="38" r="1.2"/>
  </svg>
  <div>
    <div class="cmd-clock-label">Calculating · h:m:s</div>
    <div class="cmd-clock-digits" aria-hidden="true">
      <span class="cmd-clock-unit cmd-clock-hours"></span><span>:</span>
      <span class="cmd-clock-unit cmd-clock-minutes"></span><span>:</span>
      <span class="cmd-clock-unit cmd-clock-seconds"></span>
    </div>
  </div>
</div>
"""


__all__ = ["format_elapsed", "running_timer_html"]
