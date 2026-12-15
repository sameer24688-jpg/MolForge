"""Typed wrapper over Streamlit session state."""
from __future__ import annotations

from typing import Any

import streamlit as st

_KEY_PARSE_CACHE = "_ui_parse_cache"
_KEY_RESULT = "_ui_result"
_KEY_QUEUE = "_ui_adv_queue"
_KEY_SRC_LABEL = "_ui_source_label"
_KEY_RUN_ID = "_ui_run_id"

#: Session key of the explicit large-input opt-in toggle in Options.
ALLOW_LARGE_INPUTS_KEY = "allow_large_inputs"


def get_adv_queue() -> list[dict[str, Any]]:
    return st.session_state.setdefault(_KEY_QUEUE, [])


def clear_adv_queue() -> None:
    st.session_state[_KEY_QUEUE] = []


def get_parse_cache() -> dict[str, Any] | None:
    return st.session_state.get(_KEY_PARSE_CACHE)


def set_parse_cache(value: dict[str, Any]) -> None:
    st.session_state[_KEY_PARSE_CACHE] = value


def clear_parse_cache() -> None:
    st.session_state.pop(_KEY_PARSE_CACHE, None)


def set_result(result: dict[str, Any]) -> None:
    st.session_state[_KEY_RESULT] = result
    st.session_state[_KEY_RUN_ID] = get_run_id() + 1


def get_run_id() -> int:
    """Monotonic run number, used to reset result-viewer widgets after a run."""
    return int(st.session_state.get(_KEY_RUN_ID, 0))


def get_result() -> dict[str, Any] | None:
    return st.session_state.get(_KEY_RESULT)


def clear_result() -> None:
    st.session_state.pop(_KEY_RESULT, None)


def set_source_label(label: str) -> None:
    st.session_state[_KEY_SRC_LABEL] = label


def get_source_label() -> str:
    return st.session_state.get(_KEY_SRC_LABEL, "")


def allow_large_inputs() -> bool:
    """Whether the user opted into files above ``config.max_rows``."""
    return bool(st.session_state.get(ALLOW_LARGE_INPUTS_KEY, False))


def switch_key(name: str) -> str:
    return f"sw_{name}"


def switch_value(key: str, default: bool) -> bool:
    return bool(st.session_state.get(switch_key(key), default))
